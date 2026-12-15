# -*- coding: utf-8 -*-
"""Tests for agentica.subagents registry execution helpers."""
import asyncio
import inspect
import json
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentica.agent import Agent
from agentica.memory.models import SessionSummary
from agentica.model.message import Message
from agentica.model.openai import OpenAIChat
from agentica.run.response import RunResponse
from agentica.subagents import (
    SubagentConfig,
    SubagentRegistry,
    SubagentRun,
    get_subagent_config,
    get_subagent_configs,
)
from agentica.subagents.runtime import _RUNTIME_SUBAGENT_CONFIGS
from agentica.tools.base import Function, FunctionCall, Tool
from agentica.tools.builtin import BuiltinFileTool
from agentica.tools.builtin_task_tool import BuiltinTaskTool
from agentica.workspace import Workspace

AGENT_ID = "sa_0123456789abcdef"
RUN_ID = "r_123456789abcdef0"


class RecordingAgent(Agent):
    """Keep the real child's memory, logging, steering and teardown."""

    last_init_kwargs = None
    run_delay = 0.0

    def __init__(self, **kwargs):
        RecordingAgent.last_init_kwargs = kwargs
        super().__init__(**kwargs)

    async def run_stream(self, task, config=None):
        await asyncio.sleep(self.run_delay)
        yield SimpleNamespace(event="RunResponse", content=f"done:{task}", tools=None)


def _fake_model(model_id="fake-main-model"):
    return OpenAIChat(id=model_id, api_key="fake_openai_key")


def _make_parent_agent(auxiliary_model=None, *, session_id=None, user_id=None, work_dir=None, session_base_dir=None):
    parent = Agent(
        name="parent",
        agent_id="parent-agent-id",
        model=_fake_model(),
        auxiliary_model=auxiliary_model,
        tools=[
            Function(name="read_file", entrypoint=lambda: None),
            Function(name="write_file", entrypoint=lambda: None),
            Function(name="task", entrypoint=lambda: None),
        ],
        context={},
        session_id=session_id,
        user_id=user_id,
        work_dir=work_dir,
        session_base_dir=session_base_dir,
        enable_session_log=session_base_dir is not None,
    )
    parent._run_max_api_retry = 2
    return parent


def _make_toolkit():
    def read_file():
        return None

    def write_file():
        return None

    def task():
        return None

    toolkit = Tool(name="file_tools")
    toolkit.register(read_file)
    toolkit.register(write_file)
    toolkit.register(task)
    return toolkit


@pytest.fixture(autouse=True)
def reset_subagent_registry():
    SubagentRegistry._instance = None
    _RUNTIME_SUBAGENT_CONFIGS.clear()
    RecordingAgent.last_init_kwargs = None
    RecordingAgent.run_delay = 0.0
    yield
    SubagentRegistry._instance = None
    _RUNTIME_SUBAGENT_CONFIGS.clear()


def test_spawn_applies_config_to_child_agent(tmp_path):
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["worker"] = SubagentConfig(
        type="worker",
        name="worker",
        description="worker",
        system_prompt="system prompt",
        allowed_tools=["read_file", "task"],
        denied_tools=["task"],
        tool_call_limit=7,
        can_spawn_subagents=False,
        inherit_workspace=True,
        inherit_context=True,
        timeout=5,
    )

    parent = _make_parent_agent()

    parent.workspace = Workspace(str(tmp_path))
    parent.working_memory.summary = SessionSummary(summary="parent summary")
    with patch("agentica.agent.Agent", RecordingAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="inspect this", agent_type="worker")
        )

    assert result["status"] == "completed"
    init_kwargs = RecordingAgent.last_init_kwargs
    assert init_kwargs is not None
    assert "system prompt" in init_kwargs["instructions"]
    assert "parent summary" not in init_kwargs["instructions"]
    assert "inspect this" not in init_kwargs["instructions"]
    assert "parent summary" in result["content"]
    assert result["content"].count("inspect this") == 1
    assert init_kwargs["add_history_to_context"] is True
    assert init_kwargs["enable_session_log"] is False
    assert not result["transcript_path"]
    assert [tool.name for tool in init_kwargs["tools"]] == ["read_file"]
    assert init_kwargs["workspace"] is parent.workspace
    assert init_kwargs["tool_config"].tool_call_limit == 7
    assert init_kwargs["context"]["_subagent_depth"] == 1
    assert init_kwargs["context"]["_can_spawn_subagents"] is False


def test_spawn_persists_child_transcript_and_returns_locator(tmp_path):
    """A completed subagent must leave a readable transcript, not only a short
    parent-facing summary. The locator is the recovery path when the summary is
    insufficient."""
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["worker"] = SubagentConfig(
        type="worker",
        name="worker",
        description="worker",
        system_prompt="system prompt",
    )
    parent = _make_parent_agent(
        session_id="parent-session",
        session_base_dir=str(tmp_path / "sessions"),
        work_dir=str(tmp_path),
        user_id="u1",
    )

    async def run_stream(self, task, config=None):
        self._session_log.append("user", task)
        self._session_log.append("assistant", "child saw ZX-41827")
        yield SimpleNamespace(event="RunResponse", content="summary only", tools=None)

    with patch.object(Agent, "run_stream", run_stream):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="inspect ticket ZX-41827", agent_type="worker")
        )

    assert result["status"] == "completed"
    assert re.fullmatch(r"sa_[0-9a-f]+", result["agent_id"])
    assert re.fullmatch(r"r_[0-9a-f]+", result["run_id"])
    assert result["child_session_id"] == f"parent-session.subagent.{result['agent_id']}"
    assert result["transcript_path"].endswith(f"{result['child_session_id']}.jsonl")
    transcript = Path(result["transcript_path"])
    assert transcript.is_file()
    text = transcript.read_text(encoding="utf-8")
    assert "inspect ticket ZX-41827" in text
    assert "child saw ZX-41827" in text

    meta_path = Path(result["transcript_path"]).with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["parent_session_id"] == "parent-session"
    assert meta["agent_id"] == result["agent_id"]
    assert meta["parent_run_id"] == ""
    assert meta["subagent_run_id"] == result["run_id"]
    assert meta["source"] == "subagent"


def test_spawn_records_child_tool_output_paths_in_summary(tmp_path):
    """The parent summary must not reduce child tool output to a count only;
    it needs a path that can recover the exact text on demand."""
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["worker"] = SubagentConfig(
        type="worker",
        name="worker",
        description="worker",
        system_prompt="system prompt",
    )
    parent = _make_parent_agent()
    parent.session_id = "parent-session"
    parent.work_dir = str(tmp_path)
    parent.user_id = "u1"
    full_tool_output = "line 1\nunique-child-tool-output-ZX-41827\nline 3"

    class _ToolOutputAgent(RecordingAgent):
        async def run_stream(self, task, config=None):
            tool = {
                "tool_name": "read_file",
                "tool_call_id": "call-read-1",
                "tool_args": {"file_path": "target.py"},
            }
            yield SimpleNamespace(event="ToolCallStarted", content=None, tools=[tool])
            done = dict(tool)
            done["content"] = full_tool_output
            done["metrics"] = {"time": 0.1}
            yield SimpleNamespace(event="ToolCallCompleted", content=None, tools=[done])
            yield SimpleNamespace(event="RunResponse", content="summary", tools=None)

    with patch("agentica.agent.Agent", _ToolOutputAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="inspect", agent_type="worker")
        )

    summary = result["tool_calls_summary"]
    assert summary[0]["name"] == "read_file"
    output_path = Path(summary[0]["output_path"])
    assert output_path.is_file()
    assert output_path.read_text(encoding="utf-8") == full_tool_output
    assert "unique-child-tool-output-ZX-41827" not in json.dumps(summary, ensure_ascii=False)
    assert "input" not in summary[0]


def test_spawn_filters_toolkit_functions_by_allowed_and_denied_lists():
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["worker"] = SubagentConfig(
        type="worker",
        name="worker",
        description="worker",
        system_prompt="system prompt",
        allowed_tools=["read_file", "task"],
        denied_tools=["task"],
    )
    parent = _make_parent_agent()
    parent.tools = [_make_toolkit()]

    with patch("agentica.agent.Agent", RecordingAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="inspect this", agent_type="worker")
        )

    assert result["status"] == "completed"
    init_kwargs = RecordingAgent.last_init_kwargs
    assert init_kwargs is not None
    assert len(init_kwargs["tools"]) == 1
    toolkit = init_kwargs["tools"][0]
    assert isinstance(toolkit, Tool)
    assert list(toolkit.functions.keys()) == ["read_file"]


def test_spawn_honors_timeout():
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["slow"] = SubagentConfig(
        type="slow",
        name="slow",
        description="slow",
        system_prompt="system prompt",
        timeout=0.01,
    )
    parent = _make_parent_agent()
    RecordingAgent.run_delay = 0.05

    with patch("agentica.agent.Agent", RecordingAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="slow task", agent_type="slow")
        )

    assert result["status"] == "timeout"
    assert "timed out" in result["error"].lower()
    # Even with no partial output produced, timeout must include the
    # standard payload keys so callers can render the result uniformly.
    assert result["partial"] is True
    assert "content" in result
    assert "tool_calls_summary" in result


class _CumulativeToolStreamAgent(RecordingAgent):
    """Mimics ``Agent.run_stream`` producing the cumulative ``chunk.tools`` list
    that ``Runner`` actually emits — every ToolCall* event includes ALL tool
    calls so far in the run, not just the newly-affected one. The registry is
    expected to dedupe by ``tool_call_id``.
    """

    async def run_stream(self, task, config=None):
        # Simulate two tool calls (read_file + ls), each going through
        # started -> completed, with the cumulative list growing each chunk.
        t1 = {"id": "call_1", "tool_name": "read_file",
              "tool_args": {"file_path": "a.py"}}
        t2 = {"id": "call_2", "tool_name": "glob",
              "tool_args": {"pattern": "*", "path": "."}}
        # call_1 started
        yield SimpleNamespace(event="ToolCallStarted", content=None, tools=[dict(t1)])
        # call_1 completed (cumulative list still has call_1, now with content)
        t1_done = {**t1, "content": "file content"}
        yield SimpleNamespace(event="ToolCallCompleted", content=None, tools=[t1_done])
        # call_2 started — chunk.tools now has both
        yield SimpleNamespace(event="ToolCallStarted", content=None,
                              tools=[t1_done, dict(t2)])
        # call_2 completed — chunk.tools still has both, both with content
        t2_done = {**t2, "content": "listing"}
        yield SimpleNamespace(event="ToolCallCompleted", content=None,
                              tools=[t1_done, t2_done])
        yield SimpleNamespace(event="RunResponse", content=f"done:{task}", tools=None)


def test_spawn_dedupes_subagent_tool_events_by_call_id():
    """Regression: cumulative chunk.tools must not cause duplicate
    subagent.tool_started/completed events or inflate tool_count."""
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["coder"] = SubagentConfig(
        type="coder",
        name="coder",
        description="coder",
        system_prompt="prompt",
    )
    parent = _make_parent_agent()
    received = []
    parent._event_callback = received.append

    with patch("agentica.agent.Agent", _CumulativeToolStreamAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="do work", agent_type="coder")
        )

    assert result["status"] == "completed"
    assert result["tool_count"] == 2, (
        f"Expected exactly 2 tool calls, got {result['tool_count']}. "
        "Cumulative chunk.tools must be deduped by tool_call_id."
    )
    started = [e for e in received if e["type"] == "subagent.tool_started"]
    completed = [e for e in received if e["type"] == "subagent.tool_completed"]
    assert len(started) == 2
    assert len(completed) == 2
    assert [e["tool_name"] for e in started] == ["read_file", "glob"]
    assert [e["tool_name"] for e in completed] == ["read_file", "glob"]
    for events in (started, completed):
        assert [e.get("tool_call_id") for e in events] == ["call_1", "call_2"]
    start_event = next(event for event in received if event["type"] == "subagent.start")
    end_events = [e for e in received if e["type"] == "subagent.end"]
    assert len(end_events) == 1
    for event in [start_event, *started, *completed, *end_events]:
        assert event["agent_id"] == result["agent_id"]
        assert event["run_id"] == result["run_id"]
    assert start_event["max_turns"] == 100
    assert start_event["tool_call_limit"] is None


def test_spawn_batch_returns_error_for_invalid_spec_and_keeps_order():
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["worker"] = SubagentConfig(
        type="worker",
        name="worker",
        description="worker",
        system_prompt="system prompt",
    )
    parent = _make_parent_agent()

    with patch("agentica.agent.Agent", RecordingAgent):
        results = asyncio.run(
            registry.spawn_batch(
                parent_agent=parent,
                tasks=[
                    {"type": "worker"},
                    {"task": "valid task", "type": "worker"},
                ],
            )
        )

    assert len(results) == 2
    assert results[0]["status"] == "error"
    assert "task" in results[0]["error"].lower()
    assert results[1]["status"] == "completed"
    assert results[1]["content"].count("valid task") == 1


# ---------------------------------------------------------------------------
# Regression tests for the "task tool keeps failing" bug family.
#
# Root cause (pre-fix): ``_run_child_streaming`` accumulated ``final_content``
# into a local variable, so when ``asyncio.wait_for`` cancelled it on timeout
# (or when the user Ctrl+C'd, or an exception bubbled), every byte of
# streamed content and every completed tool call was silently discarded.
# The parent Agent then saw ``content=""`` and reported "task failed".
#
# Fix: spawn() injects a mutable ``partial_sink`` dict which _run_child_streaming
# mirrors on every chunk. On timeout / exception / cancel, spawn() reads the
# sink and returns partial output with a truthful ``status`` and ``partial=True``.
# ---------------------------------------------------------------------------


class _PartialThenHangAgent(RecordingAgent):
    """Yields two content chunks + one completed tool call, then hangs forever.

    Simulates a real subagent that did meaningful work before a timeout fires.
    """

    async def run_stream(self, task, config=None):
        yield SimpleNamespace(event="RunResponse", content="first-half. ", tools=None)
        yield SimpleNamespace(
            event="ToolCallStarted", content=None,
            tools=[{"tool_call_id": "tc-1", "tool_name": "read_file",
                    "tool_args": {"file_path": "a.py"}}],
        )
        yield SimpleNamespace(
            event="ToolCallCompleted", content=None,
            tools=[{"tool_call_id": "tc-1", "tool_name": "read_file",
                    "tool_args": {"file_path": "a.py"}, "content": "content of a.py"}],
        )
        yield SimpleNamespace(event="RunResponse", content="second-half.", tools=None)
        # Hang so wait_for cancels us mid-flight.
        await asyncio.sleep(1)


def test_spawn_timeout_preserves_partial_content_and_tool_calls():
    """Bug: pre-fix, timeout returned content='' and threw away tool calls."""
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["slowish"] = SubagentConfig(
        type="slowish",
        name="slowish",
        description="slow",
        system_prompt="s",
        timeout=0.05,  # cut short before the hang
    )
    parent = _make_parent_agent()

    with patch("agentica.agent.Agent", _PartialThenHangAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="do slow work", agent_type="slowish")
        )

    assert result["status"] == "timeout"
    assert result["partial"] is True
    # Both content chunks must survive the timeout.
    assert "first-half" in result["content"]
    assert "second-half" in result["content"]
    # Note in the header must be present so the parent LLM knows why.
    assert "timed out" in result["content"].lower()
    # Completed tool call must be preserved.
    assert result["tool_count"] == 1
    assert result["tool_calls_summary"][0]["name"] == "read_file"


class _AnswersWhenSteeredAgent(RecordingAgent):
    """Keeps working until steered, then answers from what it has."""

    steered: list = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._wake = asyncio.Event()

    def steer(self, guidance="", *, automated=False, source=None, **_):
        _AnswersWhenSteeredAgent.steered.append((guidance, automated, source))
        self._wake.set()
        return True

    async def run_stream(self, task, config=None):
        await self._wake.wait()
        yield SimpleNamespace(event="RunResponse", content="findings: a.py:3", tools=None)


def test_wrap_up_delay_leaves_room_before_the_hard_timeout():
    from agentica.subagents.runtime import wrap_up_delay

    assert wrap_up_delay(1800) == 1500
    assert wrap_up_delay(100) == 80


def test_spawn_steers_child_to_answer_before_timeout():
    """Bug: a child that never stops reading hit the hard timeout and returned
    only tool names; it must be told to wrap up while there is time left."""
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["wrapper"] = SubagentConfig(
        type="wrapper", name="wrapper", description="w", system_prompt="s",
        timeout=1,
    )
    _AnswersWhenSteeredAgent.steered = []
    parent = _make_parent_agent()

    with patch("agentica.agent.Agent", _AnswersWhenSteeredAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="explore", agent_type="wrapper")
        )

    assert result["status"] == "completed"
    assert result["content"] == "findings: a.py:3"
    assert len(_AnswersWhenSteeredAgent.steered) == 1
    guidance, automated, source = _AnswersWhenSteeredAgent.steered[0]
    assert automated is True
    assert source == "wrap_up"
    assert "Do not call any more tools" in guidance


class _MaxTurnsBreakAgent(RecordingAgent):
    """Simulates Runner reaching max_turns: returns content + break_reason set."""

    async def run_stream(self, task, config=None):
        yield SimpleNamespace(event="RunResponse", content="partial answer before limit", tools=None)
        # Runner sets ``self.run_response.break_reason = "MAX_TURNS"`` when the
        # turn budget is exhausted.
        self.run_response.break_reason = "MAX_TURNS"


def test_spawn_max_turns_returns_truncated_status_with_content():
    """Bug: pre-fix, max_turns silently returned ``status=completed`` with the
    partial content — indistinguishable from a real answer."""
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["maxturner"] = SubagentConfig(
        type="maxturner",
        name="maxturner",
        description="mt",
        system_prompt="s",
    )
    parent = _make_parent_agent()

    with patch("agentica.agent.Agent", _MaxTurnsBreakAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="huge task", agent_type="maxturner")
        )

    assert result["status"] == "max_turns"
    assert result["partial"] is True
    assert "partial answer before limit" in result["content"]
    assert "max_turns" in result["content"].lower() or "limit" in result["content"].lower()


class _ToolCallLimitBreakAgent(RecordingAgent):
    async def run_stream(self, task, config=None):
        yield SimpleNamespace(event="RunResponse", content="work in progress", tools=None)
        self.run_response.break_reason = "TOOL_CALL_LIMIT"


def test_spawn_tool_call_limit_returns_dedicated_status():
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["tcl"] = SubagentConfig(
        type="tcl", name="tcl", description="tcl", system_prompt="s",
    )
    parent = _make_parent_agent()

    with patch("agentica.agent.Agent", _ToolCallLimitBreakAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="t", agent_type="tcl")
        )

    assert result["status"] == "tool_call_limit"
    assert result["partial"] is True
    assert "work in progress" in result["content"]


class _PartialThenRaiseAgent(RecordingAgent):
    async def run_stream(self, task, config=None):
        yield SimpleNamespace(event="RunResponse", content="got this far ", tools=None)
        raise RuntimeError("model API blew up")


def test_spawn_exception_returns_partial_not_empty():
    """Bug: pre-fix, any mid-stream exception returned content=''."""
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["boomer"] = SubagentConfig(
        type="boomer", name="boomer", description="b", system_prompt="s",
    )
    parent = _make_parent_agent()

    with patch("agentica.agent.Agent", _PartialThenRaiseAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="t", agent_type="boomer")
        )

    assert result["status"] == "error"
    assert result["partial"] is True
    assert "got this far" in result["content"]
    assert "model API blew up" in result["error"]


def test_default_timeout_is_generous():
    """Guard against regression: default timeout must be big enough that real
    long-running investigations don't hit it from tool loops and upstream latency."""
    cfg = SubagentConfig(
        type="x", name="x", description="x", system_prompt="s",
    )
    # An hour: p90 of successful runs is ~1000s; a run past it is spending the
    # budget on model requests, not converging.
    assert cfg.timeout == 60 * 60


def test_builtin_task_tool_surfaces_partial_on_timeout():
    """BuiltinTaskTool must forward partial content when the subagent hits a
    budget limit — not just drop it with a bare error string."""
    tool = BuiltinTaskTool()

    async def fake_spawn(self, **kwargs):
        return {
            "status": "timeout",
            "error": "Subagent timed out after 1 seconds",
            "agent_type": "code",
            "subagent_name": "code",
            "agent_id": AGENT_ID,
            "run_id": RUN_ID,
            "content": "[timed out]\n\npartial work done",
            "tool_calls_summary": [{"name": "read_file", "info": "a.py"}],
            "tool_count": 1,
            "elapsed_seconds": 1.0,
            "partial": True,
        }

    tool.set_parent_agent(_make_parent_agent())

    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        raw = asyncio.run(tool.task(description="d", prompt="d", subagent_type="code"))
    payload = json.loads(raw)
    assert payload["success"] is False
    assert payload["status"] == "timeout"
    assert payload["agent_id"] == AGENT_ID
    assert payload["run_id"] == RUN_ID
    assert payload["partial"] is True
    assert "partial work done" in payload["result"]
    assert payload["tool_calls_summary"][0]["name"] == "read_file"


def test_builtin_task_tool_spills_large_completed_result_and_keeps_locators(tmp_path, monkeypatch):
    """The task result handed to the parent should be a bounded preview plus a
    read_file-able path when the subagent's final answer is large. A test that
    only checks for a key would miss the failure mode; this verifies the saved
    file contains the exact middle that the preview omits."""
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    tool = BuiltinTaskTool()
    head = "HEAD\n" + ("h\n" * 30000)
    middle = "MIDDLE-ONLY-ZX-41827\n"
    tail = ("t\n" * 30000) + "TAIL\n"
    long_result = head + middle + tail
    transcript_path = str(tmp_path / "child.jsonl")

    async def fake_spawn(self, **kwargs):
        return {
            "status": "completed",
            "agent_type": "code",
            "subagent_name": "code",
            "model": "fake",
            "model_tier": "auxiliary",
            "agent_id": AGENT_ID,
            "run_id": RUN_ID,
            "child_session_id": f"parent.subagent.{AGENT_ID}",
            "transcript_path": transcript_path,
            "content": long_result,
            "tool_calls_summary": [],
            "tool_count": 0,
            "execution_time": 0.1,
        }

    parent = _make_parent_agent(session_id="parent", work_dir=str(tmp_path), user_id="u1")
    parent.model.functions = {"read_file": parent.tools[0]}
    tool.set_parent_agent(parent)

    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        raw = asyncio.run(tool.task(description="d", prompt="d", subagent_type="code"))
    payload = json.loads(raw)
    assert payload["success"] is True
    assert payload["agent_id"] == AGENT_ID
    assert payload["run_id"] == RUN_ID
    assert payload["child_session_id"] == f"parent.subagent.{AGENT_ID}"
    assert payload["transcript_path"] == transcript_path
    assert "<persisted-output>" in payload["result"]
    assert "MIDDLE-ONLY-ZX-41827" not in payload["result"]
    saved_line = next(
        line for line in payload["result"].splitlines()
        if line.endswith(f"{RUN_ID}-result.txt")
    )
    assert Path(saved_line).read_text(encoding="utf-8") == long_result


async def _spawn_for_lookup(parent, answer="private answer"):
    """Exercise registration, ownership and result storage before querying."""
    async def run_stream(child, task, config=None):
        if child.session_log is not None:
            child.session_log.append("user", task)
            child.session_log.append("assistant", answer)
        call = {"tool_name": "read_file", "tool_call_id": "read-1", "tool_args": {"file_path": "a.py"}}
        yield RunResponse(event="ToolCallStarted", tools=[call])
        yield RunResponse(event="ToolCallCompleted", tools=[{**call, "content": "one\ntwo\nthree"}])
        yield RunResponse(content=answer)

    with patch.object(Agent, "run_stream", run_stream):
        result = await SubagentRegistry().spawn(parent, task="lookup the trace", agent_type="code")
    assert result["status"] == "completed"
    return result


@pytest.mark.asyncio
async def test_builtin_task_tool_get_task_result_returns_registry_record(tmp_path):
    parent = _make_parent_agent(session_id="parent", session_base_dir=str(tmp_path))
    run = await _spawn_for_lookup(parent, "final answer with ZX-41827")
    tool = BuiltinTaskTool()
    tool.set_parent_agent(parent)
    payload = json.loads(await tool.get_task_result(run["agent_id"], run_id=run["run_id"]))
    assert payload["found"] is True
    assert payload["status"] == "completed"
    assert payload["subagent_type"] == "code"
    assert payload["task"] == "lookup the trace"
    assert payload["result"] == "final answer with ZX-41827"
    for key in ("agent_id", "run_id", "child_session_id", "transcript_path", "tool_calls_summary"):
        assert payload[key] == run[key]
    assert Path(payload["transcript_path"]).is_file()
    call, = payload["tool_calls_summary"]
    assert call["name"] == "read_file"
    assert "a.py" in call["info"]
    assert "input" not in call
    assert Path(call["output_path"]).read_text() == "one\ntwo\nthree"


# ---------------------------------------------------------------------------
# Locator hardening: tenant isolation, best-effort persistence, spill reuse,
# safe session ids, artifact retention, and a bounded get_task_result.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["user_id", "work_dir", "session_id"])
async def test_foreign_parent_cannot_query_resume_or_stop_a_child(tmp_path, field):
    registry = SubagentRegistry()
    identity = dict(
        user_id="tenant-A", session_id="parent", work_dir=str(tmp_path),
        session_base_dir=str(tmp_path / "sessions"),
    )
    parent = _make_parent_agent(**identity)
    run = await _spawn_for_lookup(parent)
    identity[field] = str(tmp_path / "other") if field == "work_dir" else "other"
    other = _make_parent_agent(**identity)
    tool = BuiltinTaskTool()
    tool.set_parent_agent(other)
    agent_id = run["agent_id"]
    denied = json.loads(await tool.get_task_result(agent_id, run_id=run["run_id"]))
    assert denied["found"] is False
    assert "private answer" not in json.dumps(denied)
    assert (await registry.send_input(other, agent_id, "continue"))["found"] is False
    assert registry.stop_task(other, agent_id, run_id=run["run_id"])["found"] is False
    tool.set_parent_agent(parent)
    allowed = json.loads(await tool.get_task_result(agent_id))
    assert allowed["found"] is True
    assert allowed["result"] == "private answer"


@pytest.mark.asyncio
async def test_lookup_normalizes_default_user_but_requires_original_sessionless_parent():
    registry = SubagentRegistry()
    parent = _make_parent_agent()
    run = await _spawn_for_lookup(parent)
    agent_id = run["agent_id"]
    assert (await registry.get_task_result(parent, agent_id))["found"] is True
    parent.user_id = "default"
    assert (await registry.get_task_result(parent, agent_id))["found"] is True
    other = _make_parent_agent(user_id="default")
    assert (await registry.get_task_result(other, agent_id))["found"] is False
    assert registry.get(run["run_id"]).result == "private answer"
    assert registry.get_for_owner(run["run_id"], "default") is not None
    assert registry.get_for_owner(run["run_id"], None) is not None
    assert registry.get_for_owner(run["run_id"], "someone-else") is None


@pytest.mark.asyncio
async def test_lookup_rejects_another_childs_run_id():
    parent = _make_parent_agent()
    first = await _spawn_for_lookup(parent)
    second = await _spawn_for_lookup(parent)
    result = await SubagentRegistry().get_task_result(parent, first["agent_id"], run_id=second["run_id"])
    assert result["found"] is False


def test_child_tool_output_write_failure_does_not_fail_the_run(tmp_path, monkeypatch):
    """Persisting evidence is best-effort; a full disk is not a task failure."""
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["worker"] = SubagentConfig(
        type="worker", name="worker", description="worker", system_prompt="system prompt",
    )
    parent = _make_parent_agent()
    parent.session_id = "parent-session"
    parent.work_dir = str(tmp_path)
    parent.user_id = "u1"

    class _ToolOutputAgent(RecordingAgent):
        async def run_stream(self, task, config=None):
            tool = {"tool_name": "read_file", "tool_call_id": "call-1", "tool_args": {}}
            yield SimpleNamespace(event="ToolCallStarted", content=None, tools=[tool])
            done = dict(tool)
            done["content"] = "evidence"
            done["metrics"] = {"time": 0.1}
            yield SimpleNamespace(event="ToolCallCompleted", content=None, tools=[done])
            yield SimpleNamespace(event="RunResponse", content="summary", tools=None)

    # The guard lives inside _write_child_tool_output, so make the real disk
    # write fail rather than replacing the whole helper.
    monkeypatch.setattr(
        Path, "write_text",
        lambda self, *a, **kw: (_ for _ in ()).throw(OSError("disk full")),
    )
    with patch("agentica.agent.Agent", _ToolOutputAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="inspect", agent_type="worker")
        )

    assert result["status"] == "completed"
    assert result["content"] == "summary"
    assert "output_path" not in result["tool_calls_summary"][0]


def test_spilled_child_output_reuses_the_full_copy_path(tmp_path):
    """A preview of a preview makes the parent hop twice; point at the full file."""
    from agentica.compression.tool_result_storage import maybe_persist_result

    # The child's own spill, written by the real writer, so this pins the
    # format the reader parses rather than a hand-copied imitation of it.
    preview = maybe_persist_result(
        "execute", "child-call", "X" * 60000, session_id="child",
        cwd=str(tmp_path), user_id="u1", recoverable=True,
    )
    full = Path(preview.split("Full output saved to:\n", 1)[1].split("\n", 1)[0])
    assert full.read_text(encoding="utf-8") == "X" * 60000
    path = SubagentRegistry._write_child_tool_output(
        run_id=RUN_ID, child_session_id=f"s.subagent.{AGENT_ID}",
        tool_call_id="call-1", tool_name="execute", content=preview,
        cwd=str(tmp_path), user_id="u1",
    )
    assert path == str(full)
    # No second copy was written for the parent.
    assert not any(p.name.startswith(f"{RUN_ID}-") for p in tmp_path.rglob("*.txt"))


def test_truncated_child_output_gets_no_locator(tmp_path):
    path = SubagentRegistry._write_child_tool_output(
        run_id=RUN_ID, child_session_id=f"s.subagent.{AGENT_ID}",
        tool_call_id="call-1", tool_name="execute",
        content="<truncated-output>no full copy exists</truncated-output>",
        cwd=str(tmp_path), user_id="u1",
    )
    assert path == ""


def test_incomplete_spill_gets_no_misleading_locator(tmp_path):
    """A killed-at-cap copy is not the full output; never point at it."""
    partial = tmp_path / "partial.txt"
    partial.write_text("first bytes only", encoding="utf-8")
    preview = (
        f"<persisted-output>\nINCOMPLETE copy saved to:\n{partial}\n\n"
        "The command was killed at the capture cap.\n</persisted-output>"
    )
    path = SubagentRegistry._write_child_tool_output(
        run_id=RUN_ID, child_session_id=f"s.subagent.{AGENT_ID}",
        tool_call_id="call-1", tool_name="execute", content=preview,
        cwd=str(tmp_path), user_id="u1",
    )
    assert path == ""
    assert not (tmp_path / f"s.subagent.{AGENT_ID}").exists()


def test_child_session_id_cannot_escape_the_project_dir():
    from agentica.compression.tool_result_storage import get_project_dir, get_tool_result_path

    child_id = SubagentRegistry._child_session_id("../../evil", AGENT_ID)
    assert child_id.endswith(f".subagent.{AGENT_ID}")
    assert "/" not in child_id and "\\" not in child_id and ".." not in child_id
    path = get_tool_result_path("f", cwd="/tmp/x", session_id=child_id, user_id="u")
    project_dir = get_project_dir("/tmp/x", user_id="u")
    # The generated path must stay inside this user's project directory.
    assert Path(path).resolve().is_relative_to(Path(project_dir).resolve())
    assert "tool-results" in path


@pytest.mark.asyncio
async def test_cleanup_retains_shared_child_session_artifacts(tmp_path):
    registry = SubagentRegistry()
    parent = _make_parent_agent(session_id="parent", session_base_dir=str(tmp_path))
    run = await _spawn_for_lookup(parent)
    transcript = Path(run["transcript_path"])
    meta = transcript.with_suffix(".meta.json")
    notes = transcript.with_suffix(".notes.md")
    notes.write_text("notes", encoding="utf-8")
    evidence = Path(run["tool_calls_summary"][0]["output_path"])
    registry.get(run["run_id"]).ended_at = datetime.now() - timedelta(hours=48)
    assert registry.cleanup_completed(max_age_seconds=3600) == 1
    assert registry.get(run["run_id"]) is None
    assert transcript.is_file() and meta.is_file() and notes.is_file()
    assert evidence.read_text() == "one\ntwo\nthree"
    restored = await registry.get_task_result(parent, run["agent_id"], run_id=run["run_id"])
    assert restored["result"] == run["content"]
    assert restored["tool_calls_summary"] == run["tool_calls_summary"]


@pytest.mark.asyncio
async def test_cleanup_ignores_hand_made_paths(tmp_path):
    """A foreign path must never be deleted just because a run named it."""
    registry = SubagentRegistry()
    foreign = tmp_path / "precious.jsonl"
    foreign.write_text("keep me", encoding="utf-8")
    spawned = await _spawn_for_lookup(_make_parent_agent())
    run = registry.get(spawned["run_id"])
    run.ended_at = datetime.now() - timedelta(hours=48)
    run.transcript_path = str(foreign)
    assert registry.cleanup_completed(max_age_seconds=3600) == 1
    assert foreign.exists()


@pytest.mark.asyncio
async def test_get_task_result_bounds_a_large_answer(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    parent = _make_parent_agent(session_id="s", user_id="u1", work_dir=str(tmp_path))
    parent.model.functions = {"read_file": parent.tools[0]}
    run = await _spawn_for_lookup(parent, "A" * 60000)
    tool = BuiltinTaskTool()
    tool.set_parent_agent(parent)
    payload = json.loads(await tool.get_task_result(run["agent_id"]))
    assert "<persisted-output>" in payload["result"]
    assert len(payload["result"]) < 60000


@pytest.mark.asyncio
async def test_recoverable_is_false_without_a_read_tool(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    tool = BuiltinTaskTool()
    parent = _make_parent_agent(session_id="s", user_id="u1", work_dir=str(tmp_path))
    parent.tools = [tool]
    parent.model.functions = tool.functions
    tool.set_parent_agent(parent)
    assert tool._can_recover_spill() is False
    run = await _spawn_for_lookup(parent, "A" * 60000)
    payload = json.loads(await tool.get_task_result(run["agent_id"]))
    assert "<truncated-output>" in payload["result"]
    assert len(payload["result"]) < 60000


# ---------------------------------------------------------------------------
# ReAct feedback loop: the parent Agent must be able to READ the failure
# reason from a task result and follow up in the same session.
# ---------------------------------------------------------------------------


def test_spawn_timeout_override_wins_over_config_default():
    """Parent Agent must be able to pass ``timeout_override`` to extend the
    budget for a specific retry, without re-registering the subagent type."""
    _RUNTIME_SUBAGENT_CONFIGS["overridable"] = SubagentConfig(
        type="overridable",
        name="overridable",
        description="o",
        system_prompt="s",
        timeout=1,  # tiny default
    )
    seen_timeout = {}

    class _RecordingAgent(RecordingAgent):
        async def run_stream(self, task, config=None):
            # Grab whatever ``timeout`` the registry ended up applying by
            # sleeping just under it and finishing normally.
            yield SimpleNamespace(event="RunResponse", content="ok", tools=None)

    registry = SubagentRegistry()
    parent = _make_parent_agent()

    # Without override -> uses config's timeout=1. Verify by tracking.
    orig_wait_for = asyncio.wait_for

    async def _spy_wait_for(coro, timeout):
        seen_timeout["value"] = timeout
        return await orig_wait_for(coro, timeout)

    with patch("agentica.agent.Agent", _RecordingAgent), patch(
        "agentica.subagents.runtime.asyncio.wait_for", side_effect=_spy_wait_for
    ):
        asyncio.run(
            registry.spawn(
                parent_agent=parent, task="t", agent_type="overridable",
                timeout_override=42,
            )
        )
    assert seen_timeout["value"] == 42, (
        "spawn should have used the override, not the SubagentConfig default"
    )


@pytest.mark.asyncio
async def test_send_input_resumes_partial_without_repeating_the_handoff():
    """Use retained memory, not a summary pasted into the next user prompt."""
    _RUNTIME_SUBAGENT_CONFIGS["resumable"] = SubagentConfig(
        type="resumable",
        name="resumable",
        description="r",
        system_prompt="stable instructions",
        allowed_tools=[],
    )
    prompts = []
    follow_up = "Continue: now analyze C.py."

    async def run_stream(child, task, config=None):
        prompts.append((child.instructions, task, child.session_log))
        if len(prompts) == 1:
            child._pinned_system_prompt = "frozen first prompt"
            child._pinned_tool_order = ["read_file"]
            child.working_memory.add_message(Message(role="assistant", content="A.py and B.py"))
            child.run_response.break_reason = "MAX_TURNS"
            yield RunResponse(content="partial findings")
        else:
            assert child._pinned_system_prompt == "frozen first prompt"
            assert child._pinned_tool_order == ["read_file"]
            yield RunResponse(content=child.working_memory.messages[-1].content)

    registry = SubagentRegistry()
    parent = _make_parent_agent()
    parent.tools = []
    with patch.object(Agent, "run_stream", run_stream):
        first = await registry.spawn(parent, "original task", agent_type="resumable", context="start here")
        assert first["status"] == "max_turns"
        agent_id = first["agent_id"]
        receipt = await registry.send_input(parent, agent_id, follow_up)
        assert receipt["delivery"] == "resumed"
        assert receipt["agent_id"] == agent_id
        assert receipt["run_id"] != first["run_id"]
        second = await registry.get_task_result(
            parent, agent_id, run_id=receipt["run_id"], wait=True, timeout=5,
        )

    assert second["status"] == "completed", second
    assert second["result"] == "A.py and B.py"
    assert second["child_session_id"] == first["child_session_id"]
    assert (await registry.get_task_result(parent, agent_id))["run_id"] == receipt["run_id"]
    original = await registry.get_task_result(parent, agent_id, run_id=first["run_id"])
    assert original["status"] == "max_turns"
    assert "partial findings" in original["result"]
    assert not original.get("continued_by_run_id")
    (instructions, handoff, first_log), (resumed_instructions, message, second_log) = prompts
    assert first_log is second_log is None
    assert instructions == resumed_instructions
    assert handoff.count("original task") == 1 and "start here" in handoff
    assert message.endswith(follow_up) and message.count(follow_up) == 1
    assert "original task" not in message and "partial findings" not in message
    assert "start here" not in message and "[RESUME]" not in message


def test_update_status_persists_partial_tool_calls():
    registry = SubagentRegistry()

    run = SubagentRun(
        agent_id=AGENT_ID,
        run_id=RUN_ID,
        subagent_type="partial-tools",
        parent_agent_id="parent-1",
        task_label="inspect",
        task_description="inspect",
        started_at=datetime.now(),
    )
    registry.register(run)
    tools = [{"name": "read_file", "info": "sdk_models.py"}]

    registry.update_status(
        run_id=run.run_id,
        status="max_turns",
        result="stopped at limit",
        tool_calls_summary=tools,
    )

    assert registry.get(run.run_id).tool_calls_summary == tools


def test_review_is_not_a_default_subagent():
    assert get_subagent_config("review") is None


@pytest.mark.asyncio
async def test_send_input_unknown_agent_returns_error():
    registry = SubagentRegistry()
    parent = _make_parent_agent()

    result = await registry.send_input(parent, AGENT_ID, "continue")
    assert result["found"] is False
    assert result["error"]


def test_partial_payload_carries_send_input_hint_and_both_ids():
    """The ``next_action`` string is the single most important field for the
    ReAct loop — it tells the parent Agent literally which arguments to pass
    on retry. Without it, the model has to guess."""
    _RUNTIME_SUBAGENT_CONFIGS["hinter"] = SubagentConfig(
        type="hinter",
        name="hinter",
        description="h",
        system_prompt="s",
    )

    class _HangAgent(RecordingAgent):
        async def run_stream(self, task, config=None):
            yield SimpleNamespace(event="RunResponse", content="progress made", tools=None)
            await asyncio.sleep(1)

    registry = SubagentRegistry()
    parent = _make_parent_agent()

    with patch("agentica.agent.Agent", _HangAgent):
        result = asyncio.run(
            registry.spawn(
                parent_agent=parent, task="t", agent_type="hinter",
                timeout_override=0.05,
            )
        )

    assert result["status"] == "timeout"
    hint = result.get("next_action") or ""
    assert result["run_id"].startswith("r_")
    assert result["agent_id"] in hint
    assert "send_input" in hint
    assert "resume_from_run_id" not in hint


# ---------------------------------------------------------------------------
# Only explicit Worker delegation opts into execution. Retrieval stays read-only.
# ---------------------------------------------------------------------------


def test_builtin_retrieval_configs_are_read_only():
    forbidden = {"write_file", "apply_patch"}
    # Only the shipped definitions: a user/project agent may legitimately be
    # writable, and this test is about what the package guarantees.
    configs = {
        name: cfg for name, cfg in get_subagent_configs().items() if cfg.source == "package"
    }
    worker = configs.pop("worker")
    assert worker.model_tier == "main" and worker.execute_policy == "inherit"
    assert worker.allowed_tools is None and not worker.can_spawn_subagents
    assert worker.inherit_context and not worker.inherit_workspace
    assert set(configs) == {"explore", "research", "code"}
    for cfg in configs.values():
        denied = set(cfg.denied_tools or [])
        missing = forbidden - denied
        assert not missing, f"{cfg.type} config fails to deny {missing}"
        allowed = set(cfg.allowed_tools or [])
        assert not (allowed & forbidden), (
            f"{cfg.type} config exposes forbidden tools: {allowed & forbidden}"
        )
        assert cfg.execute_policy == "read_only", (
            f"{cfg.type} config must restrict execute to read-only commands"
        )
    explore = configs["explore"]
    assert "execute" in explore.system_prompt
    assert "rg" in explore.system_prompt


def test_select_child_tools_strips_edit_tools_for_code_subagent():
    """Even if the parent has write_file, a ``code`` subagent must not
    inherit them — the cheap aux model must not be able to edit. ``execute`` is
    inherited but wrapped by the read-only policy."""
    parent = _make_parent_agent()
    parent.tools.extend([
        Function(name="apply_patch", entrypoint=lambda: None),
        Function(name="execute", entrypoint=lambda: None),
        Function(name="glob", entrypoint=lambda: None),
        Function(name="grep", entrypoint=lambda: None),
    ])

    config = get_subagent_config("code")
    child_tool_names: set = set()
    for tool in SubagentRegistry()._select_child_tools(parent.tools, config):
        if isinstance(tool, Tool):
            child_tool_names.update(tool.functions.keys())
        else:
            child_tool_names.update(SubagentRegistry._tool_names(tool))

    assert child_tool_names == {"read_file", "glob", "grep", "execute"}, (
        f"code subagent must only inherit read-only tools, got {child_tool_names}"
    )


def test_child_does_not_inherit_parent_controls():
    config = SubagentConfig(type="reader", name="reader", description="test", system_prompt="s")
    child_tools = SubagentRegistry()._select_child_tools([BuiltinTaskTool()], config)
    assert not child_tools


def test_can_spawn_subagents_exposes_task_when_explicitly_allowed():
    task_function = Function(name="task", entrypoint=lambda: None)
    config = SubagentConfig(
        type="coordinator",
        name="coordinator",
        description="coordinates one nested task",
        system_prompt="s",
        allowed_tools=["task"],
        denied_tools=[],
        can_spawn_subagents=True,
    )

    child_tools = SubagentRegistry()._select_child_tools([task_function], config)

    assert child_tools == [task_function]


def test_nested_spawn_requires_parent_permission_and_advances_depth():
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["nested-worker"] = SubagentConfig(
        type="nested-worker",
        name="nested-worker",
        description="nested worker",
        system_prompt="s",
    )
    parent = _make_parent_agent()
    parent.context = {
        "_subagent_depth": 1,
        "_can_spawn_subagents": True,
    }

    with patch("agentica.agent.Agent", RecordingAgent):
        result = asyncio.run(
            registry.spawn(
                parent_agent=parent,
                task="inspect",
                agent_type="nested-worker",
            )
        )

    assert result["status"] == "completed"
    assert RecordingAgent.last_init_kwargs["context"]["_subagent_depth"] == 2

    parent.context["_can_spawn_subagents"] = False
    denied = asyncio.run(
        registry.spawn(
            parent_agent=parent,
            task="inspect",
            agent_type="nested-worker",
        )
    )
    assert denied["status"] == "error"
    assert "Nested subagent spawning is not allowed" in denied["error"]


# ---------------------------------------------------------------------------
# Model tier routing. Workers default to main, read-only specialists to auxiliary.
# ---------------------------------------------------------------------------


def _spawn_and_get_child_model(parent, agent_type, **spawn_kwargs):
    registry = SubagentRegistry()
    with patch("agentica.agent.Agent", RecordingAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="t", agent_type=agent_type, **spawn_kwargs)
        )
    assert result["status"] == "completed"
    return RecordingAgent.last_init_kwargs["model"]


def test_retrieval_subagents_run_on_auxiliary_model():
    aux = _fake_model("fake-aux-model")
    parent = _make_parent_agent(auxiliary_model=aux)

    for agent_type in ("explore", "research", "code"):
        child_model = _spawn_and_get_child_model(parent, agent_type)
        assert child_model.id == "fake-aux-model", (
            f"{agent_type} is a retrieval type and must run on the cheap model"
        )


def test_worker_tracks_active_model_and_allows_explicit_auxiliary():
    parent = _make_parent_agent(auxiliary_model=_fake_model("aux"))
    for model_id in ("first", "switched"):
        parent.model = _fake_model(model_id)
        parent.model.max_tokens = 2048
        child = _spawn_and_get_child_model(parent, "worker")
        assert child is not parent.model and child.id == model_id and child.max_tokens == 2048
        assert child.usage is not parent.model.usage
    assert _spawn_and_get_child_model(parent, "worker", model_tier_override="auxiliary").id == "aux"


def test_child_inherits_parent_resolved_api_retry_budget():
    """The child must run with the parent's resolved retry budget.

    ``Runner`` reads ``agent._run_max_api_retry`` to build ``LoopState``, and
    its mid-stream re-issue is gated on ``_ms_attempt < max_api_retry - 1``.
    A child left on ``Agent``'s bare default of 1 makes that gate ``0 < 0`` —
    permanently false — so a single malformed SSE frame killed the whole
    subagent run while the same drop was survivable in the parent.
    """
    parent = _make_parent_agent()
    parent._run_max_api_retry = 3
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["retrier"] = SubagentConfig(
        type="retrier", name="retrier", description="r", system_prompt="s",
    )

    with patch("agentica.agent.Agent", RecordingAgent):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="t", agent_type="retrier")
        )

    assert result["status"] == "completed"
    assert RecordingAgent.last_init_kwargs["max_api_retry"] == 3


def test_runtime_subagent_can_run_on_main_model():
    aux = _fake_model("fake-aux-model")
    parent = _make_parent_agent(auxiliary_model=aux)
    _RUNTIME_SUBAGENT_CONFIGS["specialist"] = SubagentConfig(
        type="specialist",
        name="specialist",
        description="specialist",
        system_prompt="s",
        model_tier="main",
    )

    child_model = _spawn_and_get_child_model(parent, "specialist")
    assert child_model.id == "fake-main-model"

    child_model = _spawn_and_get_child_model(
        parent, "specialist", auxiliary_model_override=_fake_model("cli-aux-model")
    )
    assert child_model.id == "fake-main-model"


def test_auxiliary_model_override_wins_over_parent_resolution_for_aux_tier():
    parent = _make_parent_agent(auxiliary_model=_fake_model("profile-aux-model"))
    child_model = _spawn_and_get_child_model(
        parent, "explore", auxiliary_model_override=_fake_model("cli-aux-model")
    )
    assert child_model.id == "cli-aux-model"


def test_explicit_model_override_wins_over_tier():
    """SDK callers who name a model get exactly that model, both tiers."""
    parent = _make_parent_agent(auxiliary_model=_fake_model("fake-aux-model"))
    for agent_type in ("explore", "code"):
        child_model = _spawn_and_get_child_model(
            parent, agent_type, model_override=_fake_model("chosen-model")
        )
        assert child_model.id == "chosen-model"


def test_pinned_profile_wins_over_tier_and_tier_override():
    """A definition pinned to a profile runs that profile's model, always."""
    parent = _make_parent_agent(auxiliary_model=_fake_model("fake-aux-model"))
    _RUNTIME_SUBAGENT_CONFIGS["reviewer"] = SubagentConfig(
        type="reviewer",
        name="reviewer",
        description="reviewer",
        system_prompt="s",
        profile="venus-minimax-m4",
    )

    with patch(
        "agentica.subagents.runtime.profile_model",
        return_value=_fake_model("minimax-m4-external"),
    ):
        assert _spawn_and_get_child_model(parent, "reviewer").id == "minimax-m4-external"
        # A per-call tier hint must not move a pinned definition off its profile.
        assert _spawn_and_get_child_model(
            parent, "reviewer", model_tier_override="main"
        ).id == "minimax-m4-external"
        # An SDK caller naming a model explicitly still wins.
        assert _spawn_and_get_child_model(
            parent, "reviewer", model_override=_fake_model("chosen-model")
        ).id == "chosen-model"


def test_unknown_pinned_profile_is_an_error_not_a_fallback():
    parent = _make_parent_agent(auxiliary_model=_fake_model("fake-aux-model"))
    _RUNTIME_SUBAGENT_CONFIGS["reviewer"] = SubagentConfig(
        type="reviewer",
        name="reviewer",
        description="reviewer",
        system_prompt="s",
        profile="no-such-profile",
    )
    registry = SubagentRegistry()

    with patch("agentica.subagents.runtime.profile_model", return_value=None):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="t", agent_type="reviewer")
        )

    assert result["status"] == "error"
    assert "no-such-profile" in result["error"]
    assert RecordingAgent.last_init_kwargs is None


def test_profile_model_is_none_for_an_unknown_profile():
    from agentica.subagents.runtime import profile_model

    assert profile_model("no-such-profile-xyz") is None


def test_package_model_tiers():
    for cfg in get_subagent_configs().values():
        if cfg.source == "package":
            assert cfg.model_tier == ("main" if cfg.type == "worker" else "auxiliary")


def test_custom_subagent_can_opt_into_main_tier():
    from agentica.subagents import register_custom_subagent

    cfg = register_custom_subagent(
        name="arch-critic",
        description="d",
        system_prompt="s",
        model_tier="main",
    )
    assert cfg.model_tier == "main"
    assert get_subagent_config("arch-critic").model_tier == "main"
    # Default stays cheap so custom types don't silently burn the main model.
    assert register_custom_subagent(name="finder", description="d", system_prompt="s").model_tier == "auxiliary"


def test_subagent_start_event_reports_the_model_used():
    """Users judged subagent output without knowing which model produced it."""
    parent = _make_parent_agent(auxiliary_model=_fake_model("fake-aux-model"))
    events = []
    parent._event_callback = events.append

    _spawn_and_get_child_model(parent, "explore")
    start = next(e for e in events if e["type"] == "subagent.start")
    assert start["model_id"] == "fake-aux-model"


def test_task_tool_forwards_auxiliary_model_as_tier_hint_not_hard_override():
    aux = _fake_model("cli-aux-model")
    tool = BuiltinTaskTool(auxiliary_model=aux)
    tool.set_parent_agent(_make_parent_agent())
    captured = {}

    async def fake_spawn(self, **kwargs):
        captured.update(kwargs)
        return {"status": "completed", "content": "ok", "agent_type": "explore",
                "agent_id": AGENT_ID, "run_id": RUN_ID}

    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        asyncio.run(tool.task("d", "d", subagent_type="explore"))

    assert captured["auxiliary_model_override"] is aux
    assert "model_override" not in captured


@pytest.mark.asyncio
async def test_tasks_in_one_batch_actually_overlap():
    """The tool's own system prompt promises "launch independent tasks in one
    message to run them in parallel". The executor only honours that for
    ``concurrency_safe`` functions, so assert on the real scheduler rather than
    on the flag: three spawns must be in flight at the same moment."""
    tool = BuiltinTaskTool()
    parent = _make_parent_agent()
    tool.set_parent_agent(parent)
    events = []
    parent._event_callback = events.append
    assert "fc" not in tool.functions["task"].parameters["properties"]
    started = set()
    all_started = asyncio.Event()

    async def run_stream(child, task, config=None):
        started.add(child.session_id)
        if len(started) == 3:
            all_started.set()
        await all_started.wait()
        yield RunResponse(content="ok")

    calls = [
        FunctionCall(
            function=tool.functions["task"],
            arguments={"description": f"d{i}", "prompt": f"d{i}", "subagent_type": "explore"},
            call_id=f"c{i}",
        )
        for i in range(3)
    ]

    async def _drive():
        results = []
        async for _ in parent.model.run_function_calls(calls, results):
            pass
        return results

    with patch.object(Agent, "run_stream", run_stream):
        results = await asyncio.wait_for(_drive(), timeout=5)
    assert len(started) == len(results) == 3
    assert all(json.loads(result.content)["success"] for result in results)
    assert {(e.get("parent_call_id"), e.get("label")) for e in events if e["type"] == "subagent.start"} == {
        (f"c{i}", f"d{i}") for i in range(3)
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [3, 8, 12])
async def test_a_burst_of_tasks_shares_the_configured_limit(limit):
    """The task adapter and SDK batch must share the same parent quota."""
    parent = _make_parent_agent()
    parent.tool_config.max_concurrent_subagents = limit
    tool = BuiltinTaskTool()
    tool.set_parent_agent(parent)
    assert f"up to {limit} at a time" in tool.get_system_prompt()
    registry = SubagentRegistry()
    in_flight = 0
    peak = 0
    full = asyncio.Event()
    release = asyncio.Event()

    async def run_stream(child, task, config=None):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        if in_flight == limit:
            full.set()
        try:
            await release.wait()
            yield RunResponse(content="ok")
        finally:
            in_flight -= 1

    with patch.object(Agent, "run_stream", run_stream):
        work = asyncio.gather(
            *(tool.task(description=f"d{i}", prompt=f"d{i}") for i in range(limit)),
            registry.spawn_batch(parent, tasks=[{"task": f"batch {i}"} for i in range(limit)]),
        )
        try:
            await asyncio.wait_for(full.wait(), timeout=5)
            assert len(registry.get_active()) == 2 * limit
        finally:
            release.set()
            *results, batch = await asyncio.wait_for(work, timeout=5)

    assert peak == limit
    assert len(batch) == len(results) == limit
    assert all(json.loads(raw)["success"] for raw in results)
    assert all(run["status"] == "completed" for run in batch)


def test_task_system_prompt_exposes_model_tier_per_type():
    prompt = BuiltinTaskTool().get_system_prompt()
    assert "| Type | Name | Model | Timeout | Description |" in prompt
    explore_row = next(line for line in prompt.splitlines() if line.startswith("| `explore`"))
    # The tier labels must be the literal ``model_tier`` values: users copy them
    # into ``model_tier:`` frontmatter, where anything else is silently rejected.
    assert "| auxiliary |" in explore_row
    # The agent can only raise a timeout it knows about.
    assert "| 3600s |" in explore_row
    worker_row = next(line for line in prompt.splitlines() if line.startswith("| `worker`"))
    assert "| main | none |" in worker_row
    assert "| `review`" not in prompt


def test_task_guides_per_assignment_tier_selection_and_waiting():
    tool = BuiltinTaskTool()
    prompt = tool.get_system_prompt()
    params = tool.functions["task"].parameters["properties"]
    assert 'model_tier="auxiliary"' in prompt and "each assignment" in prompt
    assert "low-risk" in prompt and "uncertain" in prompt
    assert "new main-model worker" in prompt
    assert "low-risk" in params["model_tier"]["description"]
    assert "no wall-clock limit" in params["timeout"]["description"]
    assert "get_task_result" in prompt and "only limits the wait" in prompt


def test_task_policy_lives_only_in_the_system_prompt():
    """The task-usage policy is stated once. Repeating it in the docstring
    ships it twice on every request and lets the two copies drift apart."""
    tool = BuiltinTaskTool()
    docstring = tool.functions["task"].description or ""
    prompt = tool.get_system_prompt()

    assert "read_file" not in prompt
    assert "read_file" not in docstring
    assert "look there yourself" in prompt
    assert "task Tool" in docstring, "docstring must point at the policy section"
    assert "resume_from_run_id" not in prompt + docstring
    for name in ("send_input", "get_task_result", "stop_task"):
        assert name in prompt


def test_task_system_prompt_is_not_indented():
    """``dedent`` silently no-ops when the first line carries no indent, which
    ships the whole prompt as a markdown code block and splits the subagent
    table from its header row."""
    indented = [
        line for line in BuiltinTaskTool().get_system_prompt().splitlines()
        if line.startswith("    ") and not line.lstrip().startswith("-")
    ]
    assert not indented, f"prompt lines must not be block-indented: {indented[:3]}"


def test_task_tool_defaults_to_worker():
    sig = inspect.signature(BuiltinTaskTool.task)
    assert sig.parameters["subagent_type"].default == "worker"
    assert 'default "worker"' in BuiltinTaskTool().functions["task"].parameters["properties"]["subagent_type"]["description"]
    assert sig.parameters["background"].default is False
    assert "resume_from_run_id" not in sig.parameters
    assert "tool_call_limit" not in sig.parameters


def test_registry_spawn_defaults_to_explore():
    """Direct SDK callers must explicitly opt into a writable child."""
    sig = inspect.signature(SubagentRegistry.spawn)
    assert sig.parameters["agent_type"].default == "explore"
    assert sig.parameters["background"].default is False
    assert "resume_from_run_id" not in sig.parameters


def test_explore_budget_is_max_turns_only():
    """Builtin subagents budget by max_turns; tool_call_limit stays unlimited."""
    configs = get_subagent_configs()
    assert configs["explore"].max_turns == 200
    assert configs["explore"].tool_call_limit is None
    assert configs["code"].max_turns == 200
    assert configs["code"].tool_call_limit is None
    assert configs["research"].max_turns == 150
    assert configs["research"].tool_call_limit is None
    assert "Stop and synthesize" in configs["explore"].system_prompt


def test_subagent_max_turns_override_is_applied_without_hard_ceiling():
    """Per-call max_turns overrides pass through as-is for long-running work."""
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["long_run"] = SubagentConfig(
        type="long_run",
        name="long_run",
        description="long_run",
        system_prompt="prompt",
        max_turns=100,
    )
    parent = _make_parent_agent()
    events = []
    parent._event_callback = events.append

    with patch("agentica.agent.Agent", RecordingAgent):
        result = asyncio.run(
            registry.spawn(
                parent_agent=parent,
                task="inspect",
                agent_type="long_run",
                max_turns_override=2000,
            )
        )

    assert result["status"] == "completed"
    start_event = next(event for event in events if event["type"] == "subagent.start")
    assert start_event["max_turns"] == 2000
    assert start_event["tool_call_limit"] is None


def test_spawn_batch_defaults_each_task_to_explore():
    """Batch specs without an explicit type must use the read-only default."""
    registry = SubagentRegistry()
    captured_types = []

    async def fake_spawn(**kwargs):
        captured_types.append(kwargs["agent_type"])
        return {"status": "completed", "content": ""}

    with patch.object(registry, "spawn", side_effect=fake_spawn):
        asyncio.run(
            registry.spawn_batch(
                parent_agent=_make_parent_agent(),
                tasks=[{"task": "inspect the codebase"}],
            )
        )

    assert captured_types == ["explore"]


def test_readonly_subagent_investigation_leaves_edits_to_parent():
    """A task worker can inspect a file, while the parent retains edit authority."""
    with tempfile.TemporaryDirectory() as work_dir:
        file_path = Path(work_dir) / "example.py"
        file_path.write_text("value = 'before'\n", encoding="utf-8")
        parent_file_tool = BuiltinFileTool(work_dir=work_dir)
        child_tools = SubagentRegistry()._select_child_tools(
            [parent_file_tool],
            get_subagent_config("code"),
        )

        child_functions = {
            name
            for tool in child_tools
            for name in tool.functions
        }
        assert child_functions == {"read_file", "glob", "grep"}

        async def parent_edits_after_investigation():
            await parent_file_tool.read_file(str(file_path))
            patch = (
                "*** Begin Patch\n"
                "*** Update File: example.py\n"
                "@@\n"
                "-value = 'before'\n"
                "+value = 'after'\n"
                "*** End Patch"
            )
            return await parent_file_tool.apply_patch(patch)

        result = asyncio.run(parent_edits_after_investigation())
        assert "Successfully" in result
        assert file_path.read_text(encoding="utf-8") == "value = 'after'\n"


def _spawn_capture(tool):
    captured = {}

    async def fake_spawn(self, **kwargs):
        captured.update(kwargs)
        return {"status": "completed", "content": "ok", "agent_type": "explore",
                "agent_id": AGENT_ID, "run_id": RUN_ID}

    tool.set_parent_agent(_make_parent_agent())
    return captured, fake_spawn


def test_task_takes_the_common_description_plus_prompt_shape():
    """Models trained on Claude Code / Codex call ``task(description, prompt)``:
    a short label plus the full brief. The brief is what the subagent runs on;
    the label never reaches it."""
    tool = BuiltinTaskTool()
    captured, fake_spawn = _spawn_capture(tool)
    call = FunctionCall(
        function=tool.functions["task"],
        arguments={"description": "Audit skills", "prompt": "Read agentica/skills/bundled and report path:line.", "subagent_type": "explore"},
        call_id="c1",
    )
    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        assert asyncio.run(call.execute()) is True, call.error
    assert captured["task"] == "Read agentica/skills/bundled and report path:line."
    assert captured["agent_type"] == "explore"
    assert "system_prompt_override" not in tool.functions["task"].parameters["properties"]
    assert "resume_from_run_id" not in tool.functions["task"].parameters["properties"]
    assert "background" in tool.functions["task"].parameters["properties"]
    assert tool.functions["task"].parameters["required"] == ["description", "prompt"]


def test_task_max_turns_can_raise_the_budget_but_not_cut_it():
    """A guessed small max_turns (12) used to stop a 200-turn explore after a
    few reads with nothing to report. Only a raise is honoured."""
    default = get_subagent_config("explore").max_turns
    tool = BuiltinTaskTool()
    captured, fake_spawn = _spawn_capture(tool)
    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        asyncio.run(tool.task("a", "b", subagent_type="explore", max_turns=12))
        assert captured["max_turns_override"] is None
        asyncio.run(tool.task("a", "b", subagent_type="explore", max_turns=default * 2))
        assert captured["max_turns_override"] == default * 2


@pytest.mark.asyncio
async def test_workers_mix_model_tiers_without_implicit_deadlines():
    parent = _make_parent_agent(auxiliary_model=_fake_model("aux"))
    events = []
    parent._event_callback = events.append
    tool = BuiltinTaskTool()
    tool.set_parent_agent(parent)
    registry = SubagentRegistry()
    try:
        with patch("agentica.agent.Agent", RecordingAgent), patch.object(registry, "_wrap_up_after") as wrap_up:
            main, aux = map(json.loads, await asyncio.gather(
                tool.task("debug", "explain a race"), tool.task("count", "count rows", model_tier="auxiliary"),
            ))
            assert [main["model_tier"], aux["model_tier"]] == ["main", "auxiliary"]
            assert main["timeout"] == aux["timeout"] == 0
            assert main["max_turns"] == 200
            assert main["model"] != aux["model"]
            wrap_up.assert_not_called()
            bounded = json.loads(await tool.task("bounded", "check", timeout=120))
            assert bounded["success"]
            wrap_up.assert_called_once()
            assert registry._sessions[bounded["agent_id"]].timeout == 120
            starts = {e["run_id"]: e for e in events if e["type"] == "subagent.start"}
            for receipt in (main, aux, bounded):
                start = starts[receipt["run_id"]]
                assert start["model_tier"] == receipt["model_tier"]
                assert start["timeout"] == receipt["timeout"]
            assert bounded["timeout"] == 120
        assert get_subagent_config("worker").timeout == 0
        assert get_subagent_config("worker").max_turns == 200
        for role in ("explore", "code", "research"):
            assert get_subagent_config(role).timeout == 3600
    finally:
        await parent.close()


@pytest.mark.asyncio
async def test_unbounded_worker_does_not_mislabel_inner_timeout(monkeypatch):
    async def stream(child, prompt, config):
        raise asyncio.TimeoutError("upstream timed out")
        yield

    monkeypatch.setattr(Agent, "run_stream", stream)
    parent = _make_parent_agent()
    try:
        result = await SubagentRegistry().spawn(parent, "inspect", agent_type="worker", timeout_override=0)
        assert result["status"] == "error" and result["error"] == "upstream timed out"
    finally:
        await parent.close()


def test_task_timeout_can_raise_the_wall_clock_but_not_cut_it():
    """`timeout` had the same hole `max_turns` was fixed for: a guessed 30 cut
    an 1800 s exploration to a timeout stub with no report."""
    default = get_subagent_config("explore").timeout
    tool = BuiltinTaskTool()
    captured, fake_spawn = _spawn_capture(tool)
    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        asyncio.run(tool.task("a", "b", subagent_type="explore", timeout=30))
        assert captured["timeout_override"] is None
        asyncio.run(tool.task("a", "b", subagent_type="explore", timeout=default + 60))
        assert captured["timeout_override"] == default + 60


def test_registry_does_not_rescan_recent_runs_on_every_submission():
    registry = SubagentRegistry()
    now = datetime.now()
    with patch.object(registry, "cleanup_completed", wraps=registry.cleanup_completed) as cleanup:
        for i in range(130):
            run = SubagentRun(f"r_{i}", "worker", "parent", "inspect", "inspect", now,
                              status="completed", result="ok", ended_at=now if i else now - timedelta(days=2))
            registry.register(run)
        assert cleanup.call_count == 1
    assert registry.get("r_0") is None
    assert registry.get("r_1").result == "ok"


def test_spilled_full_copy_reads_only_a_complete_spill():
    from agentica.compression.tool_result_storage import (
        _build_persisted_message, _build_truncated_message, spilled_full_copy,
    )

    assert spilled_full_copy(_build_persisted_message("/p/full.txt", "x" * 10)) == "/p/full.txt"
    assert spilled_full_copy(_build_persisted_message("/p/part.txt", "x", incomplete=True)) is None
    assert spilled_full_copy(_build_truncated_message("x" * 10)) is None
    assert spilled_full_copy("plain text mentioning Full output saved to:\n/etc/passwd") is None


@pytest.mark.parametrize("status", ["completed", "cancelled", "timeout", "max_turns", "tool_call_limit", "truncated", "error"])
def test_every_terminal_status_is_stamped_and_reclaimed(status):
    """A run that stopped on its budget is over too: its record (task text,
    result, tool summary) must age out like a completed one."""
    registry = SubagentRegistry()
    run = SubagentRun(
        agent_id=AGENT_ID, run_id=RUN_ID, subagent_type="explore",
        parent_agent_id="parent-1", task_label="test", task_description="test",
        started_at=datetime.now(), status="running",
    )
    registry.register(run)
    registry.update_status(run.run_id, status)
    assert run.ended_at is not None
    run.ended_at = datetime.now() - timedelta(hours=2)
    assert registry.cleanup_completed(max_age_seconds=3600) == 1
    assert registry.get(run.run_id) is None
