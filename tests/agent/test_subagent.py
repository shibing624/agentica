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

from agentica.subagents import (
    SubagentConfig,
    SubagentRegistry,
    get_subagent_config,
    get_subagent_configs,
)
from agentica.subagents.runtime import _RUNTIME_SUBAGENT_CONFIGS
from agentica.tools.base import Function, Tool
from agentica.tools.builtin import BuiltinFileTool


class FakeToolConfig:
    def __init__(self, tool_call_limit=None):
        self.tool_call_limit = tool_call_limit


class RecordingAgent:
    """Minimal Agent stand-in.

    The new ``SubagentRegistry.spawn`` drives the child via ``run_stream`` and
    yields a single ``RunResponse``-shaped chunk to capture the final content.
    The shim also exposes ``model.usage.merge`` so the registry's usage
    aggregation step is exercised without instantiating a real model.
    """

    last_init_kwargs = None
    run_delay = 0.0

    def __init__(self, **kwargs):
        RecordingAgent.last_init_kwargs = kwargs
        self.name = kwargs.get("name", "child")
        self._session_log = None
        # Preserve the cloned model passed by ``SubagentRegistry.spawn`` so the
        # registry's ``parent.usage.merge(child.usage)`` step gets a real
        # ``Usage`` instance.
        self.model = kwargs.get("model")

    async def run_stream(self, task, config=None):
        await asyncio.sleep(self.run_delay)
        yield SimpleNamespace(event="RunResponse", content=f"done:{task}", tools=None)


class _FakeModel:
    """Stand-in for ``Model`` so ``copy.copy`` clones cleanly during tests."""

    def __init__(self, model_id="fake-main-model"):
        self.id = model_id
        self.tools = None
        self.functions = None
        self.function_call_stack = None
        self.tool_choice = None
        self.metrics = {}
        from agentica.model.usage import Usage
        self.usage = Usage()


def _make_parent_agent(auxiliary_model=None):
    working_memory = SimpleNamespace(summary=SimpleNamespace(summary="parent summary"))
    main_model = _FakeModel()
    return SimpleNamespace(
        name="parent",
        agent_id="parent-agent-id",
        instructions=None,
        model=main_model,
        # Mirrors Agent.resolve_auxiliary_model: per-task model -> auxiliary -> main.
        resolve_auxiliary_model=lambda task="default": auxiliary_model or main_model,
        tools=[
            Function(name="read_file", entrypoint=lambda: None),
            Function(name="write_file", entrypoint=lambda: None),
            Function(name="task", entrypoint=lambda: None),
        ],
        workspace="workspace-ref",
        working_memory=working_memory,
        context={},
        session_id=None,
        user_id=None,
        work_dir=None,
        _session_log=None,
        _event_callback=None,
        # arch_v5.md Phase 0 lineage fields read by SubagentRegistry.spawn():
        # subagent.spawn() expects parent_agent to expose Agent's RunContext
        # surface (see agentica/agent/base.py). None mirrors the real default
        # when no run is in flight.
        run_context=None,
        run_id=None,
        # Resolved per-run retry budget, set by Runner before the turn that
        # spawns us. The CLI resolves this to 2; Agent's bare default is 1.
        _run_max_api_retry=2,
    )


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


def test_spawn_applies_config_to_child_agent():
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

    with patch("agentica.agent.Agent", RecordingAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="inspect this", agent_type="worker")
        )

    assert result["status"] == "completed"
    init_kwargs = RecordingAgent.last_init_kwargs
    assert init_kwargs is not None
    assert "parent summary" in init_kwargs["instructions"]
    assert [tool.name for tool in init_kwargs["tools"]] == ["read_file"]
    assert init_kwargs["workspace"] == "workspace-ref"
    assert init_kwargs["tool_config"].tool_call_limit == 7
    assert init_kwargs["context"]["_subagent_depth"] == 1
    assert init_kwargs["context"]["_can_spawn_subagents"] is False


def test_spawn_persists_child_transcript_and_returns_locator(tmp_path):
    """A completed subagent must leave a readable transcript, not only a short
    parent-facing summary. The locator is the recovery path when the summary is
    insufficient."""
    from agentica.session.log import SessionLog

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
    parent._session_log = SessionLog(
        session_id="parent-session",
        base_dir=str(tmp_path / "sessions"),
        work_dir=str(tmp_path),
        user_id="u1",
    )

    class _TranscriptAgent(RecordingAgent):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._session_log = SessionLog(
                session_id=kwargs["session_id"],
                base_dir=kwargs["session_base_dir"],
                work_dir=kwargs.get("work_dir"),
                user_id=kwargs.get("user_id"),
            )

        async def run_stream(self, task, config=None):
            self._session_log.append("user", task)
            self._session_log.append("assistant", "child saw ZX-41827")
            yield SimpleNamespace(event="RunResponse", content="summary only", tools=None)

    with patch("agentica.agent.Agent", _TranscriptAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="inspect ticket ZX-41827", agent_type="worker")
        )

    assert result["status"] == "completed"
    assert result["run_id"]
    assert result["child_session_id"].startswith("parent-session.subagent.")
    assert result["transcript_path"].endswith(f"{result['child_session_id']}.jsonl")
    transcript = Path(result["transcript_path"])
    assert transcript.is_file()
    text = transcript.read_text(encoding="utf-8")
    assert "inspect ticket ZX-41827" in text
    assert "child saw ZX-41827" in text

    meta_path = Path(result["transcript_path"]).with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["parent_session_id"] == "parent-session"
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

    with patch("agentica.agent.Agent", _ToolOutputAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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

    with patch("agentica.agent.Agent", RecordingAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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

    with patch("agentica.agent.Agent", RecordingAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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


class _CumulativeToolStreamAgent:
    """Mimics ``Agent.run_stream`` producing the cumulative ``chunk.tools`` list
    that ``Runner`` actually emits — every ToolCall* event includes ALL tool
    calls so far in the run, not just the newly-affected one. The registry is
    expected to dedupe by ``tool_call_id``.
    """

    last_init_kwargs = None

    def __init__(self, **kwargs):
        _CumulativeToolStreamAgent.last_init_kwargs = kwargs
        self.name = kwargs.get("name", "child")
        self.model = kwargs.get("model")
        self._session_log = None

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

    with patch("agentica.agent.Agent", _CumulativeToolStreamAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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
    start_event = next(event for event in received if event["type"] == "subagent.start")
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

    with patch("agentica.agent.Agent", RecordingAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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
    assert results[1]["content"] == "done:valid task"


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

    with patch("agentica.agent.Agent", _PartialThenHangAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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

    def steer(self, guidance="", *, automated=False, **_):
        _AnswersWhenSteeredAgent.steered.append((guidance, automated))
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

    with patch("agentica.agent.Agent", _AnswersWhenSteeredAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="explore", agent_type="wrapper")
        )

    assert result["status"] == "completed"
    assert result["content"] == "findings: a.py:3"
    assert len(_AnswersWhenSteeredAgent.steered) == 1
    guidance, automated = _AnswersWhenSteeredAgent.steered[0]
    assert automated is True
    assert "Do not call any more tools" in guidance


class _MaxTurnsBreakAgent(RecordingAgent):
    """Simulates Runner reaching max_turns: returns content + break_reason set."""

    async def run_stream(self, task, config=None):
        yield SimpleNamespace(event="RunResponse", content="partial answer before limit", tools=None)
        # Runner sets ``self.run_response.break_reason = "MAX_TURNS"`` when the
        # turn budget is exhausted.
        self.run_response = SimpleNamespace(break_reason="MAX_TURNS")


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

    with patch("agentica.agent.Agent", _MaxTurnsBreakAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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
        self.run_response = SimpleNamespace(break_reason="TOOL_CALL_LIMIT")


def test_spawn_tool_call_limit_returns_dedicated_status():
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["tcl"] = SubagentConfig(
        type="tcl", name="tcl", description="tcl", system_prompt="s",
    )
    parent = _make_parent_agent()

    with patch("agentica.agent.Agent", _ToolCallLimitBreakAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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

    with patch("agentica.agent.Agent", _PartialThenRaiseAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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
    import json
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    tool = BuiltinTaskTool()

    async def fake_spawn(self, **kwargs):
        return {
            "status": "timeout",
            "error": "Subagent timed out after 1 seconds",
            "agent_type": "code",
            "subagent_name": "code",
            "run_id": "r-1",
            "content": "[timed out]\n\npartial work done",
            "tool_calls_summary": [{"name": "read_file", "info": "a.py"}],
            "tool_count": 1,
            "elapsed_seconds": 1.0,
            "partial": True,
        }

    parent = SimpleNamespace(
        _event_callback=None,
        run_context=None,
        run_id=None,
    )
    tool._parent_agent = parent

    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        raw = asyncio.run(tool.task(description="d", prompt="d", subagent_type="code"))
    payload = json.loads(raw)
    assert payload["success"] is False
    assert payload["status"] == "timeout"
    assert payload["partial"] is True
    assert "partial work done" in payload["result"]
    assert payload["tool_calls_summary"][0]["name"] == "read_file"


def test_builtin_task_tool_spills_large_completed_result_and_keeps_locators(tmp_path, monkeypatch):
    """The task result handed to the parent should be a bounded preview plus a
    read_file-able path when the subagent's final answer is large. A test that
    only checks for a key would miss the failure mode; this verifies the saved
    file contains the exact middle that the preview omits."""
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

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
            "run_id": "run-large-result",
            "child_session_id": "parent.subagent.run-large-result",
            "transcript_path": transcript_path,
            "content": long_result,
            "tool_calls_summary": [],
            "tool_count": 0,
            "execution_time": 0.1,
        }

    parent = SimpleNamespace(
        _event_callback=None,
        run_context=None,
        run_id=None,
        session_id="parent-session",
        work_dir=str(tmp_path),
        user_id="u1",
        # A real session always carries the file tools, which is what makes a
        # spilled copy recoverable at all.
        model=SimpleNamespace(functions={"read_file": None, "execute": None}),
        tools=[Function(name="read_file", entrypoint=lambda: None)],
    )
    tool._parent_agent = parent

    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        raw = asyncio.run(tool.task(description="d", prompt="d", subagent_type="code"))
    payload = json.loads(raw)
    assert payload["success"] is True
    assert payload["run_id"] == "run-large-result"
    assert payload["child_session_id"] == "parent.subagent.run-large-result"
    assert payload["transcript_path"] == transcript_path
    assert "<persisted-output>" in payload["result"]
    assert "MIDDLE-ONLY-ZX-41827" not in payload["result"]
    saved_line = next(
        line for line in payload["result"].splitlines()
        if line.endswith("run-large-result-result.txt")
    )
    assert Path(saved_line).read_text(encoding="utf-8") == long_result


def test_builtin_task_tool_get_task_result_returns_registry_record():
    from agentica.subagents import SubagentRun
    from agentica.tools.builtin_task_tool import BuiltinTaskTool
    from datetime import datetime

    registry = SubagentRegistry()
    registry._runs["run-lookup"] = SubagentRun(
        run_id="run-lookup",
        subagent_type="code",
        parent_agent_id="parent-1",
        task_label="lookup",
        task_description="lookup the trace",
        started_at=datetime.now(),
        status="completed",
        result="final answer with ZX-41827",
        tool_calls_summary=[{
            "name": "read_file",
            "info": "Read 3 lines from a.py",
            "output_path": "/tmp/a.py.out",
        }],
        child_session_id="parent.subagent.run-lookup",
        transcript_path="/tmp/run-lookup.jsonl",
    )

    tool = BuiltinTaskTool()
    tool.set_parent_agent(SimpleNamespace(user_id=None, session_id="s", work_dir=None,
                                          model=SimpleNamespace(functions={"read_file": None})))
    payload = json.loads(asyncio.run(tool.get_task_result("run-lookup")))
    assert payload == {
        "found": True,
        "run_id": "run-lookup",
        "status": "completed",
        "subagent_type": "code",
        "task": "lookup the trace",
        "result": "final answer with ZX-41827",
        "tool_calls_summary": [{
            "name": "read_file",
            "info": "Read 3 lines from a.py",
            "output_path": "/tmp/a.py.out",
        }],
        "child_session_id": "parent.subagent.run-lookup",
        "transcript_path": "/tmp/run-lookup.jsonl",
    }


# ---------------------------------------------------------------------------
# Locator hardening: tenant isolation, best-effort persistence, spill reuse,
# safe session ids, artifact retention, and a bounded get_task_result.
# ---------------------------------------------------------------------------


def _run_record(run_id, owner, **kw):
    from agentica.subagents import SubagentRun

    kw.setdefault("result", "private answer")
    kw.setdefault("ended_at", datetime.now())
    return SubagentRun(
        run_id=run_id,
        subagent_type="explore",
        parent_agent_id="parent-1",
        task_label="probe",
        task_description="private task",
        started_at=datetime.now(),
        status="completed",
        owner_user_id=owner,
        **kw,
    )


def test_get_task_result_does_not_disclose_another_tenant_run():
    """run_id is model-visible and the registry is process-wide in a gateway."""
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    registry = SubagentRegistry()
    registry._runs["run-tenant-A"] = _run_record("run-tenant-A", "tenant-A")
    tool = BuiltinTaskTool()
    tool._parent_agent = SimpleNamespace(user_id="tenant-B", session_id="s", work_dir=None)

    denied = json.loads(asyncio.run(tool.get_task_result("run-tenant-A")))
    assert denied == {"found": False, "run_id": "run-tenant-A"}

    tool._parent_agent.user_id = "tenant-A"
    allowed = json.loads(asyncio.run(tool.get_task_result("run-tenant-A")))
    assert allowed["found"] is True
    assert allowed["result"] == "private answer"


def test_get_for_owner_normalizes_none_and_default():
    registry = SubagentRegistry()
    registry._runs["run-default"] = _run_record("run-default", None)
    assert registry.get_for_owner("run-default", "default") is not None
    assert registry.get_for_owner("run-default", None) is not None
    assert registry.get_for_owner("run-default", "someone-else") is None
    assert registry.get("run-default") is not None  # SDK/internal path unchanged


def test_resume_rejects_another_tenant_run():
    registry = SubagentRegistry()
    _RUNTIME_SUBAGENT_CONFIGS["worker"] = SubagentConfig(
        type="worker", name="worker", description="worker", system_prompt="system prompt",
    )
    registry._runs["run-resume-A"] = _run_record("run-resume-A", "tenant-A")
    parent = _make_parent_agent()
    parent.user_id = "tenant-B"
    result = asyncio.run(
        registry.spawn(
            parent_agent=parent,
            task="continue",
            agent_type="worker",
            resume_from_run_id="run-resume-A",
        )
    )
    assert result["status"] == "error"
    assert "not found in registry" in result["error"]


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
    with patch("agentica.agent.Agent", _ToolOutputAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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
        run_id="run-1", child_session_id="s.subagent.run-1",
        tool_call_id="call-1", tool_name="execute", content=preview,
        cwd=str(tmp_path), user_id="u1",
    )
    assert path == str(full)
    # No second copy was written for the parent.
    assert not any(p.name.startswith("run-1-") for p in tmp_path.rglob("*.txt"))


def test_truncated_child_output_gets_no_locator(tmp_path):
    path = SubagentRegistry._write_child_tool_output(
        run_id="run-1", child_session_id="s.subagent.run-1",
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
        run_id="run-1", child_session_id="s.subagent.run-1",
        tool_call_id="call-1", tool_name="execute", content=preview,
        cwd=str(tmp_path), user_id="u1",
    )
    assert path == ""
    assert not (tmp_path / "s.subagent.run-1").exists()


def test_child_session_id_cannot_escape_the_project_dir():
    from agentica.compression.tool_result_storage import get_project_dir, get_tool_result_path

    child_id = SubagentRegistry._child_session_id("../../evil", "run-1")
    assert "/" not in child_id and "\\" not in child_id and ".." not in child_id
    path = get_tool_result_path("f", cwd="/tmp/x", session_id=child_id, user_id="u")
    project_dir = get_project_dir("/tmp/x", user_id="u")
    # The generated path must stay inside this user's project directory.
    assert Path(path).resolve().is_relative_to(Path(project_dir).resolve())
    assert "tool-results" in path


def test_cleanup_purges_only_this_runs_artifacts(tmp_path):
    registry = SubagentRegistry()
    subagents = tmp_path / "subagents"
    subagents.mkdir()
    transcript = subagents / "parent.subagent.run-1.jsonl"
    transcript.write_text("[]", encoding="utf-8")
    meta = subagents / "parent.subagent.run-1.meta.json"
    meta.write_text("{}", encoding="utf-8")
    tool_dir = tmp_path / "parent.subagent.run-1" / "tool-results"
    tool_dir.mkdir(parents=True)
    (tool_dir / "out.txt").write_text("evidence", encoding="utf-8")
    keep = subagents / "unrelated.jsonl"
    keep.write_text("[]", encoding="utf-8")

    registry._runs["run-1"] = _run_record(
        "run-1", "u1", ended_at=datetime.now() - timedelta(hours=48),
        child_session_id="parent.subagent.run-1", transcript_path=str(transcript),
    )
    removed = registry.cleanup_completed(max_age_seconds=3600, purge_files=True)
    assert removed == 1
    assert not transcript.exists() and not meta.exists() and not tool_dir.exists()
    assert keep.exists()


def test_cleanup_ignores_hand_made_paths(tmp_path):
    """A foreign path must never be deleted just because a run named it."""
    registry = SubagentRegistry()
    foreign = tmp_path / "precious.jsonl"
    foreign.write_text("keep me", encoding="utf-8")
    registry._runs["run-2"] = _run_record(
        "run-2", "u1", ended_at=datetime.now() - timedelta(hours=48),
        child_session_id="parent.subagent.run-2", transcript_path=str(foreign),
    )
    registry.cleanup_completed(max_age_seconds=3600, purge_files=True)
    assert foreign.exists()


def test_get_task_result_bounds_a_large_answer(tmp_path, monkeypatch):
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    registry = SubagentRegistry()
    registry._runs["run-big"] = _run_record(
        "run-big", "u1", result="A" * 60000,
    )
    tool = BuiltinTaskTool()
    tool._parent_agent = SimpleNamespace(
        user_id="u1", session_id="s", work_dir=str(tmp_path),
        model=SimpleNamespace(functions={"read_file": None}), tools=[],
    )
    payload = json.loads(asyncio.run(tool.get_task_result("run-big")))
    assert "<persisted-output>" in payload["result"]
    assert len(payload["result"]) < 60000


def test_recoverable_is_false_without_a_read_tool(tmp_path, monkeypatch):
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    tool = BuiltinTaskTool()
    tool._parent_agent = SimpleNamespace(
        user_id="u1", session_id="s", work_dir=str(tmp_path),
        model=SimpleNamespace(functions={"task": None}),
        tools=[Function(name="task", entrypoint=lambda: None)],
    )
    assert tool._can_recover_spill() is False


# ---------------------------------------------------------------------------
# ReAct feedback loop: the parent Agent must be able to READ the failure
# reason from a task result and RETRY with adjusted params (timeout / prompt /
# resume_from_run_id) — without having to restart the task from zero.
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
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ), patch("agentica.subagents.runtime.asyncio.wait_for", side_effect=_spy_wait_for):
        asyncio.run(
            registry.spawn(
                parent_agent=parent, task="t", agent_type="overridable",
                timeout_override=42,
            )
        )
    assert seen_timeout["value"] == 42, (
        "spawn should have used the override, not the SubagentConfig default"
    )


def test_spawn_resume_stitches_previous_partial_into_task():
    """Parent Agent passes ``resume_from_run_id`` from a prior partial run;
    spawn() must prepend the previous partial output to the new task so the
    subagent continues instead of restarting."""
    _RUNTIME_SUBAGENT_CONFIGS["resumable"] = SubagentConfig(
        type="resumable",
        name="resumable",
        description="r",
        system_prompt="s",
    )
    seen_task_text = {}

    class _CaptureTaskAgent(RecordingAgent):
        async def run_stream(self, task, config=None):
            seen_task_text["value"] = task
            yield SimpleNamespace(event="RunResponse", content="done", tools=None)

    registry = SubagentRegistry()
    # Seed a fake prior run in the singleton registry with partial output.
    from agentica.subagents import SubagentRun
    from datetime import datetime
    prior_run_id = "prior-run-id-xyz"
    registry._runs[prior_run_id] = SubagentRun(
        run_id=prior_run_id,
        subagent_type="resumable",
        parent_agent_id="parent-1",
        task_label="original task",
        task_description="original task",
        started_at=datetime.now(),
        status="timeout",
        result="I already analyzed files A.py and B.py. Findings so far: ...",
        tool_calls_summary=[{
            "name": "execute",
            "info": "git diff HEAD -- A.py B.py",
            "input": '{"command": "git diff HEAD -- A.py B.py"}',
            "output_path": "/tmp/subagent-output.txt",
        }],
    )
    parent = _make_parent_agent()

    with patch("agentica.agent.Agent", _CaptureTaskAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
        result = asyncio.run(
            registry.spawn(
                parent_agent=parent,
                task="Continue: now analyze C.py.",
                agent_type="resumable",
                resume_from_run_id=prior_run_id,
            )
        )

    assert result["status"] == "completed"
    # The subagent must have received the stitched prompt.
    stitched = seen_task_text["value"]
    assert "[RESUME]" in stitched
    assert "A.py and B.py" in stitched, "previous partial output must be injected"
    assert "COMPLETED TOOL CALLS" in stitched
    assert "git diff HEAD -- A.py B.py" in stitched
    assert "output_path=/tmp/subagent-output.txt" in stitched
    assert "read_file that path" in stitched
    assert "Re-run only the reads still needed" in stitched
    assert "Continue: now analyze C.py." in stitched, "new task must still be present"
    assert prior_run_id in stitched


def test_update_status_persists_partial_tool_calls_for_resume():
    registry = SubagentRegistry()
    from agentica.subagents import SubagentRun
    from datetime import datetime

    run = SubagentRun(
        run_id="partial-tools-run",
        subagent_type="partial-tools",
        parent_agent_id="parent-1",
        task_label="inspect",
        task_description="inspect",
        started_at=datetime.now(),
    )
    registry._runs[run.run_id] = run
    tools = [{"name": "read_file", "info": "sdk_models.py", "input": "{}"}]

    registry.update_status(
        run_id=run.run_id,
        status="max_turns",
        result="stopped at limit",
        tool_calls_summary=tools,
    )

    assert registry.get(run.run_id).tool_calls_summary == tools


def test_review_is_not_a_default_subagent():
    assert get_subagent_config("review") is None


def test_spawn_resume_unknown_run_id_returns_error():
    _RUNTIME_SUBAGENT_CONFIGS["resumable2"] = SubagentConfig(
        type="resumable2", name="resumable2", description="r", system_prompt="s",
    )
    registry = SubagentRegistry()
    parent = _make_parent_agent()

    result = asyncio.run(
        registry.spawn(
            parent_agent=parent, task="t", agent_type="resumable2",
            resume_from_run_id="does-not-exist",
        )
    )
    assert result["status"] == "error"
    assert "does-not-exist" in result["error"]


def test_partial_payload_carries_next_action_hint_and_run_id():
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

    with patch("agentica.agent.Agent", _HangAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
        result = asyncio.run(
            registry.spawn(
                parent_agent=parent, task="t", agent_type="hinter",
                timeout_override=0.05,
            )
        )

    assert result["status"] == "timeout"
    hint = result.get("next_action") or ""
    assert result["run_id"] in hint, "hint must reference the run_id to resume"
    assert "resume_from_run_id" in hint
    assert "timeout" in hint
    # Larger timeout suggestion must be strictly greater than the failed one.
    suggested = re.search(r"timeout=([\d.]+)\)", hint)
    assert suggested, f"hint must suggest a concrete timeout: {hint!r}"
    assert float(suggested.group(1)) > 0.05


# ---------------------------------------------------------------------------
# Read-only subagent guarantee: built-in subagents must NOT be able to edit
# files. Subagents run on the cheap auxiliary model, so letting them edit was
# the root cause of "the LLM delegated my query to a task subagent and the aux
# model wrote garbage code". The main agent does edits. They MAY run
# state-inspecting shell commands (git diff, tests) — see execute_policy.
# ---------------------------------------------------------------------------


def test_builtin_subagent_configs_are_read_only():
    """Built-in subagents deny write/edit tools and restrict execute to reads."""
    forbidden = {"write_file", "apply_patch"}
    # Only the shipped definitions: a user/project agent may legitimately be
    # writable, and this test is about what the package guarantees.
    configs = {
        name: cfg for name, cfg in get_subagent_configs().items() if cfg.source == "package"
    }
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
    from agentica.subagents import SubagentRegistry, get_subagent_config

    parent = SimpleNamespace(
        name="parent",
        agent_id="parent-agent-id",
        model=_FakeModel(),
        tools=[
            Function(name="read_file", entrypoint=lambda: None),
            Function(name="write_file", entrypoint=lambda: None),
            Function(name="apply_patch", entrypoint=lambda: None),
            Function(name="execute", entrypoint=lambda: None),
            Function(name="glob", entrypoint=lambda: None),
            Function(name="grep", entrypoint=lambda: None),
        ],
    )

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

    with patch("agentica.agent.Agent", RecordingAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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
# Model tier routing. Package defaults run on the auxiliary model; a custom
# definition may explicitly opt into the main model.
# ---------------------------------------------------------------------------


def _spawn_and_get_child_model(parent, agent_type, **spawn_kwargs):
    registry = SubagentRegistry()
    with patch("agentica.agent.Agent", RecordingAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="t", agent_type=agent_type, **spawn_kwargs)
        )
    assert result["status"] == "completed"
    return RecordingAgent.last_init_kwargs["model"]


def test_retrieval_subagents_run_on_auxiliary_model():
    aux = _FakeModel("fake-aux-model")
    parent = _make_parent_agent(auxiliary_model=aux)

    for agent_type in ("explore", "research", "code"):
        child_model = _spawn_and_get_child_model(parent, agent_type)
        assert child_model.id == "fake-aux-model", (
            f"{agent_type} is a retrieval type and must run on the cheap model"
        )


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

    with patch("agentica.agent.Agent", RecordingAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
        result = asyncio.run(
            registry.spawn(parent_agent=parent, task="t", agent_type="retrier")
        )

    assert result["status"] == "completed"
    assert RecordingAgent.last_init_kwargs["max_api_retry"] == 3


def test_runtime_subagent_can_run_on_main_model():
    aux = _FakeModel("fake-aux-model")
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
        parent, "specialist", auxiliary_model_override=_FakeModel("cli-aux-model")
    )
    assert child_model.id == "fake-main-model"


def test_auxiliary_model_override_wins_over_parent_resolution_for_aux_tier():
    parent = _make_parent_agent(auxiliary_model=_FakeModel("profile-aux-model"))
    child_model = _spawn_and_get_child_model(
        parent, "explore", auxiliary_model_override=_FakeModel("cli-aux-model")
    )
    assert child_model.id == "cli-aux-model"


def test_explicit_model_override_wins_over_tier():
    """SDK callers who name a model get exactly that model, both tiers."""
    parent = _make_parent_agent(auxiliary_model=_FakeModel("fake-aux-model"))
    for agent_type in ("explore", "code"):
        child_model = _spawn_and_get_child_model(
            parent, agent_type, model_override=_FakeModel("chosen-model")
        )
        assert child_model.id == "chosen-model"


def test_pinned_profile_wins_over_tier_and_tier_override():
    """A definition pinned to a profile runs that profile's model, always."""
    parent = _make_parent_agent(auxiliary_model=_FakeModel("fake-aux-model"))
    _RUNTIME_SUBAGENT_CONFIGS["reviewer"] = SubagentConfig(
        type="reviewer",
        name="reviewer",
        description="reviewer",
        system_prompt="s",
        profile="venus-minimax-m4",
    )

    with patch(
        "agentica.subagents.runtime.profile_model",
        return_value=_FakeModel("minimax-m4-external"),
    ):
        assert _spawn_and_get_child_model(parent, "reviewer").id == "minimax-m4-external"
        # A per-call tier hint must not move a pinned definition off its profile.
        assert _spawn_and_get_child_model(
            parent, "reviewer", model_tier_override="main"
        ).id == "minimax-m4-external"
        # An SDK caller naming a model explicitly still wins.
        assert _spawn_and_get_child_model(
            parent, "reviewer", model_override=_FakeModel("chosen-model")
        ).id == "chosen-model"


def test_unknown_pinned_profile_is_an_error_not_a_fallback():
    parent = _make_parent_agent(auxiliary_model=_FakeModel("fake-aux-model"))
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


def test_package_configs_are_auxiliary_tier():
    for cfg in get_subagent_configs().values():
        assert cfg.model_tier == "auxiliary", f"{cfg.type} must stay on the auxiliary model"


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
    parent = _make_parent_agent(auxiliary_model=_FakeModel("fake-aux-model"))
    events = []
    parent._event_callback = events.append

    _spawn_and_get_child_model(parent, "explore")
    start = next(e for e in events if e["type"] == "subagent.start")
    assert start["model_id"] == "fake-aux-model"


def test_task_tool_forwards_auxiliary_model_as_tier_hint_not_hard_override():
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    aux = _FakeModel("cli-aux-model")
    tool = BuiltinTaskTool(auxiliary_model=aux)
    tool.set_parent_agent(SimpleNamespace())
    captured = {}

    async def fake_spawn(self, **kwargs):
        captured.update(kwargs)
        return {"status": "completed", "content": "ok", "agent_type": "explore"}

    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        asyncio.run(tool.task("d", "d", subagent_type="explore"))

    assert captured["auxiliary_model_override"] is aux
    assert "model_override" not in captured


def test_two_tasks_in_one_batch_actually_overlap():
    """The tool's own system prompt promises "launch independent tasks in one
    message to run them in parallel". The executor only honours that for
    ``concurrency_safe`` functions, so assert on the real scheduler rather than
    on the flag: two spawns must be in flight at the same moment."""
    from agentica.model.openai import OpenAIChat
    from agentica.tools.base import FunctionCall
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    tool = BuiltinTaskTool()
    tool.set_parent_agent(SimpleNamespace())
    in_flight = 0
    peak = 0

    async def fake_spawn(self, **kwargs):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        try:
            await asyncio.sleep(0.05)
        finally:
            in_flight -= 1
        return {"status": "completed", "content": "ok", "agent_type": "explore"}

    model = OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key")
    model.metrics = {}
    model.function_call_stack = None
    model.tool_call_limit = None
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
        async for _ in model.run_function_calls(calls, results):
            pass

    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        asyncio.run(_drive())

    assert peak == 3, f"tasks ran {peak}-at-a-time; they must all be in flight together"


def test_a_burst_of_tasks_is_capped_at_three_in_flight():
    """Parallel does not mean unbounded: each subagent is a whole Agent with
    its own model and tool loop. Extra calls wait for a slot instead of all
    starting at once, matching ``SubagentRegistry.MAX_CONCURRENT``."""
    from agentica.subagents import SubagentRegistry
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    tool = BuiltinTaskTool()
    tool.set_parent_agent(SimpleNamespace())
    in_flight = 0
    peak = 0
    completed = 0

    async def fake_spawn(self, **kwargs):
        nonlocal in_flight, peak, completed
        in_flight += 1
        peak = max(peak, in_flight)
        try:
            await asyncio.sleep(0.02)
        finally:
            in_flight -= 1
        completed += 1
        return {"status": "completed", "content": "ok", "agent_type": "explore"}

    async def _drive():
        await asyncio.gather(*[
            tool.task(description=f"d{i}", prompt=f"d{i}", subagent_type="explore") for i in range(6)
        ])

    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        asyncio.run(_drive())

    assert peak == SubagentRegistry.MAX_CONCURRENT, f"{peak} subagents ran at once"
    assert completed == 6, "every queued task must still run"


def test_task_system_prompt_exposes_model_tier_per_type():
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    prompt = BuiltinTaskTool().get_system_prompt()
    assert "| Type | Name | Model | Timeout | Description |" in prompt
    explore_row = next(line for line in prompt.splitlines() if line.startswith("| `explore`"))
    # The tier labels must be the literal ``model_tier`` values: users copy them
    # into ``model_tier:`` frontmatter, where anything else is silently rejected.
    assert "| auxiliary |" in explore_row
    # The agent can only raise a timeout it knows about.
    assert "| 3600s |" in explore_row
    assert "| `review`" not in prompt


def test_task_policy_lives_only_in_the_system_prompt():
    """The task-usage policy is stated once. Repeating it in the docstring
    ships it twice on every request and lets the two copies drift apart."""
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    tool = BuiltinTaskTool()
    docstring = tool.functions["task"].description or ""
    prompt = tool.get_system_prompt()

    assert "read_file" not in prompt
    assert "read_file" not in docstring
    assert "look there yourself" in prompt
    assert "task Tool" in docstring, "docstring must point at the policy section"


def test_task_system_prompt_is_not_indented():
    """``dedent`` silently no-ops when the first line carries no indent, which
    ships the whole prompt as a markdown code block and splits the subagent
    table from its header row."""
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    indented = [
        line for line in BuiltinTaskTool().get_system_prompt().splitlines()
        if line.startswith("    ") and not line.lstrip().startswith("-")
    ]
    assert not indented, f"prompt lines must not be block-indented: {indented[:3]}"


def test_task_tool_default_subagent_type_is_explore():
    """The ``task`` tool must default to the read-only ``explore`` type, not
    ``code`` — delegating implementation by default is what caused the aux-model
    garbage-code bug."""
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    sig = inspect.signature(BuiltinTaskTool.task)
    assert sig.parameters["subagent_type"].default == "explore"
    assert "tool_call_limit" not in sig.parameters


def test_registry_spawn_defaults_to_explore():
    """Direct SDK callers must not silently create a Code child."""
    sig = inspect.signature(SubagentRegistry.spawn)
    assert sig.parameters["agent_type"].default == "explore"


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

    with patch("agentica.agent.Agent", RecordingAgent), patch(
        "agentica.agent.config.ToolConfig", FakeToolConfig
    ):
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
                parent_agent=SimpleNamespace(),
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
        return {"status": "completed", "content": "ok", "agent_type": "explore"}

    tool._parent_agent = SimpleNamespace(_event_callback=None, run_context=None, run_id=None)
    return captured, fake_spawn


def test_task_takes_the_common_description_plus_prompt_shape():
    """Models trained on Claude Code / Codex call ``task(description, prompt)``:
    a short label plus the full brief. The brief is what the subagent runs on;
    the label never reaches it."""
    from agentica.tools.builtin_task_tool import BuiltinTaskTool
    from agentica.tools.base import FunctionCall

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
    assert "system_prompt_override" not in tool.functions["task"].parameters["properties"]
    assert tool.functions["task"].parameters["required"] == ["description", "prompt"]


def test_task_max_turns_can_raise_the_budget_but_not_cut_it():
    """A guessed small max_turns (12) used to stop a 200-turn explore after a
    few reads with nothing to report. Only a raise is honoured."""
    from agentica.subagents import get_subagent_config
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    default = get_subagent_config("explore").max_turns
    tool = BuiltinTaskTool()
    captured, fake_spawn = _spawn_capture(tool)
    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        asyncio.run(tool.task("a", "b", subagent_type="explore", max_turns=12))
        assert captured["max_turns_override"] is None
        asyncio.run(tool.task("a", "b", subagent_type="explore", max_turns=default * 2))
        assert captured["max_turns_override"] == default * 2


def test_task_timeout_can_raise_the_wall_clock_but_not_cut_it():
    """`timeout` had the same hole `max_turns` was fixed for: a guessed 30 cut
    an 1800 s exploration to a timeout stub with no report."""
    from agentica.subagents import get_subagent_config
    from agentica.tools.builtin_task_tool import BuiltinTaskTool

    default = get_subagent_config("explore").timeout
    tool = BuiltinTaskTool()
    captured, fake_spawn = _spawn_capture(tool)
    with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
        asyncio.run(tool.task("a", "b", subagent_type="explore", timeout=30))
        assert captured["timeout_override"] is None
        asyncio.run(tool.task("a", "b", subagent_type="explore", timeout=default + 60))
        assert captured["timeout_override"] == default + 60


def test_spilled_full_copy_reads_only_a_complete_spill():
    from agentica.compression.tool_result_storage import (
        _build_persisted_message, _build_truncated_message, spilled_full_copy,
    )

    assert spilled_full_copy(_build_persisted_message("/p/full.txt", "x" * 10)) == "/p/full.txt"
    assert spilled_full_copy(_build_persisted_message("/p/part.txt", "x", incomplete=True)) is None
    assert spilled_full_copy(_build_truncated_message("x" * 10)) is None
    assert spilled_full_copy("plain text mentioning Full output saved to:\n/etc/passwd") is None


@pytest.mark.parametrize("status", ["timeout", "max_turns", "tool_call_limit", "truncated", "error"])
def test_every_terminal_status_is_stamped_and_reclaimed(status):
    """A run that stopped on its budget is over too: its record (task text,
    result, tool summary) must age out like a completed one."""
    from agentica.subagents import SubagentRegistry

    registry = SubagentRegistry()
    run = _run_record(f"run-{status}", "u1", ended_at=None)
    run.status = "running"
    registry._runs[run.run_id] = run
    try:
        registry.update_status(run.run_id, status)
        assert run.ended_at is not None
        run.ended_at = datetime.now() - timedelta(hours=2)
        assert registry.cleanup_completed(max_age_seconds=3600) == 1
        assert run.run_id not in registry._runs
    finally:
        registry._runs.pop(run.run_id, None)
