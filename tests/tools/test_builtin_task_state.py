# -*- coding: utf-8 -*-
"""Tests for BuiltinTodoTool, BuiltinTaskTool, and Agent auto-wiring."""
import asyncio
import json
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from agentica.agent import Agent
from agentica.model.openai import OpenAIChat
from agentica.run.response import RunResponse
from agentica.tools.base import FunctionCall
from agentica.tools.builtin import BuiltinTaskTool, BuiltinTodoTool
from agentica.tools.builtin.task_state_tools import (
    BuiltinTodoTool as CanonicalBuiltinTodoTool,
)


def test_task_state_tool_legacy_exports_point_to_canonical_classes():
    assert BuiltinTodoTool is CanonicalBuiltinTodoTool


class TestBuiltinTodoTool:
    def test_write_todos_basic(self, todo_tool):
        result = asyncio.run(todo_tool.write_todos([
            {"content": "Task A", "status": "pending"},
            {"content": "Task B", "status": "in_progress"},
        ]))
        assert result == "Todos updated (2 items: 1 in progress, 1 pending)."
        assert len(todo_tool.todos) == 2

    def test_write_todos_result_does_not_echo_the_list(self, todo_tool):
        """The model just sent this list; echoing it back is pure context cost,
        and at one update per finished step that cost repeats all session."""
        result = asyncio.run(todo_tool.write_todos([
            {"content": "Review the model layer", "status": "completed"},
            {"content": "Review the runner", "status": "in_progress"},
            {"content": "Summarise findings", "status": "pending"},
        ]))
        assert "Review the model layer" not in result
        assert len(result) < 120

    def test_write_todos_description_disambiguates_steps_from_tool_calls(self, todo_tool):
        """"3+ steps" alone reads as "3+ tool calls", which opens a todo list for
        almost every request. The description must draw that distinction and must
        not carry a bias toward calling the tool when unsure."""
        description = todo_tool.functions["write_todos"].description or ""

        assert "not 3 tool calls" in description
        assert "in_progress" in description
        assert "when in doubt" not in description.lower()

    def test_write_todos_invalid_status(self, todo_tool):
        with pytest.raises(ValueError):
            asyncio.run(todo_tool.write_todos([{"content": "Bad", "status": "unknown"}]))

    def test_write_todos_missing_content(self, todo_tool):
        with pytest.raises(ValueError):
            asyncio.run(todo_tool.write_todos([{"status": "pending"}]))

    def test_write_todos_none(self, todo_tool):
        with pytest.raises(ValueError):
            asyncio.run(todo_tool.write_todos(None))

    def test_write_todos_empty_list(self, todo_tool):
        with pytest.raises(ValueError):
            asyncio.run(todo_tool.write_todos([]))

    def test_write_todos_overwrites(self, todo_tool):
        """Writing new todos replaces old ones entirely."""
        asyncio.run(todo_tool.write_todos([{"content": "Old", "status": "pending"}]))
        asyncio.run(todo_tool.write_todos([{"content": "New1", "status": "pending"}, {"content": "New2", "status": "pending"}]))
        assert len(todo_tool.todos) == 2
        contents = [t["content"] for t in todo_tool.todos]
        assert "Old" not in contents
        assert "New1" in contents

    def test_set_agent_stores_on_agent(self):
        """When set_agent is called, todos are stored on agent.todos."""
        tool = BuiltinTodoTool()
        mock_agent = MagicMock()
        mock_agent.todos = []
        tool.set_agent(mock_agent)

        asyncio.run(tool.write_todos([
            {"content": "Task X", "status": "pending"},
            {"content": "Task Y", "status": "in_progress"},
        ]))
        # Todos should be stored on mock_agent.todos
        assert len(mock_agent.todos) == 2
        assert mock_agent.todos[0]["content"] == "Task X"
        assert mock_agent.todos[1]["content"] == "Task Y"

    def test_standalone_mode_uses_local_todos(self):
        """Without set_agent, todos are stored locally on the tool."""
        tool = BuiltinTodoTool()
        asyncio.run(tool.write_todos([{"content": "Local task", "status": "pending"}]))
        assert len(tool.todos) == 1
        assert tool.todos[0]["content"] == "Local task"
        # _agent should be None
        assert tool._agent is None

    def test_todos_property_reads_from_agent(self):
        """The todos property should read from agent when agent is set."""
        tool = BuiltinTodoTool()
        mock_agent = MagicMock()
        mock_agent.todos = [{"id": "1", "content": "Agent task", "status": "completed"}]
        tool.set_agent(mock_agent)
        assert tool.todos == mock_agent.todos

    # ---- Auto-clear tests (mirrors CC allDone logic) ----

    def test_auto_clear_when_all_completed(self, todo_tool):
        """All-completed todos should auto-clear the list."""
        result = asyncio.run(todo_tool.write_todos([
            {"content": "Task A", "status": "completed"},
            {"content": "Task B", "status": "completed"},
        ]))
        assert result == "All 2 todos completed; list cleared."
        assert len(todo_tool.todos) == 0

    def test_no_auto_clear_when_not_all_completed(self, todo_tool):
        """Partial completion should NOT clear the list."""
        result = asyncio.run(todo_tool.write_todos([
            {"content": "Task A", "status": "completed"},
            {"content": "Task B", "status": "in_progress"},
        ]))
        assert result == "Todos updated (2 items: 1 done, 1 in progress)."
        assert len(todo_tool.todos) == 2

    # ---- Tool result message format tests ----

    def test_tool_result_message_is_neutral(self, todo_tool):
        """Tool result message confirms the update without nudging re-calls."""
        result = asyncio.run(todo_tool.write_todos([
            {"content": "Task A", "status": "pending"},
        ]))
        assert result == "Todos updated (1 items: 1 pending)."


# ===========================================================================
# BuiltinTaskTool tests (requires mocking LLM / Agent)
# ===========================================================================

AGENT_ID = "sa_0123456789abcdef"
RUN_ID = "r_123456789abcdef0"


class TestBuiltinTaskTool:
    """``BuiltinTaskTool`` is a thin LLM-facing adapter around
    ``SubagentRegistry.spawn``. Tests focus on the adapter contract; the
    runtime behavior of ``spawn`` itself is covered by ``test_subagent.py``.
    """

    @pytest.fixture
    def task_parent(self):
        return Agent(model=OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key"), enable_session_log=False)

    def test_task_without_parent_returns_error(self):
        """Unbound tool (no parent agent) cannot spawn anything."""
        tool = BuiltinTaskTool()
        result = asyncio.run(tool.task("do", "do something"))
        parsed = json.loads(result)
        assert parsed["success"] is False
        assert "not bound" in parsed["error"]

    def test_task_forwards_to_spawn_and_serializes_completed(self, task_parent):
        """Adapter calls ``SubagentRegistry().spawn`` and JSON-serializes the result."""
        tool = BuiltinTaskTool()
        tool.set_parent_agent(task_parent)

        spawn_result = {
            "status": "completed",
            "agent_type": "code",
            "subagent_name": "Code Agent",
            "content": "answer is 42",
            "tool_calls_summary": [{"name": "read_file", "info": "x.py"}],
            "tool_count": 1,
            "execution_time": 0.123,
            "agent_id": AGENT_ID,
            "run_id": RUN_ID,
        }

        async def fake_spawn(self, **kwargs):
            assert kwargs["parent_agent"] is task_parent
            assert kwargs["background"] is False
            assert kwargs["task"] == "compute 6 * 7"
            assert kwargs["agent_type"] == "code"
            return spawn_result

        with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
            result = asyncio.run(tool.task("compute", "compute 6 * 7", subagent_type="code"))

        parsed = json.loads(result)
        assert parsed["success"] is True
        assert parsed["status"] == "completed"
        assert parsed["agent_id"] == AGENT_ID
        assert parsed["run_id"] == RUN_ID
        assert parsed["subagent_type"] == "code"
        assert parsed["subagent_name"] == "Code Agent"
        assert parsed["result"] == "answer is 42"
        assert parsed["tool_count"] == 1
        assert parsed["execution_time"] == 0.123

    @pytest.mark.parametrize("status", ["queued", "running"])
    def test_background_submission_is_a_receipt_not_an_answer(self, task_parent, status):
        tool = BuiltinTaskTool()
        tool.set_parent_agent(task_parent)

        async def fake_spawn(self, **kwargs):
            assert kwargs["parent_agent"] is task_parent
            assert kwargs["background"] is True
            return {
                "agent_id": AGENT_ID, "run_id": RUN_ID, "status": status,
                "background": True, "auto_notify": False,
            }

        with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
            payload = json.loads(asyncio.run(tool.task("inspect", "inspect parser", background=True)))
        assert payload["success"] is True and payload["background"] is True
        assert payload["agent_id"] == AGENT_ID and payload["run_id"] == RUN_ID
        assert payload["auto_notify"] is False
        assert payload["status"] == status and "result" not in payload

    def test_task_completed_payload_omits_tool_input_blobs(self, task_parent):
        """The parent gets locators, not every child tool argument."""
        tool = BuiltinTaskTool()
        tool.set_parent_agent(task_parent)

        async def fake_spawn(self, **kwargs):
            return {
                "status": "completed",
                "agent_type": "code",
                "content": "answer",
                "tool_calls_summary": [{
                    "name": "execute",
                    "info": "cd repo && rg ...",
                    "input": "{\"command\":\"huge command\"}",
                    "output_path": "/tmp/tool-result.txt",
                }],
                "tool_count": 1,
                "execution_time": 0.5,
                "agent_id": AGENT_ID,
                "run_id": RUN_ID,
            }

        with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
            payload = json.loads(asyncio.run(tool.task("d", "d")))

        assert payload["tool_calls_summary"] == [{
            "name": "execute",
            "info": "cd repo && rg ...",
            "output_path": "/tmp/tool-result.txt",
        }]

    def test_task_serializes_error_result(self, task_parent):
        """Adapter surfaces spawn errors through the LLM-facing JSON envelope."""
        tool = BuiltinTaskTool()
        tool.set_parent_agent(task_parent)

        async def fake_spawn(self, **kwargs):
            return {
                "status": "error",
                "agent_id": AGENT_ID,
                "run_id": RUN_ID,
                "error": "Subagent timed out after 5 seconds",
                "agent_type": "code",
                "content": "",
            }

        with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
            result = asyncio.run(tool.task("slow", "slow"))

        parsed = json.loads(result)
        assert parsed["success"] is False
        assert parsed["agent_id"] == AGENT_ID and parsed["run_id"] == RUN_ID
        assert "timed out" in parsed["error"]
        assert parsed["subagent_type"] == "code"

    def test_task_partial_payload_uses_execution_time_and_keeps_locators(self, task_parent):
        """Timeout rows need both the real elapsed time and child session links."""
        tool = BuiltinTaskTool()
        tool.set_parent_agent(task_parent)

        async def fake_spawn(self, **kwargs):
            return {
                "status": "timeout",
                "error": "Subagent timed out",
                "agent_type": "explore",
                "content": "partial",
                "tool_calls_summary": [],
                "tool_count": 1,
                "elapsed_seconds": 1801.25,
                "agent_id": AGENT_ID,
                "run_id": RUN_ID,
                "child_session_id": f"parent.subagent.{AGENT_ID}",
                "transcript_path": f"/tmp/parent.subagent.{AGENT_ID}.jsonl",
                "partial": True,
            }

        with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
            payload = json.loads(asyncio.run(tool.task("d", "d")))

        assert payload["execution_time"] == 1801.25
        assert payload["agent_id"] == AGENT_ID and payload["run_id"] == RUN_ID
        assert payload["child_session_id"] == f"parent.subagent.{AGENT_ID}"
        assert payload["transcript_path"] == f"/tmp/parent.subagent.{AGENT_ID}.jsonl"

    def test_format_tool_brief_read_file(self):
        brief = BuiltinTaskTool._format_tool_brief("read_file", {"file_path": "/a/b/c.py"})
        assert "c.py" in brief

    def test_format_tool_brief_grep(self):
        brief = BuiltinTaskTool._format_tool_brief("grep", {"pattern": "hello"}, "found 3 matches")
        assert "hello" in brief

    def test_format_tool_brief_execute(self):
        brief = BuiltinTaskTool._format_tool_brief("execute", {"command": "ls -la /tmp"})
        assert "ls -la" in brief

    def test_format_tool_brief_execute_prefers_description(self):
        brief = BuiltinTaskTool._format_tool_brief(
            "execute",
            {"command": "ls -la /tmp/idc_exec_locked.sh", "description": "Check IDC locked wrapper script"},
        )
        assert brief == "Check IDC locked wrapper script"

    def test_format_tool_brief_edit_file(self):
        brief = BuiltinTaskTool._format_tool_brief("edit_file", {"file_path": "/repo/src/app.py"})
        assert brief == "app.py"

    def test_format_tool_brief_default(self):
        brief = BuiltinTaskTool._format_tool_brief("unknown_tool", {"key": "value"})
        assert "key=" in brief

    def test_set_parent_agent(self, task_parent):
        tool = BuiltinTaskTool()
        tool.set_parent_agent(task_parent)
        assert tool._parent_agent is task_parent

    def test_task_declares_own_timeout_management(self):
        tool = BuiltinTaskTool()
        assert tool.functions["task"].manages_own_timeout is True
        assert tool.functions["get_task_result"].manages_own_timeout is True

    @pytest.mark.asyncio
    async def test_get_task_result_waits_after_send_and_stop_in_the_same_batch(self, task_parent):
        """A parallel wait would see the first result before the serial controls."""
        tool = BuiltinTaskTool()
        tool.set_parent_agent(task_parent)
        events = []
        task_parent._subagent_event_callback = events.append

        async def run_stream(child, task, config=None):
            if "follow-up" in task:
                await asyncio.Event().wait()
            yield RunResponse(content="first answer")

        with patch.object(Agent, "run_stream", run_stream):
            try:
                initial = json.loads(await tool.task("summary", "inspect parser"))
                agent_id = initial["agent_id"]
                calls = [
                    FunctionCall(
                        function=tool.functions[name], call_id=name,
                        arguments={"agent_id": agent_id, **args},
                    )
                    for name, args in [
                        ("send_input", {"message": "follow-up"}),
                        ("stop_task", {}),
                        ("get_task_result", {"wait": True, "timeout": 3}),
                    ]
                ]
                results = []
                async for _ in task_parent.model.run_function_calls(calls, results):
                    pass
                sent, stopped, final = [json.loads(result.content) for result in results]
                assert sent["delivery"] == "resumed"
                queued = next(e for e in events if e["type"] == "subagent.queued")
                assert queued["parent_call_id"] == "send_input"
                assert "fc" not in tool.functions["send_input"].parameters["properties"]
                assert sent["run_id"] != initial["run_id"]
                assert sent["run_id"] == stopped["run_id"] == final["run_id"]
                assert stopped["status"] == "stopping"
                assert final["status"] == "cancelled"
            finally:
                await task_parent.close()

    def test_task_is_parallelizable_but_not_always_read_only(self):
        # The executor only gathers ``concurrency_safe`` calls; without the flag
        # a batch of subagents runs one after another.
        tool = BuiltinTaskTool()
        assert tool.functions["task"].concurrency_safe is True
        assert tool.functions["task"].is_read_only is False
        prompt = tool.get_system_prompt()
        assert "worker" in prompt and "ownership" in prompt and "MCP" in prompt
        assert "`worker` (default)" in prompt and 'subagent_type="explore"' in prompt
        assert "You do all edits yourself" not in prompt

    def test_task_passes_auxiliary_model_to_spawn(self, task_parent):
        """When ``auxiliary_model`` is set, the adapter forwards it to spawn as
        the cheap-tier model (main-tier types ignore it)."""
        custom_model = OpenAIChat(id="aux-model", api_key="fake_openai_key")
        tool = BuiltinTaskTool(auxiliary_model=custom_model)
        tool.set_parent_agent(task_parent)

        captured: Dict[str, Any] = {}

        async def fake_spawn(self, **kwargs):
            captured.update(kwargs)
            return {"status": "completed", "agent_type": "code", "content": "ok",
                    "agent_id": AGENT_ID, "run_id": RUN_ID,
                    "tool_calls_summary": [], "tool_count": 0, "execution_time": 0}

        with patch("agentica.subagents.runtime.SubagentRegistry.spawn", new=fake_spawn):
            asyncio.run(tool.task("test", "test", subagent_type="code"))

        assert captured["auxiliary_model_override"] is custom_model


class TestTaskModelLabel:
    """The ``task`` call line names the model the subagent will run.

    "task" alone does not say whether the work went to the cheap auxiliary
    model or back to the main one, and that follows from the subagent type's
    ``model_tier`` — not from anything the model passed.
    """

    def _tool_with_models(self):
        main = OpenAIChat(id="main-model", api_key="fake")
        aux = OpenAIChat(id="aux-model", api_key="fake")
        tool = BuiltinTaskTool(auxiliary_model=aux)
        tool.set_parent_agent(Agent(model=main, auxiliary_model=aux))
        return tool

    def test_an_auxiliary_tier_type_names_the_auxiliary_model(self):
        tool = self._tool_with_models()
        assert tool.model_label_for({"subagent_type": "explore"}) == "openai/aux-model"

    def test_explicit_model_tier_override_selects_main_or_auxiliary_model(self):
        tool = self._tool_with_models()
        assert tool.model_label_for({"subagent_type": "explore", "model_tier": "main"}) == "openai/main-model"
        assert tool.model_label_for({"subagent_type": "explore", "model_tier": "auxiliary"}) == "openai/aux-model"

    def test_a_main_tier_type_names_the_parents_own_model(self):
        from agentica.subagents import register_custom_subagent, unregister_custom_subagent

        register_custom_subagent(
            name="label-probe", description="probe", system_prompt="x", model_tier="main",
        )
        try:
            tool = self._tool_with_models()
            assert tool.model_label_for({"subagent_type": "label-probe"}) == "openai/main-model"
        finally:
            unregister_custom_subagent("label-probe")

    def test_no_subagent_type_uses_worker_and_respects_tier_override(self):
        tool = self._tool_with_models()
        assert tool.model_label_for({}) == tool.model_label_for({"subagent_type": "worker"}) == "openai/main-model"
        assert tool.model_label_for({"model_tier": "auxiliary"}) == "openai/aux-model"

    def test_an_unknown_type_still_labels_the_tier_spawn_would_pick(self):
        """A bad type is refused by spawn; the call line should not go blank
        with the error, so it still reports the auxiliary model."""
        tool = self._tool_with_models()
        assert tool.model_label_for({"subagent_type": "no-such-type"}) == "openai/aux-model"

    def test_without_a_parent_agent_there_is_no_label(self):
        tool = BuiltinTaskTool()
        assert tool.model_label_for({"subagent_type": "explore"}) is None

    def test_the_label_follows_a_live_auxiliary_model_switch(self):
        """``/model`` repoints the tool's cheap-tier model in place; the next
        call line must show the new one."""
        tool = self._tool_with_models()
        assert tool.model_label_for({"subagent_type": "explore"}) == "openai/aux-model"
        tool._auxiliary_model = OpenAIChat(id="switched-model", api_key="fake")
        assert tool.model_label_for({"subagent_type": "explore"}) == "openai/switched-model"


# ===========================================================================
# Agent auto-wire tests (Agent.__init__ wires TodoTool / TaskTool)
# ===========================================================================

class TestAgentAutoWire:
    """Agent.__init__ clones stateful tools per-agent (so the user's original
    instance is never overwritten when the same logical tool is reused across
    multiple agents) and wires the per-agent clone to ``self``."""

    def test_agent_wires_todo_tool(self):
        """Agent.__init__ stores a per-agent clone of BuiltinTodoTool wired to self."""
        todo_tool = BuiltinTodoTool()
        agent = Agent(
            model=OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key"),
            tools=[todo_tool],
        )
        # User's original tool is left untouched (isolation contract)
        assert todo_tool._agent is None
        # Agent owns its own clone, wired to itself
        wired = next(t for t in agent.tools if isinstance(t, BuiltinTodoTool))
        assert wired is not todo_tool
        assert wired._agent is agent

    def test_agent_wires_task_tool(self):
        """Agent.__init__ stores a per-agent clone of BuiltinTaskTool wired to self."""
        task_tool = BuiltinTaskTool()
        agent = Agent(
            model=OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key"),
            tools=[task_tool],
        )
        assert task_tool._parent_agent is None
        wired = next(t for t in agent.tools if isinstance(t, BuiltinTaskTool))
        assert wired is not task_tool
        assert wired._parent_agent is agent

    def test_todo_tool_stores_on_agent(self):
        """After wiring, write_todos on the agent's clone stores todos on agent.todos."""
        agent = Agent(
            model=OpenAIChat(id="gpt-4o-mini", api_key="fake_openai_key"),
            tools=[BuiltinTodoTool()],
        )
        wired = next(t for t in agent.tools if isinstance(t, BuiltinTodoTool))
        asyncio.run(wired.write_todos([
            {"content": "Test task", "status": "pending"},
        ]))
        assert len(agent.todos) == 1
        assert agent.todos[0]["content"] == "Test task"
