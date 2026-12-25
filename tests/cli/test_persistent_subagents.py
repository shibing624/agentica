"""Interactive subagent ownership, handoff and display across parent turns."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from unittest.mock import Mock, call

import pytest
from rich.console import Console

from agentica.agent.base import Agent
from agentica.cli.commands import runtime
from agentica.cli.commands.context import CommandContext, PendingQueue
from agentica.cli.display import StreamDisplayManager, format_tool_display
from agentica.cli.display.activity import tool_category
from agentica.cli.interactive.app import _bind_subagent_callbacks, _drain_subagent_events
from agentica.cli.interactive.attachments import unpack_queue_payload
from agentica.cli.interactive.btw import promote_late_steer
from agentica.cli.interactive.session_state import SessionState
from agentica import Message
from agentica.cli.runtime import BUILTIN_TOOLS
from agentica.llm import OpenAIModel
from agentica.model.response import ModelResponse
from agentica.toolsets import SubagentToolset


@pytest.fixture
def host():
    parent = Agent(model=OpenAIModel("gpt-4o", api_key="fake"), session_id="original", enable_session_log=False)
    state = SessionState(current_agent=parent)
    state.background_processes.delivers_results = True
    pending = PendingQueue()
    _bind_subagent_callbacks(state, pending, quiet=False, max_wakes=1)
    return state, pending, parent


async def test_worker_approval_label_and_idle_cli_policy(host):
    from agentica.agent.approvals import PendingApproval
    from agentica.cli.approvals import format_approval_prompt
    from agentica.tools.base import Function, FunctionCall

    state, _, parent = host
    source = {"role": "worker", "agent_id": "sa_a", "run_id": "r_a", "label": "Edit report"}
    card = PendingApproval("call_a", "write_file", {}, "Edit?", "preview", subagent=source)
    rendered = format_approval_prompt(card)
    assert all(value in rendered for value in source.values())
    parent.set_permission_mode("read-only")
    read = FunctionCall(function=Function(name="read_file"), subagent=source)
    write = FunctionCall(function=Function(name="write_file"), subagent=source)
    assert await parent._subagent_idle_approve(read) == "allow"
    assert await parent._subagent_idle_approve(write) == "deny"
    assert state.approval_registry.size == 0
    state.current_agent = None
    assert await parent._subagent_idle_approve(read) == "deny"


def test_concurrent_idle_reports_spend_one_wake_and_keep_session_and_provenance(host):
    state, pending, parent = host
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(parent._subagent_report_callback, ["/clear", "/resume", "/exit"]))
    assert state.background_report_wakes == pending.qsize() == 1
    queued = unpack_queue_payload(pending.get())
    assert queued.is_relayed and queued.is_automated
    assert queued.parent_session_id == "original"
    assert sorted([queued.text, *state.pending_background_reports]) == ["/clear", "/exit", "/resume"]


@pytest.mark.parametrize("quiet", [True, False])
def test_busy_report_steers_and_late_or_refused_steer_obeys_wake_policy(host, quiet):
    state, pending, parent = host
    _bind_subagent_callbacks(state, pending, quiet=quiet, max_wakes=1)
    state.agent_running = True
    parent._begin_steer_window()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(parent._subagent_report_callback, "finished").result()
        item, = parent._drain_steer()
        assert item.text == "finished" and item.automated and item.relayed and item.source == "subagent"
        assert not state.background_report_wakes and pending.empty()
        pool.submit(parent._subagent_report_callback, "/stop all").result()
        parent.steer("intermediate report", source="subagent", message_id="msg_12", automated=True)
        parent._end_steer_window()
    state.agent_running = False
    promote_late_steer(state, pending)
    if quiet:
        assert state.pending_background_reports == ["/stop all"] and pending.empty()
    else:
        queued = unpack_queue_payload(pending.get())
        assert queued.text == "/stop all" and queued.is_automated and queued.is_relayed
        assert queued.parent_session_id == parent.session_id and pending.empty()
    # The UI still says busy but the runner has closed the steer window.
    state.agent_running = True
    parent._subagent_report_callback("refused")
    assert state.pending_background_reports[-1] == "refused" and pending.empty()


def test_switch_ignores_old_callbacks_and_queued_display_events(host):
    state, pending, parent = host
    event = {"type": "subagent.message", "background": True, "message": "old"}
    parent._subagent_event_callback(event)
    state.current_agent = Mock(session_id="fork")
    _bind_subagent_callbacks(state, pending, quiet=False, max_wakes=1)
    parent._subagent_report_callback("old")
    parent._subagent_event_callback(event)
    assert _drain_subagent_events(state, Mock()) == 0
    assert pending.empty() and not state.pending_background_reports and not state.background_report_wakes
    state.current_agent._subagent_report_callback("new")
    assert unpack_queue_payload(pending.get()).parent_session_id == "fork"


@pytest.mark.parametrize("stop", [False, True])
def test_cli_background_job_after_run_sync(tmp_path, monkeypatch, stop):
    """Script only inference; the parent, child, registry and CLI callbacks are real."""
    started, release = threading.Event(), threading.Event()

    async def respond(model, messages):
        if messages[-1].role == "user":
            args = dict(description="Check ranking", prompt="Inspect ranking", background=True, model_tier="main")
            function = dict(name="task", arguments=json.dumps(args))
            calls = [dict(type="function", id="call_task", function=function)]
            messages.append(Message(role="assistant", tool_calls=calls))
            return ModelResponse(finish_reason="tool_calls")
        receipt = json.loads(messages[-1].content)
        assert receipt["auto_notify"] and await asyncio.to_thread(started.wait, 5)
        messages.append(Message(role="assistant", content=receipt["agent_id"]))
        return ModelResponse(content=receipt["agent_id"], finish_reason="stop")

    async def child(model, messages):
        started.set()
        assert await asyncio.to_thread(release.wait, 10)
        messages.append(Message(role="assistant", content="Ranking checked."))
        yield ModelResponse(content="Ranking checked.", finish_reason="stop")

    model = OpenAIModel("gpt-4o", api_key="fake")
    monkeypatch.setattr(type(model), "response", respond)
    monkeypatch.setattr(type(model), "response_stream", child)
    parent = Agent(model=model, tools=[SubagentToolset()], session_id="ranking",
                   work_dir=str(tmp_path), session_base_dir=str(tmp_path / "sessions"))
    pending, state = PendingQueue(), SessionState(current_agent=parent, agent_running=True)
    state.background_processes.delivers_results = True
    _bind_subagent_callbacks(state, pending, quiet=False, max_wakes=1)
    ended = threading.Event()
    display_event = parent._subagent_event_callback

    def on_event(event):
        display_event(event)
        if event["type"] == "subagent.end":
            ended.set()

    parent._subagent_event_callback = on_event
    ctx = CommandContext(agent_config={}, current_agent=parent)
    output = StringIO()
    monkeypatch.setattr(runtime, "get_console", lambda: Console(file=output, width=160, color_system=None))
    try:
        agent_id = parent.run_sync("Check ranking in the background and give me the task ID.", timeout=10).content
        state.agent_running = False
        runtime._cmd_ps(ctx)
        assert agent_id.startswith("sa_") and agent_id in output.getvalue()
        if stop:
            runtime._cmd_stop(ctx, agent_id)
            assert "stopping" in output.getvalue()
        release.set()
        assert ended.wait(5)
        if not stop:
            queued = unpack_queue_payload(pending.get(timeout=5))
            assert queued.is_automated and queued.is_relayed and queued.parent_session_id == "ranking"
            assert agent_id in queued.text and "Ranking checked." in queued.text
    finally:
        release.set()
        parent.close_sync()
    assert pending.empty()
    _drain_subagent_events(state, StreamDisplayManager(runtime.get_console()))
    assert ("cancelled" if stop else "completed") in output.getvalue()


def test_disabling_delivery_still_shows_background_events_without_waking(host):
    state, pending, parent = host
    state.background_processes.delivers_results = False
    _bind_subagent_callbacks(state, pending, quiet=False, max_wakes=1)
    assert parent._subagent_report_callback is None
    stream = StringIO()
    display = StreamDisplayManager(Console(file=stream, width=150, color_system=None), subagent_verbosity="verbose")
    base = dict(background=True, agent_id="sa_abc", run_id="r_123", parent_run_id="turn")
    events = [
        dict(type="subagent.queued"),
        dict(type="subagent.start", task="check ranking"),
        dict(type="subagent.tool_started", tool_name="read_file", info="a.py"),
        dict(type="subagent.tool_completed", tool_name="read_file", info="a.py"),
        dict(type="subagent.message", message="found [bold] issue"),
        dict(type="subagent.input", delivery="steered"),
        dict(type="subagent.end", status="timeout", response="partial evidence"),
    ]
    with ThreadPoolExecutor(max_workers=1) as pool:
        list(pool.map(parent._subagent_event_callback, [base | event for event in events]))
    parent._subagent_event_callback(dict(type="subagent.message", background=False, message="foreground"))
    assert _drain_subagent_events(state, display) == len(events)
    output = stream.getvalue()
    for text in ("sa_abc", "r_123", "queued", "check ranking", "read_file", "✓", "found [bold] issue",
                 "steered", "timeout", "partial evidence"):
        assert text in output
    assert "foreground" not in output and pending.empty()


def test_ps_stop_scope_and_bulk_stop_pin_run(host, monkeypatch):
    _, _, parent = host
    ctx = CommandContext(agent_config={}, current_agent=parent)
    stream = StringIO()
    monkeypatch.setattr(runtime, "get_console", lambda: Console(file=stream, width=150))
    registry = Mock()
    monkeypatch.setattr(runtime, "SubagentRegistry", lambda: registry)
    view = dict(agent_id="sa_1", run_id="r_1", status="running", subagent_type="explore",
                task="look at [red]", elapsed_seconds=1.2, current_tool="glob")
    registry.list_active.return_value = [view, dict(view, agent_id="sa_2", run_id="r_2", status="queued")]
    registry.stop_task.return_value = {"status": "stopping"}
    runtime._cmd_ps(ctx)
    registry.list_active.assert_called_once_with(parent)
    for text in ("sa_1", "r_1", "sa_2", "queued", "explore", "running", "look at [red]", "1.2s", "glob"):
        assert text in stream.getvalue()
    runtime._cmd_stop(ctx, "")
    registry.stop_task.assert_not_called()
    stop_jobs = Mock(return_value=(0, []))
    monkeypatch.setattr(runtime, "_stop_session_jobs", stop_jobs)
    runtime._cmd_stop(ctx, "sa_1")
    registry.stop_task.assert_called_once_with(parent, "sa_1", run_id=None)
    stop_jobs.assert_not_called()
    assert "stopping" in stream.getvalue() and "Stopped" not in stream.getvalue()
    runtime._cmd_stop(ctx, "all")
    assert registry.stop_task.call_args_list[1:] == [
        call(parent, "sa_1", run_id="r_1"), call(parent, "sa_2", run_id="r_2"),
    ]
    stop_jobs.assert_called_once_with(ctx, "all")
    registry.stop_task.return_value = {"found": False}
    runtime._cmd_stop(ctx, "sa_unknown")
    assert "sa_unknown: not found" in stream.getvalue()


def test_tool_listing_and_mixed_batch_receipts():
    assert {"task", "send_input", "stop_task", "get_task_result"} <= set(BUILTIN_TOOLS)
    assert "report_to_parent" not in BUILTIN_TOOLS
    for tool in ("send_input", "stop_task", "get_task_result", "report_to_parent"):
        assert tool_category(tool) == "subagents"
    assert "background=True" in format_tool_display("task", dict(background=True))
    message = "inspect " * 15
    assert message in format_tool_display("send_input", dict(agent_id="sa_1", message=message))
    ids = dict(agent_id="sa_1", run_id="r_1")
    assert "timeout=60" in format_tool_display("get_task_result", dict(ids, wait=True, timeout=60))
    stream = StringIO()
    display = StreamDisplayManager(Console(file=stream, width=150))
    display.handle_event({"type": "subagent.start", "run_id": "foreground"})
    display.display_tool_result("task", json.dumps(dict(ids, background=True, status="queued", auto_notify=False)))
    display.display_tool_result("get_task_result", json.dumps(dict(ids, status="running", wait_timed_out=True)))
    display.display_tool_result("get_task_result", json.dumps(dict(ids, status="running", reports=["evidence"])))
    display.display_tool_result("send_input", json.dumps(dict(ids, delivery="resumed")))
    display.display_tool_result("task", json.dumps({"success": True, "tool_count": 2}))
    output = stream.getvalue()
    assert "Unknown error" not in output and output.count("task done") == 1
    for text in ("sa_1", "r_1", "queued", "auto-notify off", "running", "wait timed out", "evidence", "resumed"):
        assert text in output
