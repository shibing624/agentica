# -*- coding: utf-8 -*-
"""Tests for SDK v2 Phase 1A unified typed Events, Agent.subscribe(), and stream()/run()."""

from __future__ import annotations

import json
import gc
import threading
import weakref
from contextlib import aclosing
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List
import pytest

from agentica.agent.base import Agent
from agentica.model.base import Model
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.run import (
    ApprovalRequestedEvent,
    CompactionEndEvent,
    CompactionStartEvent,
    Event,
    GoalEvent,
    ReasoningDeltaEvent,
    RetryEvent,
    RunCancelledEvent,
    RunEventRecord,
    RunEventType,
    RunFailedEvent,
    RunFinishedEvent,
    RunStartedEvent,
    SteerInjectedEvent,
    SubagentEvent,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    event_from_dict,
    run,
    run_sync,
    stream,
    stream_sync,
)
from agentica.run.response import AgentCancelledError, RunEvent, RunResponse


# ---------------------------------------------------------------------------
# 1. Typed Event classes, .to_dict(), and event_from_dict()
# ---------------------------------------------------------------------------


def test_all_typed_events_to_dict_and_roundtrip():
    ts = 1700000000.5
    samples: List[Event] = [
        RunStartedEvent(run_id="r1", agent_id="a1", session_id="s1", timestamp=ts),
        TextDeltaEvent(delta="hello", run_id="r1", timestamp=ts),
        ReasoningDeltaEvent(delta="thinking", run_id="r1", timestamp=ts),
        ToolCallStartEvent(call_id="c1", name="add", args={"x": 1}, run_id="r1", timestamp=ts),
        ToolCallEndEvent(
            call_id="c1",
            name="add",
            args={"x": 1},
            result="2",
            is_error=False,
            elapsed_s=0.25,
            exit_code=0,
            display_meta={"diff": "+1"},
            run_id="r1",
            timestamp=ts,
        ),
        CompactionStartEvent(reason="token_limit", run_id="r1", timestamp=ts),
        CompactionEndEvent(
            summary="condensed 20 msgs",
            tokens_before=10000,
            tokens_after=2500,
            run_id="r1",
            timestamp=ts,
        ),
        ApprovalRequestedEvent(call_id="c2", tool_name="execute", args={"cmd": "ls"}, run_id="r1", timestamp=ts),
        SteerInjectedEvent(text="focus on tests", automated=True, source="subagent", run_id="r1", timestamp=ts),
        SubagentEvent(subagent_run_id="sr1", kind="start", payload={"task": "scan"}, run_id="r1", timestamp=ts),
        GoalEvent(kind="continuing", payload={"step": 2}, run_id="r1", timestamp=ts),
        RetryEvent(attempt=2, reason="rate_limit", fallback_model="backup-1", run_id="r1", timestamp=ts),
        RunFailedEvent(error="boom", run_id="r1", timestamp=ts),
        RunCancelledEvent(run_id="r1", timestamp=ts),
        RunFinishedEvent(result={"ok": True}, break_reason=None, run_id="r1", timestamp=ts),
    ]

    expected_types = [
        "run.started",
        "text.delta",
        "reasoning.delta",
        "tool.start",
        "tool.end",
        "compaction.start",
        "compaction.end",
        "approval.requested",
        "steer.injected",
        "subagent.event",
        "goal.event",
        "retry",
        "run.failed",
        "run.cancelled",
        "run.finished",
    ]
    assert [ev.type for ev in samples] == expected_types

    for ev in samples:
        d = ev.to_dict()
        assert d["type"] == ev.type
        assert d["run_id"] == "r1"
        assert d["timestamp"] == ts
        rebuilt = event_from_dict(d)
        assert rebuilt == ev


def test_event_from_dict_bridges_legacy_bus_payloads():
    # Legacy compaction
    c_start = event_from_dict({"type": "compact.start", "agent_name": "A"}, run_id="r1")
    assert isinstance(c_start, CompactionStartEvent)
    assert c_start.run_id == "r1"

    c_auto = event_from_dict({"type": "compact.auto", "before": 50, "after": 8}, run_id="r1")
    assert isinstance(c_auto, CompactionEndEvent)
    assert c_auto.tokens_before == 50
    assert c_auto.tokens_after == 8

    # Legacy fallback -> RetryEvent
    fb = event_from_dict(
        {"type": "fallback.recovered", "used_model": "gpt-4o-mini", "fallback_index": 2, "trigger": "503"},
        run_id="r1",
    )
    assert isinstance(fb, RetryEvent)
    assert fb.attempt == 2
    assert fb.reason == "503"
    assert fb.fallback_model == "gpt-4o-mini"

    fb_break = event_from_dict(
        {"type": "fallback.on_break", "used_model": "claude", "break_reason": "max_turns"},
        run_id="r1",
    )
    assert isinstance(fb_break, RetryEvent)
    assert fb_break.reason == "max_turns"
    assert fb_break.fallback_model == "claude"

    # Legacy steer.subagent -> SteerInjectedEvent
    st = event_from_dict({"type": "steer.subagent", "text": "done!", "timestamp": 123.0}, run_id="r1")
    assert isinstance(st, SteerInjectedEvent)
    assert st.text == "done!"
    assert st.automated is True
    assert st.source == "subagent"

    # Legacy subagent.* -> SubagentEvent
    sa = event_from_dict(
        {"type": "subagent.tool_started", "run_id": "child_1", "parent_run_id": "r1", "tool_name": "grep"},
    )
    assert isinstance(sa, SubagentEvent)
    assert sa.subagent_run_id == "child_1"
    assert sa.kind == "tool_started"
    assert sa.run_id == "r1"
    assert sa.payload["tool_name"] == "grep"

    # Legacy goal.* -> GoalEvent
    g = event_from_dict({"type": "goal.completed", "goal_id": "g1"}, run_id="r1")
    assert isinstance(g, GoalEvent)
    assert g.kind == "completed"
    assert g.payload["goal_id"] == "g1"

    # Telemetry-only / unknown -> None
    assert event_from_dict({"type": "context.usage", "context_tokens": 100}) is None
    assert event_from_dict({"type": "cache.cliff"}) is None
    assert event_from_dict({"type": "unknown.custom"}) is None
    assert event_from_dict({}) is None


def test_event_from_dict_hardening_against_none_and_malformed_numbers():
    retry_none = event_from_dict({"type": "retry", "attempt": None, "reason": None})
    assert isinstance(retry_none, RetryEvent)
    assert retry_none.attempt == 1
    assert retry_none.reason == ""

    retry_bad = event_from_dict({"type": "retry", "attempt": "bad", "reason": None})
    assert isinstance(retry_bad, RetryEvent)
    assert retry_bad.attempt == 1
    assert retry_bad.reason == ""

    tool_bad = event_from_dict({"type": "tool.end", "elapsed_s": "abc", "exit_code": "nope", "name": None})
    assert isinstance(tool_bad, ToolCallEndEvent)
    assert tool_bad.elapsed_s == 0.0
    assert tool_bad.exit_code is None
    assert tool_bad.name == ""

    text_none = event_from_dict({"type": "text.delta", "delta": None})
    assert isinstance(text_none, TextDeltaEvent)
    assert text_none.delta == ""

    reasoning_none = event_from_dict({"type": "reasoning.delta", "delta": None})
    assert isinstance(reasoning_none, ReasoningDeltaEvent)
    assert reasoning_none.delta == ""

    comp_bad = event_from_dict(
        {"type": "compaction.end", "summary": None, "tokens_before": "bad", "tokens_after": "bad"}
    )
    assert isinstance(comp_bad, CompactionEndEvent)
    assert comp_bad.summary == ""
    assert comp_bad.tokens_before is None
    assert comp_bad.tokens_after is None

    sub_none = event_from_dict({"type": "subagent.event", "subagent_run_id": None, "kind": None})
    assert isinstance(sub_none, SubagentEvent)
    assert sub_none.subagent_run_id == ""
    assert sub_none.kind == ""

    goal_none = event_from_dict({"type": "goal.event", "kind": None})
    assert isinstance(goal_none, GoalEvent)
    assert goal_none.kind == ""


def test_legacy_run_event_record_backward_compat():
    rec = RunEventRecord(
        run_id="r_legacy",
        event_type=RunEventType.run_started,
        agent_id="a_legacy",
        payload={"session_id": "s_legacy"},
    )
    d = rec.to_dict()
    assert d["type"] == "run.started"
    assert d["run_id"] == "r_legacy"
    assert d["agent_id"] == "a_legacy"
    assert d["session_id"] == "s_legacy"


# ---------------------------------------------------------------------------
# 2. Agent.subscribe() / unsubscribe() / channels / isolation / clone()
# ---------------------------------------------------------------------------


def _make_bare_agent() -> Agent:
    return Agent(model=None, enable_session_log=False)


def test_subscribe_unsubscribe_channels_and_validation():
    agent = _make_bare_agent()
    main_seen: List[Dict[str, Any]] = []
    sub_seen: List[Dict[str, Any]] = []
    all_seen: List[Dict[str, Any]] = []

    unsub_main = agent.subscribe(main_seen.append, channel="main")
    unsub_sub = agent.subscribe(sub_seen.append, channel="subagent")
    unsub_all = agent.subscribe(all_seen.append, channel="all")

    assert agent._has_bus_listeners(channel="main")
    assert agent._has_bus_listeners(channel="subagent")

    agent._emit_bus_event({"type": "compact.start"}, channel="main")
    agent._emit_bus_event({"type": "subagent.start", "background": True}, channel="subagent")

    assert [e["type"] for e in main_seen] == ["compact.start"]
    assert [e["type"] for e in sub_seen] == ["subagent.start"]
    assert [e["type"] for e in all_seen] == ["compact.start", "subagent.start"]

    # Unsubscribe is idempotent
    unsub_main()
    unsub_main()
    agent._emit_bus_event({"type": "compact.end"}, channel="main")
    assert [e["type"] for e in main_seen] == ["compact.start"]
    assert [e["type"] for e in all_seen] == ["compact.start", "subagent.start", "compact.end"]

    # Explicit unsubscribe across all channels
    agent.unsubscribe(all_seen.append)
    unsub_sub()
    assert not agent._has_bus_listeners(channel="main")
    assert not agent._has_bus_listeners(channel="subagent")

    with pytest.raises(ValueError):
        agent.subscribe(main_seen.append, channel="invalid")
    with pytest.raises(ValueError):
        agent.unsubscribe(main_seen.append, channel="invalid")
    with pytest.raises(TypeError):
        agent.subscribe("not-callable")  # type: ignore[arg-type]


def test_subscribe_unsub_closure_does_not_pin_agent():
    agent = _make_bare_agent()
    agent_ref = weakref.ref(agent)
    seen: List[Any] = []
    unsub = agent.subscribe(seen.append, channel="all")

    del agent
    gc.collect()
    assert agent_ref() is None
    # Calling unsub after the agent has been collected is a safe no-op.
    unsub()


def test_subscriber_exception_isolation_and_legacy_coexistence():
    agent = _make_bare_agent()
    received: List[str] = []
    legacy_received: List[str] = []

    def boom(_event: Any) -> None:
        raise RuntimeError("subscriber crashed")

    agent.subscribe(boom, channel="main")
    agent.subscribe(lambda e: received.append(e["type"]), channel="main")
    agent._event_callback = lambda e: legacy_received.append(e["type"])

    agent._emit_bus_event({"type": "compact.start"}, channel="main")
    assert received == ["compact.start"]
    assert legacy_received == ["compact.start"]


def test_clone_resets_subscribers_cleanly():
    agent = _make_bare_agent()
    seen: List[Any] = []
    agent.subscribe(seen.append, channel="all")
    assert agent._has_bus_listeners(channel="all")

    cloned = agent.clone()
    assert not cloned._has_bus_listeners(channel="main")
    assert not cloned._has_bus_listeners(channel="subagent")
    cloned._emit_bus_event({"type": "compact.start"}, channel="main")
    assert seen == []


# ---------------------------------------------------------------------------
# 3. Typed stream() / run() / stream_sync() / run_sync() with a mock Model
# ---------------------------------------------------------------------------


class _MockToolStreamModel(Model):
    """Deterministic streaming model that calls a tool on turn 1, then replies on turn 2."""

    id: str = "mock-stream-model"
    name: str = "MockStreamModel"
    provider: str = "mock"

    def __init__(self, *, fail_with: Exception | None = None, emit_bus_hook=None, **kwargs):
        super().__init__(**kwargs)
        self._fail_with = fail_with
        self._emit_bus_hook = emit_bus_hook
        self._turn = 0

    @property
    def request_kwargs(self) -> Dict[str, Any]:
        return {}

    async def invoke(self, *args, **kwargs):
        raise NotImplementedError

    async def invoke_stream(self, *args, **kwargs):
        raise NotImplementedError

    async def response(self, messages: List[Message]) -> ModelResponse:
        if self._fail_with is not None:
            raise self._fail_with
        messages.append(Message(role="assistant", content="sync reply"))
        return ModelResponse(content="sync reply", finish_reason="stop")

    async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
        if self._fail_with is not None:
            raise self._fail_with
        self._turn += 1
        if self._emit_bus_hook is not None and self._turn == 1:
            self._emit_bus_hook()

        if self._turn == 1 and "add" in (self.functions or {}):
            calls = [
                {
                    "id": "call_add_1",
                    "type": "function",
                    "function": {"name": "add", "arguments": json.dumps({"a": 2, "b": 3})},
                }
            ]
            messages.append(Message(role="assistant", content=None, tool_calls=calls))
            yield ModelResponse(reasoning_content="Let me add 2 and 3.")
            yield ModelResponse(finish_reason="tool_calls")
            return

        messages.append(Message(role="assistant", content="The sum is 5."))
        yield ModelResponse(content="The sum ")
        yield ModelResponse(content="is 5.")
        yield ModelResponse(finish_reason="stop")


@pytest.mark.asyncio
async def test_stream_yields_typed_events_for_tool_and_text_and_bus():
    def add(a: int, b: int) -> str:
        """Add two integers."""
        return str(a + b)

    agent_holder: Dict[str, Agent] = {}

    def emit_mid_run_bus_events() -> None:
        ag = agent_holder["agent"]
        ag._emit_bus_event({"type": "compact.start", "reason": "threshold"}, channel="main")
        ag._emit_bus_event({"type": "compact.auto", "before": 20, "after": 5}, channel="main")
        ag._emit_bus_event(
            {"type": "fallback.recovered", "used_model": "backup", "fallback_index": 1, "trigger": "429"},
            channel="main",
        )

    model = _MockToolStreamModel(emit_bus_hook=emit_mid_run_bus_events)
    agent = Agent(model=model, tools=[add], enable_session_log=False)
    agent_holder["agent"] = agent

    events: List[Event] = []
    async for ev in stream(agent, "What is 2 + 3?"):
        events.append(ev)

    # Subscriber must be cleaned up after stream ends
    assert not agent._has_bus_listeners(channel="all")

    types = [ev.type for ev in events]
    assert types[0] == "run.started"
    assert types[-1] == "run.finished"
    assert types.count("run.started") == 1
    assert types.count("run.finished") == 1

    assert "compaction.start" in types
    assert "compaction.end" in types
    assert "retry" in types
    assert "reasoning.delta" in types
    assert "tool.start" in types
    assert "tool.end" in types
    assert "text.delta" in types

    tool_starts = [ev for ev in events if isinstance(ev, ToolCallStartEvent)]
    tool_ends = [ev for ev in events if isinstance(ev, ToolCallEndEvent)]
    assert len(tool_starts) == 1
    assert tool_starts[0].name == "add"
    assert tool_starts[0].call_id == "call_add_1"
    assert tool_starts[0].args == {"a": 2, "b": 3}

    assert len(tool_ends) == 1
    assert tool_ends[0].name == "add"
    assert tool_ends[0].call_id == "call_add_1"
    assert tool_ends[0].result == "5"
    assert tool_ends[0].is_error is False

    text = "".join(ev.delta for ev in events if isinstance(ev, TextDeltaEvent))
    assert text == "The sum is 5."

    reasoning = "".join(ev.delta for ev in events if isinstance(ev, ReasoningDeltaEvent))
    assert reasoning == "Let me add 2 and 3."

    finished = events[-1]
    assert isinstance(finished, RunFinishedEvent)
    assert finished.break_reason is None
    assert finished.result is not None


@pytest.mark.asyncio
async def test_stream_emits_run_failed_on_error_and_unsubscribes():
    model = _MockToolStreamModel(fail_with=RuntimeError("provider down"))
    agent = Agent(model=model, enable_session_log=False)

    events = [ev async for ev in stream(agent, "hello")]
    assert not agent._has_bus_listeners(channel="all")
    assert isinstance(events[-1], RunFailedEvent)
    assert "provider down" in events[-1].error


@pytest.mark.asyncio
async def test_stream_emits_run_cancelled_on_cancel_and_unsubscribes():
    class _CancellingAgent:
        run_id = "r_cancel"
        agent_id = "a_cancel"
        session_id = "s_cancel"

        def __init__(self):
            self.subs = []

        def subscribe(self, handler, *, channel="main"):
            self.subs.append(handler)

            def _unsub():
                if handler in self.subs:
                    self.subs.remove(handler)

            return _unsub

        async def run_stream(self, *args, **kwargs):
            yield RunResponse(event=RunEvent.run_started.value, run_id=self.run_id)
            raise AgentCancelledError("cancelled by user")

    agent = _CancellingAgent()
    events = [ev async for ev in stream(agent, "stop me")]
    assert agent.subs == []
    assert [ev.type for ev in events] == ["run.started", "run.cancelled"]
    assert isinstance(events[-1], RunCancelledEvent)


@pytest.mark.asyncio
async def test_stream_unsubscribes_on_early_break():
    model = _MockToolStreamModel()
    agent = Agent(model=model, enable_session_log=False)

    seen = []
    async with aclosing(stream(agent, "hello")) as gen:
        async for ev in gen:
            seen.append(ev)
            break

    assert len(seen) == 1
    assert not agent._has_bus_listeners(channel="all")


@pytest.mark.asyncio
async def test_stream_delivers_cross_thread_bus_event_before_sentinel_with_zero_delay():
    for iteration in range(20):
        agent_holder: Dict[str, Agent] = {}

        class _CrossThreadModel(_MockToolStreamModel):
            async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
                messages.append(Message(role="assistant", content="done"))
                yield ModelResponse(content="done")
                yield ModelResponse(finish_reason="stop")
                # Emit from a background thread right before the generator returns (0 delay).
                t = threading.Thread(
                    target=lambda: agent_holder["agent"]._emit_bus_event(
                        {
                            "type": "subagent.message",
                            "run_id": f"child_{iteration}",
                            "message": f"bg-{iteration}",
                            "background": True,
                        },
                        channel="subagent",
                    )
                )
                t.start()
                t.join()

        agent = Agent(model=_CrossThreadModel(), enable_session_log=False)
        agent_holder["agent"] = agent

        events = [ev async for ev in stream(agent, "go")]
        sub_events = [ev for ev in events if isinstance(ev, SubagentEvent)]
        assert len(sub_events) == 1, f"missed cross-thread event on iteration {iteration}: {events}"
        assert sub_events[0].subagent_run_id == f"child_{iteration}"
        assert isinstance(events[-1], RunFinishedEvent)


def test_run_package_stream_not_shadowed_by_submodule():
    import importlib
    import agentica
    from agentica import Agent, run as top_level_run

    run_pkg = importlib.import_module("agentica.run")
    streaming_mod = importlib.import_module("agentica.run.streaming")

    assert run_pkg.stream is stream
    assert run_pkg.stream is streaming_mod.stream
    assert callable(run_pkg.stream)
    # Top-level `agentica.run` stays the callable coroutine function even after
    # importing `Agent` and `agentica.run.*`.
    assert top_level_run is streaming_mod.run
    assert agentica.run is streaming_mod.run
    assert callable(agentica.run)


@pytest.mark.asyncio
async def test_run_and_sync_wrappers():
    model = _MockToolStreamModel()
    agent = Agent(model=model, enable_session_log=False)
    resp = await run(agent, "hi")
    assert resp.content == "sync reply"

    resp_sync = run_sync(Agent(model=_MockToolStreamModel(), enable_session_log=False), "hi")
    assert resp_sync.content == "sync reply"

    sync_events = list(stream_sync(Agent(model=_MockToolStreamModel(), enable_session_log=False), "hi"))
    assert sync_events[0].type == "run.started"
    assert sync_events[-1].type == "run.finished"
    assert "".join(e.delta for e in sync_events if isinstance(e, TextDeltaEvent)) == "The sum is 5."


# ---------------------------------------------------------------------------
# 4. Product consumers migrated off raw _event_callback / _subagent_event_callback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "agentica/cli/interactive/stream_loop.py",
        "agentica/cli/interactive/app.py",
        "gateway/src/agentica_gateway/services/agent_service/execution.py",
        "gateway/src/agentica_gateway/services/agent_service/subagents.py",
    ],
)
def test_cli_and_gateway_do_not_assign_raw_event_callbacks(rel_path: str):
    root = Path(__file__).resolve().parents[2]
    src = (root / rel_path).read_text(encoding="utf-8")
    assert "._event_callback =" not in src
    assert "._subagent_event_callback =" not in src
