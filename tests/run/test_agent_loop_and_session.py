# -*- coding: utf-8 -*-
"""Tests for agent_loop(), iter_run(), Session / SessionStore, and RunOptions (SDK v2 Phase 2B)."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List

import pytest

from agentica.agent import Agent
from agentica.model.base import Model
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.model.usage import RequestUsage
from agentica.run import (
    Event,
    ReasoningDeltaEvent,
    RunConfig,
    RunFinishedEvent,
    RunMetadata,
    RunOptions,
    RunResponse,
    RunResult,
    RunStartedEvent,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    TurnStep,
    agent_loop,
    get_current_run_state,
    iter_run,
    run,
)
from agentica.run.context import RunSource
from agentica.run.response import RunBreakReason
from agentica.sessions import InMemorySessionStore, JsonlSessionStore, Session, SessionStore


class _MultiTurnMockModel(Model):
    """Deterministic model for testing multi-turn tool loops, transform_messages,
    max_turns, and iter_run() stepping."""

    id: str = "gpt-4o-mini"
    name: str = "MultiTurnMockModel"
    provider: str = "mock"

    def __init__(
        self,
        *,
        tool_turns: int = 1,
        tool_name: str = "multiply",
        recorded_requests: List[List[Message]] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._tool_turns = tool_turns
        self._tool_name = tool_name
        self._turn = 0
        self._recorded_requests = recorded_requests if recorded_requests is not None else []

    @property
    def request_kwargs(self) -> Dict[str, Any]:
        return {}

    async def invoke(self, *args, **kwargs):
        raise NotImplementedError

    async def invoke_stream(self, *args, **kwargs):
        raise NotImplementedError

    def _snapshot(self, messages: List[Message]) -> None:
        self._recorded_requests.append([m.model_copy(deep=True) for m in messages])

    def _record_usage(self) -> None:
        self.usage.add(RequestUsage(input_tokens=50, output_tokens=10))
        if self._cost_tracker is not None:
            self._cost_tracker.record(model_id=self.id, input_tokens=50, output_tokens=10)

    async def response(self, messages: List[Message]) -> ModelResponse:
        self._turn += 1
        self._snapshot(messages)
        self._record_usage()

        if self._turn <= self._tool_turns and self._tool_name in (self.functions or {}):
            calls = [
                {
                    "id": f"call_{self._turn}",
                    "type": "function",
                    "function": {
                        "name": self._tool_name,
                        "arguments": json.dumps({"a": 6, "b": 7}),
                    },
                }
            ]
            messages.append(Message(role="assistant", content=None, tool_calls=calls))
            return ModelResponse(content=None, finish_reason="tool_calls")

        tool_results = [str(m.content) for m in messages if m.role == "tool"]
        user_texts = [m.content for m in messages if m.role == "user" and isinstance(m.content, str)]
        reply = f"final:users={len(user_texts)}|last_user={user_texts[-1] if user_texts else ''}|tools={','.join(tool_results)}"
        messages.append(Message(role="assistant", content=reply))
        return ModelResponse(content=reply, reasoning_content="done thinking", finish_reason="stop")

    async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
        self._turn += 1
        self._snapshot(messages)
        self._record_usage()

        if self._turn <= self._tool_turns and self._tool_name in (self.functions or {}):
            calls = [
                {
                    "id": f"call_{self._turn}",
                    "type": "function",
                    "function": {
                        "name": self._tool_name,
                        "arguments": json.dumps({"a": 6, "b": 7}),
                    },
                }
            ]
            messages.append(Message(role="assistant", content=None, tool_calls=calls))
            yield ModelResponse(reasoning_content=f"calling tool turn {self._turn}")
            yield ModelResponse(finish_reason="tool_calls")
            return

        tool_results = [str(m.content) for m in messages if m.role == "tool"]
        reply = f"answer={','.join(tool_results) or 'none'}"
        messages.append(Message(role="assistant", content=reply))
        yield ModelResponse(reasoning_content="summarizing")
        yield ModelResponse(content="answer=")
        yield ModelResponse(content=",".join(tool_results) or "none")
        yield ModelResponse(finish_reason="stop")


# ---------------------------------------------------------------------------
# 1. agent_loop()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_loop_multi_turn_tools_deps_and_non_mutation():
    def multiply(a: int, b: int) -> str:
        """Multiply two numbers and include deps suffix."""
        state = get_current_run_state()
        assert state is not None
        suffix = state.deps["unit"] if state.deps else ""
        return f"{a * b}{suffix}"

    recorded: List[List[Message]] = []
    caller_model = _MultiTurnMockModel(tool_turns=1, recorded_requests=recorded)
    caller_messages = [Message(role="user", content="Compute 6 * 7")]
    original_msg_snapshot = caller_messages[0].model_copy(deep=True)

    events: List[Event] = [
        ev
        async for ev in agent_loop(
            model=caller_model,
            messages=caller_messages,
            tools=[multiply],
            system="You are a calculator.",
            deps={"unit": "pts"},
        )
    ]

    # Event lifecycle checks
    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[-1], RunFinishedEvent)
    assert any(isinstance(e, ReasoningDeltaEvent) for e in events)
    tool_starts = [e for e in events if isinstance(e, ToolCallStartEvent)]
    tool_ends = [e for e in events if isinstance(e, ToolCallEndEvent)]
    assert len(tool_starts) == 1
    assert tool_starts[0].name == "multiply"
    assert tool_starts[0].args == {"a": 6, "b": 7}
    assert len(tool_ends) == 1
    assert tool_ends[0].result == "42pts"
    assert tool_ends[0].is_error is False

    text = "".join(e.delta for e in events if isinstance(e, TextDeltaEvent))
    assert text == "answer=42pts"

    finished = events[-1]
    assert isinstance(finished, RunFinishedEvent)
    assert isinstance(finished.result, RunResult)
    assert finished.result.content == "answer=42pts"
    assert finished.result.break_reason is None
    assert finished.result.cost_tracker is not None
    assert finished.result.cost_tracker.turns == 2

    # System prompt was prepended on LLM requests
    assert recorded[0][0].role == "system"
    assert recorded[0][0].content == "You are a calculator."

    # Non-mutation guarantees: caller's messages list and Model instance are untouched
    assert len(caller_messages) == 1
    assert caller_messages[0].content == original_msg_snapshot.content
    assert caller_model.tools is None
    assert caller_model.functions is None
    assert caller_model.usage.total_tokens == 0
    assert caller_model._cost_tracker is None
    assert get_current_run_state() is None


@pytest.mark.asyncio
async def test_agent_loop_transform_messages_sync_and_async():
    def multiply(a: int, b: int) -> str:
        return str(a * b)

    # Sync transform_messages
    sync_calls = 0
    recorded_sync: List[List[Message]] = []

    def sync_transform(msgs: List[Message]) -> List[Message]:
        nonlocal sync_calls
        sync_calls += 1
        return [
            Message(role="system", content=f"sync-transform-call-{sync_calls}"),
            *[m for m in msgs if m.role != "system"],
        ]

    events_sync = [
        ev
        async for ev in agent_loop(
            model=_MultiTurnMockModel(tool_turns=1, recorded_requests=recorded_sync),
            messages=[Message(role="user", content="go")],
            tools=[multiply],
            transform_messages=sync_transform,
        )
    ]
    assert sync_calls == 2
    assert recorded_sync[0][0].content == "sync-transform-call-1"
    assert recorded_sync[1][0].content == "sync-transform-call-2"
    assert isinstance(events_sync[-1], RunFinishedEvent)

    # Async transform_messages
    async_calls = 0
    recorded_async: List[List[Message]] = []

    async def async_transform(msgs: List[Message]) -> List[Message]:
        nonlocal async_calls
        async_calls += 1
        return [
            Message(role="system", content=f"async-transform-call-{async_calls}"),
            *[m for m in msgs if m.role != "system"],
        ]

    events_async = [
        ev
        async for ev in agent_loop(
            model=_MultiTurnMockModel(tool_turns=1, recorded_requests=recorded_async),
            messages=[Message(role="user", content="go")],
            tools=[multiply],
            transform_messages=async_transform,
        )
    ]
    assert async_calls == 2
    assert recorded_async[0][0].content == "async-transform-call-1"
    assert recorded_async[1][0].content == "async-transform-call-2"
    assert isinstance(events_async[-1], RunFinishedEvent)


@pytest.mark.asyncio
async def test_agent_loop_max_turns_enforcement():
    def multiply(a: int, b: int) -> str:
        return str(a * b)

    recorded: List[List[Message]] = []
    # Model tries to call tools for 10 turns, but max_turns=2 stops it cleanly
    events = [
        ev
        async for ev in agent_loop(
            model=_MultiTurnMockModel(tool_turns=10, recorded_requests=recorded),
            messages=[Message(role="user", content="loop forever")],
            tools=[multiply],
            max_turns=2,
        )
    ]
    assert len(recorded) == 2
    finished = events[-1]
    assert isinstance(finished, RunFinishedEvent)
    assert finished.break_reason == RunBreakReason.MAX_TURNS.value
    assert finished.result is not None
    assert finished.result.break_reason == RunBreakReason.MAX_TURNS.value
    assert finished.result.is_complete is False


# ---------------------------------------------------------------------------
# 2. iter_run()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_iter_run_step_by_step_and_message_injection_and_session():
    def multiply(a: int, b: int) -> str:
        state = get_current_run_state()
        tag = state.deps["tag"] if state and state.deps else "none"
        return f"{a * b}:{tag}"

    recorded: List[List[Message]] = []
    agent = Agent(
        model=_MultiTurnMockModel(tool_turns=1, recorded_requests=recorded),
        tools=[multiply],
        enable_session_log=False,
    )
    session = Session(session_id="iter-sess")

    steps_seen: List[TurnStep] = []
    async with iter_run(agent, "Start calculation", session=session, deps={"tag": "iter"}) as steps:
        async for step in steps:
            steps_seen.append(step)
            if step.step_index == 1:
                assert step.is_final is False
                assert len(step.tool_calls) == 1
                assert step.tool_calls[0].tool_name == "multiply"
                assert step.tool_calls[0].content == "42:iter"
                # Inject steering message before turn 2
                step.inject_message("Keep answer short")

    assert len(steps_seen) == 2
    assert steps_seen[1].is_final is True
    assert steps_seen[1].result is not None
    assert "last_user=Keep answer short" in str(steps_seen[1].result.content)
    assert "42:iter" in str(steps_seen[1].result.content)

    # Turn 2's LLM request must contain the injected user message
    turn2_users = [m.content for m in recorded[1] if m.role == "user"]
    assert "Keep answer short" in turn2_users

    # Session persisted the turn, while agent.working_memory remained clean
    stored = await session.load()
    assert len(stored) >= 2
    assert len(agent.working_memory.messages) == 0


@pytest.mark.asyncio
async def test_iter_run_early_cancel_stops_before_next_turn():
    def multiply(a: int, b: int) -> str:
        return str(a * b)

    recorded: List[List[Message]] = []
    agent = Agent(
        model=_MultiTurnMockModel(tool_turns=5, recorded_requests=recorded),
        tools=[multiply],
        enable_session_log=False,
    )

    steps_seen: List[TurnStep] = []
    async with iter_run(agent, "Stop after first step") as steps:
        async for step in steps:
            steps_seen.append(step)
            step.cancel()

    assert len(steps_seen) == 1
    assert len(recorded) == 1, "Turn 2 must never execute after step.cancel()"


# ---------------------------------------------------------------------------
# 3. Session & SessionStore (InMemory + JsonlSessionStore round-trip)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_in_memory_session_store_lifecycle():
    store = InMemorySessionStore()
    assert isinstance(store, SessionStore)

    s = Session(session_id="mem-1", store=store)
    assert s.log is None
    assert await s.load() == []

    await s.append([
        Message(role="user", content="hello"),
        Message(role="assistant", content="world"),
    ])
    assert len(s.messages) == 2

    reloaded = await s.load()
    assert [(m.role, m.content) for m in reloaded] == [("user", "hello"), ("assistant", "world")]

    await s.clear()
    assert s.messages == []
    assert await s.load() == []


@pytest.mark.asyncio
async def test_jsonl_session_store_round_trip_and_multi_turn_agent(tmp_path):
    store = JsonlSessionStore(base_dir=str(tmp_path))
    assert isinstance(store, SessionStore)
    # Explicit opt-in: constructing the store creates no files until used
    assert list(tmp_path.iterdir()) == []

    s1 = Session(session_id="disk-roundtrip", store=store)
    assert s1.log is not None

    recorded: List[List[Message]] = []
    agent = Agent(
        model=_MultiTurnMockModel(tool_turns=0, recorded_requests=recorded),
        enable_session_log=False,
    )

    res1 = await run(agent, "First disk message", session=s1)
    assert res1.session_id == "disk-roundtrip"
    assert s1.log.path.exists()

    # Construct a brand new Session + JsonlSessionStore pointing at the same base_dir
    store2 = JsonlSessionStore(base_dir=str(tmp_path))
    s2 = Session(session_id="disk-roundtrip", store=store2)
    loaded = await s2.load()
    assert len(loaded) == 2
    assert loaded[0].role == "user"
    assert loaded[0].content == "First disk message"
    assert loaded[1].role == "assistant"
    assert loaded[1].content == res1.content

    # Run turn 2 on the reloaded session and verify turn 1 was replayed to the model
    res2 = await run(agent, "Second disk message", session=s2)
    assert "users=2" in str(res2.content)
    assert "last_user=Second disk message" in str(res2.content)

    # Clear removes persisted file
    await s2.clear()
    assert not s1.log.path.exists()
    assert await s2.load() == []


# ---------------------------------------------------------------------------
# 4. RunOptions, RunMetadata, RunResult
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_options_metadata_and_result_alias():
    assert RunResult is RunResponse

    logged_flag: List[bool] = []
    meta = RunMetadata(
        source=RunSource.gateway,
        channel="wechat",
        automated_input=True,
        input_meta={"job_id": "cron-7"},
        ticket_id="tk-999",
        on_user_logged=lambda: logged_flag.append(True),
    )
    opts = RunOptions(
        max_turns=3,
        max_cost_usd=0.25,
        timeout=15.0,
        first_token_timeout=5.0,
        idle_timeout=4.0,
        tool_choice="auto",
        enabled_tools=["read_file"],
        fallback_models=["openai:gpt-4o-mini"],
        metadata=meta,
    )

    cfg = opts.to_run_config()
    assert isinstance(cfg, RunConfig)
    assert cfg.max_turns == 3
    assert cfg.max_cost_usd == 0.25
    assert cfg.run_timeout == 15.0
    assert cfg.first_token_timeout == 5.0
    assert cfg.idle_timeout == 4.0
    assert cfg.tool_choice == "auto"
    assert cfg.enabled_tools == ["read_file"]
    assert len(cfg.fallback_models) == 1
    assert cfg.fallback_models[0].id == "gpt-4o-mini"
    assert cfg.source == RunSource.gateway
    assert cfg.channel == "wechat"
    assert cfg.automated_input is True
    assert cfg.input_meta == {"job_id": "cron-7"}
    assert cfg.ticket_id == "tk-999"
    assert cfg.on_user_logged is not None
    cfg.on_user_logged()
    assert logged_flag == [True]

    # Passing both options and config must fail loudly
    agent = Agent(model=_MultiTurnMockModel(tool_turns=0), enable_session_log=False)
    with pytest.raises(ValueError, match="not both"):
        await run(agent, "hi", options=opts, config=cfg)

    # Passing options=max_turns=1 actually enforces the limit during run()
    def multiply(a: int, b: int) -> str:
        return str(a * b)

    loop_agent = Agent(
        model=_MultiTurnMockModel(tool_turns=5),
        tools=[multiply],
        enable_session_log=False,
    )
    res = await run(loop_agent, "limit me", options=RunOptions(max_turns=1))
    assert res.break_reason == RunBreakReason.MAX_TURNS.value


# ---------------------------------------------------------------------------
# 5. Review regressions: I1, I2, I3, I5, M1, M5
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_loop_propagates_external_timeout_cancellation():
    """I1: external asyncio.timeout/CancelledError must propagate instead of becoming RunCancelledEvent."""
    import asyncio

    class _SlowStreamModel(Model):
        def __init__(self, **kwargs):
            kwargs.setdefault("id", "gpt-4o-mini")
            super().__init__(**kwargs)

        @property
        def request_kwargs(self) -> Dict[str, Any]:
            return {}

        async def invoke(self, *args, **kwargs):
            raise NotImplementedError

        async def invoke_stream(self, *args, **kwargs):
            raise NotImplementedError

        async def response(self, messages: List[Message]) -> ModelResponse:
            await asyncio.sleep(2.0)
            return ModelResponse(content="too late")

        async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
            await asyncio.sleep(2.0)
            yield ModelResponse(content="too late")

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            async for _ev in agent_loop(_SlowStreamModel(), [Message(role="user", content="slow")]):
                pass

    assert get_current_run_state() is None


@pytest.mark.asyncio
async def test_jsonl_session_store_chains_past_event_rows_and_preserves_none_content(tmp_path):
    """I2 + M5: reopened JsonlSessionStore must chain parent_uuid onto last conversational row
    (never out-of-band event/goal rows) and preserve assistant content=None with tool_calls."""
    store1 = JsonlSessionStore(base_dir=str(tmp_path))
    sid = "chain-past-event"

    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "ping", "arguments": "{}"},
        }
    ]
    await store1.append(
        sid,
        [
            Message(role="user", content="turn 1"),
            Message(role="assistant", content=None, tool_calls=tool_calls),
            Message(role="tool", content="pong", tool_call_id="call_1", tool_name="ping"),
            Message(role="assistant", content="done 1"),
        ],
    )
    # Write an out-of-band event row at the tail of the JSONL file
    event_uuid = store1.get_log(sid).append_event("session_meta", model="gpt-4o-mini")

    # Reopen with a brand-new JsonlSessionStore and append turn 2
    store2 = JsonlSessionStore(base_dir=str(tmp_path))
    await store2.append(sid, [Message(role="user", content="turn 2")])

    log_path = store2.get_log(sid).path
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assistant_done_row = next(r for r in rows if r.get("type") == "assistant" and r.get("content") == "done 1")
    turn2_row = next(r for r in rows if r.get("type") == "user" and r.get("content") == "turn 2")

    assert turn2_row["parent_uuid"] == assistant_done_row["uuid"]
    assert turn2_row["parent_uuid"] != event_uuid

    # M5: round-trip preserves content=None on assistant tool_calls message
    reloaded = await store2.load(sid)
    assistant_tc_msg = next(m for m in reloaded if m.role == "assistant" and m.tool_calls)
    assert assistant_tc_msg.content is None


@pytest.mark.asyncio
async def test_agent_loop_does_not_mutate_caller_owned_function_or_tool():
    """I3: agent_loop() must clone caller-owned Function and Tool so _agent is not cleared."""
    from agentica.tools.base import Function, Tool

    class _SentinelAgent:
        pass

    sentinel_agent = _SentinelAgent()

    def multiply(a: int, b: int) -> str:
        return str(a * b)

    fn = Function.from_callable(multiply)
    fn._agent = sentinel_agent

    toolkit = Tool(name="math_kit")
    toolkit.register(multiply)
    toolkit.functions["multiply"]._agent = sentinel_agent

    events_fn = [
        ev
        async for ev in agent_loop(
            model=_MultiTurnMockModel(tool_turns=1),
            messages=[Message(role="user", content="6*7")],
            tools=[fn],
        )
    ]
    assert isinstance(events_fn[-1], RunFinishedEvent)
    assert fn._agent is sentinel_agent

    events_kit = [
        ev
        async for ev in agent_loop(
            model=_MultiTurnMockModel(tool_turns=1),
            messages=[Message(role="user", content="6*7")],
            tools=[toolkit],
        )
    ]
    assert isinstance(events_kit[-1], RunFinishedEvent)
    assert toolkit.functions["multiply"]._agent is sentinel_agent


@pytest.mark.asyncio
async def test_iter_run_fails_loud_on_unsupported_options_and_m1_default():
    """I5 + M1: iter_run() fails loudly on unsupported RunOptions/RunConfig fields;
    RunOptions(output_type=...) leaves use_structured_outputs=None."""
    from pydantic import BaseModel
    from agentica.agent.hooks import RunHooks

    class _Answer(BaseModel):
        value: int

    # M1: output_type alone must not force use_structured_outputs=True
    cfg = RunOptions(output_type=_Answer).to_run_config()
    assert cfg.response_model is _Answer
    assert cfg.use_structured_outputs is None

    agent = Agent(model=_MultiTurnMockModel(tool_turns=0), enable_session_log=False)

    # I5: unsupported fields raise ValueError clearly
    with pytest.raises(ValueError, match="timeout"):
        async with iter_run(agent, "hi", options=RunOptions(timeout=5.0)):
            pass

    with pytest.raises(ValueError, match="fallback_models"):
        async with iter_run(agent, "hi", options=RunOptions(fallback_models=["openai:gpt-4o-mini"])):
            pass

    with pytest.raises(ValueError, match="hooks"):
        async with iter_run(agent, "hi", config=RunConfig(hooks=RunHooks())):
            pass
