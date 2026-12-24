# -*- coding: utf-8 -*-
"""Concurrency isolation & RunState tests for shared Agent instances (SDK v2 Phase 2B)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Dict, List, Optional

import pytest

from agentica.agent import Agent
from agentica.model.base import Model
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.model.usage import RequestUsage
from agentica.run import (
    Event,
    RunFinishedEvent,
    RunState,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    get_current_run_state,
    run,
    stream,
)
from agentica.run.response import AgentCancelledError
from agentica.sessions import InMemorySessionStore, Session


class _ConcurrentEchoModel(Model):
    """Async mock model that sleeps with message-dependent latency, optionally calls a tool,
    records distinct token usage per call into its attached CostTracker, and echoes the
    exact user message so any cross-talk is immediately caught."""

    id: str = "gpt-4o-mini"
    name: str = "ConcurrentEchoModel"
    provider: str = "mock"

    def __init__(self, *, use_tool: bool = False, delay_scale: float = 0.01, **kwargs):
        kwargs.setdefault("id", "gpt-4o-mini")
        kwargs.setdefault("name", "ConcurrentEchoModel")
        kwargs.setdefault("provider", "mock")
        super().__init__(**kwargs)
        self._use_tool = use_tool
        self._delay_scale = delay_scale

    @property
    def request_kwargs(self) -> Dict[str, Any]:
        return {}

    async def invoke(self, *args, **kwargs):
        raise NotImplementedError

    async def invoke_stream(self, *args, **kwargs):
        raise NotImplementedError

    @staticmethod
    def _last_user_text(messages: List[Message]) -> str:
        for m in reversed(messages):
            if m.role == "user" and isinstance(m.content, str):
                return m.content
        return ""

    @staticmethod
    def _last_tool_result(messages: List[Message]) -> Optional[str]:
        if messages and messages[-1].role == "tool":
            return str(messages[-1].content)
        return None

    def _record_usage(self, token_seed: int) -> None:
        in_toks = 100 + token_seed * 10
        out_toks = 20 + token_seed * 2
        self.usage.add(RequestUsage(input_tokens=in_toks, output_tokens=out_toks))
        if self._cost_tracker is not None:
            self._cost_tracker.record(
                model_id=self.id,
                input_tokens=in_toks,
                output_tokens=out_toks,
            )

    async def response(self, messages: List[Message]) -> ModelResponse:
        user_text = self._last_user_text(messages)
        # Extract integer index if present (e.g. "msg-7") so delays scramble completion order
        seed = 0
        if "-" in user_text:
            tail = user_text.rsplit("-", 1)[-1]
            if tail.isdigit():
                seed = int(tail)

        # Invert delay so higher indices finish earlier, forcing heavy interleaving
        await asyncio.sleep(((10 - (seed % 10)) * self._delay_scale))

        tool_out = self._last_tool_result(messages)
        if self._use_tool and tool_out is None and self.functions:
            fn_name = next(iter(self.functions.keys()))
            self._record_usage(seed)
            calls = [
                {
                    "id": f"call_{seed}",
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": json.dumps({"tag": user_text}),
                    },
                }
            ]
            messages.append(Message(role="assistant", content=None, tool_calls=calls))
            return ModelResponse(content=None, finish_reason="tool_calls")

        self._record_usage(seed)
        history_users = [
            m.content for m in messages if m.role == "user" and isinstance(m.content, str)
        ]
        reply = f"reply:{user_text}"
        if tool_out is not None:
            reply += f"|tool={tool_out}"
        if len(history_users) > 1:
            reply += f"|history={','.join(history_users)}"
        messages.append(Message(role="assistant", content=reply))
        return ModelResponse(content=reply, finish_reason="stop")

    async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
        user_text = self._last_user_text(messages)
        seed = 0
        if "-" in user_text:
            tail = user_text.rsplit("-", 1)[-1]
            if tail.isdigit():
                seed = int(tail)

        await asyncio.sleep(((10 - (seed % 10)) * self._delay_scale))

        tool_out = self._last_tool_result(messages)
        if self._use_tool and tool_out is None and self.functions:
            fn_name = next(iter(self.functions.keys()))
            self._record_usage(seed)
            calls = [
                {
                    "id": f"call_{seed}",
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": json.dumps({"tag": user_text}),
                    },
                }
            ]
            messages.append(Message(role="assistant", content=None, tool_calls=calls))
            yield ModelResponse(finish_reason="tool_calls")
            return

        self._record_usage(seed)
        reply = f"reply:{user_text}"
        if tool_out is not None:
            reply += f"|tool={tool_out}"
        messages.append(Message(role="assistant", content=reply))
        mid = len(reply) // 2
        yield ModelResponse(content=reply[:mid])
        await asyncio.sleep(0.002)
        yield ModelResponse(content=reply[mid:])
        yield ModelResponse(finish_reason="stop")


@pytest.mark.asyncio
async def test_ten_concurrent_runs_on_shared_agent_zero_crosstalk():
    async def echo_tool(tag: str) -> str:
        """Return tagged payload after async yield."""
        await asyncio.sleep(0.005)
        state = get_current_run_state()
        assert state is not None
        return f"ran:{tag}:{state.run_id[:8]}"

    model = _ConcurrentEchoModel(use_tool=True, delay_scale=0.004)
    agent = Agent(model=model, tools=[echo_tool], enable_session_log=False)

    results = await asyncio.gather(*(agent.run(f"msg-{i}") for i in range(10)))

    assert len(results) == 10
    run_ids = [r.run_id for r in results]
    assert len(set(run_ids)) == 10, "Every concurrent run must have a unique run_id"

    cost_trackers = [r.cost_tracker for r in results]
    assert all(ct is not None for ct in cost_trackers)
    assert len({id(ct) for ct in cost_trackers}) == 10, "Each run must own an isolated CostTracker"

    for i, res in enumerate(results):
        expected_prefix = f"reply:msg-{i}|tool=ran:msg-{i}:{res.run_id[:8]}"
        assert res.content == expected_prefix
        # Two LLM calls per run (tool call + final answer), each recording 100+10*i input tokens
        assert res.cost_tracker is not None
        assert res.cost_tracker.turns == 2
        assert res.cost_tracker.total_input_tokens == 2 * (100 + i * 10)
        assert res.cost_tracker.total_output_tokens == 2 * (20 + i * 2)
        assert res.cost_tracker.total_cost_usd > 0


@pytest.mark.asyncio
async def test_concurrent_streams_on_shared_agent_isolated_events():
    async def echo_tool(tag: str) -> str:
        await asyncio.sleep(0.003)
        return f"ok:{tag}"

    agent = Agent(
        model=_ConcurrentEchoModel(use_tool=True, delay_scale=0.004),
        tools=[echo_tool],
        enable_session_log=False,
    )

    async def collect(idx: int) -> List[Event]:
        return [ev async for ev in stream(agent, f"stream-{idx}")]

    all_streams = await asyncio.gather(*(collect(i) for i in range(6)))

    seen_run_ids = set()
    for i, events in enumerate(all_streams):
        types = [e.type for e in events]
        assert types[0] == "run.started"
        assert types[-1] == "run.finished"
        assert "tool.start" in types
        assert "tool.end" in types

        text = "".join(e.delta for e in events if isinstance(e, TextDeltaEvent))
        assert text == f"reply:stream-{i}|tool=ok:stream-{i}"

        tool_starts = [e for e in events if isinstance(e, ToolCallStartEvent)]
        tool_ends = [e for e in events if isinstance(e, ToolCallEndEvent)]
        assert len(tool_starts) == 1
        assert tool_starts[0].args == {"tag": f"stream-{i}"}
        assert len(tool_ends) == 1
        assert tool_ends[0].result == f"ok:stream-{i}"

        finished = events[-1]
        assert isinstance(finished, RunFinishedEvent)
        assert finished.result is not None
        assert finished.result.content == f"reply:stream-{i}|tool=ok:stream-{i}"
        assert finished.run_id
        seen_run_ids.add(finished.run_id)

    assert len(seen_run_ids) == 6
    assert not agent._has_bus_listeners(channel="all")


@pytest.mark.asyncio
async def test_concurrent_sessions_and_deps_isolation_without_mutating_agent():
    def sync_deps_tool(tag: str) -> str:
        """Sync tool executed in thread pool — must still see its own ContextVar RunState.deps."""
        state = get_current_run_state()
        assert state is not None
        return f"deps={state.deps['tenant']}:{tag}"

    agent = Agent(
        model=_ConcurrentEchoModel(use_tool=True, delay_scale=0.005),
        tools=[sync_deps_tool],
        enable_session_log=False,
    )

    store = InMemorySessionStore()
    s1 = Session(session_id="sess-alpha", store=store)
    s2 = Session(session_id="sess-beta", store=store)

    r1_t1, r2_t1 = await asyncio.gather(
        run(agent, "hello-1", session=s1, deps={"tenant": "alpha"}),
        run(agent, "hello-2", session=s2, deps={"tenant": "beta"}),
    )

    assert r1_t1.content == "reply:hello-1|tool=deps=alpha:hello-1"
    assert r2_t1.content == "reply:hello-2|tool=deps=beta:hello-2"
    assert r1_t1.session_id == "sess-alpha"
    assert r2_t1.session_id == "sess-beta"

    # Shared Agent definition's working_memory must NOT be mutated when session= is used
    assert len(agent.working_memory.messages) == 0
    assert len(agent.working_memory.runs) == 0

    # Turn 2 concurrently on both sessions: each must see ONLY its own session's turn 1 history
    r1_t2, r2_t2 = await asyncio.gather(
        run(agent, "follow-1", session=s1, deps={"tenant": "alpha-2"}),
        run(agent, "follow-2", session=s2, deps={"tenant": "beta-2"}),
    )

    assert r1_t2.content == "reply:follow-1|tool=deps=alpha-2:follow-1|history=hello-1,follow-1"
    assert r2_t2.content == "reply:follow-2|tool=deps=beta-2:follow-2|history=hello-2,follow-2"
    assert len(agent.working_memory.messages) == 0

    s1_loaded = await s1.load()
    s2_loaded = await s2.load()
    s1_user_msgs = [m.content for m in s1_loaded if m.role == "user"]
    s2_user_msgs = [m.content for m in s2_loaded if m.role == "user"]
    assert s1_user_msgs == ["hello-1", "follow-1"]
    assert s2_user_msgs == ["hello-2", "follow-2"]


@pytest.mark.asyncio
async def test_cancelling_one_concurrent_run_does_not_cancel_siblings():
    started_events: Dict[str, asyncio.Event] = {
        "victim": asyncio.Event(),
        "sibling-1": asyncio.Event(),
        "sibling-2": asyncio.Event(),
    }
    captured_states: Dict[str, RunState] = {}

    class _SlowModel(Model):
        id: str = "mock-slow"
        name: str = "MockSlow"
        provider: str = "mock"

        @property
        def request_kwargs(self) -> Dict[str, Any]:
            return {}

        async def invoke(self, *args, **kwargs):
            raise NotImplementedError

        async def invoke_stream(self, *args, **kwargs):
            raise NotImplementedError

        async def response(self, messages: List[Message]) -> ModelResponse:
            tag = next(
                (m.content for m in reversed(messages) if m.role == "user" and isinstance(m.content, str)),
                "",
            )
            state = get_current_run_state()
            assert state is not None
            captured_states[tag] = state
            if tag in started_events:
                started_events[tag].set()
            # Sleep long enough for the test to cancel ONLY "victim"
            await asyncio.sleep(0.15 if tag == "victim" else 0.05)
            reply = f"done:{tag}"
            messages.append(Message(role="assistant", content=reply))
            return ModelResponse(content=reply, finish_reason="stop")

        async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
            raise NotImplementedError

    agent = Agent(model=_SlowModel(), enable_session_log=False)

    t_victim = asyncio.create_task(agent.run("victim"))
    t_sib1 = asyncio.create_task(agent.run("sibling-1"))
    t_sib2 = asyncio.create_task(agent.run("sibling-2"))

    await asyncio.gather(*(ev.wait() for ev in started_events.values()))

    # Cancel ONLY victim via its isolated RunState
    captured_states["victim"].cancel()

    res_victim, res_sib1, res_sib2 = await asyncio.gather(
        t_victim, t_sib1, t_sib2, return_exceptions=True
    )

    assert isinstance(res_victim, AgentCancelledError)
    assert not isinstance(res_sib1, BaseException)
    assert not isinstance(res_sib2, BaseException)
    assert res_sib1.content == "done:sibling-1"
    assert res_sib2.content == "done:sibling-2"


@pytest.mark.asyncio
async def test_sequential_runs_still_update_agent_state_for_backward_compat():
    agent = Agent(
        model=_ConcurrentEchoModel(use_tool=False, delay_scale=0.001),
        add_history_to_context=True,
        enable_session_log=False,
    )

    r1 = await agent.run("first-1")
    assert agent.run_response.content == "reply:first-1"
    assert agent.run_id == r1.run_id
    assert len(agent.working_memory.runs) == 1

    r2 = await agent.run("second-2")
    assert agent.run_response.content == "reply:second-2|history=first-1,second-2"
    assert agent.run_id == r2.run_id
    assert len(agent.working_memory.runs) == 2


def test_agent_lazy_string_model_spec_resolution():
    agent = Agent(
        model="openai:gpt-4o-mini",
        auxiliary_model="anthropic:claude-sonnet-4-6",
        fallback_models=["deepseek:deepseek-chat"],
        enable_session_log=False,
    )
    assert agent.model is not None
    assert agent.model.id == "gpt-4o-mini"
    assert agent.auxiliary_model is not None
    assert agent.auxiliary_model.id == "claude-sonnet-4-6"
    assert len(agent.fallback_models) == 1
    assert agent.fallback_models[0].id == "deepseek-chat"

    with pytest.raises(ValueError, match="provider:model_id"):
        Agent(model="not-a-valid-spec", enable_session_log=False)


# ---------------------------------------------------------------------------
# Review regressions: C1, C2, I4, I6
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_runs_persist_both_turns_to_session_log(tmp_path):
    """C1: concurrent runs on an Agent with enable_session_log=True persist BOTH turns on disk."""
    agent = Agent(
        model=_ConcurrentEchoModel(use_tool=False, delay_scale=0.005),
        session_id="concurrent-jsonl-test",
        session_base_dir=str(tmp_path),
        enable_session_log=True,
    )
    assert agent.session_log is not None

    res_a, res_b = await asyncio.gather(
        agent.run("turn-1"),
        agent.run("turn-2"),
    )
    assert res_a.content == "reply:turn-1"
    assert res_b.content == "reply:turn-2"

    log_path = agent.session_log.path
    assert log_path.exists()
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    user_contents = {r.get("content") for r in rows if r.get("type") == "user"}
    assistant_contents = {r.get("content") for r in rows if r.get("type") == "assistant"}
    assert {"turn-1", "turn-2"}.issubset(user_contents)
    assert {"reply:turn-1", "reply:turn-2"}.issubset(assistant_contents)


@pytest.mark.asyncio
async def test_agent_cancel_cancels_active_isolated_session_run():
    """I6: Agent.cancel() must reach and cancel active isolated session/concurrent runs."""
    entered = asyncio.Event()

    class _HangingModel(Model):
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
            entered.set()
            await asyncio.sleep(5.0)
            messages.append(Message(role="assistant", content="never"))
            return ModelResponse(content="never", finish_reason="stop")

        async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
            raise NotImplementedError

    agent = Agent(model=_HangingModel(), enable_session_log=False)
    session = Session(session_id="cancel-isolated")

    task = asyncio.create_task(run(agent, "hang", session=session))
    await entered.wait()
    agent.cancel()

    with pytest.raises(AgentCancelledError):
        await task
    assert len(agent._active_isolated_runs) == 0


@pytest.mark.asyncio
async def test_abandoned_run_stream_reclaims_primary_slot_and_never_leaks_contextvar():
    """C2 + I4: abandoned run_stream/stream/agent_loop must not pin slot forever or leak RunState."""
    from agentica.run import agent_loop

    agent = Agent(
        model=_ConcurrentEchoModel(use_tool=False, delay_scale=0.001),
        enable_session_log=False,
    )

    # Abandon run_stream inside a short-lived task without calling aclose()
    async def _abandon_in_task() -> None:
        async for _chunk in agent.run_stream("abandoned-1"):
            assert get_current_run_state() is None
            break
        assert get_current_run_state() is None

    t = asyncio.create_task(_abandon_in_task())
    await t
    assert t.done()

    # Next sequential run must reclaim the primary slot (updating agent.run_response)
    res = await agent.run("reclaimed-2")
    assert res.content == "reply:reclaimed-2"
    assert agent.run_response.content == "reply:reclaimed-2"
    assert get_current_run_state() is None

    # Breaking out of run_stream() directly in caller task must not leak RunState
    async for _chunk in agent.run_stream("direct-break-3"):
        assert get_current_run_state() is None
        break
    assert get_current_run_state() is None

    # Breaking out of stream() directly in caller task must not leak RunState
    async for _ev in stream(agent, "stream-break-4"):
        assert get_current_run_state() is None
        break
    assert get_current_run_state() is None

    # Breaking out of agent_loop() directly in caller task must not leak RunState
    async for _ev in agent_loop(_ConcurrentEchoModel(delay_scale=0.001), [Message(role="user", content="loop-break-5")]):
        assert get_current_run_state() is None
        break
    assert get_current_run_state() is None
