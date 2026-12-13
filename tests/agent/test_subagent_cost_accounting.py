# -*- coding: utf-8 -*-
"""Tests for P0-1: recursive subagent CostTracker & Usage accounting."""
import asyncio
from dataclasses import dataclass
from threading import Event

import pytest

from agentica.agent import Agent
from agentica.model.base import Model
from agentica.model.cost import CostTracker
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.model.usage import RequestUsage
from agentica.run.response import AgentCancelledError, RunResponse
from agentica.subagents import (
    SubagentRegistry,
    register_custom_subagent,
    unregister_custom_subagent,
)


@dataclass
class _StubModel(Model):
    """Minimal Model subclass with deterministic usage & cost — no network."""

    id: str = "gpt-4o-mini"
    name: str = "StubModel"
    provider: str = "openai"
    reply_text: str = "subagent done"
    delay_sec: float = 0.0
    raise_exc: bool = False
    input_tokens: int = 120
    output_tokens: int = 40

    def _emit_usage(self) -> None:
        self.usage.add(
            RequestUsage(
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
                total_tokens=self.input_tokens + self.output_tokens,
            )
        )
        if self._cost_tracker is not None:
            self._cost_tracker.record(
                model_id=self.id,
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
            )

    @property
    def request_kwargs(self):
        return {}

    async def invoke(self, *args, **kwargs):
        return None

    async def invoke_stream(self, *args, **kwargs):
        if False:
            yield None

    def parse_provider_response(self, response, **kwargs):
        return ModelResponse(content=self.reply_text)

    def parse_provider_response_delta(self, response_delta):
        return ModelResponse(content="")

    async def response(self, messages, **kwargs):
        if self.delay_sec:
            await asyncio.sleep(self.delay_sec)
        if self.raise_exc:
            self._emit_usage()
            raise RuntimeError("boom inside child")
        self._emit_usage()
        messages.append(Message(role="assistant", content=self.reply_text))
        return ModelResponse(content=self.reply_text)

    async def response_stream(self, messages, **kwargs):
        if self.delay_sec:
            await asyncio.sleep(self.delay_sec)
        if self.raise_exc:
            self._emit_usage()
            raise RuntimeError("boom inside child stream")
        self._emit_usage()
        messages.append(Message(role="assistant", content=self.reply_text))
        yield ModelResponse(content=self.reply_text)


def test_cost_tracker_merge_accumulates_totals_cleanly():
    parent = CostTracker()
    parent.record(model_id="gpt-4o", input_tokens=500, output_tokens=100)

    child = CostTracker()
    child.record(
        model_id="gpt-4o-mini",
        input_tokens=2000,
        output_tokens=300,
        cache_read_tokens=400,
        cache_write_tokens=50,
    )
    child.record(model_id="unknown-model-xyz", input_tokens=100, output_tokens=20)

    parent_cost_before = parent.total_cost_usd
    parent.merge(child)

    assert parent.total_input_tokens == 2600
    assert parent.total_output_tokens == 420
    assert parent.turns == 3
    assert parent.total_cost_usd > parent_cost_before
    assert parent.has_unknown_model is True
    assert parent.model_usage["gpt-4o-mini"].cache_read_tokens == 400
    assert parent.model_usage["gpt-4o-mini"].cache_write_tokens == 50

    # Merging None or self is a safe no-op
    before_tokens = parent.total_input_tokens
    parent.merge(None)
    parent.merge(parent)
    assert parent.total_input_tokens == before_tokens


@pytest.mark.asyncio
async def test_subagent_spawn_keeps_child_cost_isolated_from_main_usage_on_success():
    parent_model = _StubModel(id="gpt-4o", input_tokens=100, output_tokens=20)
    parent_tracker = CostTracker()
    parent_tracker.record(model_id="gpt-4o", input_tokens=100, output_tokens=20)
    parent_model._cost_tracker = parent_tracker

    parent_agent = Agent(model=parent_model, enable_session_log=False)
    parent_agent.run_id = "parent-turn"
    parent_agent.run_response = RunResponse(run_id=parent_agent.run_id)
    child_model = _StubModel(id="gpt-4o-mini", input_tokens=300, output_tokens=80)

    registry = SubagentRegistry()
    register_custom_subagent(
        name="cost-worker",
        description="test",
        system_prompt="test",
        allowed_tools=[],
        max_turns=3,
        timeout=10,
    )
    try:
        res = await registry.spawn(
            parent_agent=parent_agent,
            task="compute summary",
            agent_type="cost-worker",
            model_override=child_model,
        )
    finally:
        unregister_custom_subagent("cost-worker")
    assert res["status"] == "completed"
    assert registry.get(res["run_id"]).parent_run_id == "parent-turn"
    # Main model tracker & Usage stay unpolluted by child spend.
    assert parent_tracker.total_input_tokens == 100
    assert parent_tracker.total_output_tokens == 20
    assert list(parent_tracker.model_usage) == ["gpt-4o"]
    assert parent_model.usage.input_tokens == 0
    # Subagent spend goes to dedicated subagent trackers + returned token_usage.
    sub_tracker = parent_agent._subagent_cost_tracker
    assert sub_tracker is not None
    assert sub_tracker.total_input_tokens == 300
    assert sub_tracker.total_output_tokens == 80
    assert "gpt-4o-mini" in sub_tracker.model_usage
    assert parent_agent.run_response.subagent_cost_tracker is not None
    assert parent_agent.run_response.subagent_cost_tracker.total_input_tokens == 300
    assert res["token_usage"]["input_tokens"] == 300
    assert res["token_usage"]["output_tokens"] == 80
    assert res["token_usage"]["api_calls"] == 1


@pytest.mark.asyncio
async def test_background_cost_is_charged_once_without_changing_a_later_parent_turn():
    started, release = Event(), Event()

    class DelayedModel(_StubModel):
        async def response_stream(self, messages, **kwargs):
            started.set()
            assert await asyncio.to_thread(release.wait, 5)
            async for chunk in super().response_stream(messages, **kwargs):
                yield chunk

    parent = Agent(model=_StubModel(id="gpt-4o"), enable_session_log=False)
    parent.run_id = "parent-first"
    parent.run_response = RunResponse(run_id=parent.run_id)
    registry = SubagentRegistry()
    try:
        receipt = await registry.spawn(
            parent, "compute summary", model_override=DelayedModel(input_tokens=350, output_tokens=45),
            background=True,
        )
        assert receipt["status"] in {"queued", "running"}
        assert await asyncio.to_thread(started.wait, 5)
        agent_id, run_id = receipt["agent_id"], receipt["run_id"]
        pending = await registry.get_task_result(parent, agent_id, run_id=run_id, wait=True, timeout=0)
        assert pending["status"] == "running" and pending["wait_timed_out"] is True
        parent.run_id = "parent-second"
        parent.run_response = RunResponse(run_id=parent.run_id)
        release.set()
        for _ in range(2):
            result = await registry.get_task_result(parent, agent_id, run_id=run_id, wait=True, timeout=5)
            assert result["status"] == "completed", result
            assert result["token_usage"]["input_tokens"] == 350
            assert result["token_usage"]["output_tokens"] == 45
        assert registry.get(run_id).parent_run_id == "parent-first"
        assert parent.run_response.subagent_cost_tracker is None
        assert parent.model.usage.input_tokens == 0
        assert parent._subagent_cost_tracker.total_input_tokens == 350
        assert parent._subagent_cost_tracker.total_output_tokens == 45
        assert parent._subagent_cost_tracker.turns == 1
    finally:
        release.set()
        await parent.close()


@pytest.mark.asyncio
async def test_subagent_spawn_isolates_child_cost_on_error_path():
    parent_model = _StubModel(id="gpt-4o")
    parent_tracker = CostTracker()
    parent_model._cost_tracker = parent_tracker

    parent_agent = Agent(model=parent_model, enable_session_log=False)
    failing_child_model = _StubModel(
        id="gpt-4o-mini", input_tokens=250, output_tokens=50, raise_exc=True
    )

    registry = SubagentRegistry()
    register_custom_subagent(
        name="failing-worker",
        description="test",
        system_prompt="test",
        allowed_tools=[],
        max_turns=2,
        timeout=10,
    )
    try:
        res = await registry.spawn(
            parent_agent=parent_agent,
            task="trigger error",
            agent_type="failing-worker",
            model_override=failing_child_model,
        )
    finally:
        unregister_custom_subagent("failing-worker")
    assert res["status"] == "error"
    assert parent_tracker.total_input_tokens == 0
    assert parent_model.usage.input_tokens == 0
    assert parent_agent._subagent_cost_tracker is not None
    assert parent_agent._subagent_cost_tracker.total_input_tokens == 250
    assert parent_agent._subagent_cost_tracker.total_output_tokens == 50
    assert res["token_usage"]["input_tokens"] == 250
    assert res["token_usage"]["output_tokens"] == 50


def test_budget_and_total_cost_include_subagent_spend():
    from agentica.agent.goals import GoalManager
    from agentica.runner import Runner

    main_ct = CostTracker()
    main_ct.record(model_id="gpt-4o", input_tokens=1000, output_tokens=100)
    sub_ct = CostTracker()
    sub_ct.record(model_id="gpt-4o-mini", input_tokens=2000, output_tokens=200, cache_read_tokens=500)

    rr = RunResponse(cost_tracker=main_ct, subagent_cost_tracker=sub_ct)
    assert rr.total_cost_usd == pytest.approx(main_ct.total_cost_usd + sub_ct.total_cost_usd)

    # Budget check sums main + subagent cost even when main alone is under budget.
    combined_cap = main_ct.total_cost_usd + sub_ct.total_cost_usd - 1e-9
    assert Runner._check_cost_budget(main_ct, combined_cap) is None
    msg = Runner._check_cost_budget(main_ct, combined_cap, subagent_cost_tracker=sub_ct)
    assert msg is not None and "Cost budget exceeded" in msg

    # GoalManager token_delta includes both main and subagent prompt+output tokens.
    _, token_delta, _, _ = GoalManager.extract_turn_signals(rr, tokens_baseline=100)
    assert token_delta == (1000 + 100) + (2500 + 200)


@pytest.mark.asyncio
async def test_nested_subagent_and_cancel_path_preserve_per_model_breakdown():
    from agentica.subagents.runtime import _collect_child_usage
    from agentica.cron.scheduler import run_usage

    # Nested child (gpt-4o-mini) + grandchild (claude-3-5-haiku) stay split per model.
    child_model = _StubModel(id="gpt-4o-mini", input_tokens=400, output_tokens=50)
    child_ct = CostTracker()
    child_ct.record("openai/GPT-4o-mini", input_tokens=400, output_tokens=50)
    child_model._cost_tracker = child_ct
    child_agent = Agent(model=child_model, enable_session_log=False)
    grandchild_ct = CostTracker()
    grandchild_ct.record("anthropic/Claude-3-5-Haiku", input_tokens=200, output_tokens=20)
    child_agent.run_response = RunResponse(cost_tracker=child_ct, subagent_cost_tracker=grandchild_ct)

    combined, payload = _collect_child_usage(child_agent)
    assert combined is not None and payload is not None
    assert [m["model"] for m in payload["models"]] == ["gpt-4o-mini", "claude-3-5-haiku"]
    assert payload["api_calls"] == 2

    # Cron run_usage keeps main tokens unpolluted while summing main + subagent USD.
    main_ct = CostTracker()
    main_ct.record("gpt-4o", input_tokens=100, output_tokens=10)
    rr = RunResponse(cost_tracker=main_ct, subagent_cost_tracker=combined)
    cron_summary = run_usage(rr)
    assert cron_summary is not None
    assert cron_summary["input_tokens"] == 100
    assert cron_summary["api_calls"] == 1
    assert cron_summary["cost_usd"] == pytest.approx(main_ct.total_cost_usd + combined.total_cost_usd, rel=1e-4)
    assert [r["model"] for r in cron_summary["subagent_usage"]] == ["gpt-4o-mini", "claude-3-5-haiku"]

    # Genuine cancel inside SubagentRegistry.spawn persists token_usage on SubagentRun.
    emitted = asyncio.Event()

    @dataclass
    class _EmitThenWaitModel(_StubModel):
        async def response_stream(self, messages, **kwargs):
            self._emit_usage()
            emitted.set()
            await asyncio.Event().wait()
            messages.append(Message(role="assistant", content=self.reply_text))
            yield ModelResponse(content=self.reply_text)

    parent_model = _StubModel(id="gpt-4o")
    parent_model._cost_tracker = CostTracker()
    parent_agent = Agent(model=parent_model, enable_session_log=False)
    slow_child = _EmitThenWaitModel(id="gpt-4o-mini", input_tokens=150, output_tokens=30)

    registry = SubagentRegistry()
    register_custom_subagent(
        name="cancel-worker",
        description="test",
        system_prompt="test",
        allowed_tools=[],
        max_turns=2,
        timeout=30,
    )
    task = asyncio.create_task(
        registry.spawn(
            parent_agent=parent_agent,
            task="emit usage then wait",
            agent_type="cancel-worker",
            model_override=slow_child,
        )
    )
    try:
        await asyncio.wait_for(emitted.wait(), timeout=5)
        running, = registry.list_active(parent_agent)
        assert running["status"] == "running"
        task.cancel()
        with pytest.raises((asyncio.CancelledError, AgentCancelledError)):
            await task
        cancelled = await registry.get_task_result(
            parent_agent, running["agent_id"], run_id=running["run_id"]
        )
        assert cancelled["status"] == "cancelled"
        assert cancelled["token_usage"]["input_tokens"] == 150
        assert cancelled["token_usage"]["output_tokens"] == 30
        assert parent_agent._subagent_cost_tracker is not None
        assert parent_agent._subagent_cost_tracker.total_input_tokens == 150
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        unregister_custom_subagent("cancel-worker")
