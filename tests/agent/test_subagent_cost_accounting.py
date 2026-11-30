# -*- coding: utf-8 -*-
"""Tests for P0-1: recursive subagent CostTracker & Usage accounting."""
import asyncio
from dataclasses import dataclass
import pytest

from agentica.agent import Agent
from agentica.model.base import Model
from agentica.model.cost import CostTracker
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.model.usage import RequestUsage
from agentica.subagents import (
    SubagentConfig,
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
async def test_subagent_spawn_rolls_child_cost_and_usage_into_parent_on_success():
    parent_model = _StubModel(id="gpt-4o", input_tokens=100, output_tokens=20)
    parent_tracker = CostTracker()
    parent_tracker.record(model_id="gpt-4o", input_tokens=100, output_tokens=20)
    parent_model._cost_tracker = parent_tracker

    parent_agent = Agent(model=parent_model, enable_session_log=False)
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
    assert parent_tracker.total_input_tokens == 400
    assert parent_tracker.total_output_tokens == 100
    assert "gpt-4o-mini" in parent_tracker.model_usage
    assert parent_model.usage.input_tokens == 300


@pytest.mark.asyncio
async def test_subagent_spawn_rolls_child_cost_on_error_path():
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
    assert parent_tracker.total_input_tokens == 250
    assert parent_tracker.total_output_tokens == 50
    assert parent_model.usage.input_tokens == 250
