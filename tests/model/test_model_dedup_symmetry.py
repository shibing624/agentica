# -*- coding: utf-8 -*-
"""Symmetry and safety tests for deduplicated Model and Runner helpers."""

import asyncio
from types import SimpleNamespace

from pydantic import BaseModel
import pytest

from agentica.model.openai.chat import OpenAIChat
from agentica.model.cost import CostTracker
from agentica.model.message import Message
from agentica.model.metrics import Metrics
from agentica.model.response import ModelResponse
from agentica.runner import Runner


class _Details(BaseModel):
    cached_tokens: int = 0
    cache_creation_tokens: int = 0


class _CompletionDetails(BaseModel):
    reasoning_tokens: int = 0


def _make_usage_obj():
    return SimpleNamespace(
        prompt_tokens=120,
        completion_tokens=45,
        total_tokens=165,
        prompt_tokens_details=_Details(cached_tokens=80, cache_creation_tokens=10),
        completion_tokens_details=_CompletionDetails(reasoning_tokens=15),
    )


def test_update_usage_and_stream_metrics_record_identical_accounting():
    # Non-streaming model
    m_sync = OpenAIChat(id="gpt-4o-mini", api_key="fake")
    m_sync._cost_tracker = CostTracker()
    msg_sync = Message(role="assistant", content="ok")
    metrics_sync = Metrics()
    metrics_sync.response_timer.start()
    metrics_sync.response_timer.stop()
    m_sync.update_usage_metrics(msg_sync, metrics_sync, _make_usage_obj())

    # Streaming model with matching parsed metrics
    m_stream = OpenAIChat(id="gpt-4o-mini", api_key="fake")
    m_stream._cost_tracker = CostTracker()
    msg_stream = Message(role="assistant", content="ok")
    metrics_stream = Metrics()
    metrics_stream.response_timer.start()
    metrics_stream.response_timer.stop()
    metrics_stream.input_tokens = 120
    metrics_stream.prompt_tokens = 120
    metrics_stream.output_tokens = 45
    metrics_stream.completion_tokens = 45
    metrics_stream.total_tokens = 165
    metrics_stream.prompt_tokens_details = {"cached_tokens": 80, "cache_creation_tokens": 10}
    metrics_stream.completion_tokens_details = {"reasoning_tokens": 15}
    m_stream.update_stream_metrics(msg_stream, metrics_stream)

    for key in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens", "total_tokens"):
        assert msg_sync.metrics[key] == msg_stream.metrics[key]
        assert m_sync.metrics[key] == m_stream.metrics[key]

    assert msg_sync.metrics["prompt_tokens_details"] == msg_stream.metrics["prompt_tokens_details"]
    assert msg_sync.metrics["completion_tokens_details"] == msg_stream.metrics["completion_tokens_details"]
    assert m_sync.usage.input_tokens == m_stream.usage.input_tokens == 120
    assert m_sync.usage.output_tokens == m_stream.usage.output_tokens == 45
    assert m_sync.usage.request_usage_entries[-1].input_tokens_details.cache_read_tokens == 80
    assert m_stream.usage.request_usage_entries[-1].input_tokens_details.cache_read_tokens == 80
    assert m_sync.usage.request_usage_entries[-1].output_tokens_details.reasoning_tokens == 15
    assert m_stream.usage.request_usage_entries[-1].output_tokens_details.reasoning_tokens == 15
    assert m_sync._cost_tracker.total_cost_usd == pytest.approx(m_stream._cost_tracker.total_cost_usd)


@pytest.mark.asyncio
async def test_handle_tool_calls_and_stream_refuse_unknown_and_run_valid_identically():
    def echo(x: str) -> str:
        return f"echo:{x}"

    def _build_model_and_msgs():
        model = OpenAIChat(id="gpt-4o-mini", api_key="fake")
        model.add_tool(echo)
        asst = Message(
            role="assistant",
            content=None,
            tool_calls=[
                {"id": "tc_bad", "type": "function", "function": {"name": "missing_fn", "arguments": "{}"}},
                {"id": "tc_ok", "type": "function", "function": {"name": "echo", "arguments": '{"x":"hi"}'}},
            ],
        )
        return model, asst, [Message(role="user", content="go"), asst]

    m1, a1, msgs1 = _build_model_and_msgs()
    await m1.handle_tool_calls(a1, msgs1, ModelResponse(content=""))

    m2, a2, msgs2 = _build_model_and_msgs()
    events = [ev async for ev in m2.handle_stream_tool_calls(a2, msgs2)]

    assert [m.role for m in msgs1] == [m.role for m in msgs2] == ["user", "assistant", "tool", "tool"]
    assert msgs1[2].tool_call_id == msgs2[2].tool_call_id == "tc_bad"
    assert msgs1[2].tool_call_error is True and msgs2[2].tool_call_error is True
    assert msgs1[3].tool_call_id == msgs2[3].tool_call_id == "tc_ok"
    assert "echo:hi" in str(msgs1[3].content)
    assert "echo:hi" in str(msgs2[3].content)
    assert len(events) >= 2


@pytest.mark.asyncio
async def test_nonstream_runner_tool_calls_still_format_partial_results_on_error():
    def boom() -> str:
        raise RuntimeError("boom")

    model = OpenAIChat(id="gpt-4o-mini", api_key="fake")
    model.add_tool(boom)
    asst = Message(
        role="assistant",
        content=None,
        tool_calls=[
            {"id": "tc_1", "type": "function", "function": {"name": "boom", "arguments": "{}"}},
            {"id": "tc_2", "type": "function", "function": {"name": "boom", "arguments": "{}"}},
        ],
    )
    messages = [Message(role="user", content="run"), asst]

    class _DummyRunner(Runner):
        async def _execute_tool_calls(self, *, function_calls, function_call_results, **kwargs):
            function_call_results.append(
                Message(role="tool", tool_call_id="tc_1", tool_name="boom", content="ok-partial")
            )
            raise asyncio.CancelledError()
            yield  # pragma: no cover

    agent = SimpleNamespace(
        run_response=SimpleNamespace(tools=None),
        stream_intermediate_steps=False,
    )
    runner = _DummyRunner(agent)
    with pytest.raises(asyncio.CancelledError):
        await runner._handle_tool_calls_in_runner(messages, agent, model, stream=False)

    # Even on CancelledError mid-tool-execution, both tc_1 and tc_2 must have tool responses
    tool_ids = [m.tool_call_id for m in messages if m.role == "tool"]
    assert tool_ids == ["tc_1", "tc_2"]
