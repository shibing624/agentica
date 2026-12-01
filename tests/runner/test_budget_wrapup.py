# -*- coding: utf-8 -*-
"""Tests for RunConfig.max_turns and Runner graceful budget wrap-up notice."""
import asyncio
import time
from typing import Any, List

from agentica.agent import Agent
from agentica.model.base import Model
from agentica.model.loop_state import LoopState
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.run.config import RunConfig
from agentica.runner.loop import LoopMixin


def test_budget_wrapup_triggers_once_at_time_threshold():
    messages = [Message(role="user", content="task")]
    state = LoopState(
        run_timeout=100.0,
        run_start_monotonic=time.monotonic() - 80.0,
    )

    assert LoopMixin._maybe_inject_budget_wrapup(messages, state) is True
    assert state.wrapup_nudged is True
    assert len(messages) == 2
    assert messages[-1]._injected is True
    assert messages[-1]._runtime_notice is True
    assert "Budget notice" in str(messages[-1].content)

    # One-shot: second call is a no-op.
    assert LoopMixin._maybe_inject_budget_wrapup(messages, state) is False
    assert len(messages) == 2


def test_budget_wrapup_triggers_before_max_turns():
    messages = [Message(role="user", content="task")]
    state = LoopState(max_turns=5, turn_count=2)
    assert LoopMixin._maybe_inject_budget_wrapup(messages, state) is False

    state.turn_count = 3
    assert LoopMixin._maybe_inject_budget_wrapup(messages, state) is True
    assert "max_turns=5" in str(messages[-1].content)


def test_budget_wrapup_skips_short_timeouts():
    messages = [Message(role="user", content="task")]
    state = LoopState(run_timeout=10.0, run_start_monotonic=time.monotonic() - 9.0)
    assert LoopMixin._maybe_inject_budget_wrapup(messages, state) is False


def test_run_config_max_turns_nudges_and_converges():
    def ping() -> str:
        """Return pong."""
        return "pong"

    class _LoopModel(Model):
        def __init__(self):
            super().__init__(id="test-model", name="LoopModel", provider="openai")
            self.saw_budget_notice = False
            self.turn = 0

        @property
        def request_kwargs(self) -> dict:
            return {}

        async def invoke(self, messages: List[Message]) -> Any:
            return None

        async def invoke_stream(self, messages: List[Message]) -> Any:
            yield None

        async def response(self, messages: List[Message]) -> ModelResponse:
            self.turn += 1
            if any("Budget notice" in str(m.content) for m in messages):
                self.saw_budget_notice = True
                messages.append(Message(role="assistant", content="Wrapped up cleanly."))
                return ModelResponse(content="Wrapped up cleanly.")
            messages.append(
                Message(
                    role="assistant",
                    content="",
                    tool_calls=[
                        {
                            "id": f"call_{self.turn}",
                            "type": "function",
                            "function": {"name": "ping", "arguments": "{}"},
                        }
                    ],
                )
            )
            return ModelResponse(content="")

        async def response_stream(self, messages: List[Message]):
            yield await self.response(messages)

        def parse_provider_response(self, response: Any) -> ModelResponse:
            return response

        def parse_provider_response_delta(self, response_delta: Any) -> ModelResponse:
            return response_delta

    model = _LoopModel()
    agent = Agent(model=model, tools=[ping], enable_session_log=False)

    resp = asyncio.run(agent.run("keep going", config=RunConfig(max_turns=4)))

    assert model.saw_budget_notice is True
    assert resp.content == "Wrapped up cleanly."
    assert model.turn == 3
