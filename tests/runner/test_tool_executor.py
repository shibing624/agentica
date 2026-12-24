# -*- coding: utf-8 -*-
"""Direct unit tests for ``agentica.runner.tool_executor.ToolExecutor``."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pytest

from agentica.guardrails.tool import (
    ToolGuardrailFunctionOutput,
    ToolInputGuardrail,
    ToolInputGuardrailData,
    ToolOutputGuardrail,
    ToolOutputGuardrailData,
)
from agentica.model.base import Model
from agentica.model.message import AssistantMessage, Message
from agentica.model.response import ModelResponse, ModelResponseEvent
from agentica.runner.tool_executor import ToolExecutor
from agentica.tools.base import Function, FunctionCall, ToolCallException


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_fc(
    fn,
    *,
    name: Optional[str] = None,
    arguments: Optional[Dict[str, Any]] = None,
    call_id: str = "call_1",
    concurrency_safe: bool = False,
    timeout: Optional[float] = None,
    show_result: bool = False,
) -> FunctionCall:
    func = Function.from_callable(fn)
    if name is not None:
        func.name = name
    func.concurrency_safe = concurrency_safe
    func.show_result = show_result
    if timeout is not None:
        func.timeout = timeout
    return FunctionCall(function=func, arguments=arguments or {}, call_id=call_id)


@dataclass
class _StubModel(Model):
    id: str = "stub-model"

    @property
    def request_kwargs(self) -> Dict[str, Any]:
        return {}

    async def invoke(self, messages: List[Message]) -> Any:
        raise NotImplementedError

    async def invoke_stream(self, messages: List[Message]) -> Any:
        if False:
            yield None

    async def response(self, messages: List[Message]) -> ModelResponse:
        raise NotImplementedError

    async def response_stream(self, messages: List[Message]):
        if False:
            yield None


# ── 1. Parallel safe vs sequential unsafe execution ──────────────────────────


def test_parallel_concurrency_safe_execution_and_semaphore():
    """Consecutive concurrency_safe tools run concurrently up to max_concurrent_tools."""
    active = 0
    peak_active = 0
    start_times: List[float] = []
    end_times: List[float] = []

    async def slow_read(tag: str) -> str:
        """Async read-only tool."""
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        start_times.append(time.monotonic())
        await asyncio.sleep(0.05)
        end_times.append(time.monotonic())
        active -= 1
        return f"read:{tag}"

    calls = [
        _make_fc(slow_read, arguments={"tag": str(i)}, call_id=f"c{i}", concurrency_safe=True)
        for i in range(4)
    ]

    # Limit concurrency to 2: must overlap (peak == 2) without exceeding 2.
    executor = ToolExecutor(max_concurrent_tools=2)
    results: List[Message] = []
    events: List[ModelResponse] = []

    async def _run():
        async for ev in executor.execute(calls, results):
            events.append(ev)

    asyncio.run(_run())
    tool_span = max(end_times) - min(start_times)

    assert peak_active == 2
    # 4 * 0.05s at concurrency 2 -> ~0.10s (well below sequential 0.20s)
    assert tool_span < 0.18
    assert [m.content for m in results] == ["read:0", "read:1", "read:2", "read:3"]
    assert all(m.tool_call_error is False for m in results)
    # Phase 1 emits 4 started, Phase 3 emits 4 completed
    assert [e.event for e in events] == (
        [ModelResponseEvent.tool_call_started.value] * 4
        + [ModelResponseEvent.tool_call_completed.value] * 4
    )


def test_sequential_non_safe_and_mixed_segment_ordering():
    """Unsafe tools run serially; mixed [safe, safe, unsafe, safe] respects order barriers."""
    trace: List[str] = []

    async def safe_tool(name: str) -> str:
        """Safe tool."""
        trace.append(f"start:{name}")
        await asyncio.sleep(0.02)
        trace.append(f"end:{name}")
        return name

    async def unsafe_tool(name: str) -> str:
        """Unsafe mutating tool."""
        trace.append(f"start:{name}")
        await asyncio.sleep(0.02)
        trace.append(f"end:{name}")
        return name

    calls = [
        _make_fc(safe_tool, arguments={"name": "s1"}, call_id="1", concurrency_safe=True),
        _make_fc(safe_tool, arguments={"name": "s2"}, call_id="2", concurrency_safe=True),
        _make_fc(unsafe_tool, arguments={"name": "u1"}, call_id="3", concurrency_safe=False),
        _make_fc(unsafe_tool, arguments={"name": "u2"}, call_id="4", concurrency_safe=False),
        _make_fc(safe_tool, arguments={"name": "s3"}, call_id="5", concurrency_safe=True),
    ]

    executor = ToolExecutor()
    results: List[Message] = []

    async def _run():
        async for _ in executor.execute(calls, results):
            pass

    asyncio.run(_run())

    # s1 and s2 both finish before u1 starts; u1 finishes before u2 starts; u2 finishes before s3 starts.
    assert trace.index("end:s1") < trace.index("start:u1")
    assert trace.index("end:s2") < trace.index("start:u1")
    assert trace.index("end:u1") < trace.index("start:u2")
    assert trace.index("end:u2") < trace.index("start:s3")
    assert [m.content for m in results] == ["s1", "s2", "u1", "u2", "s3"]


def test_shell_error_aborts_subsequent_unsafe_calls():
    """A timed-out / aborted shell tool cancels later unsafe calls in the same batch."""
    ran_second = False

    async def timing_out_shell() -> str:
        """Shell tool that exceeds its timeout."""
        await asyncio.sleep(0.5)
        return "never"

    def later_write() -> str:
        """Mutating tool that must not run after sibling shell error."""
        nonlocal ran_second
        ran_second = True
        return "written"

    calls = [
        _make_fc(timing_out_shell, name="execute", call_id="c1", concurrency_safe=False, timeout=0.02),
        _make_fc(later_write, name="write_file", call_id="c2", concurrency_safe=False),
    ]
    executor = ToolExecutor()
    results: List[Message] = []

    async def _run():
        async for _ in executor.execute(calls, results):
            pass

    asyncio.run(_run())

    assert ran_second is False
    assert len(results) == 2
    assert results[0].tool_call_error is True
    assert results[1].tool_call_error is True
    assert "sibling bash/execute tool errored" in (results[1].content or "")


# ── 2. Approval allow / deny ─────────────────────────────────────────────────


def test_approval_allow_and_deny():
    executed: List[str] = []
    logged_events: List[tuple] = []

    class _FakeSessionLog:
        def append_event(self, event_type: str, **payload: Any) -> None:
            logged_events.append((event_type, payload))

    def action(target: str) -> str:
        """Perform an action."""
        executed.append(target)
        return f"done:{target}"

    async def approve(fc: FunctionCall) -> str:
        fc.approval_waited = True
        if fc.arguments and fc.arguments.get("target") == "allowed":
            return "allow"
        return "deny"

    calls = [
        _make_fc(action, arguments={"target": "denied"}, call_id="c_deny", concurrency_safe=False),
        _make_fc(action, arguments={"target": "allowed"}, call_id="c_allow", concurrency_safe=False),
    ]
    executor = ToolExecutor(approve_fn=approve, session_log=_FakeSessionLog())
    results: List[Message] = []

    async def _run():
        async for _ in executor.execute(calls, results):
            pass

    asyncio.run(_run())

    # Deny skips execution without aborting sibling unsafe calls.
    assert executed == ["allowed"]
    assert results[0].tool_call_error is True
    assert "denied" in (results[0].content or "").lower()
    assert results[1].tool_call_error is False
    assert results[1].content == "done:allowed"
    assert calls[1].skip_hard_safety is True
    # Both approval decisions recorded in session_log.
    assert len(logged_events) == 2
    assert logged_events[0][0] == "approval_decision"
    assert logged_events[0][1]["decision"] == "deny"
    assert logged_events[1][1]["decision"] == "allow"


# ── 3. Tool input & output guardrails ────────────────────────────────────────


def test_tool_input_and_output_guardrails():
    ran_calls: List[str] = []

    def echo(text: str) -> str:
        """Echo text."""
        ran_calls.append(text)
        return f"out:{text}"

    async def input_guard(data: ToolInputGuardrailData) -> ToolGuardrailFunctionOutput:
        if data.context.tool_arguments and "forbidden" in data.context.tool_arguments:
            return ToolGuardrailFunctionOutput.reject_content("Blocked by input guardrail")
        return ToolGuardrailFunctionOutput.allow()

    async def output_guard(data: ToolOutputGuardrailData) -> ToolGuardrailFunctionOutput:
        if isinstance(data.output, str) and "leak" in data.output:
            return ToolGuardrailFunctionOutput.reject_content("Blocked by output guardrail")
        return ToolGuardrailFunctionOutput.allow()

    executor = ToolExecutor(
        tool_input_guardrails=[ToolInputGuardrail(guardrail_function=input_guard, name="in_g")],
        tool_output_guardrails=[ToolOutputGuardrail(guardrail_function=output_guard, name="out_g")],
    )

    calls = [
        _make_fc(echo, arguments={"text": "forbidden"}, call_id="c1", concurrency_safe=True),
        _make_fc(echo, arguments={"text": "contains_leak"}, call_id="c2", concurrency_safe=True),
        _make_fc(echo, arguments={"text": "clean"}, call_id="c3", concurrency_safe=False),
    ]
    results: List[Message] = []

    async def _run():
        async for _ in executor.execute(calls, results):
            pass

    asyncio.run(_run())

    # Input-blocked call never ran; output-blocked & clean calls ran.
    assert set(ran_calls) == {"contains_leak", "clean"}
    assert results[0].tool_call_error is True
    assert results[0].content == "Blocked by input guardrail"
    assert results[1].tool_call_error is True
    assert results[1].content == "Blocked by output guardrail"
    assert results[2].tool_call_error is False
    assert results[2].content == "out:clean"


# ── 4. Redaction (errors, outputs, private key floor, streaming) ─────────────


def test_redaction_in_tool_executor(monkeypatch):
    monkeypatch.delenv("AGENTICA_REDACT_TOOL_OUTPUTS", raising=False)
    monkeypatch.delenv("AGENTICA_REDACT_STREAMED_TEXT", raising=False)

    def return_private_key() -> str:
        """Returns an unterminated PEM private key."""
        return "prefix\n-----BEGIN PRIVATE KEY-----\nsuper-secret-body\n"

    def raise_with_secret() -> str:
        """Raises an error containing a real-looking OpenAI key."""
        raise RuntimeError("auth failed with sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890")

    def return_gh_token() -> str:
        """Returns a GitHub token."""
        return "token=ghp_abcdefghijklmnopqrstuvwxyz1234567890"

    executor = ToolExecutor()
    results: List[Message] = []

    async def _run(calls):
        async for _ in executor.execute(calls, results):
            pass

    asyncio.run(
        _run([
            _make_fc(return_private_key, call_id="c_pem"),
            _make_fc(raise_with_secret, call_id="c_err"),
            _make_fc(return_gh_token, call_id="c_tok"),
        ])
    )

    # Unterminated private key is ALWAYS redacted (safety floor).
    assert "super-secret-body" not in (results[0].content or "")
    assert "REDACTED_PRIVATE_KEY" in (results[0].content or "")

    # Raised tool error secrets are ALWAYS redacted.
    assert results[1].tool_call_error is True
    assert "sk-proj-ABCDEFGHIJKL" not in (results[1].content or "")
    assert "REDACTED" in (results[1].content or "")

    # Normal tool output passes through verbatim when toggle is off.
    assert "ghp_abcdefghijklmnopqrstuvwxyz1234567890" in (results[2].content or "")

    # With AGENTICA_REDACT_TOOL_OUTPUTS=1, tool output is redacted too.
    monkeypatch.setenv("AGENTICA_REDACT_TOOL_OUTPUTS", "1")
    results2: List[Message] = []

    async def _run2():
        async for _ in ToolExecutor().execute(
            [_make_fc(return_gh_token, call_id="c_tok2")], results2
        ):
            pass

    asyncio.run(_run2())
    assert "ghp_abcdefghijklmnopqrstuvwxyz1234567890" not in (results2[0].content or "")
    assert "REDACTED" in (results2[0].content or "")


# ── 5. Error formatting, soft errors, repeated failure notice, timeouts ──────


def test_error_formatting_soft_errors_repeated_failures_and_timeout():
    def soft_fail() -> str:
        """Returns a soft Error: string."""
        return "Error: File not found"

    def hard_fail(x: int) -> str:
        """Always raises."""
        raise ValueError(f"boom {x}")

    async def slow_timeout() -> str:
        """Exceeds its timeout."""
        await asyncio.sleep(0.5)
        return "never"

    def raises_tce() -> str:
        """Raises ToolCallException with extra user message and stop flag."""
        raise ToolCallException("stop now", user_message="follow-up note", stop_execution=True)

    executor = ToolExecutor()
    results: List[Message] = []

    async def _run():
        # Run hard_fail(1) twice to trigger the repeated failure soft notice.
        async for _ in executor.execute(
            [
                _make_fc(soft_fail, call_id="c_soft"),
                _make_fc(hard_fail, arguments={"x": 1}, call_id="c_h1"),
                _make_fc(hard_fail, arguments={"x": 1}, call_id="c_h2"),
                _make_fc(slow_timeout, call_id="c_to", timeout=0.03),
                _make_fc(raises_tce, call_id="c_tce"),
            ],
            results,
        ):
            pass

    asyncio.run(_run())

    # Soft error flagged as tool_call_error=True while keeping message verbatim.
    assert results[0].tool_call_error is True
    assert results[0].content == "Error: File not found"

    # First hard fail has no repeated notice; second hard fail appends notice.
    assert results[1].tool_call_error is True
    assert "boom 1" in (results[1].content or "")
    assert "failed 2 times" not in (results[1].content or "")
    assert results[2].tool_call_error is True
    assert "failed 2 times" in (results[2].content or "")

    # Timeout formatted cleanly.
    assert results[3].tool_call_error is True
    assert "timed out" in (results[3].content or "")

    # ToolCallException appends user_message with stop_after_tool_call=True.
    assert results[4].stop_after_tool_call is True
    assert results[5].role == "user"
    assert results[5].content == "follow-up note"
    assert results[5].stop_after_tool_call is True


# ── 6. Tool call limit & callback events ─────────────────────────────────────


def test_tool_call_limit_standalone_and_model_bound():
    def ping(n: int) -> str:
        """Simple tool."""
        return f"pong:{n}"

    # Standalone ToolExecutor with on_limit_reached callback
    limit_hits: List[int] = []
    callback_events: List[tuple] = []
    executor = ToolExecutor(
        tool_call_limit=2,
        on_limit_reached=lambda: limit_hits.append(1),
    )
    results: List[Message] = []

    def _on_event(ev, fc, ok, dur, err):
        callback_events.append((ev, fc.call_id, ok, err))

    async def _run_standalone():
        async for _ in executor.execute(
            [
                _make_fc(ping, arguments={"n": 1}, call_id="c1"),
                _make_fc(ping, arguments={"n": 2}, call_id="c2"),
            ],
            results,
            tool_event_callback=_on_event,
        ):
            pass

    asyncio.run(_run_standalone())
    assert len(results) == 2
    assert executor.limit_reached is True
    assert limit_hits == [1]
    assert [e[:3] for e in callback_events] == [
        ("started", "c1", None),
        ("completed", "c1", True),
        ("started", "c2", None),
        ("completed", "c2", True),
    ]

    # Model-bound delegation path sets tool_choice = "none" on limit
    model = _StubModel(tool_call_limit=1)
    model_results: List[Message] = []

    async def _run_model():
        async for _ in model.run_function_calls(
            [_make_fc(ping, arguments={"n": 1}, call_id="m1")],
            model_results,
        ):
            pass

    asyncio.run(_run_model())
    assert len(model_results) == 1
    assert model.tool_choice == "none"
    assert len(model.function_call_stack or []) == 1


def test_prepare_and_handle_tool_calls_with_unknown_tool():
    def greet(who: str) -> str:
        """Greet someone."""
        return f"hi {who}"

    fn = Function.from_callable(greet)
    executor = ToolExecutor(functions={"greet": fn})

    assistant_msg = AssistantMessage(
        content=None,
        tool_calls=[
            {"id": "tc_ok", "type": "function", "function": {"name": "greet", "arguments": '{"who": "world"}'}},
            {"id": "tc_bad", "type": "function", "function": {"name": "missing_tool", "arguments": "{}"}},
        ],
    )
    messages: List[Message] = [assistant_msg]
    model_resp = ModelResponse()

    out = asyncio.run(executor.handle_tool_calls(assistant_msg, messages, model_resp))
    assert out is model_resp
    tool_msgs = [m for m in messages if m.role == "tool"]
    assert len(tool_msgs) == 2
    by_id = {m.tool_call_id: m for m in tool_msgs}
    assert by_id["tc_ok"].content == "hi world"
    assert by_id["tc_ok"].tool_call_error is False
    assert by_id["tc_bad"].tool_call_error is True
    assert "missing_tool" in (by_id["tc_bad"].content or "")
