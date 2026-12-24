# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Unified GuardrailMiddleware with InputGuardrail, OutputGuardrail, ToolGuardrail,
and single GuardrailViolation exception (SDK v2 Phase 3A).

Replaces the legacy 22-symbol guardrail hierarchy with three thin declarative
wrappers that execute directly inside the unified Middleware onion pipeline.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import inspect
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Callable,
    Deque,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from agentica.middleware.base import (
    Middleware,
    ModelCallNext,
    ModelCallRequest,
    ToolCallNext,
    ToolCallOutcome,
    ToolCallRequest,
)
from agentica.model.response import ModelResponse

if TYPE_CHECKING:
    from agentica.model.message import Message
    from agentica.run.state import RunState

GuardrailStage = Literal["input", "output", "tool_input", "tool_output"]


class GuardrailViolation(Exception):
    """Single exception raised when any input, output, or tool guardrail blocks execution."""

    def __init__(
        self,
        message: str,
        *,
        guardrail_name: str = "guardrail",
        stage: GuardrailStage = "input",
        details: Optional[Any] = None,
    ) -> None:
        self.guardrail_name = guardrail_name
        self.stage = stage
        self.reason = message
        self.details = details
        super().__init__(message)


def _count_positional_params(fn: Callable[..., Any]) -> int:
    """Count positional parameters accepted by ``fn`` (returns 99 for ``*args``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 1
    count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return 99
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return count


async def _invoke_check(fn: Callable[..., Any], *available_args: Any) -> Any:
    """Invoke a sync or async guardrail check, adapting to its positional arity."""
    arity = _count_positional_params(fn)
    call_args = available_args[: max(0, min(arity, len(available_args)))]
    result = fn(*call_args)
    if inspect.isawaitable(result):
        result = await result
    return result


def _interpret_check_result(
    result: Any,
    *,
    guardrail_name: str,
    stage: GuardrailStage,
) -> None:
    """Interpret a guardrail check return value and raise ``GuardrailViolation`` on block.

    Accepted return conventions:
    - ``True`` or ``None``: allow
    - ``False``: block with default message
    - ``(False, "reason")``: block with custom reason
    - ``(True, ...)``: allow
    - non-empty ``str``: block with that string as the reason
    - ``GuardrailOutput`` (object with ``tripwire_triggered`` bool attribute)
    - raising ``GuardrailViolation`` directly: propagated as-is

    Any other return type fails closed with ``TypeError``.
    """
    if result is None or result is True:
        return
    if result is False:
        raise GuardrailViolation(
            f"Blocked by {stage} guardrail '{guardrail_name}'",
            guardrail_name=guardrail_name,
            stage=stage,
        )
    if isinstance(result, str):
        if result.strip():
            raise GuardrailViolation(
                result,
                guardrail_name=guardrail_name,
                stage=stage,
            )
        return
    if isinstance(result, tuple) and len(result) >= 1 and isinstance(result[0], bool):
        allowed = result[0]
        if not allowed:
            reason = (
                str(result[1])
                if len(result) >= 2 and result[1]
                else f"Blocked by {stage} guardrail '{guardrail_name}'"
            )
            details = result[2] if len(result) >= 3 else None
            raise GuardrailViolation(
                reason,
                guardrail_name=guardrail_name,
                stage=stage,
                details=details,
            )
        return
    if hasattr(result, "tripwire_triggered") and isinstance(
        getattr(result, "tripwire_triggered"), bool
    ):
        if result.tripwire_triggered:
            info = getattr(result, "output_info", None)
            reason = (
                str(info)
                if info
                else f"Blocked by {stage} guardrail '{guardrail_name}'"
            )
            raise GuardrailViolation(
                reason,
                guardrail_name=guardrail_name,
                stage=stage,
                details=info,
            )
        return
    raise TypeError(
        f"Guardrail '{guardrail_name}' ({stage}) returned unsupported type "
        f"{type(result).__name__!r}; expected bool, None, str, (bool, str) tuple, "
        "or GuardrailOutput."
    )


def _extract_message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def _find_latest_user_message(messages: Sequence["Message"]) -> Optional["Message"]:
    for msg in reversed(messages):
        role = getattr(msg, "role", None)
        if role == "user":
            return msg
    return None


def _find_latest_assistant_message(messages: Sequence["Message"]) -> Optional["Message"]:
    for msg in reversed(messages):
        role = getattr(msg, "role", None)
        if role == "assistant":
            return msg
    return None


@dataclass
class InputGuardrail:
    """Thin input guardrail evaluated before an LLM call.

    ``check`` receives ``(text,)`` or ``(text, state)`` where ``text`` is the
    latest user message text. Return ``False``, ``(False, reason)``, a non-empty
    reason ``str``, or raise ``GuardrailViolation`` to block.
    """

    check: Callable[..., Any]
    name: Optional[str] = None

    @property
    def guardrail_name(self) -> str:
        return self.name or getattr(self.check, "__name__", "input_guardrail")

    async def validate(self, text: str, state: "RunState") -> None:
        try:
            result = await _invoke_check(self.check, text, state)
        except GuardrailViolation:
            raise
        _interpret_check_result(
            result, guardrail_name=self.guardrail_name, stage="input"
        )


@dataclass
class OutputGuardrail:
    """Thin output guardrail evaluated on final assistant responses.

    ``check`` receives ``(output,)`` or ``(output, state)``. Return ``False``,
    ``(False, reason)``, a non-empty reason ``str``, or raise
    ``GuardrailViolation`` to block.
    """

    check: Callable[..., Any]
    name: Optional[str] = None

    @property
    def guardrail_name(self) -> str:
        return self.name or getattr(self.check, "__name__", "output_guardrail")

    async def validate(self, output: Any, state: "RunState") -> None:
        try:
            result = await _invoke_check(self.check, output, state)
        except GuardrailViolation:
            raise
        _interpret_check_result(
            result, guardrail_name=self.guardrail_name, stage="output"
        )


@dataclass
class ToolGuardrail:
    """Thin tool guardrail evaluated before (``stage='input'``) or after (``stage='output'``) a tool call.

    - For ``stage='input'``: ``check`` receives ``(request,)`` or ``(request, state)``.
    - For ``stage='output'``: ``check`` receives ``(outcome,)``, ``(request, outcome)``,
      or ``(request, outcome, state)``.
    """

    check: Callable[..., Any]
    name: Optional[str] = None
    tool_names: Optional[Sequence[str]] = None
    stage: Literal["input", "output"] = "input"

    def __post_init__(self) -> None:
        if self.stage not in ("input", "output"):
            raise ValueError(
                f"ToolGuardrail.stage must be 'input' or 'output', got {self.stage!r}"
            )

    @property
    def guardrail_name(self) -> str:
        return self.name or getattr(self.check, "__name__", "tool_guardrail")

    def matches(self, tool_name: str) -> bool:
        if self.tool_names is None:
            return True
        return tool_name in self.tool_names

    async def validate_input(
        self, request: ToolCallRequest, state: "RunState"
    ) -> None:
        if self.stage != "input" or not self.matches(request.name):
            return
        try:
            result = await _invoke_check(self.check, request, state)
        except GuardrailViolation:
            raise
        _interpret_check_result(
            result, guardrail_name=self.guardrail_name, stage="tool_input"
        )

    async def validate_output(
        self,
        request: ToolCallRequest,
        outcome: ToolCallOutcome,
        state: "RunState",
    ) -> None:
        if self.stage != "output" or not self.matches(request.name):
            return
        arity = _count_positional_params(self.check)
        try:
            if arity <= 1:
                raw = self.check(outcome)
            elif arity == 2:
                raw = self.check(request, outcome)
            else:
                raw = self.check(request, outcome, state)
            if inspect.isawaitable(raw):
                raw = await raw
        except GuardrailViolation:
            raise
        _interpret_check_result(
            raw, guardrail_name=self.guardrail_name, stage="tool_output"
        )


def _coerce_input_guardrail(item: Union[InputGuardrail, Callable[..., Any]]) -> InputGuardrail:
    if isinstance(item, InputGuardrail):
        return item
    if callable(item):
        return InputGuardrail(check=item)
    raise TypeError(f"Expected InputGuardrail or callable, got {type(item).__name__}")


def _coerce_output_guardrail(item: Union[OutputGuardrail, Callable[..., Any]]) -> OutputGuardrail:
    if isinstance(item, OutputGuardrail):
        return item
    if callable(item):
        return OutputGuardrail(check=item)
    raise TypeError(f"Expected OutputGuardrail or callable, got {type(item).__name__}")


def _coerce_tool_guardrail(item: Union[ToolGuardrail, Callable[..., Any]]) -> ToolGuardrail:
    if isinstance(item, ToolGuardrail):
        return item
    if callable(item):
        return ToolGuardrail(check=item)
    raise TypeError(f"Expected ToolGuardrail or callable, got {type(item).__name__}")


class GuardrailMiddleware(Middleware):
    """Unified input, output, and tool guardrail enforcement inside MiddlewareChain."""

    _MAX_TRACKED_USER_KEYS = 512

    def __init__(
        self,
        *,
        input_guardrails: Optional[Sequence[Union[InputGuardrail, Callable[..., Any]]]] = None,
        output_guardrails: Optional[Sequence[Union[OutputGuardrail, Callable[..., Any]]]] = None,
        tool_guardrails: Optional[Sequence[Union[ToolGuardrail, Callable[..., Any]]]] = None,
    ) -> None:
        self.input_guardrails: Tuple[InputGuardrail, ...] = tuple(
            _coerce_input_guardrail(g) for g in (input_guardrails or ())
        )
        self.output_guardrails: Tuple[OutputGuardrail, ...] = tuple(
            _coerce_output_guardrail(g) for g in (output_guardrails or ())
        )
        self.tool_guardrails: Tuple[ToolGuardrail, ...] = tuple(
            _coerce_tool_guardrail(g) for g in (tool_guardrails or ())
        )
        self._checked_keys_order: Deque[Tuple[str, int]] = deque()
        self._checked_keys_set: Set[Tuple[str, int]] = set()

    def _mark_user_checked(self, key: Tuple[str, int]) -> bool:
        """Return True if ``key`` was newly marked; False if already validated."""
        if key in self._checked_keys_set:
            return False
        self._checked_keys_set.add(key)
        self._checked_keys_order.append(key)
        while len(self._checked_keys_order) > self._MAX_TRACKED_USER_KEYS:
            evicted = self._checked_keys_order.popleft()
            self._checked_keys_set.discard(evicted)
        return True

    async def _run_input_checks(
        self, state: "RunState", request: ModelCallRequest
    ) -> None:
        if not self.input_guardrails:
            return
        user_msg = _find_latest_user_message(request.messages)
        if user_msg is None:
            return
        run_id = getattr(state, "run_id", "") or ""
        key = (run_id, id(user_msg))
        if not self._mark_user_checked(key):
            return
        text = _extract_message_text(getattr(user_msg, "content", None))
        for guardrail in self.input_guardrails:
            await guardrail.validate(text, state)

    async def _run_output_checks(self, state: "RunState", output: Any) -> None:
        for guardrail in self.output_guardrails:
            await guardrail.validate(output, state)

    async def wrap_model_call(
        self,
        state: "RunState",
        request: ModelCallRequest,
        call_next: ModelCallNext,
    ) -> Any:
        await self._run_input_checks(state, request)

        pre_call_len = len(request.messages)
        response = await call_next(request)
        if not self.output_guardrails:
            return response

        # Non-streaming ModelResponse
        if isinstance(response, ModelResponse):
            # Only inspect assistant messages appended by THIS call so a swapped
            # ModelCallRequest or stale prior-turn tool_calls can never bypass output checks.
            new_asst = _find_latest_assistant_message(request.messages[pre_call_len:])
            has_tool_calls = bool(
                response.finish_reason == "tool_calls"
                or (new_asst is not None and getattr(new_asst, "tool_calls", None))
            )
            if not has_tool_calls:
                output_value = (
                    response.parsed
                    if getattr(response, "parsed", None) is not None
                    else response.content
                )
                await self._run_output_checks(state, output_value)
            return response

        # Streaming async iterator: buffer until stream finishes so a blocked
        # output never leaks disallowed chunks downstream.
        if hasattr(response, "__aiter__"):
            async def _guarded_stream() -> AsyncIterator[Any]:
                buffered: List[Any] = []
                text_parts: List[str] = []
                saw_tool_finish = False
                async for chunk in response:
                    buffered.append(chunk)
                    if isinstance(chunk, ModelResponse):
                        if chunk.content:
                            text_parts.append(str(chunk.content))
                        if chunk.finish_reason == "tool_calls":
                            saw_tool_finish = True

                new_asst = _find_latest_assistant_message(
                    request.messages[pre_call_len:]
                )
                has_tool_calls = saw_tool_finish or bool(
                    new_asst is not None and getattr(new_asst, "tool_calls", None)
                )
                if not has_tool_calls:
                    output_text = "".join(text_parts)
                    if not output_text and new_asst is not None:
                        output_text = _extract_message_text(
                            getattr(new_asst, "content", None)
                        )
                    await self._run_output_checks(state, output_text)

                for chunk in buffered:
                    yield chunk

            return _guarded_stream()

        return response

    async def wrap_tool_call(
        self,
        state: "RunState",
        request: ToolCallRequest,
        call_next: ToolCallNext,
    ) -> ToolCallOutcome:
        if not self.tool_guardrails:
            return await call_next(request)

        for guardrail in self.tool_guardrails:
            if guardrail.stage == "input":
                await guardrail.validate_input(request, state)

        outcome = await call_next(request)

        for guardrail in self.tool_guardrails:
            if guardrail.stage == "output":
                await guardrail.validate_output(request, outcome, state)

        return outcome


__all__ = [
    "GuardrailMiddleware",
    "GuardrailStage",
    "GuardrailViolation",
    "InputGuardrail",
    "OutputGuardrail",
    "ToolGuardrail",
]
