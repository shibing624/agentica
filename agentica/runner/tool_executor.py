# -*- encoding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Dedicated tool-call executor decoupled from the LLM Model layer.

Handles concurrency-split execution (parallel read-only/safe segments, serial
unsafe calls), user approvals, input/output guardrails, secret redaction,
multimodal tool results, Layer-0 result spilling / batch budgets, lifecycle
hooks, and tool-call limit enforcement.
"""
import asyncio
import collections.abc
import inspect
import json
import re
from pathlib import Path
from types import GeneratorType
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Union,
)

from agentica.agent.hooks import RunHooks, _CompositeRunHooks
from agentica.middleware.base import (
    MiddlewareChain,
    ToolCallOutcome,
    ToolCallRequest,
)
from agentica.middleware.guardrail import GuardrailViolation
from agentica.model.media import (
    MAX_FRAME_BYTES,
    MIME_BY_EXT,
    decode_image_item,
    get_image_type,
    is_multimodal_tool_result,
    multimodal_text_summary,
    save_session_frame,
    session_frame_url,
)
from agentica.model.message import Message
from agentica.model.response import ModelResponse, ModelResponseEvent
from agentica.run.response import AgentCancelledError
from agentica.run.state import RunState, get_current_run_state
from agentica.security.redact import (
    redact_sensitive_text,
    redact_streamed_text_enabled,
    redact_tool_outputs_enabled,
)
from agentica.tools.base import (
    Function,
    FunctionCall,
    ToolCallException,
    get_function_call_for_tool_call,
    unknown_tool_error,
)
from agentica.tools.helpers import ToolDisplayOutput
from agentica.utils.log import logger
from agentica.utils.timer import Timer

if TYPE_CHECKING:
    from agentica.model.base import Model


_STREAM_REDACTION_MAX_BUFFER_CHARS = 4096
_STREAM_REDACTION_TAIL_CHARS = 512
_STREAM_PRIVATE_KEY_BEGIN_RE = re.compile(r"-----BEGIN[A-Z ]*PRIVATE KEY-----")
_STREAM_PRIVATE_KEY_END_RE = re.compile(r"-----END[A-Z ]*PRIVATE KEY-----")


def _extract_analyze_image_sources(function_call: FunctionCall) -> List[str]:
    args = function_call.arguments
    if not isinstance(args, dict):
        return []
    raw = args.get("images")
    items = [raw] if isinstance(raw, str) else list(raw) if isinstance(raw, list) else []
    return [str(item).strip() for item in items if str(item or "").strip()]


def _cache_analyze_image_files(
    sources: List[str],
    owner: str,
    session_id: str,
    *,
    work_dir: Optional[str] = None,
) -> Dict[str, str]:
    """Persist local ``analyze_image`` inputs so previews survive temp-dir cleanup."""
    cached: Dict[str, str] = {}
    for source in sources:
        if source in cached or source.startswith(("http://", "https://")):
            continue
        path = Path(source).expanduser()
        if not path.is_absolute() and work_dir:
            path = Path(work_dir) / path
        try:
            if not path.is_file():
                continue
            size = path.stat().st_size
            if size == 0 or size > MAX_FRAME_BYTES:
                continue
            raw_bytes = path.read_bytes()
        except OSError:
            continue
        img_type = get_image_type(raw_bytes)
        if not img_type:
            continue
        mime = MIME_BY_EXT.get("jpg" if img_type == "jpeg" else img_type)
        if not mime:
            continue
        try:
            fid, _ = save_session_frame(owner, session_id, raw_bytes, mime)
        except OSError:
            continue
        cached[source] = session_frame_url(session_id, fid)
    return cached

_SHELL_TOOL_NAMES = frozenset({"execute", "bash", "shell", "run_command"})
_DEFAULT_TOOL_TIMEOUT = 120.0

ToolEventCallback = Callable[
    [str, FunctionCall, Optional[bool], Optional[float], Optional[str]],
    None,
]


async def _emit_run_hook(
    agent: Any,
    method_name: str,
    awaitable: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> Any:
    """Dispatch a tool-lifecycle hook on behalf of the tool executor.

    Single source of truth lives elsewhere:
    - ``_CompositeRunHooks`` owns fan-out + observer-driven leaf recording.
    - Non-composite single hooks route directly through ``HookRecorder.run``
      so the audit trail is uniform regardless of hook composition.

    The ``metadata`` payload (tool_name / tool_call_id / is_error / elapsed)
    is the audit value for tool events even when the hook itself returns
    None, so it is always recorded.

    Caller MUST gate on ``agent._run_hooks is not None`` before invoking.
    """
    hooks = agent._run_hooks
    if isinstance(hooks, _CompositeRunHooks):
        return await awaitable
    return await agent._hook_recorder.run(
        hooks,
        "run",
        method_name,
        awaitable,
        base_class=RunHooks,
        metadata=metadata,
    )


def _redact_unterminated_private_key_block(text: str) -> str:
    """Force-redact any unterminated PEM private-key block, plus full secret
    redaction on the surrounding text.

    This is the *unconditional* safety floor — it runs regardless of the
    ``AGENTICA_REDACT_TOOL_OUTPUTS`` toggle so a leaking private key can
    never reach the LLM context, even when the user has disabled general
    redaction to preserve byte-exact tool round-trips.
    """
    key_begin = _STREAM_PRIVATE_KEY_BEGIN_RE.search(text)
    if key_begin and not _STREAM_PRIVATE_KEY_END_RE.search(text, key_begin.end()):
        prefix = redact_sensitive_text(text[: key_begin.start()]) or ""
        return prefix + "***REDACTED_PRIVATE_KEY***"
    return redact_sensitive_text(text) or ""


def _maybe_redact_tool_output(text: str) -> str:
    """Apply the safety floor unconditionally; full redaction only when enabled.

    Without the toggle, we still scan for and mask unterminated private-key
    blocks (a hard floor — those are never legitimate), but ordinary text
    flows through verbatim so ``read_file`` -> ``apply_patch`` round-trips
    keep working.
    """
    key_begin = _STREAM_PRIVATE_KEY_BEGIN_RE.search(text)
    if key_begin and not _STREAM_PRIVATE_KEY_END_RE.search(text, key_begin.end()):
        prefix_text = text[: key_begin.start()]
        if redact_tool_outputs_enabled():
            prefix_text = redact_sensitive_text(prefix_text) or ""
        return prefix_text + "***REDACTED_PRIVATE_KEY***"
    if redact_tool_outputs_enabled():
        return redact_sensitive_text(text) or ""
    return text


def _take_redactable_stream_text(buffer: str, final: bool = False) -> tuple[str, str]:
    """Return text that can be redacted and streamed without splitting secrets."""
    if not buffer:
        return "", ""
    if final:
        return _redact_unterminated_private_key_block(buffer), ""

    key_begin = _STREAM_PRIVATE_KEY_BEGIN_RE.search(buffer)
    if key_begin and not _STREAM_PRIVATE_KEY_END_RE.search(buffer, key_begin.end()):
        prefix = buffer[: key_begin.start()]
        if prefix:
            return redact_sensitive_text(prefix) or "", buffer[key_begin.start() :]
        return "", buffer

    newline_idx = max(buffer.rfind("\n"), buffer.rfind("\r"))
    if newline_idx >= 0:
        split_at = newline_idx + 1
        return redact_sensitive_text(buffer[:split_at]) or "", buffer[split_at:]

    if len(buffer) <= _STREAM_REDACTION_MAX_BUFFER_CHARS:
        return "", buffer

    split_limit = max(0, len(buffer) - _STREAM_REDACTION_TAIL_CHARS)
    split_at = -1
    for idx in range(split_limit - 1, -1, -1):
        if buffer[idx].isspace():
            split_at = idx + 1
            break
    if split_at <= 0:
        split_at = split_limit
    return redact_sensitive_text(buffer[:split_at]) or "", buffer[split_at:]


def _spill_session_id(agent: Optional[Any], fallback_session_id: Optional[str] = None) -> str:
    """Directory a spilled tool result belongs to.

    Keyed by session, never by run: a run id is a fresh uuid per turn, so
    it scatters one conversation's spills across as many directories as it
    had turns and leaves nothing that can be found again or cleaned up.
    """
    return (
        (agent.session_id if agent is not None else None)
        or fallback_session_id
        or "default"
    )


def _spill_user_id(agent: Optional[Any], fallback_user_id: Optional[str] = None) -> Optional[str]:
    """Tenant partition for spilled results, so two agents sharing a cwd
    cannot read each other's output. None falls back to "default"."""
    if agent is not None and getattr(agent, "workspace", None) is not None:
        return agent.workspace.user_id
    return fallback_user_id


class ToolExecutor:
    """Executes tool calls with concurrency splitting, approvals, guardrails,
    redaction, spilling, lifecycle hooks, and tool-call limit enforcement.

    Can be constructed either directly with explicit dependencies (standalone
    use in Runner / tests) or bound to a ``Model`` instance via
    ``ToolExecutor(model)`` / ``ToolExecutor.from_model(model)``.
    """

    def __init__(
        self,
        model: Optional["Model"] = None,
        *,
        functions: Optional[Dict[str, Function]] = None,
        agent: Optional[Any] = None,
        run_hooks: Optional[Any] = None,
        tool_input_guardrails: Optional[List[Any]] = None,
        tool_output_guardrails: Optional[List[Any]] = None,
        approve_fn: Optional[Callable[[FunctionCall], Any]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
        session_log: Optional[Any] = None,
        max_concurrent_tools: Optional[int] = None,
        tool_call_limit: Optional[int] = None,
        default_timeout: float = _DEFAULT_TOOL_TIMEOUT,
        supports_images: Optional[bool] = None,
        context_window: Optional[int] = None,
        model_id: Optional[str] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        on_limit_reached: Optional[Callable[[], None]] = None,
        middleware_chain: Optional[MiddlewareChain] = None,
        run_state: Optional[RunState] = None,
    ) -> None:
        self.model = model
        self._explicit_agent = agent
        self._explicit_run_hooks = run_hooks
        self._explicit_input_guardrails = tool_input_guardrails
        self._explicit_output_guardrails = tool_output_guardrails
        self._explicit_approve_fn = approve_fn
        self._explicit_is_cancelled = is_cancelled
        self._explicit_session_log = session_log
        self._on_limit_reached = on_limit_reached
        self._explicit_middleware_chain = middleware_chain
        self._explicit_run_state = run_state

        self.functions: Optional[Dict[str, Function]] = (
            functions if functions is not None else (model.functions if model is not None else None)
        )
        self.max_concurrent_tools: int = (
            max_concurrent_tools
            if max_concurrent_tools is not None
            else (model.max_concurrent_tools if model is not None else 10)
        )
        self.tool_call_limit: Optional[int] = (
            tool_call_limit
            if tool_call_limit is not None
            else (model.tool_call_limit if model is not None else None)
        )
        self.default_timeout: float = default_timeout
        self.supports_images: bool = (
            supports_images
            if supports_images is not None
            else bool(model.supports_images if model is not None else False)
        )
        self.context_window: int = (
            context_window
            if context_window is not None
            else (model.context_window if (model is not None and model.context_window) else 128_000)
        )
        self.model_id: str = (
            model_id if model_id is not None else (model.id if model is not None else "unknown")
        )
        self.user_id: Optional[str] = (
            user_id if user_id is not None else (model.user_id if model is not None else None)
        )
        self.session_id: Optional[str] = (
            session_id if session_id is not None else (model.session_id if model is not None else None)
        )
        self.metrics: Dict[str, Any] = (
            metrics if metrics is not None else (model.metrics if model is not None else {})
        )

        # Standalone state when not bound to a Model / ModelRunState.
        self.function_call_stack: List[FunctionCall] = []
        self.failed_call_counts: Dict[str, int] = {}
        self.limit_reached: bool = False

    @classmethod
    def from_model(cls, model: "Model") -> "ToolExecutor":
        """Create a ToolExecutor bound to an existing Model instance."""
        return cls(model=model)

    # ── Dependency resolution helpers ────────────────────────────────────────

    def _resolve_agent(self) -> Optional[Any]:
        if self._explicit_agent is not None:
            return self._explicit_agent
        if self.model is not None and self.model._agent_ref is not None:
            return self.model._agent_ref()
        return None

    def _get_function_call_stack(self) -> List[FunctionCall]:
        if self.model is not None:
            return self.model._get_function_call_stack()
        return self.function_call_stack

    def _get_failed_call_counts(self) -> Dict[str, int]:
        if self.model is not None:
            return self.model._get_failed_call_counts()
        return self.failed_call_counts

    def _is_cancelled(self, agent: Optional[Any], fc: FunctionCall) -> bool:
        if fc.function.interrupt_behavior != "cancel":
            return False
        if self._explicit_is_cancelled is not None:
            return bool(self._explicit_is_cancelled())
        return agent is not None and bool(getattr(agent, "_cancelled", False))

    def _resolve_approve_fn(self, agent: Optional[Any]) -> Optional[Callable[[FunctionCall], Any]]:
        if self._explicit_approve_fn is not None:
            return self._explicit_approve_fn
        if agent is not None:
            return getattr(agent, "approve", None)
        return None

    def _resolve_session_log(self, agent: Optional[Any]) -> Optional[Any]:
        if self._explicit_session_log is not None:
            return self._explicit_session_log
        if agent is not None:
            return getattr(agent, "_session_log", None)
        return None

    def _resolve_middleware_chain(
        self, agent: Optional[Any]
    ) -> Optional[MiddlewareChain]:
        if self._explicit_middleware_chain is not None:
            return self._explicit_middleware_chain
        if agent is not None:
            chain = getattr(agent, "_middleware_chain", None)
            if chain is not None:
                return chain
            mws = getattr(agent, "middleware", None)
            if mws:
                return MiddlewareChain(mws)
        return None

    def _resolve_run_state(self, agent: Optional[Any]) -> RunState:
        if self._explicit_run_state is not None:
            return self._explicit_run_state
        current = get_current_run_state()
        if current is not None:
            return current
        if agent is not None:
            active = getattr(agent, "_active_run_state", None)
            if active is not None:
                return active
        return RunState(_target_agent=agent)

    def _has_input_guardrails(self, agent: Optional[Any]) -> bool:
        if self._explicit_input_guardrails:
            return True
        return agent is not None and bool(getattr(agent, "tool_input_guardrails", None))

    def _has_output_guardrails(self, agent: Optional[Any]) -> bool:
        if self._explicit_output_guardrails:
            return True
        return agent is not None and bool(getattr(agent, "tool_output_guardrails", None))

    async def _run_input_guardrails(
        self, agent: Optional[Any], fc: FunctionCall
    ) -> Optional[str]:
        if not self._has_input_guardrails(agent):
            return None
        fc_args = json.dumps(fc.arguments) if fc.arguments else None
        if self._explicit_input_guardrails:
            from agentica.guardrails.tool import (
                ToolContext,
                ToolInputGuardrailData,
                run_tool_input_guardrails,
            )

            try:
                data = ToolInputGuardrailData(
                    context=ToolContext(
                        tool_name=fc.function.name,
                        tool_arguments=fc_args,
                        tool_call_id=fc.call_id,
                        agent=agent,
                    ),
                    agent=agent,
                )
                result = await run_tool_input_guardrails(data, self._explicit_input_guardrails)
                if result.is_reject_content():
                    return result.get_reject_message()
            except Exception as e:
                logger.warning(f"Tool input guardrail error for '{fc.function.name}': {e}")
            return None

        from agentica.guardrails.tool import check_input_guardrails

        return await check_input_guardrails(agent, fc.function.name, fc_args, fc.call_id)

    async def _run_output_guardrails(
        self, agent: Optional[Any], fc: FunctionCall
    ) -> Optional[str]:
        if not self._has_output_guardrails(agent):
            return None
        fc_args = json.dumps(fc.arguments) if fc.arguments else None
        if self._explicit_output_guardrails:
            from agentica.guardrails.tool import (
                ToolContext,
                ToolOutputGuardrailData,
                run_tool_output_guardrails,
            )

            try:
                data = ToolOutputGuardrailData(
                    context=ToolContext(
                        tool_name=fc.function.name,
                        tool_arguments=fc_args,
                        tool_call_id=fc.call_id,
                        agent=agent,
                    ),
                    agent=agent,
                    output=fc.result,
                )
                result = await run_tool_output_guardrails(data, self._explicit_output_guardrails)
                if result.is_reject_content():
                    return result.get_reject_message()
            except Exception as e:
                logger.warning(f"Tool output guardrail error for '{fc.function.name}': {e}")
            return None

        from agentica.guardrails.tool import check_output_guardrails

        return await check_output_guardrails(
            agent, fc.function.name, fc_args, fc.call_id, fc.result
        )

    async def _dispatch_hook(
        self,
        agent: Optional[Any],
        method_name: str,
        *,
        tool_name: str,
        tool_call_id: str,
        tool_args: Any,
        result: Any = None,
        is_error: Optional[bool] = None,
        elapsed: Optional[float] = None,
    ) -> None:
        if self._explicit_run_hooks is not None:
            hooks = self._explicit_run_hooks
            if method_name == "on_tool_start":
                await hooks.on_tool_start(
                    agent=agent,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    tool_args=tool_args,
                )
            elif method_name == "on_tool_end":
                await hooks.on_tool_end(
                    agent=agent,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    tool_args=tool_args,
                    result=result,
                    is_error=bool(is_error),
                    elapsed=elapsed or 0.0,
                )
            return

        if agent is None or not hasattr(agent, "_run_hooks") or agent._run_hooks is None:
            return

        if method_name == "on_tool_start":
            await _emit_run_hook(
                agent,
                "on_tool_start",
                agent._run_hooks.on_tool_start(
                    agent=agent,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    tool_args=tool_args,
                ),
                metadata={
                    "tool_name": tool_name,
                    "tool_call_id": tool_call_id,
                },
            )
        elif method_name == "on_tool_end":
            await _emit_run_hook(
                agent,
                "on_tool_end",
                agent._run_hooks.on_tool_end(
                    agent=agent,
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    tool_args=tool_args,
                    result=result,
                    is_error=bool(is_error),
                    elapsed=elapsed or 0.0,
                ),
                metadata={
                    "tool_name": tool_name,
                    "tool_call_id": tool_call_id,
                    "is_error": bool(is_error),
                    "tool_elapsed": elapsed or 0.0,
                },
            )

    # ── Public API ───────────────────────────────────────────────────────────

    @staticmethod
    def refused_tool_result(
        tool_call: Dict[str, Any], reason: str, role: str = "tool"
    ) -> Message:
        """Build an error tool Message answering a call refused before it ran."""
        return Message(
            role=role,
            tool_call_id=tool_call.get("id"),
            tool_name=tool_call["function"]["name"],
            content=reason,
            tool_call_error=True,
        )

    def prepare_function_calls(
        self,
        assistant_message: Message,
        messages: List[Message],
        tool_role: str = "tool",
    ) -> List[FunctionCall]:
        """Resolve tool calls on ``assistant_message``; append refusals inline."""
        function_calls_to_run: List[FunctionCall] = []
        refuse = (
            self.model.refused_tool_result
            if self.model is not None
            else self.refused_tool_result
        )
        for tool_call in assistant_message.tool_calls or ():
            fc = get_function_call_for_tool_call(tool_call, self.functions)
            if fc is None:
                messages.append(
                    refuse(
                        tool_call,
                        unknown_tool_error(tool_call["function"]["name"], self.functions),
                        tool_role,
                    )
                )
                continue
            if fc.error is not None:
                messages.append(refuse(tool_call, fc.error, tool_role))
                continue
            function_calls_to_run.append(fc)
        return function_calls_to_run

    async def run_function_calls(
        self,
        function_calls: List[FunctionCall],
        function_call_results: List[Message],
        tool_role: str = "tool",
        tool_event_callback: Optional[ToolEventCallback] = None,
    ) -> AsyncIterator[ModelResponse]:
        """Execute tool calls, managing ``ModelRunState`` when bound to a Model."""
        token = None
        if self.model is not None and self.model.current_run_state() is None:
            token = self.model.begin_run_state(tool_choice=self.model.tool_choice)
        try:
            async for response in self.execute_impl(
                function_calls=function_calls,
                function_call_results=function_call_results,
                tool_role=tool_role,
                tool_event_callback=tool_event_callback,
            ):
                yield response
        finally:
            if token is not None and self.model is not None:
                state = self.model._get_model_run_state()
                self.model.function_call_stack = list(state.function_call_stack)
                self.model._failed_call_counts = dict(state.failed_call_counts)
                self.model.tool_choice = state.tool_choice
                self.model.reset_run_state(token)

    # Alias for cleaner standalone invocation.
    execute = run_function_calls

    async def execute_impl(
        self,
        function_calls: List[FunctionCall],
        function_call_results: List[Message],
        tool_role: str = "tool",
        tool_event_callback: Optional[ToolEventCallback] = None,
    ) -> AsyncIterator[ModelResponse]:
        """Execute tool calls with concurrency-split execution.

        Strategy (mirrors CC's StreamingToolExecutor):
        - the batch runs in the order the model issued it;
        - consecutive concurrency-safe calls form a segment that runs in
          parallel (``asyncio.gather``); every other call runs alone, after
          everything before it has finished and before anything after it starts.
        - A *bash/execute* error aborts the remaining unsafe calls after it,
          whichever segment the failure happened in.

        Phase 1: Emit tool_call_started events (in order)
        Phase 2: Execute segments in order
        Phase 3: Process results in original order
        """
        function_call_stack = self._get_function_call_stack()
        failed_call_counts = self._get_failed_call_counts()
        agent = self._resolve_agent()

        # Phase 1: Emit started events for all function calls
        for fc in function_calls:
            await self._dispatch_hook(
                agent,
                "on_tool_start",
                tool_name=fc.function.name,
                tool_call_id=fc.call_id or "",
                tool_args=fc.arguments,
            )
            yield ModelResponse(
                content=fc.get_call_str(),
                tool_call={
                    "role": tool_role,
                    "tool_call_id": fc.call_id,
                    "tool_name": fc.function.name,
                    "tool_args": fc.arguments,
                },
                event=ModelResponseEvent.tool_call_started.value,
            )

        # Phase 2: Concurrency-split execution
        timers, exceptions, results = await self._execute_batch(
            function_calls=function_calls,
            agent=agent,
            tool_event_callback=tool_event_callback,
        )

        # Phase 3: Process results in original order
        for i, fc in enumerate(function_calls):
            async for resp in self._process_single_result(
                idx=i,
                function_call=fc,
                raw_result=results[i],
                exc=exceptions[i],
                elapsed=timers[i].elapsed,
                tool_role=tool_role,
                agent=agent,
                failed_call_counts=failed_call_counts,
                function_call_results=function_call_results,
                function_call_stack=function_call_stack,
            ):
                yield resp

        # Post-batch: tool_call_limit and Layer-0 batch budget
        self._enforce_limit_and_budget(
            function_call_stack=function_call_stack,
            function_call_results=function_call_results,
            agent=agent,
        )

    async def _execute_batch(
        self,
        *,
        function_calls: List[FunctionCall],
        agent: Optional[Any],
        tool_event_callback: Optional[ToolEventCallback],
    ) -> tuple[List[Timer], List[Optional[BaseException]], List[bool]]:
        timers = [Timer() for _ in function_calls]
        exceptions: List[Optional[BaseException]] = [None] * len(function_calls)
        results: List[bool] = [False] * len(function_calls)
        started_indices: set[int] = set()

        safe_indices = [i for i, fc in enumerate(function_calls) if fc.is_concurrency_safe()]
        unsafe_indices = [i for i, fc in enumerate(function_calls) if not fc.is_concurrency_safe()]

        if safe_indices or unsafe_indices:
            logger.debug(
                f"[tool-exec] batch: {len(function_calls)} call(s), "
                f"safe={len(safe_indices)} (parallel), "
                f"unsafe={len(unsafe_indices)} (serial)"
            )

        from agentica.agent.approvals import (
            DENIED_TOOL_RESULT,
            approved_by_user,
            approved_file_write,
        )

        sem = (
            asyncio.Semaphore(self.max_concurrent_tools)
            if self.max_concurrent_tools and self.max_concurrent_tools > 0
            else None
        )

        def _notify_tool_event(event: str, idx: int) -> None:
            if tool_event_callback is None:
                return
            fc = function_calls[idx]
            if event == "started":
                tool_event_callback(event, fc, None, None, None)
                return
            ok = results[idx]
            error: Optional[str] = None
            if ok and isinstance(fc.result, str) and fc.result.lstrip().startswith("Error:"):
                ok = False
                error = fc.result
            elif not ok:
                failure = exceptions[idx] or fc.error or fc.result
                if failure is not None:
                    error = str(failure)
            tool_event_callback(event, fc, ok, timers[idx].elapsed, error)

        async def _call_execute(idx: int, fc: FunctionCall) -> Any:
            started_indices.add(idx)
            _notify_tool_event("started", idx)

            async def _raw_execute() -> Any:
                token = approved_by_user.set(fc.skip_hard_safety)
                file_token = approved_file_write.set(fc.file_write_approval)
                try:
                    if fc.function.manages_own_timeout:
                        return await fc.execute()
                    timeout = fc.function.timeout or self.default_timeout
                    return await asyncio.wait_for(fc.execute(), timeout=timeout)
                finally:
                    approved_file_write.reset(file_token)
                    approved_by_user.reset(token)

            middleware_chain = self._resolve_middleware_chain(agent)
            if middleware_chain is None or not middleware_chain.has_wrap_tool_call:
                return await _raw_execute()

            run_state = self._resolve_run_state(agent)
            req = ToolCallRequest(
                call_id=fc.call_id or "",
                name=fc.function.name,
                args=dict(fc.arguments or {}),
                function_call=fc,
            )

            inner_called = False
            orig_raw_ok: Any = False
            orig_outcome_result: Any = None
            orig_outcome_is_err: bool = False

            async def _inner(inner_req: ToolCallRequest) -> ToolCallOutcome:
                nonlocal inner_called, orig_raw_ok, orig_outcome_result, orig_outcome_is_err
                inner_called = True
                if inner_req.args is not None:
                    fc.arguments = dict(inner_req.args)
                ok = await _raw_execute()
                orig_raw_ok = ok
                is_err = not bool(ok)
                display_meta = (
                    fc.result.display_meta
                    if isinstance(fc.result, ToolDisplayOutput)
                    else None
                )
                if (
                    not is_err
                    and (display_meta is None or "exit_code" not in display_meta)
                    and isinstance(fc.result, str)
                    and fc.result.lstrip().startswith("Error:")
                ):
                    is_err = True
                elif (
                    not is_err
                    and display_meta is not None
                    and isinstance(display_meta.get("exit_code"), int)
                    and display_meta["exit_code"] != 0
                ):
                    is_err = True
                orig_outcome_is_err = is_err
                orig_outcome_result = (
                    fc.result
                    if not is_err
                    else (
                        fc.result
                        if isinstance(fc.result, ToolDisplayOutput)
                        else (fc.error if fc.error is not None else fc.result)
                    )
                )
                return ToolCallOutcome(
                    result=orig_outcome_result,
                    is_error=is_err,
                    short_circuited=False,
                )

            outcome = await middleware_chain.wrap_tool_call(run_state, req, _inner)
            if not inner_called and req.args is not None:
                fc.arguments = dict(req.args)
            if isinstance(outcome, ToolCallOutcome):
                if (
                    inner_called
                    and not outcome.short_circuited
                    and outcome.result is orig_outcome_result
                    and outcome.is_error == orig_outcome_is_err
                ):
                    return orig_raw_ok
                result_changed = (
                    not inner_called
                    or outcome.short_circuited
                    or outcome.result is not orig_outcome_result
                )
                if outcome.is_error:
                    if result_changed:
                        fc.result = outcome.result
                    fc.error = (
                        str(outcome.result)
                        if outcome.result is not None
                        else (fc.error or "Tool call failed")
                    )
                    return False
                if result_changed:
                    fc.result = outcome.result
                fc.error = None
                return True
            fc.result = outcome
            fc.error = None
            return True

        def _mark_cancelled(idx: int) -> None:
            exceptions[idx] = RuntimeError("Tool cancelled by user")
            results[idx] = False
            timers[idx].start()
            timers[idx].stop()

        async def _denied_by_user(idx: int, fc: FunctionCall) -> bool:
            approve_fn = self._resolve_approve_fn(agent)
            if approve_fn is None:
                return False
            try:
                raw_decision = approve_fn(fc)
                decision = (
                    await raw_decision if inspect.isawaitable(raw_decision) else raw_decision
                )
            except Exception:
                decision = "deny"
            if decision not in ("allow", "allow_prefix", "deny", "deny_prefix"):
                decision = "deny"
            session_log = self._resolve_session_log(agent)
            if session_log is not None and (fc.approval_waited or fc.approval_trace):
                payload: Dict[str, Any] = {
                    "tool_call_id": fc.call_id or "",
                    "decision": decision,
                    "tool": fc.function.name,
                }
                if fc.approval_trace:
                    payload.update(
                        {k: v for k, v in fc.approval_trace.items() if v is not None}
                    )
                    payload["decision"] = decision
                session_log.append_event("approval_decision", **payload)
            if decision in ("allow", "allow_prefix"):
                fc.skip_hard_safety = True
                return False
            fc.result = fc.denied_result or DENIED_TOOL_RESULT
            fc.error = fc.result
            results[idx] = False
            exceptions[idx] = None
            return True

        async def _execute_safe(idx: int, fc: FunctionCall) -> None:
            if self._is_cancelled(agent, fc):
                _mark_cancelled(idx)
                return
            if await _denied_by_user(idx, fc):
                return
            reject_msg = await self._run_input_guardrails(agent, fc)
            if reject_msg is not None:
                fc.result = reject_msg
                fc.error = reject_msg
                results[idx] = False
                timers[idx].start()
                timers[idx].stop()
                return

            async def _run_body() -> None:
                timers[idx].start()
                try:
                    results[idx] = await _call_execute(idx, fc)
                    out_reject = await self._run_output_guardrails(agent, fc)
                    if out_reject is not None:
                        fc.result = out_reject
                        fc.error = out_reject
                        results[idx] = False
                except asyncio.TimeoutError:
                    timeout = fc.function.timeout or self.default_timeout
                    exceptions[idx] = TimeoutError(
                        f"Tool '{fc.function.name}' timed out after {timeout}s"
                    )
                    results[idx] = False
                except ToolCallException as tce:
                    exceptions[idx] = tce
                    results[idx] = False
                except AgentCancelledError as exc:
                    exceptions[idx] = exc
                    raise
                except GuardrailViolation as exc:
                    exceptions[idx] = exc
                    raise
                except Exception as exc:
                    exceptions[idx] = exc
                    results[idx] = False
                finally:
                    timers[idx].stop()
                    if idx in started_indices:
                        _notify_tool_event("completed", idx)

            if sem is not None:
                async with sem:
                    await _run_body()
            else:
                await _run_body()

        bash_errored = False

        async def _run_safe_segment(seg: List[int]) -> None:
            nonlocal bash_errored
            gather_results = await asyncio.gather(
                *[_execute_safe(i, function_calls[i]) for i in seg],
                return_exceptions=True,
            )
            for r in gather_results:
                if isinstance(
                    r,
                    (asyncio.CancelledError, AgentCancelledError, GuardrailViolation),
                ):
                    raise r
            for gi, idx in enumerate(seg):
                if isinstance(gather_results[gi], BaseException) and exceptions[idx] is None:
                    exceptions[idx] = gather_results[gi]
                    results[idx] = False
            if any(
                function_calls[i].function.name in _SHELL_TOOL_NAMES and exceptions[i] is not None
                for i in seg
            ):
                bash_errored = True

        async def _run_unsafe(idx: int) -> None:
            nonlocal bash_errored
            fc = function_calls[idx]
            if bash_errored:
                exceptions[idx] = RuntimeError("Cancelled: sibling bash/execute tool errored")
                results[idx] = False
                timers[idx].start()
                timers[idx].stop()
                return
            if self._is_cancelled(agent, fc):
                _mark_cancelled(idx)
                return
            if await _denied_by_user(idx, fc):
                return
            reject_msg = await self._run_input_guardrails(agent, fc)
            if reject_msg is not None:
                fc.result = reject_msg
                fc.error = reject_msg
                results[idx] = False
                timers[idx].start()
                timers[idx].stop()
                return
            timers[idx].start()
            try:
                results[idx] = await _call_execute(idx, fc)
                out_reject = await self._run_output_guardrails(agent, fc)
                if out_reject is not None:
                    fc.result = out_reject
                    fc.error = out_reject
                    results[idx] = False
            except asyncio.TimeoutError:
                timeout = fc.function.timeout or self.default_timeout
                exceptions[idx] = TimeoutError(
                    f"Tool '{fc.function.name}' timed out after {timeout}s"
                )
                results[idx] = False
                if fc.function.name in _SHELL_TOOL_NAMES:
                    bash_errored = True
            except ToolCallException as tce:
                exceptions[idx] = tce
                results[idx] = False
                if fc.function.name in _SHELL_TOOL_NAMES:
                    bash_errored = True
            except AgentCancelledError as exc:
                exceptions[idx] = exc
                raise
            except GuardrailViolation as exc:
                exceptions[idx] = exc
                raise
            except Exception as exc:
                exceptions[idx] = exc
                results[idx] = False
                if fc.function.name in _SHELL_TOOL_NAMES:
                    bash_errored = True
            finally:
                timers[idx].stop()
                if idx in started_indices:
                    _notify_tool_event("completed", idx)

        safe_set = set(safe_indices)
        segment: List[int] = []
        for idx in range(len(function_calls)):
            if idx in safe_set:
                segment.append(idx)
                continue
            if segment:
                await _run_safe_segment(segment)
                segment = []
            await _run_unsafe(idx)
        if segment:
            await _run_safe_segment(segment)

        return timers, exceptions, results

    async def _process_single_result(
        self,
        *,
        idx: int,
        function_call: FunctionCall,
        raw_result: Any,
        exc: Optional[BaseException],
        elapsed: float,
        tool_role: str,
        agent: Optional[Any],
        failed_call_counts: Dict[str, int],
        function_call_results: List[Message],
        function_call_stack: List[FunctionCall],
    ) -> AsyncIterator[ModelResponse]:
        function_call_success = raw_result if not isinstance(raw_result, Exception) else False
        stop_execution_after_tool_call = False
        additional_messages: List[Message] = []

        if exc is not None:
            if isinstance(exc, ToolCallException):
                tce = exc
                if tce.user_message is not None:
                    if isinstance(tce.user_message, str):
                        additional_messages.append(Message(role="user", content=tce.user_message))
                    else:
                        additional_messages.append(tce.user_message)
                if tce.agent_message is not None:
                    if isinstance(tce.agent_message, str):
                        additional_messages.append(
                            Message(role="assistant", content=tce.agent_message)
                        )
                    else:
                        additional_messages.append(tce.agent_message)
                if tce.messages is not None and len(tce.messages) > 0:
                    for m in tce.messages:
                        if isinstance(m, Message):
                            additional_messages.append(m)
                        elif isinstance(m, dict):
                            try:
                                additional_messages.append(Message(**m))
                            except Exception as e:
                                logger.warning(f"Failed to convert dict to Message: {e}")
                if tce.stop_execution:
                    stop_execution_after_tool_call = True
                    for m in additional_messages:
                        m.stop_after_tool_call = True
            else:
                function_call.error = str(exc)
                logger.warning(f"Tool {function_call.function.name} failed: {exc}")

        tool_display_meta = (
            function_call.result.display_meta
            if isinstance(function_call.result, ToolDisplayOutput)
            else None
        )
        function_call_output: Optional[Union[List[Any], str]] = ""
        is_stream_result = isinstance(
            function_call.result, (GeneratorType, collections.abc.Iterator)
        )
        if is_stream_result:
            stream_redact = redact_streamed_text_enabled()
            stream_redaction_buffer = ""
            for item in function_call.result:
                item_text = str(item)
                function_call_output += item_text
                if function_call.function.show_result:
                    if stream_redact:
                        stream_redaction_buffer += item_text
                        redacted_chunk, stream_redaction_buffer = _take_redactable_stream_text(
                            stream_redaction_buffer
                        )
                        if redacted_chunk:
                            yield ModelResponse(content=redacted_chunk)
                    else:
                        yield ModelResponse(content=item_text)
            if (
                function_call.function.show_result
                and stream_redact
                and stream_redaction_buffer
            ):
                redacted_chunk, stream_redaction_buffer = _take_redactable_stream_text(
                    stream_redaction_buffer,
                    final=True,
                )
                if redacted_chunk:
                    yield ModelResponse(content=redacted_chunk)
        else:
            function_call_output = function_call.result
            if is_multimodal_tool_result(function_call_output):
                envelope: Dict[str, Any] = function_call_output  # type: ignore[assignment]
                envelope_images = envelope.get("images") or []
                preview_urls: List[str] = []
                cached_images: Dict[str, str] = {}
                analyze_sources = (
                    _extract_analyze_image_sources(function_call)
                    if function_call.function.name == "analyze_image"
                    else []
                )
                if envelope_images:
                    tool_display_meta = {
                        **(tool_display_meta or {}),
                        "images": list(envelope_images),
                    }
                    frame_agent = self._resolve_agent()
                    frame_sid = (
                        frame_agent.session_id
                        if frame_agent is not None
                        else self.session_id
                    )
                    if frame_sid:
                        frame_owner = (
                            self.user_id
                            or _spill_user_id(frame_agent, self.user_id)
                            or "default"
                        )
                        for img_idx, img in enumerate(envelope_images):
                            decoded = decode_image_item(img)
                            if decoded is None:
                                continue
                            raw_bytes, mime = decoded
                            try:
                                fid, _ = save_session_frame(
                                    frame_owner, frame_sid, raw_bytes, mime
                                )
                            except OSError:
                                continue
                            url = session_frame_url(frame_sid, fid)
                            if url not in preview_urls:
                                preview_urls.append(url)
                            if img_idx < len(analyze_sources):
                                cached_images[analyze_sources[img_idx]] = url
                    if cached_images:
                        tool_display_meta["cached_images"] = cached_images
                preview_hint = (
                    "\nPreview URL (use ![caption](url) in final answer only when showing a key frame): "
                    + ", ".join(preview_urls)
                    if preview_urls
                    else ""
                )
                if self.supports_images:
                    media_message = Message(
                        role="user",
                        content=(envelope.get("text") or "") + preview_hint,
                        images=envelope_images,
                    )
                    media_message._tool_media = True
                    media_message._injected = True
                    media_message._runtime_notice = True
                    additional_messages.append(media_message)
                function_call_output = multimodal_text_summary(envelope)
                if preview_hint and not self.supports_images:
                    function_call_output = f"{function_call_output}{preview_hint}"
            elif (
                function_call.function.name == "analyze_image"
                and function_call_success
            ):
                frame_agent = self._resolve_agent()
                frame_sid = (
                    frame_agent.session_id
                    if frame_agent is not None
                    else self.session_id
                )
                if frame_sid:
                    frame_owner = (
                        self.user_id
                        or _spill_user_id(frame_agent, self.user_id)
                        or "default"
                    )
                    work_dir = frame_agent.work_dir if frame_agent is not None else None
                    cached_images = _cache_analyze_image_files(
                        _extract_analyze_image_sources(function_call),
                        frame_owner,
                        frame_sid,
                        work_dir=work_dir,
                    )
                    if cached_images:
                        tool_display_meta = {
                            **(tool_display_meta or {}),
                            "cached_images": cached_images,
                        }
            elif function_call_output is not None and not isinstance(function_call_output, str):
                function_call_output = str(function_call_output)

        if isinstance(function_call_output, str):
            function_call_output = _maybe_redact_tool_output(function_call_output)
        if function_call.function.show_result and not is_stream_result:
            yield ModelResponse(content=function_call_output)

        # Soft-error detection for builtin tools returning "Error: ..." strings.
        soft_error = (
            function_call_success
            and (tool_display_meta is None or "exit_code" not in tool_display_meta)
            and isinstance(function_call_output, str)
            and function_call_output.lstrip().startswith("Error:")
        )
        if soft_error:
            function_call_success = False

        if function_call_success or soft_error:
            result_content = function_call_output
        else:
            raw_err = function_call.error
            result_content = (
                redact_sensitive_text(raw_err) if isinstance(raw_err, str) else raw_err
            )
        if not function_call_success:
            call_key = (
                f"{function_call.function.name}:"
                f"{json.dumps(function_call.arguments, sort_keys=True, default=str)}"
            )
            failed_call_counts[call_key] = failed_call_counts.get(call_key, 0) + 1
            n_failed = failed_call_counts[call_key]
            if n_failed >= 2 and isinstance(result_content, str):
                result_content += (
                    f"\n\n[Notice: This exact call has failed {n_failed} times "
                    f"this run with the same error. Consider a different approach.]"
                )

        # Layer 0: per-result size bound
        if (
            isinstance(result_content, str)
            and function_call.function.max_result_size_chars is not None
        ):
            try:
                from agentica.compression.tool_result_storage import (
                    can_recover_spill,
                    maybe_persist_result,
                )

                spill_agent = self._resolve_agent()
                result_content = maybe_persist_result(
                    tool_name=function_call.function.name,
                    tool_use_id=function_call.call_id or f"call_{idx}",
                    content=result_content,
                    session_id=_spill_session_id(spill_agent, self.session_id),
                    max_result_size_chars=function_call.function.max_result_size_chars,
                    user_id=_spill_user_id(spill_agent, self.user_id),
                    recoverable=can_recover_spill(self.functions or {}),
                )
            except Exception as persist_err:
                logger.debug(f"Tool result persistence skipped: {persist_err}")

        function_call_result = Message(
            role=tool_role,
            content=result_content,
            tool_call_id=function_call.call_id,
            tool_name=function_call.function.name,
            tool_args=function_call.arguments,
            tool_call_error=not function_call_success,
            stop_after_tool_call=(
                function_call.function.stop_after_tool_call or stop_execution_after_tool_call
            ),
            metrics={"time": elapsed},
        )

        completed_tool_call = function_call_result.model_dump(
            include={
                "content",
                "tool_call_id",
                "tool_name",
                "tool_args",
                "tool_call_error",
                "metrics",
                "created_at",
            }
        )
        if tool_display_meta is not None:
            completed_tool_call["tool_display_meta"] = tool_display_meta
            if "exit_code" in tool_display_meta:
                completed_tool_call["exit_code"] = tool_display_meta["exit_code"]
            if "cached_images" in tool_display_meta:
                completed_tool_call["cached_images"] = tool_display_meta["cached_images"]
        yield ModelResponse(
            content=f"{function_call.get_call_str()} completed in {elapsed:.4f}s.",
            tool_call=completed_tool_call,
            event=ModelResponseEvent.tool_call_completed.value,
        )

        hook_result = (
            function_call_output
            if (function_call_success or soft_error)
            else function_call.error
        )
        await self._dispatch_hook(
            agent,
            "on_tool_end",
            tool_name=function_call.function.name,
            tool_call_id=function_call.call_id or "",
            tool_args=function_call.arguments,
            result=hook_result,
            is_error=not function_call_success,
            elapsed=elapsed,
        )

        tool_times = self.metrics.setdefault("tool_call_times", {})
        tool_times.setdefault(function_call.function.name, []).append(elapsed)

        function_call_results.append(function_call_result)
        if additional_messages:
            function_call_results.extend(additional_messages)
        function_call_stack.append(function_call)

    def _enforce_limit_and_budget(
        self,
        *,
        function_call_stack: List[FunctionCall],
        function_call_results: List[Message],
        agent: Optional[Any],
    ) -> None:
        if self.tool_call_limit and len(function_call_stack) >= self.tool_call_limit:
            self.limit_reached = True
            if self._on_limit_reached is not None:
                self._on_limit_reached()
            elif self.model is not None:
                self.model.deactivate_function_calls()

        try:
            from agentica.compression.manager import (
                compact_token_limit_of,
                working_context_window,
            )
            from agentica.compression.tool_result_storage import (
                can_recover_spill,
                enforce_tool_batch_budget,
            )

            budget_agent = self._resolve_agent() if agent is None else agent
            cap = compact_token_limit_of(budget_agent.tool_config) if budget_agent is not None else None
            enforce_tool_batch_budget(
                function_call_results,
                context_window=working_context_window(self.context_window, cap),
                model_id=self.model_id,
                session_id=_spill_session_id(budget_agent, self.session_id),
                user_id=_spill_user_id(budget_agent, self.user_id),
                recoverable=can_recover_spill(self.functions or {}),
            )
        except Exception as budget_err:
            logger.warning(f"Tool result budget enforcement failed: {budget_err}")

    # ── OpenAI-compatible protocol helpers (delegated from Model) ────────────

    async def handle_tool_calls(
        self,
        assistant_message: Message,
        messages: List[Message],
        model_response: ModelResponse,
        tool_role: str = "tool",
    ) -> Optional[ModelResponse]:
        """Handle tool calls in the assistant message (OpenAI-compatible default)."""
        run_tools = self.model.run_tools if self.model is not None else True
        if assistant_message.tool_calls and run_tools:
            if model_response.content is None:
                model_response.content = ""
            function_call_results: List[Message] = []
            if self.model is not None:
                function_calls_to_run = self.model._prepare_function_calls(
                    assistant_message, messages, tool_role
                )
                async for _ in self.model.run_function_calls(
                    function_calls=function_calls_to_run,
                    function_call_results=function_call_results,
                    tool_role=tool_role,
                ):
                    pass
                if function_call_results:
                    self.model.format_tool_results(
                        function_call_results,
                        messages,
                        self.model._tool_round_metadata(assistant_message, tool_role),
                    )
            else:
                function_calls_to_run = self.prepare_function_calls(
                    assistant_message, messages, tool_role
                )
                async for _ in self.run_function_calls(
                    function_calls=function_calls_to_run,
                    function_call_results=function_call_results,
                    tool_role=tool_role,
                ):
                    pass
                if function_call_results:
                    messages.extend(function_call_results)
            return model_response
        return None

    async def handle_stream_tool_calls(
        self,
        assistant_message: Message,
        messages: List[Message],
        tool_role: str = "tool",
    ) -> AsyncIterator[ModelResponse]:
        """Handle tool calls for response stream (OpenAI-compatible default)."""
        run_tools = self.model.run_tools if self.model is not None else True
        if assistant_message.tool_calls and run_tools:
            function_call_results: List[Message] = []
            if self.model is not None:
                function_calls_to_run = self.model._prepare_function_calls(
                    assistant_message, messages, tool_role
                )
                async for resp in self.model.run_function_calls(
                    function_calls=function_calls_to_run,
                    function_call_results=function_call_results,
                    tool_role=tool_role,
                ):
                    yield resp
                if function_call_results:
                    self.model.format_tool_results(
                        function_call_results,
                        messages,
                        self.model._tool_round_metadata(assistant_message, tool_role),
                    )
            else:
                function_calls_to_run = self.prepare_function_calls(
                    assistant_message, messages, tool_role
                )
                async for resp in self.run_function_calls(
                    function_calls=function_calls_to_run,
                    function_call_results=function_call_results,
                    tool_role=tool_role,
                ):
                    yield resp
                if function_call_results:
                    messages.extend(function_call_results)


__all__ = [
    "ToolExecutor",
    "ToolEventCallback",
    "_emit_run_hook",
    "_maybe_redact_tool_output",
    "_redact_unterminated_private_key_block",
    "_take_redactable_stream_text",
]
