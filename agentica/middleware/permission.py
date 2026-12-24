# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: PermissionMiddleware, ApprovalHandler Protocol, and PermissionPolicy ordering.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Literal,
    Optional,
    Protocol,
    Tuple,
    Union,
    runtime_checkable,
)

from agentica.agent.permissions import (
    PERMISSION_MODES,
    sandbox_should_be_enabled,
    validate_permission_mode,
)
from agentica.middleware.base import (
    Middleware,
    ToolCallNext,
    ToolCallOutcome,
    ToolCallRequest,
)

if TYPE_CHECKING:
    from agentica.run.state import RunState

PermissionPolicy = Literal["read-only", "auto", "allow-all"]

# Ordered most-restrictive to least-restrictive (shared by SDK, CLI, Gateway, Cron).
PERMISSION_POLICY_ORDER: Tuple[PermissionPolicy, ...] = (
    "read-only",
    "auto",
    "allow-all",
)

_VALID_APPROVAL_DECISIONS = frozenset(
    {"allow", "allow_prefix", "deny", "deny_prefix"}
)
_ALLOW_DECISIONS = frozenset({"allow", "allow_prefix"})


def permission_policy_rank(policy: str) -> int:
    """Return strictness rank (0 = read-only, 1 = auto, 2 = allow-all)."""
    validate_permission_mode(policy)
    return PERMISSION_POLICY_ORDER.index(policy)  # type: ignore[arg-type]


def is_policy_stricter_or_equal(candidate: str, ceiling: str) -> bool:
    """Return True when ``candidate`` is at least as restrictive as ``ceiling``."""
    return permission_policy_rank(candidate) <= permission_policy_rank(ceiling)


@runtime_checkable
class ApprovalHandler(Protocol):
    """Protocol for custom tool-call approval handlers.

    Implementations may be sync or async callables accepting a
    ``ToolCallRequest`` and returning either:
    - a decision string: ``"allow"`` | ``"allow_prefix"`` | ``"deny"`` | ``"deny_prefix"``
    - a boolean: ``True`` (allow) or ``False`` (deny)
    """

    def __call__(
        self, request: ToolCallRequest
    ) -> Union[str, bool, Awaitable[Union[str, bool]]]: ...


def _normalize_decision(raw: Any) -> str:
    if isinstance(raw, bool):
        return "allow" if raw else "deny"
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned in _VALID_APPROVAL_DECISIONS:
            return cleaned
    return "deny"


def _is_read_only_tool_call(request: ToolCallRequest) -> bool:
    """Return True only when the target tool is explicitly marked read-only and non-destructive."""
    fc = request.function_call
    fn = getattr(fc, "function", None) if fc is not None else None
    if fn is None:
        return False
    if getattr(fn, "is_destructive", False):
        return False
    return bool(getattr(fn, "is_read_only", False))


def _is_destructive_tool_call(request: ToolCallRequest) -> bool:
    fc = request.function_call
    fn = getattr(fc, "function", None) if fc is not None else None
    return bool(getattr(fn, "is_destructive", False)) if fn is not None else False


async def _invoke_handler(
    handler: ApprovalHandler, request: ToolCallRequest
) -> str:
    try:
        raw = handler(request)
        if inspect.isawaitable(raw):
            raw = await raw
    except Exception:
        return "deny"
    return _normalize_decision(raw)


@dataclass
class PermissionMiddleware(Middleware):
    """Configure tool permission tier, auto-review, sandbox policy, and approval handler.

    Works both when mounted on an ``Agent`` (via ``configure_agent``) and when
    passed directly to stateless ``agent_loop(..., middleware=[...])``.
    """

    policy: PermissionPolicy = "auto"
    auto_review: bool = True
    auto_review_timeout: float = 20.0
    handler: Optional[ApprovalHandler] = None
    sandbox_policy: Optional[Any] = None
    _approve_fn: Optional[Callable[[Any], Awaitable[str]]] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        validate_permission_mode(self.policy)
        if self.auto_review_timeout < 0:
            raise ValueError(
                f"auto_review_timeout must be >= 0, got {self.auto_review_timeout!r}"
            )
        if self.handler is not None:
            self._approve_fn = self._build_approve_fn()

    def _build_approve_fn(self) -> Callable[[Any], Awaitable[str]]:
        handler = self.handler
        assert handler is not None

        async def _approve(fc: Any) -> str:
            req = ToolCallRequest(
                call_id=getattr(fc, "call_id", None) or "",
                name=getattr(getattr(fc, "function", None), "name", ""),
                args=dict(getattr(fc, "arguments", None) or {}),
                function_call=fc,
            )
            return await _invoke_handler(handler, req)

        return _approve

    def configure_agent(self, agent: Any) -> None:
        tool_cfg = getattr(agent, "tool_config", None)
        if tool_cfg is not None:
            tool_cfg.permission_mode = self.policy
            tool_cfg.enable_auto_review = self.auto_review
            tool_cfg.auto_review_timeout = self.auto_review_timeout

        if self.sandbox_policy is not None:
            from agentica.agent.config import SandboxConfig

            if isinstance(self.sandbox_policy, SandboxConfig):
                agent.sandbox_config = self.sandbox_policy
            elif isinstance(self.sandbox_policy, dict):
                sb = getattr(agent, "sandbox_config", None)
                if sb is not None:
                    for key, value in self.sandbox_policy.items():
                        if hasattr(sb, key):
                            setattr(sb, key, value)
            else:
                agent.sandbox_config = self.sandbox_policy
        else:
            sb = getattr(agent, "sandbox_config", None)
            if sb is not None:
                sb.enabled = sandbox_should_be_enabled(self.policy)

        if self.handler is not None:
            if self._approve_fn is None:
                self._approve_fn = self._build_approve_fn()
            agent.approve = self._approve_fn

    async def wrap_tool_call(
        self,
        state: "RunState",
        request: ToolCallRequest,
        call_next: ToolCallNext,
    ) -> ToolCallOutcome:
        # When mounted on an Agent via configure_agent(), ToolExecutor already
        # enforces Agent permission_mode / agent.approve. Avoid double prompts.
        target_agent = getattr(state, "_target_agent", None)
        if target_agent is not None:
            if (
                self._approve_fn is not None
                and getattr(target_agent, "approve", None) is self._approve_fn
            ):
                return await call_next(request)
            if self.handler is None:
                return await call_next(request)

        # Stateless agent_loop() (or Agent where configure_agent did not wire approve):
        if self.policy == "allow-all":
            return await call_next(request)

        if self.policy == "read-only":
            if _is_read_only_tool_call(request):
                return await call_next(request)
            if self.handler is not None:
                decision = await _invoke_handler(self.handler, request)
                if decision in _ALLOW_DECISIONS:
                    return await call_next(request)
                from agentica.agent.approvals import DENIED_TOOL_RESULT

                return ToolCallOutcome(
                    result=DENIED_TOOL_RESULT,
                    is_error=True,
                    short_circuited=True,
                )
            return ToolCallOutcome(
                result=(
                    f"Tool call '{request.name}' denied by 'read-only' permission policy "
                    "(only read-only tools may run without an approval handler)."
                ),
                is_error=True,
                short_circuited=True,
            )

        # policy == "auto"
        if self.handler is not None:
            decision = await _invoke_handler(self.handler, request)
            if decision in _ALLOW_DECISIONS:
                return await call_next(request)
            from agentica.agent.approvals import DENIED_TOOL_RESULT

            return ToolCallOutcome(
                result=DENIED_TOOL_RESULT,
                is_error=True,
                short_circuited=True,
            )

        if _is_destructive_tool_call(request):
            return ToolCallOutcome(
                result=(
                    f"Destructive tool call '{request.name}' denied under 'auto' "
                    "permission policy (no approval handler configured)."
                ),
                is_error=True,
                short_circuited=True,
            )
        return await call_next(request)


__all__ = [
    "ApprovalHandler",
    "PERMISSION_MODES",
    "PERMISSION_POLICY_ORDER",
    "PermissionMiddleware",
    "PermissionPolicy",
    "is_policy_stricter_or_equal",
    "permission_policy_rank",
    "validate_permission_mode",
]
