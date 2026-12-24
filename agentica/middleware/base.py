# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Unified onion-model Middleware protocol and MiddlewareChain (SDK v2 Phase 3A).

Middlewares compose cleanly around every LLM call, tool call, message
transformation, emitted event, and run completion:

    middleware=[m1, m2]

    wrap_model_call / wrap_tool_call (onion order):
        m1 enter -> m2 enter -> inner -> m2 exit -> m1 exit

    configure_agent / transform_messages / on_event / on_run_end (list order):
        m1 -> m2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
)

from agentica.utils.log import logger

if TYPE_CHECKING:
    from agentica.model.message import Message
    from agentica.run.events import Event
    from agentica.run.state import RunState


@dataclass
class ModelCallRequest:
    """Structured request passed through ``Middleware.wrap_model_call``."""

    model: Any
    messages: List["Message"]
    stream: bool = False
    tools: Optional[Any] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallRequest:
    """Structured request passed through ``Middleware.wrap_tool_call``."""

    call_id: str
    name: str
    args: Dict[str, Any] = field(default_factory=dict)
    function_call: Any = None


@dataclass
class ToolCallOutcome:
    """Structured outcome returned by ``Middleware.wrap_tool_call``."""

    result: Any = None
    is_error: bool = False
    short_circuited: bool = False


ModelCallNext = Callable[[ModelCallRequest], Awaitable[Any]]
ToolCallNext = Callable[[ToolCallRequest], Awaitable[ToolCallOutcome]]


class Middleware:
    """Base class for composable Agentica SDK v2 middlewares.

    All methods are optional overrides with zero-side-effect pass-through
    defaults. Subclasses only implement the hooks they need.
    """

    def configure_agent(self, agent: Any) -> None:
        """Optional hook run once during ``Agent.__init__`` before ``_post_init()``."""

    async def transform_messages(
        self,
        state: "RunState",
        messages: List["Message"],
    ) -> List["Message"]:
        """Run before every LLM call to inspect, prune, compact, or inject messages."""
        return messages

    async def wrap_model_call(
        self,
        state: "RunState",
        request: ModelCallRequest,
        call_next: ModelCallNext,
    ) -> Any:
        """Wrap an LLM call (inspect/modify request or response, cache, retry, or block)."""
        return await call_next(request)

    async def wrap_tool_call(
        self,
        state: "RunState",
        request: ToolCallRequest,
        call_next: ToolCallNext,
    ) -> ToolCallOutcome:
        """Wrap a tool call (inspect/rewrite args, approve, short-circuit, or block)."""
        return await call_next(request)

    async def on_event(self, state: "RunState", event: "Event") -> None:
        """Side-channel observer invoked for emitted events (error-isolated)."""

    async def on_run_end(self, state: "RunState", result: Any) -> None:
        """Invoked once after a run completes with its final result (error-isolated)."""


def _overrides(mw: Middleware, method_name: str) -> bool:
    """Return True if ``mw`` overrides ``Middleware.<method_name>``."""
    return getattr(type(mw), method_name, None) is not getattr(Middleware, method_name)


class MiddlewareChain:
    """Composes a sequence of ``Middleware`` instances with zero-overhead fast paths.

    Pre-indexes which middlewares override each hook so mounting declarative-only
    middlewares (which only override ``configure_agent``) adds zero runtime
    coroutine overhead on the LLM/tool hot path.
    """

    __slots__ = (
        "_middlewares",
        "_configure_middlewares",
        "_transform_middlewares",
        "_model_middlewares",
        "_tool_middlewares",
        "_event_middlewares",
        "_end_middlewares",
    )

    def __init__(self, middlewares: Optional[Sequence[Middleware]] = None) -> None:
        items: List[Middleware] = []
        for mw in middlewares or ():
            if not isinstance(mw, Middleware):
                raise TypeError(
                    f"Expected Middleware instance, got {type(mw).__name__}"
                )
            items.append(mw)
        self._middlewares: Tuple[Middleware, ...] = tuple(items)
        self._configure_middlewares: Tuple[Middleware, ...] = tuple(
            mw for mw in self._middlewares if _overrides(mw, "configure_agent")
        )
        self._transform_middlewares: Tuple[Middleware, ...] = tuple(
            mw for mw in self._middlewares if _overrides(mw, "transform_messages")
        )
        self._model_middlewares: Tuple[Middleware, ...] = tuple(
            mw for mw in self._middlewares if _overrides(mw, "wrap_model_call")
        )
        self._tool_middlewares: Tuple[Middleware, ...] = tuple(
            mw for mw in self._middlewares if _overrides(mw, "wrap_tool_call")
        )
        self._event_middlewares: Tuple[Middleware, ...] = tuple(
            mw for mw in self._middlewares if _overrides(mw, "on_event")
        )
        self._end_middlewares: Tuple[Middleware, ...] = tuple(
            mw for mw in self._middlewares if _overrides(mw, "on_run_end")
        )

    def __bool__(self) -> bool:
        return bool(self._middlewares)

    def __len__(self) -> int:
        return len(self._middlewares)

    def __iter__(self) -> Iterator[Middleware]:
        return iter(self._middlewares)

    @property
    def middlewares(self) -> Tuple[Middleware, ...]:
        return self._middlewares

    @property
    def has_transform_messages(self) -> bool:
        return bool(self._transform_middlewares)

    @property
    def has_wrap_model_call(self) -> bool:
        return bool(self._model_middlewares)

    @property
    def has_wrap_tool_call(self) -> bool:
        return bool(self._tool_middlewares)

    @property
    def has_on_event(self) -> bool:
        return bool(self._event_middlewares)

    @property
    def has_on_run_end(self) -> bool:
        return bool(self._end_middlewares)

    def configure_agent(self, agent: Any) -> None:
        """Run ``configure_agent(agent)`` in declaration order."""
        for mw in self._configure_middlewares:
            mw.configure_agent(agent)

    async def transform_messages(
        self,
        state: "RunState",
        messages: List["Message"],
    ) -> List["Message"]:
        """Run ``transform_messages`` in declaration order ``[m1, m2, ...]``."""
        if not self._transform_middlewares:
            return messages
        current = messages
        for mw in self._transform_middlewares:
            updated = await mw.transform_messages(state, current)
            if updated is not None:
                current = updated
        return current

    async def wrap_model_call(
        self,
        state: "RunState",
        request: ModelCallRequest,
        inner: ModelCallNext,
    ) -> Any:
        """Compose ``wrap_model_call`` as an onion with ``m1`` outermost."""
        if not self._model_middlewares:
            return await inner(request)
        call_next: ModelCallNext = inner
        for mw in reversed(self._model_middlewares):
            next_fn = call_next

            async def _step(
                req: ModelCallRequest,
                _mw: Middleware = mw,
                _next: ModelCallNext = next_fn,
            ) -> Any:
                return await _mw.wrap_model_call(state, req, _next)

            call_next = _step
        return await call_next(request)

    async def wrap_tool_call(
        self,
        state: "RunState",
        request: ToolCallRequest,
        inner: ToolCallNext,
    ) -> ToolCallOutcome:
        """Compose ``wrap_tool_call`` as an onion with ``m1`` outermost."""
        if not self._tool_middlewares:
            return await inner(request)
        call_next: ToolCallNext = inner
        for mw in reversed(self._tool_middlewares):
            next_fn = call_next

            async def _step(
                req: ToolCallRequest,
                _mw: Middleware = mw,
                _next: ToolCallNext = next_fn,
            ) -> ToolCallOutcome:
                return await _mw.wrap_tool_call(state, req, _next)

            call_next = _step
        return await call_next(request)

    async def on_event(self, state: "RunState", event: Any) -> None:
        """Notify all ``on_event`` observers in declaration order (error-isolated)."""
        if not self._event_middlewares:
            return
        for mw in self._event_middlewares:
            try:
                await mw.on_event(state, event)
            except Exception as exc:
                logger.warning(
                    f"Middleware {type(mw).__name__}.on_event failed: {exc}",
                    exc_info=True,
                )

    async def on_run_end(self, state: "RunState", result: Any) -> None:
        """Notify all ``on_run_end`` observers in declaration order (error-isolated)."""
        if not self._end_middlewares:
            return
        for mw in self._end_middlewares:
            try:
                await mw.on_run_end(state, result)
            except Exception as exc:
                logger.warning(
                    f"Middleware {type(mw).__name__}.on_run_end failed: {exc}",
                    exc_info=True,
                )


__all__ = [
    "Middleware",
    "MiddlewareChain",
    "ModelCallNext",
    "ModelCallRequest",
    "ToolCallNext",
    "ToolCallOutcome",
    "ToolCallRequest",
]
