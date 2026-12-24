# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Generic ToolContext[DepsT] dependency injection primitive for SDK v2.

Tools declare a parameter annotated with ``ToolContext`` or ``ToolContext[MyDeps]``
(any parameter name, sync or async, with or without ``from __future__ import annotations``)::

    from dataclasses import dataclass
    from agentica import tool
    from agentica.tools.context import ToolContext

    @dataclass
    class AppDeps:
        tenant_id: str

    @tool(read_only=True)
    async def get_tenant(ctx: ToolContext[AppDeps], key: str) -> str:
        return f"{ctx.deps.tenant_id}:{key}"

The ``ctx`` parameter is automatically:
1. Omitted from the LLM-facing JSON Schema (``properties`` and ``required``).
2. Populated at execution time from ``get_current_run_state()`` and injected
   into both sync and async tool entrypoints without Pydantic validating ``DepsT``.
"""

from __future__ import annotations

import ast
import inspect
import types
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Generic,
    List,
    Optional,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

DepsT = TypeVar("DepsT")


@dataclass
class ToolContext(Generic[DepsT]):
    """Runtime execution context automatically injected into tools.

    Attributes:
        deps: Per-run dependency payload passed to ``run(..., deps=...)`` /
            ``stream(..., deps=...)`` / ``agent_loop(..., deps=...)``.
        session_id: Active session identifier, if bound.
        run_id: Active run identifier, if bound.
        tool_call_id: Provider/host call ID for this specific tool invocation.
        agent: Active ``Agent`` instance executing this tool, if any.
    """

    deps: DepsT = None  # type: ignore[assignment]
    session_id: Optional[str] = None
    run_id: Optional[str] = None
    tool_call_id: Optional[str] = None
    agent: Optional[Any] = None
    _run_state: Optional[Any] = field(default=None, repr=False, compare=False)

    @property
    def cancelled(self) -> bool:
        """Return True if the active run has been cancelled."""
        state = self._run_state
        if state is None:
            from agentica.run.state import get_current_run_state

            state = get_current_run_state()
        if state is not None:
            is_cancelled = getattr(state, "is_cancelled", None)
            if callable(is_cancelled):
                return bool(is_cancelled())
            return bool(getattr(state, "cancelled", False))
        if self.agent is not None:
            return bool(getattr(self.agent, "_cancelled", False))
        return False

    def emit(self, event_or_payload: Any, *, channel: str = "main") -> None:
        """Forward a structured event or payload to the active agent's event bus.

        Safe to call when no agent or listener is attached (no-op).
        """
        target_agent = self.agent
        if target_agent is None:
            state = self._run_state
            if state is None:
                from agentica.run.state import get_current_run_state

                state = get_current_run_state()
            if state is not None:
                target_agent = getattr(state, "_target_agent", None)
        if target_agent is None:
            return

        if isinstance(event_or_payload, dict):
            payload: Dict[str, Any] = dict(event_or_payload)
        elif hasattr(event_or_payload, "to_dict") and callable(event_or_payload.to_dict):
            raw = event_or_payload.to_dict()
            payload = dict(raw) if isinstance(raw, dict) else {"type": "tool.event", "data": raw}
        else:
            payload = {"type": "tool.event", "data": event_or_payload}

        if self.run_id and "run_id" not in payload:
            payload["run_id"] = self.run_id
        if self.tool_call_id and "tool_call_id" not in payload:
            payload["tool_call_id"] = self.tool_call_id

        from agentica.run.events import emit_agent_event

        emit_agent_event(target_agent, payload, channel=channel)


def _resolve_attr_chain(node: ast.AST, globalns: Optional[Dict[str, Any]]) -> Any:
    """Resolve an AST ``Name`` or ``Attribute`` chain in ``globalns``, or return sentinel."""
    if not globalns:
        return None
    if isinstance(node, ast.Name):
        return globalns.get(node.id)
    if isinstance(node, ast.Attribute):
        parent = _resolve_attr_chain(node.value, globalns)
        if parent is not None:
            return getattr(parent, node.attr, None)
    return None


def _flatten_bitor(node: ast.AST) -> List[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _flatten_bitor(node.left) + _flatten_bitor(node.right)
    return [node]


def _is_none_ast(node: ast.AST) -> bool:
    return (isinstance(node, ast.Constant) and node.value is None) or (
        isinstance(node, ast.Name) and node.id == "None"
    )


def _is_tool_context_ast(node: ast.AST, globalns: Optional[Dict[str, Any]] = None) -> bool:
    """Check whether a parsed annotation AST node refers to ``ToolContext``."""
    if isinstance(node, ast.Name):
        if globalns and node.id in globalns:
            return is_tool_context_annotation(globalns[node.id], globalns=globalns)
        return node.id == "ToolContext"

    if isinstance(node, ast.Attribute):
        resolved = _resolve_attr_chain(node, globalns)
        if resolved is not None:
            return is_tool_context_annotation(resolved, globalns=globalns)
        # Unresolved dotted reference (e.g. TYPE_CHECKING-only import):
        # accept ``...ToolContext`` unless it explicitly points to guardrails.
        if node.attr != "ToolContext":
            return False
        full_parts: List[str] = [node.attr]
        cur: ast.AST = node.value
        while isinstance(cur, ast.Attribute):
            full_parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            full_parts.append(cur.id)
        return "guardrails" not in full_parts

    if isinstance(node, ast.Subscript):
        val = node.value
        # Handle Optional[ToolContext[...]] and Union[ToolContext[...], None]
        resolved_val = _resolve_attr_chain(val, globalns)
        val_name = val.id if isinstance(val, ast.Name) else (val.attr if isinstance(val, ast.Attribute) else None)
        if resolved_val is Optional or (resolved_val is None and val_name == "Optional"):
            return _is_tool_context_ast(node.slice, globalns)
        if resolved_val is Union or (resolved_val is None and val_name == "Union"):
            elts = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            non_none = [e for e in elts if not _is_none_ast(e)]
            return bool(non_none) and all(_is_tool_context_ast(e, globalns) for e in non_none)
        # Handle ToolContext[SomeDeps] or Alias[SomeDeps]
        return _is_tool_context_ast(val, globalns)

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        elts = _flatten_bitor(node)
        non_none = [e for e in elts if not _is_none_ast(e)]
        return bool(non_none) and all(_is_tool_context_ast(e, globalns) for e in non_none)

    return False


def is_tool_context_annotation(
    annotation: Any,
    *,
    globalns: Optional[Dict[str, Any]] = None,
) -> bool:
    """Return True if ``annotation`` denotes ``ToolContext`` or ``ToolContext[DepsT]``.

    Handles:
    - Direct class: ``ToolContext`` (and subclasses)
    - Generic alias: ``ToolContext[MyDeps]``
    - Optional/Union: ``Optional[ToolContext[MyDeps]]``, ``ToolContext[MyDeps] | None``
    - Forward-reference string annotations (including ``from __future__ import annotations``
      even when ``MyDeps`` is a function-local class not present in module globals).
    """
    if annotation is None or annotation is inspect.Parameter.empty:
        return False

    if annotation is ToolContext:
        return True

    if isinstance(annotation, type):
        try:
            return issubclass(annotation, ToolContext)
        except TypeError:
            return False

    if isinstance(annotation, str):
        text = annotation.strip()
        if not text:
            return False
        try:
            expr = ast.parse(text, mode="eval").body
        except SyntaxError:
            return False
        return _is_tool_context_ast(expr, globalns)

    origin = get_origin(annotation)
    if origin is not None:
        if origin is ToolContext:
            return True
        if isinstance(origin, type):
            try:
                if issubclass(origin, ToolContext):
                    return True
            except TypeError:
                pass
        if origin is Union or origin is types.UnionType:
            non_none = [arg for arg in get_args(annotation) if arg is not type(None)]
            return bool(non_none) and all(
                is_tool_context_annotation(arg, globalns=globalns) for arg in non_none
            )

    return False


def _callable_globals(func: Callable[..., Any]) -> Dict[str, Any]:
    """Collect module globals for ``func``, outermost-first so the innermost user function wins."""
    chain: List[Callable[..., Any]] = []
    seen: set[int] = set()
    cur: Any = func.__func__ if inspect.ismethod(func) else func
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        nxt = getattr(cur, "__wrapped__", None)
        cur = nxt.__func__ if inspect.ismethod(nxt) else nxt
    merged: Dict[str, Any] = {}
    for candidate in chain:
        g = getattr(candidate, "__globals__", None)
        if isinstance(g, dict):
            merged.update(g)
    return merged


def find_tool_context_params(func: Callable[..., Any]) -> List[str]:
    """Return parameter names on ``func`` annotated as ``ToolContext`` / ``ToolContext[DepsT]``."""
    cached = getattr(func, "_tool_context_params", None)
    if cached is not None:
        return list(cached)

    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return []

    globalns = _callable_globals(func)
    found: List[str] = []
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if is_tool_context_annotation(param.annotation, globalns=globalns):
            found.append(name)
    return found


def build_tool_context(
    *,
    tool_call_id: Optional[str] = None,
    fallback_agent: Optional[Any] = None,
) -> ToolContext[Any]:
    """Construct a ``ToolContext`` from the active ``RunState`` (ContextVar)."""
    from agentica.run.state import get_current_run_state

    run_state = get_current_run_state()
    agent = (
        getattr(run_state, "_target_agent", None)
        if run_state is not None
        else None
    ) or fallback_agent

    deps = run_state.deps if run_state is not None else None
    run_id = (
        run_state.run_id
        if run_state is not None and run_state.run_id
        else getattr(agent, "run_id", None)
    )

    session_id: Optional[str] = None
    if run_state is not None and run_state.session is not None:
        session_id = getattr(run_state.session, "session_id", None)
    if session_id is None and run_state is not None and run_state.run_context is not None:
        session_id = getattr(run_state.run_context, "session_id", None)
    if session_id is None and agent is not None:
        session_id = getattr(agent, "session_id", None)

    return ToolContext(
        deps=deps,
        session_id=session_id,
        run_id=run_id,
        tool_call_id=tool_call_id,
        agent=agent,
        _run_state=run_state,
    )


__all__ = [
    "DepsT",
    "ToolContext",
    "build_tool_context",
    "find_tool_context_params",
    "is_tool_context_annotation",
]
