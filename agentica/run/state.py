# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Per-run mutable execution state with ContextVar isolation (SDK v2 Phase 2B).

``RunState`` owns every mutable field that belongs to a single execution of an
``Agent`` or ``agent_loop()``: run identity, response handle, cancellation
state, asyncio task/loop handles, per-run config overrides, dependency
injection payload (``deps``), explicit ``session`` handle, and mid-run
steering queue.

Binding ``RunState`` in a ``ContextVar`` lets tools, hooks, and callbacks
inspect the active run via ``get_current_run_state()`` with strict isolation
across concurrent ``asyncio.gather(...)`` executions on the same ``Agent``
instance.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    TYPE_CHECKING,
)
from uuid import uuid4

if TYPE_CHECKING:
    from agentica.agent.hooks import RunHooks
    from agentica.model.base import Model
    from agentica.run.context import RunContext
    from agentica.run.response import RunResponse


@dataclass
class RunState:
    """Isolated mutable state for a single agent or loop execution."""

    run_id: str = field(default_factory=lambda: str(uuid4()))
    run_input: Optional[Any] = None
    run_context: Optional["RunContext"] = None
    run_response: Optional["RunResponse"] = None
    stream: Optional[bool] = None
    stream_intermediate_steps: bool = False
    cancelled: bool = False
    running: bool = False
    run_loop: Optional[Any] = None
    run_task: Optional[Any] = None
    run_hooks: Optional["RunHooks"] = None
    run_max_cost_usd: Optional[float] = None
    run_timeout: Optional[float] = None
    run_max_turns: Optional[int] = None
    run_fallback_models: List[Any] = field(default_factory=list)
    run_fallback_on_break: bool = False
    run_automated_input: bool = False
    run_messages: Optional[List[Any]] = None
    run_channel: Optional[str] = None
    run_input_meta: Optional[Dict[str, Any]] = None
    run_ticket_id: Optional[str] = None
    run_on_user_logged: Optional[Callable[[], None]] = None
    run_max_api_retry: int = 1
    enabled_tools: Optional[List[str]] = None
    enabled_skills: Optional[List[str]] = None
    deps: Optional[Any] = None
    session: Optional[Any] = None
    steer_queue: List[Any] = field(default_factory=list)

    # Internal reference to the isolated execution Agent running this state (if any).
    _target_agent: Optional[Any] = field(default=None, repr=False, compare=False)

    def cancel(self) -> None:
        """Cancel ONLY this run without affecting sibling concurrent runs.

        Thread-safe: sets the soft cancellation flag and schedules
        ``CancelledError`` on this run's asyncio task if one is active.
        """
        self.cancelled = True
        target = self._target_agent
        if target is not None:
            # Mark target cancelled and cancel its owned subagents + task.
            target._cancelled = True
            registry = getattr(target, "_subagent_registry", None)
            if registry is not None and getattr(target, "_running", False):
                try:
                    registry.cancel_owned(target, self.run_id)
                except Exception:
                    pass
            target_loop = getattr(target, "_run_loop", None)
            target_task = getattr(target, "_run_task", None)
            if target_loop is not None and target_task is not None and not target_task.done():
                try:
                    target_loop.call_soon_threadsafe(target_task.cancel)
                except RuntimeError:
                    pass
        loop = self.run_loop
        task = self.run_task
        if loop is not None and task is not None and not task.done():
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    def is_cancelled(self) -> bool:
        """Return True if this run has been cancelled."""
        if self.cancelled:
            return True
        target = self._target_agent
        if target is not None and getattr(target, "_cancelled", False):
            return True
        return False

    def steer(
        self,
        guidance: str = "",
        *,
        relayed: bool = False,
        automated: bool = False,
        images: Optional[Any] = None,
        source: str = "",
        message_id: str = "",
    ) -> bool:
        """Inject mid-run steering guidance into this specific run."""
        target = self._target_agent
        if target is not None and hasattr(target, "steer"):
            return bool(
                target.steer(
                    guidance,
                    relayed=relayed,
                    automated=automated,
                    images=images,
                    source=source,
                    message_id=message_id,
                )
            )
        if not self.running:
            return False
        text = (guidance or "").strip()
        if not text and not images:
            return False
        self.steer_queue.append(
            {
                "text": text,
                "relayed": relayed or automated,
                "images": tuple(images or ()),
                "automated": automated,
                "source": source,
                "message_id": message_id,
            }
        )
        return True


_CURRENT_RUN_STATE: ContextVar[Optional[RunState]] = ContextVar(
    "_CURRENT_RUN_STATE",
    default=None,
)


def get_current_run_state() -> Optional[RunState]:
    """Return the ``RunState`` bound to the current execution context, or None."""
    return _CURRENT_RUN_STATE.get()


def set_current_run_state(state: Optional[RunState]) -> Token[Optional[RunState]]:
    """Bind ``state`` to the current execution context and return a reset token."""
    return _CURRENT_RUN_STATE.set(state)


def reset_current_run_state(token: Token[Optional[RunState]]) -> None:
    """Restore the previous ``RunState`` using a token from ``set_current_run_state``.

    Tolerates cross-context generator finalization (``ValueError``) so
    abandoned async generators never raise during garbage collection.
    """
    try:
        _CURRENT_RUN_STATE.reset(token)
    except ValueError:
        pass


@contextmanager
def run_state_scope(state: RunState) -> Iterator[RunState]:
    """Context manager that binds ``state`` for the duration of a ``with`` block."""
    token = set_current_run_state(state)
    try:
        yield state
    finally:
        reset_current_run_state(token)


def resolve_model_spec(spec: Any) -> Optional["Model"]:
    """Lazily resolve a ``"provider:model_id"`` string into a ``Model`` instance.

    Non-string values (including ``None`` and existing ``Model`` instances) are
    returned unchanged.

    Resolution order:
    1. ``agentica.llm.factory.create_model`` / ``agentica.llm.create_model``
       when the ``agentica.llm`` package is available.
    2. Fallback parser for ``"provider:model_id"`` backed by
       ``agentica.model.providers.create_provider`` (and ``Ollama``).
    """
    if spec is None or not isinstance(spec, str):
        return spec

    raw = spec.strip()
    if not raw:
        raise ValueError("Model spec string must be non-empty.")

    # Prefer the v2 agentica.llm factory when available.
    try:
        from agentica.llm.factory import create_model  # type: ignore[import-not-found]

        return create_model(raw)
    except ModuleNotFoundError as exc:
        if exc.name and not exc.name.startswith("agentica.llm"):
            raise
    except ImportError:
        pass

    try:
        from agentica.llm import create_model as llm_create_model  # type: ignore[import-not-found]

        return llm_create_model(raw)
    except ModuleNotFoundError as exc:
        if exc.name and not exc.name.startswith("agentica.llm"):
            raise
    except ImportError:
        pass

    # Standalone fallback before agentica.llm is merged.
    if ":" not in raw:
        raise ValueError(
            f"Invalid model spec {spec!r}: expected 'provider:model_id' "
            "(for example 'openai:gpt-4o', 'anthropic:claude-sonnet-4-6', "
            "or 'deepseek:deepseek-chat')."
        )

    provider, model_id = raw.split(":", 1)
    provider = provider.strip().lower()
    model_id = model_id.strip()
    if not provider or not model_id:
        raise ValueError(
            f"Invalid model spec {spec!r}: both provider and model_id must be non-empty."
        )

    if provider == "ollama":
        from agentica.model.ollama.chat import Ollama

        return Ollama(id=model_id)

    from agentica.model.providers import create_provider

    return create_provider(provider, id=model_id)


__all__ = [
    "RunState",
    "_CURRENT_RUN_STATE",
    "get_current_run_state",
    "set_current_run_state",
    "reset_current_run_state",
    "run_state_scope",
    "resolve_model_spec",
]
