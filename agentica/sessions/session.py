# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Explicit Session object decoupling conversation history from Agent definition.

A ``Session`` owns a ``session_id``, a pluggable ``SessionStore`` (defaulting to
``InMemorySessionStore`` with zero disk side effects), a cached message list,
and active-run controls (``steer()`` / ``cancel()``). Passing ``session=...``
to ``run()`` / ``stream()`` / ``agent.run()`` / ``iter_run()`` loads prior
messages from the session and appends the new turn back into it without
mutating the shared ``Agent`` definition.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, TYPE_CHECKING, Union
from uuid import uuid4

from agentica.model.message import Message
from agentica.sessions.store import (
    InMemorySessionStore,
    JsonlSessionStore,
    SessionStore,
    _normalize_message,
)

if TYPE_CHECKING:
    from agentica.run.state import RunState
    from agentica.session.log import SessionLog


class Session:
    """Explicit conversation session decoupled from the immutable ``Agent`` definition."""

    def __init__(
        self,
        session_id: Optional[str] = None,
        *,
        store: Optional[SessionStore] = None,
        messages: Optional[Sequence[Union[Message, Dict[str, Any]]]] = None,
    ) -> None:
        self.session_id: str = session_id or str(uuid4())
        self.store: SessionStore = store if store is not None else InMemorySessionStore()
        self.messages: List[Message] = (
            [_normalize_message(m) for m in messages] if messages else []
        )
        self._lock = threading.Lock()
        self._active_run_state: Optional["RunState"] = None

    @property
    def log(self) -> Optional["SessionLog"]:
        """Return the underlying ``SessionLog`` when backed by ``JsonlSessionStore``."""
        if isinstance(self.store, JsonlSessionStore):
            return self.store.get_log(self.session_id)
        getter = getattr(self.store, "get_log", None)
        if callable(getter):
            return getter(self.session_id)
        return None

    async def load(self) -> List[Message]:
        """Load messages from ``self.store`` and refresh ``self.messages``."""
        loaded = await self.store.load(self.session_id)
        with self._lock:
            self.messages = [m.model_copy(deep=True) for m in loaded]
            return [m.model_copy(deep=True) for m in self.messages]

    async def append(
        self,
        messages: Union[Message, Dict[str, Any], Sequence[Union[Message, Dict[str, Any]]]],
    ) -> None:
        """Append one or more messages to ``self.store`` and ``self.messages``."""
        if isinstance(messages, (Message, dict)):
            items: List[Message] = [_normalize_message(messages)]
        else:
            items = [_normalize_message(m) for m in messages]
        if not items:
            return
        await self.store.append(self.session_id, items)
        with self._lock:
            self.messages.extend(m.model_copy(deep=True) for m in items)

    async def clear(self) -> None:
        """Clear all messages in both ``self.store`` and ``self.messages``."""
        await self.store.clear(self.session_id)
        with self._lock:
            self.messages.clear()

    def _bind_run(self, run_state: "RunState") -> None:
        with self._lock:
            self._active_run_state = run_state

    def _unbind_run(self, run_state: "RunState") -> None:
        with self._lock:
            if self._active_run_state is run_state:
                self._active_run_state = None

    def steer(
        self,
        text: str = "",
        *,
        relayed: bool = False,
        automated: bool = False,
        images: Optional[Sequence[Any]] = None,
        source: str = "",
        message_id: str = "",
    ) -> bool:
        """Inject mid-run steering guidance into the run currently bound to this session."""
        with self._lock:
            state = self._active_run_state
        if state is None:
            return False
        return state.steer(
            text,
            relayed=relayed,
            automated=automated,
            images=images,
            source=source,
            message_id=message_id,
        )

    def cancel(self) -> None:
        """Cancel the run currently bound to this session (no-op if idle)."""
        with self._lock:
            state = self._active_run_state
        if state is not None:
            state.cancel()

    def __repr__(self) -> str:
        return (
            f"Session(session_id={self.session_id!r}, "
            f"store={type(self.store).__name__}, "
            f"messages={len(self.messages)})"
        )


__all__ = ["Session"]
