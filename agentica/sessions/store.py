# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Explicit SessionStore Protocol and concrete stores (SDK v2 Phase 2B).

- ``SessionStore``: minimal async protocol (``load``, ``append``, ``clear``).
- ``InMemorySessionStore``: zero-I/O in-memory dict store (default for ephemeral SDK & tests).
- ``JsonlSessionStore``: wraps ``agentica.session.log.SessionLog`` as single source of truth on disk.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Protocol, Sequence, Union, runtime_checkable

from agentica.model.message import Message

if False:  # pragma: no cover - type-only import without loading session.log eagerly
    from agentica.session.log import SessionLog


def _normalize_message(item: Union[Message, Dict[str, Any]]) -> Message:
    if isinstance(item, Message):
        return item.model_copy(deep=True)
    if isinstance(item, dict):
        return Message.model_validate(item)
    raise TypeError(f"Expected Message or dict, got {type(item).__name__}")


def _message_to_log_payload(msg: Message) -> tuple[str, Any, Dict[str, Any]]:
    """Extract ``(role, content, meta)`` suitable for ``SessionLog.append``."""
    role = msg.role
    content: Any = msg.durable_content()
    if content is None and not (role == "assistant" and msg.tool_calls):
        content = ""

    meta: Dict[str, Any] = {}
    if msg.tool_calls is not None:
        meta["tool_calls"] = msg.tool_calls
    if msg.tool_call_id is not None:
        meta["tool_call_id"] = msg.tool_call_id
    if msg.tool_name is not None:
        meta["tool_name"] = msg.tool_name
    if msg.tool_args is not None:
        meta["tool_args"] = msg.tool_args
    if msg.tool_call_error is not None:
        meta["tool_call_error"] = bool(msg.tool_call_error)
        if role == "tool":
            meta["is_error"] = bool(msg.tool_call_error)
    if msg.reasoning_content is not None:
        meta["reasoning_content"] = msg.reasoning_content
    if msg.finish_reason is not None:
        meta["finish_reason"] = msg.finish_reason
    if msg.provider_data is not None:
        meta["provider_data"] = msg.provider_data
    if msg.provider_checkpoint is not None:
        meta["provider_checkpoint"] = msg.provider_checkpoint
    if msg.metrics:
        meta["metrics"] = dict(msg.metrics)
    if msg.automated:
        meta["automated"] = True
    return role, content, meta


@runtime_checkable
class SessionStore(Protocol):
    """Async storage protocol for conversation session messages."""

    async def load(self, session_id: str) -> List[Message]:
        """Load ordered conversation messages for ``session_id``."""
        ...

    async def append(self, session_id: str, messages: Sequence[Message]) -> None:
        """Append new ``messages`` to ``session_id``."""
        ...

    async def clear(self, session_id: str) -> None:
        """Remove all stored messages for ``session_id``."""
        ...


class InMemorySessionStore:
    """Ephemeral in-memory ``SessionStore`` with zero filesystem side effects."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, List[Message]] = {}

    async def load(self, session_id: str) -> List[Message]:
        with self._lock:
            stored = self._sessions.get(session_id)
            if not stored:
                return []
            return [m.model_copy(deep=True) for m in stored]

    async def append(self, session_id: str, messages: Sequence[Union[Message, Dict[str, Any]]]) -> None:
        if not messages:
            return
        normalized = [_normalize_message(m) for m in messages]
        with self._lock:
            bucket = self._sessions.setdefault(session_id, [])
            bucket.extend(normalized)

    async def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def list_sessions(self) -> List[str]:
        """Return sorted session IDs currently stored in memory."""
        with self._lock:
            return sorted(self._sessions.keys())


def _last_conversational_uuid(log: "SessionLog") -> Optional[str]:
    """Return the UUID of the last conversational entry (ignoring out-of-band event/goal rows).

    Matches ``SessionLog.seal_incomplete_turn`` so reopening a log that ended
    with an out-of-band ``event`` or ``goal`` entry never chains the next turn's
    ``parent_uuid`` onto a non-conversational row.
    """
    if not log.path.exists():
        return None
    tail_uuid: Optional[str] = None
    for entry in log._iter_entries():
        entry_type = entry.get("type", "")
        if entry_type in ("goal", "event"):
            continue
        entry_uuid = entry.get("uuid")
        if entry_uuid:
            tail_uuid = entry_uuid
    return tail_uuid


class JsonlSessionStore:
    """Disk-backed ``SessionStore`` wrapping ``agentica.session.log.SessionLog``.

    Explicit opt-in: constructing ``JsonlSessionStore`` performs no disk I/O
    until ``get_log()``, ``load()``, ``append()``, or ``clear()`` is called.
    """

    def __init__(
        self,
        base_dir: Optional[str] = None,
        *,
        work_dir: Optional[str] = None,
        user_id: Optional[str] = None,
        search_index: Optional[Any] = None,
    ) -> None:
        self.base_dir = base_dir
        self.work_dir = work_dir
        self.user_id = user_id
        self.search_index = search_index
        self._lock = threading.Lock()
        self._logs: Dict[str, Any] = {}

    def get_log(self, session_id: str) -> "SessionLog":
        """Return (creating lazily) the ``SessionLog`` bound to ``session_id``."""
        with self._lock:
            log = self._logs.get(session_id)
            if log is None:
                from agentica.session.log import SessionLog

                log = SessionLog(
                    session_id=session_id,
                    base_dir=self.base_dir,
                    search_index=self.search_index,
                    work_dir=self.work_dir,
                    user_id=self.user_id,
                )
                self._logs[session_id] = log
            return log

    async def load(self, session_id: str) -> List[Message]:
        log = self.get_log(session_id)
        rows = log.load()
        if log.path.exists():
            log._last_uuid = _last_conversational_uuid(log)
        return [Message.model_validate(row) for row in rows]

    async def append(self, session_id: str, messages: Sequence[Union[Message, Dict[str, Any]]]) -> None:
        if not messages:
            return
        log = self.get_log(session_id)
        # Chain onto the last conversational entry (never out-of-band event/goal rows).
        if log._last_uuid is None and log.path.exists():
            log._last_uuid = _last_conversational_uuid(log)
        for item in messages:
            msg = _normalize_message(item)
            role, content, meta = _message_to_log_payload(msg)
            log.append(role, content, **meta)

    async def clear(self, session_id: str) -> None:
        with self._lock:
            log = self._logs.pop(session_id, None)
        if log is None:
            from agentica.session.log import SessionLog

            log = SessionLog(
                session_id=session_id,
                base_dir=self.base_dir,
                search_index=self.search_index,
                work_dir=self.work_dir,
                user_id=self.user_id,
            )
        for path in (log.path, log.meta_path):
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
        log._last_uuid = None


__all__ = [
    "SessionStore",
    "InMemorySessionStore",
    "JsonlSessionStore",
]
