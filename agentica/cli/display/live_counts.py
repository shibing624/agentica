"""
@author:XuMing(xuming624@qq.com)
@description: TTL-cached live counts for the status bar (supervision tasks, subagents).

The status bar repaints several times a second, so counting supervision tasks
(directory glob + JSON reads) or walking the subagent registry on every repaint
would be pure cost. Both counts are read at most once per ``_TTL_SECONDS``.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Tuple

_TTL_SECONDS = 5.0
_cache: Dict[Tuple[str, ...], Tuple[float, int, Any]] = {}


def _cached(key: Tuple[str, ...], compute: Callable[[], int], pin: Any = None) -> int:
    """``pin`` keeps the keyed object alive for the TTL.

    The subagent count is keyed on ``id(agent)``; without a strong reference a
    freed agent's address can be reused by a new one, which would then inherit
    the old count for up to five seconds.
    """
    now = time.monotonic()
    hit = _cache.get(key)
    if hit is not None and hit[0] > now:
        return hit[1]
    value = compute()
    _cache[key] = (now + _TTL_SECONDS, value, pin)
    return value


def active_supervision_count(session_id: str, user_id: Optional[str]) -> int:
    """Active (not done) supervision tasks for one session."""

    def compute() -> int:
        if not session_id:
            return 0
        try:
            from agentica.supervision.store import list_tasks

            return len(list_tasks(user_id=user_id, include_done=False, session_id=session_id, limit=50))
        except Exception:
            return 0

    return _cached(("sv", session_id, user_id or ""), compute)


def active_subagent_count(agent: Any) -> int:
    """Subagent runs currently active for ``agent`` (0 without an agent)."""

    def compute() -> int:
        if agent is None:
            return 0
        try:
            from agentica.subagents import SubagentRegistry

            return len(SubagentRegistry().list_active(agent))
        except Exception:
            return 0

    return _cached(("sub", str(id(agent))), compute, pin=agent)


def active_terminal_count(records_dir: Any, registry: Any, session_id: Optional[str]) -> int:
    """Running background terminals for one session (not the whole process)."""

    def compute() -> int:
        if registry is None and records_dir is None:
            return 0
        try:
            from agentica.tools.background_processes import count_running_session_jobs

            return count_running_session_jobs(records_dir, registry, session_id=session_id or None)
        except Exception:
            return 0

    return _cached(
        ("term", str(records_dir or ""), str(id(registry)) if registry is not None else "", session_id or ""),
        compute,
        pin=registry,
    )


def reset_cache() -> None:
    """Drop cached counts (tests, and /new-style session switches)."""
    _cache.clear()
