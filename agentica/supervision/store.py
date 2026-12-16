# -*- coding: utf-8 -*-
from __future__ import annotations

import contextlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from uuid import uuid4

from .types import MonitorRef, SupervisionEvent, SupervisionTask

TERMINAL_STATUSES = {"completed", "failed", "stopped", "killed"}
VALID_STATUSES = {"running", "paused", "blocked"} | TERMINAL_STATUSES
VALID_NOTIFY = {"silent", "exception", "milestone", "digest"}
VALID_EVENTS = {
    "created",
    "attached",
    "progress",
    "stalled",
    "recovered",
    "contact_lost",
    "contact_restored",
    "resource_available",
    "milestone",
    "metric_anomaly",
    "blocked",
    "result_unknown",
    *TERMINAL_STATUSES,
    "review_due",
    "reviewed",
}
_TASK_ID_RE = re.compile(r"^sv_[0-9a-f]{12}$")


def now_ms() -> int:
    return int(time.time() * 1000)


def supervision_root(user_id: Optional[str] = None) -> Path:
    from agentica.compression.tool_result_storage import safe_user_segment

    base = Path(os.path.expanduser(os.getenv("AGENTICA_HOME", "~/.agentica"))) / "supervision"
    return base / safe_user_segment(user_id)


def _path(task_id: str, user_id: Optional[str] = None) -> Path:
    if not _TASK_ID_RE.fullmatch(task_id):
        raise ValueError("invalid supervision task_id")
    return supervision_root(user_id) / f"{task_id}.json"


@contextlib.contextmanager
def _lock(path: Path):
    lock_path = path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name != "nt":
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
        else:
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        yield
    finally:
        try:
            if os.name != "nt":
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
            else:
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        finally:
            os.close(fd)


def _write(path: Path, task: SupervisionTask) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(task.to_dict(), fh, ensure_ascii=False)
    os.replace(tmp, path)


def _read(path: Path) -> Optional[SupervisionTask]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return SupervisionTask.from_dict(data) if isinstance(data, dict) and data.get("id") else None
    except (OSError, ValueError, TypeError):
        return None


def _event(kind: str, summary: str = "", monitor_id: str = "", payload: Optional[Dict[str, Any]] = None,
           event_id: Optional[str] = None, at_ms: Optional[int] = None) -> SupervisionEvent:
    if kind not in VALID_EVENTS:
        raise ValueError(f"Unsupported supervision event kind: {kind}")
    return SupervisionEvent(
        id=event_id or uuid4().hex,
        kind=kind,
        at_ms=at_ms or now_ms(),
        monitor_id=monitor_id,
        summary=summary[:500],
        payload=payload or {},
    )


def _append_event(task: SupervisionTask, event: SupervisionEvent) -> bool:
    if any(e.id == event.id for e in task.events):
        return False
    task.events.append(event)
    del task.events[:-200]
    task.updated_at_ms = max(task.updated_at_ms, event.at_ms)
    if event.kind in TERMINAL_STATUSES:
        if not event.monitor_id:
            task.status = event.kind
        else:
            task.monitor_status[event.monitor_id] = "paused" if event.payload.get("observer_only") else event.kind
            monitor_ids = {m.id for m in task.monitors}
            if monitor_ids and monitor_ids.issubset(task.monitor_status):
                states = {task.monitor_status[mid] for mid in monitor_ids}
                task.status = next(s for s in ("failed", "killed", "stopped", "completed", "paused") if s in states)
    elif event.kind == "blocked":
        if task.status not in TERMINAL_STATUSES:
            task.status = "blocked"
    elif event.kind == "recovered" and task.status == "blocked":
        task.status = "running"
    return True


def create_task(*, name: str, goal: str, session_id: str, user_id: Optional[str] = None, notify: str = "exception",
                review_interval_seconds: int = 21600, budget: Optional[Dict[str, Any]] = None) -> SupervisionTask:
    name = " ".join(name.split())
    goal = goal.strip()
    if not name or not goal:
        raise ValueError("name and goal are required")
    if notify not in VALID_NOTIFY:
        raise ValueError(f"notify must be one of {sorted(VALID_NOTIFY)}")
    interval = int(review_interval_seconds)
    if interval < 300:
        raise ValueError("review_interval_seconds must be at least 300")
    created = now_ms()
    task = SupervisionTask(
        id="sv_" + uuid4().hex[:12],
        name=name,
        goal=goal,
        session_id=session_id,
        user_id=user_id or "",
        notify=notify,
        review_interval_seconds=interval,
        next_review_at_ms=created + interval * 1000,
        created_at_ms=created,
        updated_at_ms=created,
        budget=budget or {},
    )
    _append_event(task, _event("created", "supervision task created", at_ms=created))
    path = _path(task.id, user_id)
    with _lock(path):
        _write(path, task)
    return task


def get_task(task_id: str, user_id: Optional[str] = None) -> Optional[SupervisionTask]:
    try:
        return _read(_path(task_id, user_id))
    except ValueError:
        return None


def find_task(task_id: str, user_id: Optional[str] = None) -> Optional[SupervisionTask]:
    """Look up a supervision task by id, scoping to ``user_id`` only when provided."""
    if user_id is not None:
        return get_task(task_id, user_id)
    if not _TASK_ID_RE.fullmatch(task_id):
        return None
    candidates: List[str] = []
    env_user = (os.getenv("AGENTICA_USER_ID") or "").strip()
    if env_user:
        candidates.append(env_user)
    if "default" not in candidates:
        candidates.append("default")
    for candidate in candidates:
        found = get_task(task_id, candidate)
        if found is not None:
            return found
    base = Path(os.path.expanduser(os.getenv("AGENTICA_HOME", "~/.agentica"))) / "supervision"
    if not base.is_dir() or base.is_symlink():
        return None
    for user_dir in sorted(base.iterdir()):
        if user_dir.is_symlink() or not user_dir.is_dir():
            continue
        path = user_dir / f"{task_id}.json"
        if path.is_symlink():
            continue
        task = _read(path)
        if task is not None:
            return task
    return None


def list_tasks(
    *, user_id: Optional[str] = None, include_done: bool = False, limit: int = 50,
    session_id: Optional[str] = None,
) -> List[SupervisionTask]:
    root = supervision_root(user_id)
    if not root.is_dir():
        return []
    tasks: List[SupervisionTask] = []
    for path in sorted(root.glob("sv_*.json")):
        task = _read(path)
        if task is None:
            continue
        if not include_done and task.status in TERMINAL_STATUSES:
            continue
        if session_id is not None and task.session_id != session_id:
            continue
        tasks.append(task)
    tasks.sort(key=lambda t: t.updated_at_ms or t.created_at_ms, reverse=True)
    return tasks[:limit]


def _mutate(task_id: str, user_id: Optional[str], fn) -> SupervisionTask:
    path = _path(task_id, user_id)
    with _lock(path):
        task = _read(path)
        if task is None:
            raise KeyError(task_id)
        fn(task)
        task.updated_at_ms = max(task.updated_at_ms, now_ms())
        _write(path, task)
        return task


def attach_monitor(task_id: str, *, monitor_id: str, kind: str = "watch", session_id: str = "", label: str = "",
                   user_id: Optional[str] = None) -> SupervisionTask:
    monitor = MonitorRef(id=monitor_id, kind=kind, session_id=session_id, label=label)

    def change(task: SupervisionTask) -> None:
        if not any(m.id == monitor.id for m in task.monitors):
            task.monitors.append(monitor)
        if task.status == "paused":
            task.status = "running"
        _append_event(task, _event("attached", f"attached {kind} {monitor_id}", monitor_id=monitor_id,
                                   event_id=f"attached:{monitor_id}"))
    return _mutate(task_id, user_id, change)


def record_event(task_id: str, *, kind: str, summary: str = "", monitor_id: str = "",
                 payload: Optional[Dict[str, Any]] = None, event_id: Optional[str] = None,
                 user_id: Optional[str] = None) -> SupervisionTask:
    event = _event(kind, summary, monitor_id, payload, event_id=event_id)

    def change(task: SupervisionTask) -> None:
        _append_event(task, event)
    return _mutate(task_id, user_id, change)


def update_task(task_id: str, *, status: Optional[str] = None, next_review_after_seconds: Optional[int] = None,
                user_id: Optional[str] = None) -> SupervisionTask:
    def change(task: SupervisionTask) -> None:
        if status is not None:
            if status not in VALID_STATUSES:
                raise ValueError(f"status must be one of {sorted(VALID_STATUSES)}")
            task.status = status
        if next_review_after_seconds is not None:
            seconds = int(next_review_after_seconds)
            if seconds < 300:
                raise ValueError("next_review_after_seconds must be at least 300")
            task.next_review_at_ms = now_ms() + seconds * 1000
    return _mutate(task_id, user_id, change)


def ingest_monitor_events(task: SupervisionTask, monitor_id: str, telemetry: Dict[str, Any]) -> List[SupervisionEvent]:
    seen = {e.id for e in task.events}
    out: List[SupervisionEvent] = []
    for raw in telemetry.get("events") or []:
        if not isinstance(raw, dict):
            continue
        kind = raw.get("kind")
        if kind not in VALID_EVENTS:
            continue
        event_id = f"watch:{monitor_id}:{raw.get('id') or raw.get('at') or kind}"
        if event_id in seen:
            continue
        try:
            at_ms = int(float(raw.get("at") or 0) * 1000) or now_ms()
        except (TypeError, ValueError, OverflowError):
            at_ms = now_ms()
        payload = {k: raw[k] for k in ("id", "kind", "at") if k in raw}
        if "completed" in telemetry:
            payload["completed"] = telemetry["completed"]
        if "total" in telemetry:
            payload["total"] = telemetry["total"]
        event = _event(kind, monitor_id=monitor_id, event_id=event_id, at_ms=at_ms, payload=payload)
        out.append(event)
        seen.add(event_id)
    return out
