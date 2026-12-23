# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class MonitorRef:
    id: str
    kind: str
    session_id: str = ""
    label: str = ""
    attached_at_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "session_id": self.session_id,
            "label": self.label,
        }
        if self.attached_at_ms:
            out["attached_at_ms"] = self.attached_at_ms
        return out

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "MonitorRef":
        return MonitorRef(
            id=str(data["id"]),
            kind=str(data.get("kind") or "watch"),
            session_id=str(data.get("session_id") or ""),
            label=str(data.get("label") or ""),
            attached_at_ms=int(data.get("attached_at_ms") or 0),
        )


@dataclass(frozen=True)
class SupervisionEvent:
    id: str
    kind: str
    at_ms: int
    monitor_id: str = ""
    summary: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "at_ms": self.at_ms,
            "monitor_id": self.monitor_id,
            "summary": self.summary,
            "payload": self.payload,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "SupervisionEvent":
        payload = data.get("payload") or {}
        return SupervisionEvent(
            id=str(data["id"]),
            kind=str(data["kind"]),
            at_ms=int(data.get("at_ms") or 0),
            monitor_id=str(data.get("monitor_id") or ""),
            summary=str(data.get("summary") or ""),
            payload=payload if isinstance(payload, dict) else {},
        )


@dataclass
class SupervisionTask:
    id: str
    name: str
    goal: str
    session_id: str
    user_id: str = ""
    status: str = "running"
    notify: str = "exception"
    review_interval_seconds: int = 21600
    next_review_at_ms: int = 0
    last_review_at_ms: int = 0
    budget: Dict[str, Any] = field(default_factory=dict)
    monitor_status: Dict[str, str] = field(default_factory=dict)
    created_at_ms: int = 0
    updated_at_ms: int = 0
    monitors: List[MonitorRef] = field(default_factory=list)
    events: List[SupervisionEvent] = field(default_factory=list)
    total_events: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "goal": self.goal,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "status": self.status,
            "notify": self.notify,
            "review_interval_seconds": self.review_interval_seconds,
            "next_review_at_ms": self.next_review_at_ms,
            "last_review_at_ms": self.last_review_at_ms,
            "budget": self.budget,
            "monitor_status": self.monitor_status,
            "created_at_ms": self.created_at_ms,
            "updated_at_ms": self.updated_at_ms,
            "monitors": [m.to_dict() for m in self.monitors],
            "events": [e.to_dict() for e in self.events],
            "total_events": max(self.total_events, len(self.events)),
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "SupervisionTask":
        monitors = data.get("monitors") or []
        events = data.get("events") or []
        parsed_events = [SupervisionEvent.from_dict(e) for e in events if isinstance(e, dict) and e.get("id") and e.get("kind")]
        return SupervisionTask(
            id=str(data["id"]),
            name=str(data["name"]),
            goal=str(data["goal"]),
            session_id=str(data.get("session_id") or ""),
            user_id=str(data.get("user_id") or ""),
            status=str(data.get("status") or "running"),
            notify=str(data.get("notify") or "exception"),
            review_interval_seconds=int(data.get("review_interval_seconds") or 21600),
            next_review_at_ms=int(data.get("next_review_at_ms") or 0),
            last_review_at_ms=int(data.get("last_review_at_ms") or 0),
            budget=data.get("budget") if isinstance(data.get("budget"), dict) else {},
            monitor_status=data.get("monitor_status") if isinstance(data.get("monitor_status"), dict) else {},
            created_at_ms=int(data.get("created_at_ms") or 0),
            updated_at_ms=int(data.get("updated_at_ms") or 0),
            monitors=[MonitorRef.from_dict(m) for m in monitors if isinstance(m, dict) and m.get("id")],
            events=parsed_events,
            total_events=max(int(data.get("total_events") or 0), len(parsed_events)),
        )


TaskList = List[SupervisionTask]
