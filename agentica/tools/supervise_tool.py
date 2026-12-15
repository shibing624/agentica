# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from agentica.supervision import attach_monitor, create_task, get_task, list_tasks, record_event, update_task
from agentica.tools.base import Tool

_SUPERVISE_DESCRIPTION = """Manage durable long-running task supervision.

This is for multi-hour/day work that has background commands or external watches.
It is deliberately separate from:
- `task`: independent worker or read-only specialist delegation.
- `write_todos`: this conversation's short checklist.

Use `supervise` to create a named long-running task, attach `execute(background=True)`
/ `agentica watch` ids to it, record structured events, list status, or mark final
completion. Supervision stores compact task state and event history so normal
monitoring does not require hourly LLM cron turns."""

_PARAMETERS = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "description": "create, list, get, attach, event, update, complete, fail"},
        "task_id": {"type": "string", "description": "Supervision task id returned by create/list"},
        "name": {"type": "string", "description": "Short human-readable task name for create"},
        "goal": {"type": "string", "description": "Durable goal/definition of done for create"},
        "monitor_id": {"type": "string", "description": "Background job or watch id to attach or report from, e.g. term_83"},
        "kind": {"type": "string", "description": "For attach: monitor kind. For event: event kind such as stalled/completed/resource_available"},
        "summary": {"type": "string", "description": "Short event summary"},
        "notify": {"type": "string", "description": "Notification policy for create: silent, exception, milestone, digest"},
        "review_interval_seconds": {"type": "integer", "description": "Maximum interval between model reviews; min 300"},
        "next_review_after_seconds": {"type": "integer", "description": "For update: schedule next model review relative to now; min 300"},
        "status": {"type": "string", "description": "For update: running, paused, blocked, completed, failed, stopped, killed"},
        "include_done": {"type": "boolean", "description": "List completed/failed/stopped/killed tasks too"},
        "budget": {"type": "string", "description": "Optional JSON object for token/wake/cost budget"},
        "payload": {"type": "string", "description": "Optional JSON object attached to an event"},
    },
}


def _json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _parse_object(text: Optional[str], name: str) -> Dict[str, Any]:
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be a JSON object")
    return data


class SuperviseTool(Tool):
    def __init__(self, owner: Optional[str] = None):
        super().__init__(name="supervise", description=_SUPERVISE_DESCRIPTION)
        self._owner = owner
        self.register(self.supervise, is_destructive=True, parameters_override=_PARAMETERS)

    def supervise(
        self,
        action: str,
        task_id: Optional[str] = None,
        name: Optional[str] = None,
        goal: Optional[str] = None,
        monitor_id: Optional[str] = None,
        kind: Optional[str] = None,
        summary: Optional[str] = None,
        notify: Optional[str] = None,
        review_interval_seconds: Optional[int] = None,
        next_review_after_seconds: Optional[int] = None,
        status: Optional[str] = None,
        include_done: bool = False,
        budget: Optional[str] = None,
        payload: Optional[str] = None,
        agent: Any = None,
    ) -> str:
        act = (action or "").strip().lower()
        user_id = self._owner or (agent.user_id if agent is not None else None)
        session_id = agent.session_id if agent is not None else ""
        try:
            if act == "create":
                task = create_task(
                    name=name or "",
                    goal=goal or "",
                    session_id=session_id,
                    user_id=user_id,
                    notify=notify or "exception",
                    review_interval_seconds=review_interval_seconds or 21600,
                    budget=_parse_object(budget, "budget"),
                )
                return _json({"success": True, "task": task.to_dict()})
            if act == "list":
                return _json({"success": True, "tasks": [t.to_dict() for t in list_tasks(user_id=user_id, include_done=include_done)]})
            if act == "get":
                if not task_id:
                    return _json({"success": False, "error": "task_id is required"})
                task = get_task(task_id, user_id)
                return _json({"success": bool(task), "task": task.to_dict() if task else None})
            if act == "attach":
                if not task_id or not monitor_id:
                    return _json({"success": False, "error": "task_id and monitor_id are required"})
                task = attach_monitor(task_id, monitor_id=monitor_id, kind=kind or "watch", session_id=session_id,
                                      label=summary or "", user_id=user_id)
                linked = False
                try:
                    from agentica.tools.background_processes import tag_supervision_record
                    linked = tag_supervision_record(
                        session_id=session_id, monitor_id=monitor_id, task_id=task_id, user_id=user_id,
                    )
                except Exception:
                    linked = False
                return _json({"success": True, "linked_record": linked, "task": task.to_dict()})
            if act == "event":
                if not task_id:
                    return _json({"success": False, "error": "task_id is required"})
                task = record_event(task_id, kind=kind or "progress", summary=summary or "", monitor_id=monitor_id or "",
                                    payload=_parse_object(payload, "payload"), user_id=user_id)
                return _json({"success": True, "task": task.to_dict()})
            if act in {"complete", "fail"}:
                if not task_id:
                    return _json({"success": False, "error": "task_id is required"})
                task = record_event(task_id, kind="completed" if act == "complete" else "failed", summary=summary or "",
                                    monitor_id=monitor_id or "", payload=_parse_object(payload, "payload"), user_id=user_id)
                return _json({"success": True, "task": task.to_dict()})
            if act == "update":
                if not task_id:
                    return _json({"success": False, "error": "task_id is required"})
                task = update_task(task_id, status=status, next_review_after_seconds=next_review_after_seconds, user_id=user_id)
                return _json({"success": True, "task": task.to_dict()})
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            return _json({"success": False, "error": str(exc)})
        return _json({"success": False, "error": "unsupported action"})

    def __repr__(self) -> str:
        return "SuperviseTool()"
