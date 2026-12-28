# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from agentica.supervision import (
    attach_monitor,
    create_task,
    detach_monitor,
    get_task,
    list_tasks,
    query_events,
    record_event,
    task_events_path,
    task_state_path,
    update_task,
)
from agentica.supervision.store import (
    CANONICAL_MONITOR_KINDS,
    TERMINAL_STATUSES,
    normalize_monitor_kind,
)
from agentica.supervision.types import SupervisionEvent, SupervisionTask
from agentica.tools.base import Tool

_SUPERVISE_DESCRIPTION = """Manage durable long-running task supervision (passive state ledger).

Create a task when the GOAL spans multiple phases, hours/days, compactions, or
restarts — even if only one aggregated `agentica watch` is running right now
(attach `term_N` / `sa_...` / `r_...` via `monitor_ids` on `create` or with
`action="attach"`).
Skip `supervise` for single-shot short background commands (`execute(background=True)`)
or a standalone detached job where you only care about its exit notification
(`agentica watch`).

Passive ledger only: `supervise` persists goal, monitors, milestones, and
`.events.jsonl` across compacts/restarts and updates the UI card. It does NOT
run a timer or wake the model on `review_interval_seconds` — use `cronjob`
only when you actually need a scheduled safety check. `notify` and `budget`
are advisory metadata, not enforced gates.

Deliberately separate from:
- `task`: independent worker or read-only specialist delegation.
- `write_todos`: this conversation's short checklist.

Returns compact, newest-first structured digests (never raw full-history JSON dumps)
along with greppable state/event log paths so multi-week experiments stay accurate
and never suffer tail truncation. Use `action="events"` (with `kind`/`monitor_id`/`search`)
or `grep` on the events log path for deep history."""

_PARAMETERS = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["create", "list", "get", "events", "attach", "detach", "event", "update", "complete", "fail"],
            "description": "Operation: create, list, get, events (query history), attach, detach, event, update, complete, fail",
        },
        "task_id": {"type": "string", "description": "Supervision task id returned by create/list (e.g. sv_...)"},
        "name": {"type": "string", "description": "Short human-readable task name for create"},
        "goal": {"type": "string", "description": "Durable goal/definition of done for create"},
        "monitor_id": {
            "type": "string",
            "description": "Monitor id to attach, detach, or filter by: background terminal/watch (term_83) or subagent (sa_... / r_...)",
        },
        "monitor_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "For create/attach: optional list of monitor ids (term_N / sa_... / r_...) to attach in one call. Auto-infers kind and label.",
        },
        "kind": {
            "type": "string",
            "description": (
                "For attach: canonical monitor kind ('watch', 'command', or 'subagent'; auto-inferred if omitted). "
                "For event: event kind (milestone, progress, blocked, recovered, resource_available, metric_anomaly, stalled, etc.). "
                "For events: optional filter (e.g. 'milestone', 'failed,blocked', or 'all')."
            ),
        },
        "label": {
            "type": "string",
            "description": "For attach: short human-readable description for this monitor (auto-inherited from the job/subagent if omitted)",
        },
        "summary": {
            "type": "string",
            "description": "Short summary for event/complete/fail/detach (also accepted as fallback monitor label on attach)",
        },
        "monitor_filter": {
            "type": "string",
            "enum": ["active", "failed", "all"],
            "description": "For get: which monitors to list ('active' default, 'failed', or 'all')",
        },
        "search": {
            "type": "string",
            "description": "For events: case-insensitive substring or regex filter over event history",
        },
        "limit": {
            "type": "integer",
            "description": "Max items to return (get: recent events default 10; events: default 20, max 200; list: default 20)",
        },
        "notify": {"type": "string", "description": "Optional advisory label for create: silent, exception, milestone, digest (stored for display; does not suppress or push wakes)"},
        "review_interval_seconds": {"type": "integer", "description": "Optional target review cadence in seconds (min 300, default 21600). Stored as a due timestamp only — does NOT wake the model; pair with cronjob for timed checks"},
        "next_review_after_seconds": {"type": "integer", "description": "For update: set the next due-review timestamp relative to now in seconds (min 300). Display/query metadata only; does NOT wake the model"},
        "status": {"type": "string", "description": "For update: running, paused, blocked, completed, failed, stopped, killed"},
        "include_done": {"type": "boolean", "description": "For list: include completed/failed/stopped/killed tasks"},
        "budget": {"type": "string", "description": "Optional JSON metadata object for token/wake/cost budget (advisory only; not enforced)"},
        "payload": {"type": "string", "description": "Optional JSON object attached to an event"},
    },
    "required": ["action"],
}

_TERM_ID_RE = re.compile(r"^term_[0-9]+$")
_SUBAGENT_ID_RE = re.compile(r"^(sa_|r_|run_)[A-Za-z0-9_-]+$")
_SETTLED_MONITOR_STATUSES = TERMINAL_STATUSES | {"paused"}
_ALERT_MONITOR_STATUSES = {
    "failed", "killed", "lost", "stalled", "unknown", "stop_unknown", "unwatched",
    "error", "timeout", "max_turns", "tool_call_limit", "truncated",
}
_SUBAGENT_SETTLED_STATUSES = {"completed", "error", "cancelled", "interrupted", "timeout", "max_turns", "tool_call_limit", "truncated"}


def _parse_object(text: Optional[str], name: str) -> Dict[str, Any]:
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be a JSON object")
    return data


def _fmt_ts(ms: int) -> str:
    if not ms or ms <= 0:
        return "-"
    try:
        return datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M")
    except (OSError, OverflowError, ValueError):
        return "-"


def _clip(text: str, max_chars: int = 220) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1] + "…"


def _fmt_eta(seconds: Any) -> str:
    try:
        total = int(float(seconds))
    except (TypeError, ValueError):
        return ""
    if total <= 0:
        return ""
    hours, rem = divmod(total, 3600)
    minutes = rem // 60
    if hours:
        return f"{hours}h{minutes}m" if minutes else f"{hours}h"
    if minutes:
        return f"{minutes}m"
    return f"{total}s"


def _resolve_monitor_rows(
    task: SupervisionTask,
    job_views: Dict[str, Dict[str, Any]],
    agent: Any = None,
) -> List[Dict[str, Any]]:
    """Return monitor rows ordered newest-first with resolved live/settled status."""
    subagent_registry = None
    if agent is not None and any(m.kind == "subagent" or _SUBAGENT_ID_RE.match(m.id) for m in task.monitors):
        try:
            from agentica.subagents import SubagentRegistry

            subagent_registry = SubagentRegistry()
        except Exception:
            subagent_registry = None

    rows: List[Dict[str, Any]] = []
    # Preserve reverse attachment order so newest monitors come first.
    for idx, m in enumerate(task.monitors):
        recorded = task.monitor_status.get(m.id)
        job = job_views.get(m.id)
        sub_snap = None
        if job is None and subagent_registry is not None and (m.kind == "subagent" or _SUBAGENT_ID_RE.match(m.id)):
            try:
                sub_snap = subagent_registry.supervision_snapshot(agent, m.id)
            except Exception:
                sub_snap = None

        status = recorded or ""
        if not status and job is not None:
            health = (job.get("telemetry") or {}).get("health") if job.get("status") == "running" else None
            if health == "unreachable":
                status = "lost"
            elif health:
                status = str(health)
            else:
                status = str(job.get("status") or "running")
        elif not status and sub_snap is not None:
            status = str(sub_snap.get("status") or "running")
        elif not status:
            status = "unlinked"

        label = m.label or (job.get("label") if job else "") or (sub_snap.get("label") if sub_snap else "")
        if label == m.id:
            label = ""

        progress_bits: List[str] = []
        if job is not None:
            telem = job.get("telemetry") or {}
            if "completed" in telem:
                comp = telem["completed"]
                tot = telem.get("total")
                progress_bits.append(f"{comp}/{tot}" if tot else str(comp))
            if status == "running" and telem.get("eta_seconds"):
                eta = _fmt_eta(telem["eta_seconds"])
                if eta:
                    progress_bits.append(f"eta {eta}")
            if not progress_bits and status in {"running", "unwatched", "stop_unknown"} and job.get("progress"):
                progress_bits.append(_clip(str(job["progress"]), 90))
            if job.get("exit_code") not in (None, 0):
                progress_bits.append(f"exit {job['exit_code']}")
        elif sub_snap is not None:
            if sub_snap.get("current_tool"):
                progress_bits.append(f"tool: {sub_snap['current_tool']}")
            elif sub_snap.get("tool_count"):
                progress_bits.append(f"{sub_snap['tool_count']} tools")

        log_path = ""
        if job is not None and job.get("log_path"):
            log_path = str(job["log_path"])
        elif sub_snap is not None and sub_snap.get("transcript_path"):
            log_path = str(sub_snap["transcript_path"])

        is_settled = status in _SETTLED_MONITOR_STATUSES or (
            sub_snap is not None and status in _SUBAGENT_SETTLED_STATUSES
        )
        is_alert = status in _ALERT_MONITOR_STATUSES
        rows.append({
            "idx": idx,
            "monitor": m,
            "id": m.id,
            "kind": m.kind,
            "status": status,
            "label": _clip(str(label), 120) if label else "",
            "progress": ", ".join(progress_bits),
            "log_path": log_path,
            "is_settled": is_settled,
            "is_alert": is_alert,
            "unlinked": status == "unlinked",
        })

    rows.sort(key=lambda r: (r["monitor"].attached_at_ms, r["idx"]), reverse=True)
    return rows


def _monitor_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    active = sum(1 for r in rows if not r["is_settled"])
    completed = sum(1 for r in rows if r["status"] == "completed")
    failed = sum(1 for r in rows if r["status"] in {"failed", "killed", "error", "timeout", "max_turns", "tool_call_limit", "truncated"})
    stopped = sum(1 for r in rows if r["status"] in {"stopped", "paused", "cancelled", "interrupted"})
    unlinked = sum(1 for r in rows if r["unlinked"])
    return {
        "total": len(rows),
        "active": active,
        "completed": completed,
        "failed": failed,
        "stopped": stopped,
        "unlinked": unlinked,
    }


def _fmt_counts(counts: Dict[str, int]) -> str:
    parts = [f"{counts['active']} active", f"{counts['completed']} completed"]
    if counts["failed"]:
        parts.append(f"{counts['failed']} failed")
    if counts["stopped"]:
        parts.append(f"{counts['stopped']} stopped/paused")
    if counts["unlinked"]:
        parts.append(f"{counts['unlinked']} unlinked")
    return f"{' · '.join(parts)} ({counts['total']} total)"


def _fmt_monitor_line(row: Dict[str, Any], *, include_log: bool = True) -> str:
    head = f"- `{row['id']}` [{row['kind']} · {row['status']}]"
    bits: List[str] = []
    if row["label"]:
        bits.append(row["label"])
    if row["progress"]:
        bits.append(row["progress"])
    if include_log and row["log_path"]:
        bits.append(f"log: `{row['log_path']}`")
    return f"{head} " + " | ".join(bits) if bits else head


def _fmt_event_line(ev: SupervisionEvent, *, max_summary: int = 240) -> str:
    mid = f" ({ev.monitor_id})" if ev.monitor_id else ""
    summary = _clip(ev.summary, max_summary) if ev.summary else ""
    extra = ""
    if not summary and ev.payload:
        keys = [f"{k}={v}" for k, v in ev.payload.items() if k in ("exit_code", "completed", "total", "subagent_status")]
        if keys:
            extra = ", ".join(keys)
    text = summary or extra
    return f"- [{_fmt_ts(ev.at_ms)}] {ev.kind}{mid}" + (f": {text}" if text else "")


def _files_line(task_id: str, user_id: Optional[str]) -> str:
    state_p = task_state_path(task_id, user_id)
    events_p = task_events_path(task_id, user_id)
    return f"state=`{state_p}` | events=`{events_p}`"


class SuperviseTool(Tool):
    def __init__(self, owner: Optional[str] = None):
        super().__init__(name="supervise", description=_SUPERVISE_DESCRIPTION)
        self._owner = owner
        self.register(self.supervise, is_destructive=True, parameters_override=_PARAMETERS)

    def _job_views(self, session_id: str, user_id: Optional[str], *, ingest: bool = False) -> Dict[str, Dict[str, Any]]:
        if not session_id:
            return {}
        try:
            from agentica.tools.background_processes import load_supervision_job_views

            return load_supervision_job_views(session_id=session_id, user_id=user_id, ingest=ingest)
        except Exception:
            return {}

    def _format_write_receipt(
        self,
        headline: str,
        task: SupervisionTask,
        user_id: Optional[str],
        agent: Any,
        *,
        extra_lines: Optional[List[str]] = None,
    ) -> str:
        views = self._job_views(task.session_id, user_id, ingest=False)
        rows = _resolve_monitor_rows(task, views, agent)
        counts = _monitor_counts(rows)
        lines = [headline]
        if extra_lines:
            lines.extend(extra_lines)
        lines.append(f"- Status: {task.status} | Monitors: {_fmt_counts(counts)}")
        active_rows = [r for r in rows if not r["is_settled"]]
        if active_rows:
            preview = "; ".join(
                f"`{r['id']}` [{r['kind']}/{r['status']}]" + (f" {_clip(r['label'], 48)}" if r["label"] else "")
                for r in active_rows[:6]
            )
            more = f" (+{len(active_rows) - 6} more)" if len(active_rows) > 6 else ""
            lines.append(f"- Active: {preview}{more}")
        lines.append(f"- Files: {_files_line(task.id, user_id)}")
        return "\n".join(lines)

    def _format_task_detail(
        self,
        task: SupervisionTask,
        user_id: Optional[str],
        agent: Any,
        *,
        monitor_filter: str = "active",
        events_limit: int = 10,
    ) -> str:
        views = self._job_views(task.session_id, user_id, ingest=True)
        # Re-read after ingest so freshly settled monitors reflect immediately.
        refreshed = get_task(task.id, user_id) or task
        rows = _resolve_monitor_rows(refreshed, views, agent)
        counts = _monitor_counts(rows)

        lines = [
            f"## Supervision `{refreshed.id}` — {refreshed.name}",
            (
                f"- Status: {refreshed.status} | Notify: {refreshed.notify}"
                f" | Next review: {_fmt_ts(refreshed.next_review_at_ms)}"
                f" | Updated: {_fmt_ts(refreshed.updated_at_ms)}"
            ),
            f"- Goal: {refreshed.goal}",
            f"- Monitors: {_fmt_counts(counts)}",
        ]

        flt = (monitor_filter or "active").strip().lower()
        active_rows = [r for r in rows if not r["is_settled"]]
        failed_rows = [r for r in rows if r["is_alert"] and r["is_settled"]]

        if flt == "all":
            shown = active_rows + [r for r in rows if r["is_settled"]]
            cap = 40
            lines.append("")
            lines.append(f"### Monitors (showing {min(len(shown), cap)} of {len(shown)}, active & newest first)")
            for r in shown[:cap]:
                lines.append(_fmt_monitor_line(r, include_log=not r["is_settled"]))
            if len(shown) > cap:
                lines.append(f"- ... and {len(shown) - cap} older monitor(s) omitted (inspect state file for full list).")
        elif flt == "failed":
            alerts = [r for r in rows if r["is_alert"]]
            cap = 25
            lines.append("")
            lines.append(f"### Failed / Alerted Monitors ({min(len(alerts), cap)} of {len(alerts)}, newest first)")
            if alerts:
                for r in alerts[:cap]:
                    lines.append(_fmt_monitor_line(r, include_log=True))
                if len(alerts) > cap:
                    lines.append(f"- ... and {len(alerts) - cap} older failed monitor(s).")
            else:
                lines.append("- None.")
        else:
            # Default: active monitors first (full detail), plus latest 3 failures if any.
            if active_rows:
                cap = 25
                lines.append("")
                lines.append(f"### Active Monitors ({len(active_rows)}, newest first)")
                for r in active_rows[:cap]:
                    lines.append(_fmt_monitor_line(r, include_log=True))
                if len(active_rows) > cap:
                    lines.append(f"- ... and {len(active_rows) - cap} more active monitor(s).")
            if failed_rows:
                lines.append("")
                lines.append(f"### Recent Failed / Killed Monitors (latest {min(len(failed_rows), 3)} of {len(failed_rows)})")
                for r in failed_rows[:3]:
                    lines.append(_fmt_monitor_line(r, include_log=False))
            settled_count = counts["total"] - counts["active"]
            if settled_count > 0:
                lines.append(
                    f"- Settled history: {settled_count} monitor(s) hidden by default "
                    f"(use `monitor_filter=\"failed\"` or `monitor_filter=\"all\"` to inspect)."
                )

        if counts["unlinked"] > 0:
            lines.append(
                f"- Note: {counts['unlinked']} monitor(s) have no active/disk record (`unlinked`). "
                f"Detach obsolete ones with `supervise(action=\"detach\", task_id=\"{refreshed.id}\", monitor_id=\"...\")`."
            )

        ev_cap = max(1, min(int(events_limit or 10), 50))
        recent, total_non_bk = query_events(refreshed.id, user_id, limit=ev_cap)
        total_all = max(refreshed.total_events, len(refreshed.events))
        lines.append("")
        lines.append(
            f"### Recent Events (newest first, showing {len(recent)} of {total_non_bk} meaningful; {total_all} total)"
        )
        if recent:
            for ev in recent:
                lines.append(_fmt_event_line(ev))
        else:
            lines.append("- No events recorded yet.")

        lines.append("")
        lines.append(f"Files (greppable): {_files_line(refreshed.id, user_id)}")
        lines.append(
            f'Tip: Query history with `supervise(action="events", task_id="{refreshed.id}", '
            f'kind="milestone", search="...", limit=20)` or `grep` the events log.'
        )
        return "\n".join(lines)

    def _format_task_list(self, tasks: List[SupervisionTask], user_id: Optional[str], agent: Any, include_done: bool) -> str:
        if not tasks:
            scope = "all" if include_done else "active"
            return f"No {scope} supervision tasks."
        header_scope = "all" if include_done else "active"
        lines = [f"## Supervision Tasks ({len(tasks)} {header_scope})"]
        views_by_session: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for task in tasks:
            if task.session_id and task.session_id not in views_by_session:
                views_by_session[task.session_id] = self._job_views(task.session_id, user_id, ingest=False)
            rows = _resolve_monitor_rows(task, views_by_session.get(task.session_id, {}), agent)
            counts = _monitor_counts(rows)
            lines.append(
                f"- `{task.id}` [{task.status}] **{task.name}** — {_fmt_counts(counts)} | updated: {_fmt_ts(task.updated_at_ms)}"
            )
            lines.append(f"  Goal: {_clip(task.goal, 180)}")
            latest, _ = query_events(task.id, user_id, limit=1)
            if latest:
                lines.append(f"  Latest: {_fmt_event_line(latest[0], max_summary=180)[2:]}")
            lines.append(f"  Files: {_files_line(task.id, user_id)}")
        return "\n".join(lines)

    def _attach_one(
        self,
        task_id: str,
        mid: str,
        *,
        session_id: str,
        user_id: Optional[str],
        agent: Any,
        kind: Optional[str] = None,
        explicit_label: str = "",
    ) -> Dict[str, Any]:
        """Attach one terminal/watch/subagent monitor and reconcile settled state."""
        mid = mid.strip()
        norm_kind, norm_label = normalize_monitor_kind(kind, mid, explicit_label)
        caller_specified_canonical = (kind or "").strip().lower() in CANONICAL_MONITOR_KINDS

        linked_record = False
        linked_log = ""
        effective_session_id = session_id
        linked_bg_rec: Optional[Dict[str, Any]] = None
        linked_sub_snap: Optional[Dict[str, Any]] = None

        if _TERM_ID_RE.fullmatch(mid):
            try:
                from agentica.tools.background_processes import link_supervision_record

                linked_bg_rec = link_supervision_record(
                    session_id=session_id,
                    monitor_id=mid,
                    task_id=task_id,
                    user_id=user_id,
                )
            except Exception:
                linked_bg_rec = None
            if linked_bg_rec is not None:
                linked_record = True
                linked_log = str(linked_bg_rec.get("log_path") or "")
                effective_session_id = str(linked_bg_rec.get("session_id") or session_id)
                if not caller_specified_canonical:
                    rec_kind = str(linked_bg_rec.get("kind") or "")
                    if rec_kind in {"watch", "command"}:
                        norm_kind = rec_kind
                if not norm_label:
                    rec_label = " ".join(str(linked_bg_rec.get("label") or "").split())
                    if rec_label and rec_label != mid:
                        norm_label = rec_label[:160]
        elif norm_kind == "subagent" or _SUBAGENT_ID_RE.match(mid):
            norm_kind = "subagent"
            if agent is not None:
                try:
                    from agentica.subagents import SubagentRegistry

                    linked_sub_snap = SubagentRegistry().attach_supervision(agent, mid, task_id)
                except Exception:
                    linked_sub_snap = None
            if linked_sub_snap is not None:
                linked_record = True
                linked_log = str(linked_sub_snap.get("transcript_path") or "")
                if not norm_label:
                    norm_label = str(linked_sub_snap.get("label") or "")[:160]

        task = attach_monitor(
            task_id,
            monitor_id=mid,
            kind=norm_kind,
            session_id=effective_session_id,
            label=norm_label,
            user_id=user_id,
        )

        # Immediately reconcile if the attached terminal/subagent already settled or emitted telemetry.
        if linked_bg_rec is not None and (
            linked_bg_rec.get("finished_at") is not None or linked_bg_rec.get("telemetry")
        ):
            try:
                from agentica.tools.background_processes import ingest_supervision_record

                ingest_supervision_record(linked_bg_rec, owner=user_id or "")
                task = get_task(task_id, user_id) or task
            except Exception:
                pass
        elif linked_sub_snap is not None and linked_sub_snap.get("finished"):
            try:
                from agentica.subagents import SubagentRegistry

                ev_kind = SubagentRegistry._supervision_event_kind(str(linked_sub_snap.get("status") or ""))
                if ev_kind:
                    task = record_event(
                        task_id,
                        kind=ev_kind,
                        monitor_id=mid,
                        summary=f"subagent {mid} ({norm_label or linked_sub_snap.get('subagent_type', '')}) {linked_sub_snap.get('status')}",
                        payload={
                            "agent_id": linked_sub_snap.get("agent_id", ""),
                            "run_id": linked_sub_snap.get("run_id", ""),
                            "subagent_status": linked_sub_snap.get("status", ""),
                        },
                        event_id=f"subagent:{linked_sub_snap.get('run_id', mid)}:{ev_kind}",
                        user_id=user_id,
                    )
            except Exception:
                pass

        return {
            "task": task,
            "monitor_id": mid,
            "kind": norm_kind,
            "label": norm_label,
            "linked_record": linked_record,
            "linked_log": linked_log,
        }

    def _unattached_live_hint(
        self,
        task: SupervisionTask,
        session_id: str,
        user_id: Optional[str],
    ) -> Optional[str]:
        """List currently running session jobs not yet linked to any supervision task."""
        if not session_id:
            return None
        views = self._job_views(session_id, user_id, ingest=False)
        attached = {m.id for m in task.monitors}
        live_statuses = {"running", "unwatched", "stop_unknown"}
        candidates: List[str] = []
        for jid, v in views.items():
            if jid in attached or v.get("supervision_task_id"):
                continue
            if v.get("status") not in live_statuses:
                continue
            kind = str(v.get("kind") or "command")
            label = " ".join(str(v.get("label") or "").split())
            label_part = f" {_clip(label, 40)}" if label and label != jid else ""
            candidates.append(f"`{jid}` [{kind}]{label_part}")
        if not candidates:
            return None
        shown = ", ".join(candidates[:5])
        more = f" (+{len(candidates) - 5} more)" if len(candidates) > 5 else ""
        return (
            f"- Unattached live job(s) in this session: {shown}{more}. "
            f'Attach related ones with `supervise(action="attach", task_id="{task.id}", monitor_ids=[...])`.'
        )

    def supervise(
        self,
        action: str,
        task_id: Optional[str] = None,
        name: Optional[str] = None,
        goal: Optional[str] = None,
        monitor_id: Optional[str] = None,
        monitor_ids: Optional[List[str]] = None,
        kind: Optional[str] = None,
        label: Optional[str] = None,
        summary: Optional[str] = None,
        monitor_filter: Optional[str] = None,
        search: Optional[str] = None,
        limit: Optional[int] = None,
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
                extra_lines = [
                    f"- Goal: {task.goal}",
                    f"- Review target: {_fmt_ts(task.next_review_at_ms)} (advisory; no auto-wake)",
                ]
                requested_mids: List[str] = []
                seen_mids: set[str] = set()
                extra_mids = [monitor_ids] if isinstance(monitor_ids, str) else list(monitor_ids or [])
                for raw in ([monitor_id] if monitor_id else []) + extra_mids:
                    mid = str(raw or "").strip()
                    if mid and mid not in seen_mids:
                        seen_mids.add(mid)
                        requested_mids.append(mid)
                if requested_mids:
                    attached_bits: List[str] = []
                    for mid in requested_mids:
                        res = self._attach_one(
                            task.id,
                            mid,
                            session_id=session_id,
                            user_id=user_id,
                            agent=agent,
                            kind=kind if len(requested_mids) == 1 else None,
                            explicit_label=" ".join((label or "").split()) if len(requested_mids) == 1 else "",
                        )
                        task = res["task"]
                        attached_bits.append(f"`{mid}` ({res['kind']})")
                    extra_lines.append(f"- Attached: {', '.join(attached_bits)}")
                hint = self._unattached_live_hint(task, session_id, user_id)
                if hint:
                    extra_lines.append(hint)
                return self._format_write_receipt(
                    f"Created supervision task `{task.id}` — {task.name}",
                    task,
                    user_id,
                    agent,
                    extra_lines=extra_lines,
                )

            if act == "list":
                list_cap = max(1, min(int(limit or 20), 100))
                tasks = list_tasks(user_id=user_id, include_done=include_done, limit=list_cap)
                return self._format_task_list(tasks, user_id, agent, include_done=include_done)

            if act == "get":
                if not task_id:
                    return "Error: task_id is required"
                task = get_task(task_id, user_id)
                if task is None:
                    return f"Error: supervision task `{task_id}` not found"
                return self._format_task_detail(
                    task,
                    user_id,
                    agent,
                    monitor_filter=monitor_filter or "active",
                    events_limit=limit or 10,
                )

            if act == "events":
                if not task_id:
                    return "Error: task_id is required"
                task = get_task(task_id, user_id)
                if task is None:
                    return f"Error: supervision task `{task_id}` not found"
                ev_limit = max(1, min(int(limit or 20), 200))
                matched, total = query_events(
                    task_id,
                    user_id,
                    kind=kind,
                    monitor_id=monitor_id,
                    search=search,
                    limit=ev_limit,
                )
                filters = [
                    f"kind={kind}" if kind else "",
                    f"monitor={monitor_id}" if monitor_id else "",
                    f"search={search!r}" if search else "",
                ]
                filter_desc = ", ".join(f for f in filters if f) or "non-bookkeeping"
                lines = [
                    f"## Events for `{task.id}` — {task.name} ({filter_desc}; showing {len(matched)} of {total}, newest first)",
                ]
                if matched:
                    lines.extend(_fmt_event_line(ev, max_summary=360) for ev in matched)
                else:
                    lines.append("- No matching events.")
                lines.append(f"- Events log (greppable): `{task_events_path(task.id, user_id)}`")
                return "\n".join(lines)

            if act == "attach":
                target_mids: List[str] = []
                seen_mids = set()
                extra_mids = [monitor_ids] if isinstance(monitor_ids, str) else list(monitor_ids or [])
                for raw in ([monitor_id] if monitor_id else []) + extra_mids:
                    mid = str(raw or "").strip()
                    if mid and mid not in seen_mids:
                        seen_mids.add(mid)
                        target_mids.append(mid)
                if not task_id or not target_mids:
                    return "Error: task_id and monitor_id are required"
                # Validate task existence before mutating any external background record or subagent run.
                if get_task(task_id, user_id) is None:
                    raise KeyError(task_id)
                single = len(target_mids) == 1
                explicit_label = " ".join(((label or summary or "")).split()) if single else ""
                extra = []
                for mid in target_mids:
                    res = self._attach_one(
                        task_id,
                        mid,
                        session_id=session_id,
                        user_id=user_id,
                        agent=agent,
                        kind=kind if single else None,
                        explicit_label=explicit_label,
                    )
                    task = res["task"]
                    extra.append(
                        f"- Monitor: `{mid}` ({res['kind']}) | Record linked: {'yes' if res['linked_record'] else 'no'}"
                        + (f" | Label: {_clip(res['label'], 120)}" if res["label"] else "")
                    )
                    if res["linked_log"]:
                        extra.append(f"- Log: `{res['linked_log']}`")
                headline = (
                    f"Attached `{target_mids[0]}` to `{task.id}` — {task.name}"
                    if single
                    else f"Attached {len(target_mids)} monitors to `{task.id}` — {task.name}"
                )
                return self._format_write_receipt(
                    headline,
                    task,
                    user_id,
                    agent,
                    extra_lines=extra,
                )

            if act == "detach":
                if not task_id or not monitor_id:
                    return "Error: task_id and monitor_id are required"
                mid = monitor_id.strip()
                task = detach_monitor(task_id, monitor_id=mid, reason=summary or "", user_id=user_id)
                if _TERM_ID_RE.fullmatch(mid):
                    try:
                        from agentica.tools.background_processes import unlink_supervision_record

                        unlink_supervision_record(
                            session_id=session_id,
                            monitor_id=mid,
                            task_id=task.id,
                            user_id=user_id,
                        )
                    except Exception:
                        pass
                elif agent is not None and _SUBAGENT_ID_RE.match(mid):
                    try:
                        from agentica.subagents import SubagentRegistry

                        SubagentRegistry().detach_supervision(agent, mid, task.id)
                    except Exception:
                        pass
                return self._format_write_receipt(
                    f"Detached `{mid}` from `{task.id}` — {task.name}",
                    task,
                    user_id,
                    agent,
                )

            if act == "event":
                if not task_id:
                    return "Error: task_id is required"
                ev_kind = kind or "progress"
                task = record_event(
                    task_id,
                    kind=ev_kind,
                    summary=summary or "",
                    monitor_id=monitor_id or "",
                    payload=_parse_object(payload, "payload"),
                    user_id=user_id,
                )
                latest = task.events[-1] if task.events else None
                extra = [_fmt_event_line(latest, max_summary=300)] if latest else []
                return self._format_write_receipt(
                    f"Recorded `{ev_kind}` on `{task.id}` — {task.name}",
                    task,
                    user_id,
                    agent,
                    extra_lines=extra,
                )

            if act in {"complete", "fail"}:
                if not task_id:
                    return "Error: task_id is required"
                ev_kind = "completed" if act == "complete" else "failed"
                task = record_event(
                    task_id,
                    kind=ev_kind,
                    summary=summary or "",
                    monitor_id=monitor_id or "",
                    payload=_parse_object(payload, "payload"),
                    user_id=user_id,
                )
                latest = task.events[-1] if task.events else None
                extra = [_fmt_event_line(latest, max_summary=300)] if latest else []
                return self._format_write_receipt(
                    f"Marked `{task.id}` ({task.name}) as {ev_kind}",
                    task,
                    user_id,
                    agent,
                    extra_lines=extra,
                )

            if act == "update":
                if not task_id:
                    return "Error: task_id is required"
                task = update_task(
                    task_id,
                    status=status,
                    next_review_after_seconds=next_review_after_seconds,
                    user_id=user_id,
                )
                extra = [f"- Next review: {_fmt_ts(task.next_review_at_ms)}"]
                return self._format_write_receipt(
                    f"Updated `{task.id}` — {task.name}",
                    task,
                    user_id,
                    agent,
                    extra_lines=extra,
                )
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            return f"Error: {exc}"
        return f"Error: unsupported action {action!r}"

    def __repr__(self) -> str:
        return "SuperviseTool()"
