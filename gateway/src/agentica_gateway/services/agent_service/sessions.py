# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Session listing, SessionLog locating, fork/feedback/archive/pin, and background jobs.
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from agentica.compression.tool_result_storage import safe_user_segment
from agentica.security.redact import redact_sensitive_text
from agentica.session.catalog import (
    DEFAULT_RECENT_DAYS,
    Catalog,
    LiveState,
    forget_preview,
    im_source_of_session_id,
    list_catalog,
)
from agentica.session.log import SessionLog, iso_timestamp
from agentica.session.rows import strip_image_markers, tool_error_of
from agentica.run.context import RunSource
from agentica.subagents import SubagentRegistry
from agentica.subagents.session import Owner, SubagentSession, child_meta_index
from agentica.tools.background_processes import (
    BackgroundProcess,
    BackgroundProcessCompleted,
    BackgroundProcessRegistry,
    background_job_view_from_process,
    background_report_from_record,
    background_result_for_agent,
    claim_job_delivery,
    completed_from_record,
    delivery_owner,
    load_session_job_views,
    ingest_supervision_record,
    ingest_supervision_records,
    list_all_job_views,
    mark_job_delivered,
    max_report_wakes,
    note_job_delivery_failure,
    read_log_tail,
    record_file_is_settled,
    release_job_claim,
    render_batch_report,
    report_wake_allowed,
    stop_all_session_jobs,
    stop_session_job,
    scan_orphaned_watch_records,
    undelivered_job_records,
)
from agentica.utils.log import logger

from ...config import settings
from ..cua_activity import cua_store
from .types import (
    _TITLE_PROMPT,
    _log_report_failure,
)


def _pkg():
    return sys.modules["agentica_gateway.services.agent_service"]


#: How often a deferred background report re-checks whether its session went
#: idle. Named so tests can shorten it instead of sleeping through real seconds.
BACKGROUND_IDLE_POLL_SECONDS = 1.0


_SUBAGENT_LIVE_STATUSES = frozenset({"queued", "starting", "running", "stopping"})
_SUBAGENT_ID_RE = re.compile(r"sa_[0-9a-f]{16}")


def _iso_to_ms(raw: Any) -> Optional[int]:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return int(datetime.fromisoformat(raw).timestamp() * 1000)
    except ValueError:
        return None


def _token_total(usage: Any) -> Optional[int]:
    if not isinstance(usage, dict):
        return None
    inp = usage.get("input_tokens")
    out = usage.get("output_tokens")
    if isinstance(inp, (int, float)) or isinstance(out, (int, float)):
        return int((inp or 0) + (out or 0))
    return None


def _extract_trace_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        parts = []
        for blk in raw:
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                parts.append(blk["text"])
            elif isinstance(blk, str):
                parts.append(blk)
        return "\n".join(parts).strip()
    return ""


def _fmt_trace_args(raw: Any, limit: int = 16_000) -> tuple[str, bool]:
    if raw is None:
        return "", False
    if isinstance(raw, str):
        text = raw.strip()
        if text:
            try:
                text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
            except ValueError:
                pass
    else:
        try:
            text = json.dumps(raw, ensure_ascii=False, indent=2)
        except TypeError:
            text = str(raw)
    redacted = redact_sensitive_text(text)
    if len(redacted) > limit:
        return redacted[:limit], True
    return redacted, False


_PARENT_INPUT_PREFIX = "[Parent agent input, not user approval]"


def _strip_parent_input_prefix(text: str) -> tuple[str, bool]:
    stripped = text.lstrip()
    if stripped.startswith(_PARENT_INPUT_PREFIX):
        rest = stripped[len(_PARENT_INPUT_PREFIX):].lstrip("\r\n ")
        return rest, True
    return text, False


def _parse_subagent_turns(
    session: SubagentSession,
    *,
    only_run_id: Optional[str] = None,
    include_items: bool = True,
    include_inputs: bool = True,
) -> List[Dict[str, Any]]:
    """Parse all execution rounds of a subagent JSONL transcript in one pass."""
    _RESULT_LIMIT = 24_000
    _TEXT_LIMIT = 16_000
    _INPUT_LIMIT = 8_000

    turns: List[Dict[str, Any]] = []
    by_run_id: Dict[str, Dict[str, Any]] = {}
    current: Optional[Dict[str, Any]] = None
    saw_initial_user = False
    tool_by_call_id: Dict[str, Dict[str, Any]] = {}
    unmatched_tools: List[Dict[str, Any]] = []

    log = session.open_log()
    for row in log.iter_raw_entries():
        rtype = row.get("type")
        if rtype == "event" and row.get("agent_id") == session.agent_id:
            name = row.get("name")
            rid = str(row.get("run_id") or "")
            if name == "subagent.start" and rid:
                continued_from = row.get("continued_from")
                if isinstance(continued_from, str) and continued_from in by_run_id:
                    by_run_id[continued_from]["continued_by_run_id"] = rid
                raw_task_label = redact_sensitive_text(str(row.get("task") or ""))
                raw_task_input = redact_sensitive_text(str(row.get("task_input") or row.get("task") or ""))
                task_label, _ = _strip_parent_input_prefix(raw_task_label)
                task_input, had_parent_prefix = _strip_parent_input_prefix(raw_task_input)
                if had_parent_prefix or row.get("source") == "parent":
                    turn_source = "parent"
                elif row.get("source") == "user":
                    turn_source = "user"
                elif turns:
                    # Follow-up without the parent prefix is a user message.
                    # First-turn logs written before ``source`` existed stay parent.
                    turn_source = "user"
                else:
                    turn_source = "parent"
                current = {
                    "run_id": rid,
                    "parent_run_id": str(row.get("parent_run_id") or ""),
                    "continued_from": continued_from if isinstance(continued_from, str) else None,
                    "continued_by_run_id": None,
                    "source": turn_source,
                    "status": "running",
                    "started_ms": _iso_to_ms(row.get("started_at")),
                    "ended_ms": None,
                    "task": task_label,
                    "task_input": task_input,
                    "response": "",
                    "error": "",
                    "latest_report": "",
                    "tool_count": 0,
                    "total_tokens": None,
                    "unavailable_tools": [],
                    "user_uuid": None,
                    "reply_uuid": None,
                    "feedback": None,
                    "items": [],
                }
                by_run_id[rid] = current
                if only_run_id is None or rid == only_run_id:
                    turns.append(current)
                saw_initial_user = False
                tool_by_call_id = {}
                unmatched_tools = []
                continue
            if name == "subagent.end" and rid:
                target_turn = by_run_id.get(rid)
                if target_turn is not None:
                    target_turn["status"] = str(row.get("status") or target_turn["status"])
                    target_turn["ended_ms"] = _iso_to_ms(row.get("ended_at"))
                    target_turn["response"] = redact_sensitive_text(str(row.get("result") or row.get("error") or ""))
                    target_turn["error"] = redact_sensitive_text(str(row.get("error") or ""))
                    target_turn["latest_report"] = redact_sensitive_text(str(row.get("latest_report") or ""))
                    tools_sum = row.get("tool_calls_summary")
                    if isinstance(tools_sum, list):
                        target_turn["tool_count"] = len(tools_sum)
                    target_turn["total_tokens"] = _token_total(row.get("token_usage"))
                    target_turn["unavailable_tools"] = list(row.get("unavailable_tools") or [])
                if current is not None and current["run_id"] == rid:
                    current = None
                continue

        if current is None or not include_items:
            continue
        if only_run_id is not None and current["run_id"] != only_run_id:
            continue

        if rtype == "user":
            text = _extract_trace_text(row.get("content"))
            if not text:
                continue
            clean_text, had_parent_prefix = _strip_parent_input_prefix(text)
            if not saw_initial_user:
                saw_initial_user = True
                if row.get("uuid"):
                    current["user_uuid"] = str(row["uuid"])
                if not current["task_input"]:
                    current["task_input"] = redact_sensitive_text(clean_text[:_INPUT_LIMIT])
                continue
            if include_inputs:
                red = redact_sensitive_text(clean_text)
                current["items"].append({
                    "kind": "input",
                    "source": "parent" if had_parent_prefix else "user",
                    "text": red[:_INPUT_LIMIT],
                    "truncated": len(red) > _INPUT_LIMIT,
                })
        elif rtype == "assistant":
            if row.get("uuid"):
                current["reply_uuid"] = str(row["uuid"])
            reasoning = _extract_trace_text(row.get("reasoning_content"))
            if reasoning:
                red = redact_sensitive_text(reasoning)
                current["items"].append({
                    "kind": "thinking",
                    "text": red[:_TEXT_LIMIT],
                    "truncated": len(red) > _TEXT_LIMIT,
                })
            text = _extract_trace_text(
                row.get("partial_content") if row.get("partial_content") is not None else row.get("content")
            )
            if text:
                red = redact_sensitive_text(text)
                current["items"].append({
                    "kind": "assistant",
                    "text": red[:_TEXT_LIMIT],
                    "truncated": len(red) > _TEXT_LIMIT,
                })
            tcs = row.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    tname = str(fn.get("name") or tc.get("name") or "")
                    if not tname:
                        continue
                    cid = str(tc.get("id") or "")
                    args_str, args_trunc = _fmt_trace_args(
                        fn.get("arguments") if "arguments" in fn else tc.get("arguments")
                    )
                    entry: Dict[str, Any] = {
                        "kind": "tool",
                        "call_id": cid,
                        "name": tname,
                        "args": args_str,
                        "args_truncated": args_trunc,
                        "status": "running",
                        "result": None,
                        "result_truncated": False,
                        "diff": None,
                        "is_error": False,
                        "exit_code": None,
                        "elapsed_ms": None,
                    }
                    current["items"].append(entry)
                    if cid:
                        tool_by_call_id[cid] = entry
                    unmatched_tools.append(entry)
        elif rtype in ("tool", "tool_audit"):
            cid = str(row.get("tool_call_id") or "")
            tname = str(row.get("tool_name") or "")
            target = tool_by_call_id.get(cid) if cid else None
            if target is None and tname:
                for cand in unmatched_tools:
                    if cand["result"] is None and cand["name"] == tname:
                        target = cand
                        break
            raw_res = row.get("content")
            res_str = raw_res if isinstance(raw_res, str) else ("" if raw_res is None else str(raw_res))
            red_res = redact_sensitive_text(res_str)
            raw_diff = row.get("diff")
            diff_str = (
                redact_sensitive_text(raw_diff)[:_RESULT_LIMIT]
                if isinstance(raw_diff, str) and raw_diff.strip()
                else None
            )
            is_err = tool_error_of(row)
            if target is None:
                target = {
                    "kind": "tool",
                    "call_id": cid,
                    "name": tname or "tool",
                    "args": "",
                    "args_truncated": False,
                    "status": "error" if is_err else "completed",
                    "result": red_res[:_RESULT_LIMIT],
                    "result_truncated": len(red_res) > _RESULT_LIMIT,
                    "diff": diff_str,
                    "is_error": is_err,
                    "exit_code": row.get("exit_code"),
                    "elapsed_ms": row.get("elapsed_ms"),
                }
                current["items"].append(target)
            else:
                target["result"] = red_res[:_RESULT_LIMIT]
                target["result_truncated"] = len(red_res) > _RESULT_LIMIT
                if diff_str:
                    target["diff"] = diff_str
                target["is_error"] = is_err
                target["status"] = "error" if is_err else "completed"
                if "exit_code" in row:
                    target["exit_code"] = row.get("exit_code")
                if "elapsed_ms" in row:
                    target["elapsed_ms"] = row.get("elapsed_ms")
            if not current["ended_ms"]:
                current["tool_count"] += 1

    return turns


def _stable_subagent_label(first_task: str, subagent_type: str, agent_id: str) -> str:
    """A child keeps the title of its first turn; later follow-ups do not rename it."""
    line = (first_task or "").splitlines()[0].strip() if first_task else ""
    return line or subagent_type or agent_id


def _attach_turn_feedback(session: SubagentSession, turns: List[Dict[str, Any]]) -> None:
    feedback = session.open_log().read_feedback()
    if not feedback:
        return
    for turn in turns:
        reply_uuid = turn.get("reply_uuid")
        if isinstance(reply_uuid, str) and reply_uuid in feedback:
            turn["feedback"] = feedback[reply_uuid]


def _settled_subagent_status(status: str, live: bool) -> str:
    """Disk runs that never wrote subagent.end stay 'running' after a crash."""
    if not live and status in _SUBAGENT_LIVE_STATUSES:
        return "interrupted"
    return status


def _subagent_registry_live(agent_id: str) -> bool:
    """Nested runs are absent from the top-level SubagentFeed; the registry still knows."""
    session = SubagentRegistry()._sessions.get(agent_id)
    return session is not None and session.active is not None


def _overlay_live_step_items(turn: Dict[str, Any], live_row: Dict[str, Any]) -> None:
    """Append in-flight live steps that have not yet been flushed to JSONL."""
    existing_calls = {
        str(it.get("call_id") or "")
        for it in turn["items"]
        if it.get("kind") == "tool" and it.get("call_id")
    }
    for step in live_row.get("activity") or []:
        if step.get("kind") == "tool":
            cid = str(step.get("call_id") or "")
            if cid and cid in existing_calls:
                continue
            turn["items"].append({
                "kind": "tool",
                "call_id": cid,
                "name": str(step.get("name") or "tool"),
                "args": redact_sensitive_text(str(step.get("info") or "")),
                "args_truncated": False,
                "status": str(step.get("status") or "running"),
                "result": None,
                "result_truncated": False,
                "diff": None,
                "is_error": step.get("status") == "error",
                "exit_code": None,
                "elapsed_ms": step.get("elapsed_ms"),
            })
        elif step.get("kind") == "input" and step.get("info"):
            text = redact_sensitive_text(str(step["info"]))
            if not any(it.get("kind") == "input" and it.get("text") == text for it in turn["items"]):
                turn["items"].append({"kind": "input", "text": text, "truncated": False})


class AgentSessionsMixin:
    """Session discovery, fork/feedback/rename/archive/delete, and background processes."""

    def live_state(self, owner: Optional[str] = None) -> LiveState:
        """What this process knows about the owner's sessions and the disk does not."""
        uid = self._owner(owner)
        prefix = self._sk("", uid)
        running = set()
        pending_approvals: Dict[str, str] = {}
        pending_questions: Dict[str, str] = {}
        for turn in _pkg().live_turn.iter_owner(uid):
            if turn.done:
                continue
            running.add(turn.session_id)
            approvals = turn.approvals.list()
            if approvals:
                pending_approvals[turn.session_id] = approvals[0].name or "tool"
            q_label = turn.pending_question_label()
            if q_label:
                pending_questions[turn.session_id] = q_label
        running |= {
            key[len(prefix):] for key, lock in self._session_locks.items()
            if key.startswith(prefix) and lock.locked()
        }
        # A CLI session mid-turn keeps writing rows this process cannot see a
        # run for. Its presence record says so; without it the row reads as
        # "unread" and the dot re-lights on every row the turn writes.
        from agentica.live import list_live_peers

        busy_peers = {peer.session_id for peer in list_live_peers() if peer.busy and peer.session_id}
        supervision_counts: Dict[str, int] = {}
        try:
            from agentica.supervision.store import list_tasks

            for task in list_tasks(user_id=uid, include_done=False, limit=1000):
                if task.session_id:
                    supervision_counts[task.session_id] = supervision_counts.get(task.session_id, 0) + 1
        except Exception as exc:  # noqa: BLE001 - a broken store must not hide sessions
            logger.debug(f"supervision counts unavailable for catalog: {exc}")
        return LiveState(
            running=running,
            busy_peers=busy_peers,
            registries={k[len(prefix):]: v for k, v in self._session_background.items() if k.startswith(prefix)},
            approval_modes={k[len(prefix):]: v for k, v in self._session_approval_modes.items() if k.startswith(prefix)},
            pending_approvals=pending_approvals,
            pending_questions=pending_questions,
            supervision_counts=supervision_counts,
        )

    def session_catalog(
        self,
        owner: Optional[str] = None,
        *,
        work_dir: Optional[str] = None,
        scope: str = "recent",
        recent_days: int = DEFAULT_RECENT_DAYS,
        include_cli: bool = False,
        hide_temp_dirs: bool = False,
    ) -> Catalog:
        """The owner's session list (``agentica.session.catalog``) with this process's live state."""
        catalog = list_catalog(
            user_id=self._owner(owner),
            work_dir=work_dir,
            scope=scope,
            recent_days=recent_days,
            include_cli=include_cli,
            hide_temp_dirs=hide_temp_dirs,
            workspace_dir=str(settings.base_dir),
            live=self.live_state(owner),
            fallback_base_dir=self._session_base_dir(str(settings.base_dir), owner),
        )
        self._add_unlogged_live_rows(catalog, owner, work_dir)
        return catalog

    def list_sessions(self, owner: Optional[str] = None, **kwargs: Any) -> List[Dict[str, Any]]:
        return self.session_catalog(owner, **kwargs).rows

    def _add_unlogged_live_rows(self, catalog: Catalog, owner: Optional[str], work_dir: Optional[str]) -> None:
        """A run started a moment ago has a LiveTurn and no log line yet: list it now."""
        uid = self._owner(owner)
        seen = {row["session_id"] for row in catalog.rows}
        real_dir = os.path.realpath(work_dir) if work_dir else ""
        for turn in _pkg().live_turn.iter_owner(uid):
            if turn.done or turn.session_id in seen:
                continue
            turn_dir = self.get_session_work_dir(turn.session_id, owner=uid)
            if real_dir and os.path.realpath(turn_dir or "") != real_dir:
                continue
            live_log = self.session_log_for(turn.session_id, owner=uid)
            source = live_log.get_source() or im_source_of_session_id(turn.session_id) or "gateway"
            approvals = turn.approvals.list()
            pending_approval = (approvals[0].name or "tool") if approvals else ""
            pending_question = turn.pending_question_label()
            catalog.rows.insert(0, {
                "session_id": turn.session_id,
                "name": SessionLog.display_title(
                    name=live_log.get_name(),
                    first_user=strip_image_markers(turn.user_message or ""),
                    cron_job_name=((turn.cron_job or {}).get("name") or ""),
                ),
                "preview": "",
                "user_count": 0,
                "first_timestamp": iso_timestamp(),
                "last_timestamp": None,
                "last_read_at": None,
                "mtime": time.time(),
                "unread": False,
                "marked_unread": False,
                "size_bytes": 0,
                "archived": False,
                "pinned": False,
                "settled_at": None,
                "settled": False,
                "snoozed_until": None,
                "snoozed": False,
                "triage_state": "needs_you" if (pending_approval or pending_question) else "working",
                "work_dir": turn_dir,
                "git_branch": live_log._git_branch or "",
                "running": True,
                "interrupted": False,
                "background_jobs": 0,
                "active_supervision": 0,
                "pending_approval": pending_approval,
                "pending_question": pending_question,
                "needs_attention": bool(pending_approval or pending_question),
                "source": source,
                "origin": source,
                "approval_mode": self._saved_approval_mode(turn.session_id, owner=uid),
            })

    def session_log_for(self, session_id: str, owner: Optional[str] = None) -> SessionLog:
        """Open the on-disk SessionLog for a session (may not exist yet)."""
        base_dir, work_dir = self._locate_session(session_id, owner)
        return SessionLog(session_id=session_id, base_dir=base_dir, work_dir=work_dir or None)

    @staticmethod
    def _jsonl_has_content(path: Path) -> bool:
        """True when ``path`` is a real transcript, not a 0-byte touch stub."""
        try:
            return path.is_file() and path.stat().st_size > 0
        except OSError:
            return False

    def _locate_session(self, session_id: str, owner: Optional[str] = None) -> tuple[str, str]:
        """Find the project directory that actually holds this session's jsonl."""
        key = self._sk(session_id, owner)
        remembered = self._session_work_dirs.get(key)
        if remembered and key in self._session_log_dirs:
            return self._session_log_dirs[key], remembered

        fallback_work = str(settings.base_dir)
        fallback = self._session_base_dir(fallback_work, owner)
        hits = [
            h for h in SessionLog.find_sessions(session_id, user_id=self._owner(owner))
            if h.get("session_id") == session_id
        ]
        contentful = [h for h in hits if (h.get("size_bytes") or 0) > 0]
        chosen = contentful or hits
        if chosen:
            hit = max(chosen, key=lambda h: int(h.get("size_bytes") or 0))
            work_dir = hit.get("workspace_dir") or hit.get("work_dir") or fallback_work
            self._session_work_dirs[key] = work_dir
            self._session_log_dirs[key] = str(hit["base_dir"])
            keep = Path(hit["path"])
            for shadow in hits:
                path = Path(shadow["path"])
                if path != keep and not self._jsonl_has_content(path):
                    try:
                        path.unlink()
                    except OSError:
                        pass
            return self._session_log_dirs[key], work_dir
        return fallback, fallback_work

    def _drop_cached_agents(self) -> None:
        """Make every session rebuild its agent with the current settings."""
        running = {key for key, lock in self._session_locks.items() if lock.locked()}
        for key in self._cache.keys():
            if key in running or self._has_active_subagents(key):
                self._stale_agents.add(key)
            else:
                self._cache.delete(key)
        self._schedule_drain_released_agents()

    def invalidate_session_agent(
        self, session_id: str, owner: Optional[str] = None,
    ) -> None:
        """Make one session rebuild its agent after its cwd/settings changed."""
        key = self._sk(session_id, owner)
        lock = self._session_locks.get(key)
        if (lock is not None and lock.locked()) or self._has_active_subagents(key):
            self._stale_agents.add(key)
            return
        self._cache.delete(key)
        self._schedule_drain_released_agents()

    def delete_session(self, session_id: str, owner: Optional[str] = None) -> bool:
        """Delete a session: cached Agent + persistent SessionLog JSONL + meta."""
        base_dir, work_dir = self._locate_session(session_id, owner)
        key = self._sk(session_id, owner)
        # A queued first execution owns a slot but has no sidecar yet.
        if self._has_active_subagents(key):
            raise BlockingIOError("Subagents are still active")
        log = SessionLog(session_id=session_id, base_dir=base_dir)
        log.delete_subagents(user_id=self._owner(owner), work_dir=work_dir)
        removed = self._cache.delete(key)
        self._schedule_drain_released_agents()
        _pkg().live_turn.drop(session_id, owner=self._owner(owner))
        self._session_work_dirs.pop(key, None)
        self._session_log_dirs.pop(key, None)
        self._session_approval_modes.pop(key, None)
        self._session_grants.pop(key, None)
        background = self._session_background.pop(key, None)
        bg_records_dir = Path(base_dir) / session_id / "background"
        if background is not None or bg_records_dir.is_dir():
            threading.Thread(
                target=stop_all_session_jobs,
                args=(bg_records_dir, background, self._owner(owner)),
                daemon=True,
            ).start()
        self._session_locks.pop(key, None)
        self._stale_agents.discard(key)
        self._pending_model_switches.pop(key, None)
        self._report_wakes.pop(key, None)
        self._subagent_feeds.pop(key, None)
        cua_store.clear_session(self._owner(owner), session_id)
        log_existed = False
        try:
            forget_preview(str(log.path))
            from agentica.session import read_cache as _read_cache
            _read_cache.forget(str(log.path))
            if log.path.exists():
                log.path.unlink()
                log_existed = True
            meta = log.base_dir / f"{session_id}.meta.json"
            if meta.exists():
                meta.unlink()
            for sidecar_name in (
                f"{session_id}.notes.md",
                f"{session_id}.notes.history.json",
                f"{session_id}.notes.history.jsonl",
                f"{session_id}.idx.json",
                f"{session_id}.outline.json",
            ):
                sidecar = log.base_dir / sidecar_name
                if sidecar.exists():
                    sidecar.unlink()
            session_artifacts = log.base_dir / session_id
            if session_artifacts.is_dir():
                shutil.rmtree(session_artifacts, ignore_errors=True)
        except Exception as e:
            logger.warning(f"Failed to remove SessionLog for {session_id}: {e}")
        logger.debug(f"Session deleted: {session_id}")
        return removed or log_existed

    # ============== Background commands (the Web's /ps and /stop) ==============

    def _session_bg_records_dir(self, session_id: str, owner: Optional[str]) -> Path:
        base_dir, _ = self._locate_session(session_id, owner)
        return Path(base_dir) / session_id / "background"

    def _background_registry(
        self,
        session_id: str,
        owner: Optional[str],
        *,
        records_dir: Optional[Path] = None,
    ) -> BackgroundProcessRegistry:
        key = self._sk(session_id, owner)
        uid = self._owner(owner)
        records_dir = records_dir if records_dir is not None else self._session_bg_records_dir(session_id, owner)
        registry = self._session_background.get(key)
        if registry is None:
            registry = BackgroundProcessRegistry(
                user_id=uid,
                delivers_results=self.background_report_handler is not None,
                session_id=session_id,
                records_dir=records_dir,
                on_change=lambda: _pkg().live_turn.bump_pulse(uid),
            )
            self._session_background[key] = registry
            threading.Thread(
                target=self._deliver_background_reports,
                args=(registry, session_id, owner),
                daemon=True,
                name=f"bg-report-{session_id}",
            ).start()
        else:
            registry.bind_session(session_id=session_id, records_dir=records_dir)
        return registry

    def _deliver_background_reports(
        self, registry: BackgroundProcessRegistry, session_id: str, owner: Optional[str],
    ) -> None:
        """Hand each finished command back to the agent, exactly once.

        The durable record is the source, not this process's completion queue: a
        job started by the CLI has a record here and never had an event in this
        registry, and a job whose owner process died has a record and no event
        anywhere. The queue is only a wakeup, so the sweep also runs on a timer
        to adopt reports that finished while nothing was watching.
        """
        idle = 0
        key = self._sk(session_id, owner)
        # Events whose durable record is unusable. Held, not dropped: while a
        # sweep is in flight the queue still has to be drained, and discarding
        # these here would lose the only copy of the report.
        unusable: List[BackgroundProcessCompleted] = []
        while self._background_registry_is_current(session_id, owner, registry):
            event = None
            try:
                event = registry.wait_completed(timeout=1.0)
                idle = 0
            except queue.Empty:
                idle += 1
            if (
                event is not None
                and not event.stop_requested
                and not record_file_is_settled(event.record_path)
            ):
                unusable.append(event)
            loop = self._loop
            if loop is None or loop.is_closed():
                return
            # One delivery job per session at a time. A sweep waits for the
            # conversation to be idle, so on a long turn every tick would
            # otherwise stack another waiting coroutine.
            if key in self._bg_delivery_inflight:
                continue
            records_dir = registry.records_dir or self._session_bg_records_dir(session_id, owner)
            if idle:
                ingest_supervision_records(records_dir, owner=self._owner(owner))
            if unusable:
                # The record cannot be adopted by the sweep (no transcript, or
                # the best-effort completion write failed), so the event is the
                # only copy left.
                pending_event = unusable.pop(0)
                self._bg_delivery_inflight.add(key)
                future = asyncio.run_coroutine_threadsafe(
                    self._report_background_event(session_id, owner, registry, pending_event), loop,
                )
                future.add_done_callback(self._background_delivery_done(key))
                continue
            if idle and idle % 5:
                continue
            self._bg_delivery_inflight.add(key)
            future = asyncio.run_coroutine_threadsafe(
                self._sweep_undelivered_background(session_id, owner), loop,
            )
            future.add_done_callback(self._background_delivery_done(key))

    def _background_delivery_done(self, key: str):
        """Release the per-session delivery slot and log a failed coroutine."""

        def _cb(future) -> None:
            self._bg_delivery_inflight.discard(key)
            _log_report_failure(future)

        return _cb

    def report_wake_allowed(self, session_id: str, owner: Optional[str] = None) -> bool:
        """Whether a finished-job report may still open a turn on this session.

        ``background_report_max_wakes`` bounds how many turns reports may open
        in a row while nobody is asking anything; unset means no limit.
        """
        return report_wake_allowed(
            self._report_wakes.get(self._sk(session_id, owner), 0), max_report_wakes()
        )

    def note_report_wake(self, session_id: str, owner: Optional[str] = None) -> None:
        """Count one turn a finished-job report opened on this session."""
        key = self._sk(session_id, owner)
        self._report_wakes[key] = self._report_wakes.get(key, 0) + 1

    def reset_report_wakes(self, session_id: str, owner: Optional[str] = None) -> None:
        """A person starting a turn ends the streak: reports may wake again."""
        self._report_wakes.pop(self._sk(session_id, owner), None)

    def record_quiet_report(self, session_id: str, owner: str, report: str, **meta: Any) -> None:
        """Persist a notice without starting a turn or passing through command dispatch."""
        try:
            log = self.session_log_for(session_id, owner=owner)
            log.append("user", report, automated=True, **meta)
            _pkg().live_turn.bump_pulse(owner)
        except Exception as exc:
            logger.warning(f"Failed to record quiet report for {session_id}: {exc}")

    def list_subagent_runs(self, session_id: str, owner: str) -> List[Dict[str, Any]]:
        feed = self._subagent_feeds.get(self._sk(session_id, owner))
        return [row.copy() for row in feed.runs.values()] if feed else []

    def list_all_subagent_runs(self, owner: Optional[str] = None) -> List[Dict[str, Any]]:
        uid = self._owner(owner)
        prefix = self._sk("", uid)
        rows: List[Dict[str, Any]] = []
        for key, feed in list(self._subagent_feeds.items()):
            if not key.startswith(prefix):
                continue
            sid = key[len(prefix):]
            for row in feed.runs.values():
                copy_row = row.copy()
                copy_row.setdefault("session_id", sid)
                rows.append(copy_row)
        return rows

    def subagent_history(self, session_id: str, owner: str, agent_id: str, run_id: str) -> dict | None:
        """Read one settled run on demand, without opening an Agent or consuming any reports."""
        if not re.fullmatch(r"sa_[0-9a-f]{16}", agent_id):
            return None
        base, project = self._locate_session(session_id, owner)
        identity = Owner(safe_user_segment(owner), str(Path(project).resolve()), session_id, str(Path(base).resolve()))
        child_id = SubagentRegistry._child_session_id(session_id, agent_id)
        session = SubagentSession.load(identity, agent_id, Path(base) / "subagents" / f"{child_id}.jsonl")
        if not session:
            return None
        run = session.read_run(run_id)
        if not run or not run.ended_at:
            return None
        tools = run.tool_calls_summary or []
        usage = run.token_usage
        end_ms = int(run.ended_at.timestamp() * 1000)
        return {
            "agent_id": agent_id, "run_id": run_id, "parent_run_id": run.parent_run_id,
            "task": redact_sensitive_text(run.task_description),
            "agent_name": session.subagent_type, "model_id": session.model_id, "status": run.status,
            "subagent_type": session.subagent_type, **session.run_metadata(run),
            "started_ms": int(run.started_at.timestamp() * 1000), "ended_ms": end_ms,
            "tool_count": len(tools), "total_tokens": usage["input_tokens"] + usage["output_tokens"] if usage else None,
            "activity": [
                {"kind": "tool", "seq": i, "name": t["name"], "info": redact_sensitive_text(t.get("info", ""))}
                for i, t in enumerate(tools)
            ],
            "message": redact_sensitive_text(run.latest_report),
            "response": redact_sensitive_text(run.result or run.error or ""),
        }

    def _load_subagent_session(self, session_id: str, owner: str, agent_id: str) -> Optional[SubagentSession]:
        if not _SUBAGENT_ID_RE.fullmatch(agent_id):
            return None
        base, project = self._locate_session(session_id, owner)
        return self._find_subagent_session(
            Path(base) / "subagents",
            session_id,
            agent_id,
            safe_user_segment(owner),
            str(Path(project).resolve()),
        )

    def _find_subagent_session(
        self, sub_dir: Path, parent_session_id: str, agent_id: str, user: str, project: str,
    ) -> Optional[SubagentSession]:
        identity = Owner(user, project, parent_session_id, str(sub_dir.resolve()) if sub_dir.exists() else str(sub_dir))
        child_id = SubagentRegistry._child_session_id(parent_session_id, agent_id)
        loaded = SubagentSession.load(identity, agent_id, sub_dir / f"{child_id}.jsonl")
        if loaded is not None:
            return loaded
        if not sub_dir.is_dir():
            return None
        index = child_meta_index(sub_dir)
        for meta_path in index.get(parent_session_id, ()):
            stem = meta_path.name[:-len(".meta.json")]
            if ".subagent." not in stem:
                continue
            aid = stem.rsplit(".subagent.", 1)[1]
            if not _SUBAGENT_ID_RE.fullmatch(aid):
                continue
            child = SubagentSession.load(identity, aid, meta_path.with_name(f"{stem}.jsonl"))
            if child is None:
                continue
            nested = self._find_subagent_session(
                Path(child.transcript_path).parent / "subagents",
                child.child_session_id,
                agent_id,
                user,
                project,
            )
            if nested is not None:
                return nested
        return None

    def list_subagent_threads(
        self, session_id: str, owner: str, live_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """List all subagent threads (persisted multi-turn sessions merged with live feed).

        ``live_rows`` must be a snapshot taken on the gateway loop. ``SubagentFeed``
        is mutated only there; iterating ``feed.runs`` from a worker thread races
        with ``setdefault`` / ``del``.
        """
        base, project = self._locate_session(session_id, owner)
        sub_dir = Path(base) / "subagents"
        identity = Owner(safe_user_segment(owner), str(Path(project).resolve()), session_id, str(Path(base).resolve()))

        if live_rows is None:
            live_rows = self.list_subagent_runs(session_id, owner)
        live_by_agent: Dict[str, List[Dict[str, Any]]] = {}
        for row in live_rows:
            aid = str(row.get("agent_id") or "")
            if aid:
                live_by_agent.setdefault(aid, []).append(row)

        threads: Dict[str, Dict[str, Any]] = {}
        index = child_meta_index(sub_dir)
        for meta_path in index.get(session_id, ()):
            stem = meta_path.name[:-len(".meta.json")]
            if ".subagent." not in stem:
                continue
            aid = stem.rsplit(".subagent.", 1)[1]
            if not _SUBAGENT_ID_RE.fullmatch(aid):
                continue
            session = SubagentSession.load(identity, aid, meta_path.with_name(f"{stem}.jsonl"))
            if session is None:
                continue
            turns = _parse_subagent_turns(session, include_items=False)
            live_rows = live_by_agent.get(aid, [])
            live_by_run = {str(r.get("run_id") or ""): r for r in live_rows}
            runs_summary: List[Dict[str, Any]] = []
            for t in turns:
                lr = live_by_run.pop(t["run_id"], None)
                status = str(lr.get("status") or t["status"]) if lr else _settled_subagent_status(t["status"], False)
                tool_count = max(int(t["tool_count"] or 0), int(lr.get("tool_count") or 0)) if lr else int(t["tool_count"] or 0)
                tokens = t["total_tokens"] if t["total_tokens"] is not None else (lr.get("total_tokens") if lr else None)
                resp = t["response"] or (str(lr.get("response") or "") if lr else "")
                runs_summary.append({
                    "run_id": t["run_id"],
                    "parent_run_id": t["parent_run_id"],
                    "continued_by_run_id": t["continued_by_run_id"],
                    "status": status,
                    "task": t["task"],
                    "started_ms": t["started_ms"] or (lr.get("started_ms") if lr else None),
                    "ended_ms": t["ended_ms"] or (lr.get("ended_ms") if lr else None),
                    "tool_count": tool_count,
                    "total_tokens": tokens,
                    "response_preview": resp.replace("\n", " ")[:240],
                })
            for lr in live_by_run.values():
                runs_summary.append({
                    "run_id": str(lr.get("run_id") or ""),
                    "parent_run_id": str(lr.get("parent_run_id") or ""),
                    "continued_by_run_id": None,
                    "status": str(lr.get("status") or "queued"),
                    "task": str(lr.get("label") or lr.get("task") or ""),
                    "started_ms": lr.get("started_ms"),
                    "ended_ms": lr.get("ended_ms"),
                    "tool_count": int(lr.get("tool_count") or 0),
                    "total_tokens": lr.get("total_tokens"),
                    "response_preview": str(lr.get("response") or "").replace("\n", " ")[:240],
                })
            if not runs_summary:
                continue
            runs_summary.sort(key=lambda r: (r["started_ms"] or 0, r["run_id"]))
            latest = runs_summary[-1]
            first = runs_summary[0]
            is_live = any(str(lr.get("status") or "") in _SUBAGENT_LIVE_STATUSES for lr in live_rows)
            token_vals = [r["total_tokens"] for r in runs_summary if isinstance(r["total_tokens"], int)]
            updated_candidates = [
                int(lr["updated_us"]) // 1000 for lr in live_rows if lr.get("updated_us")
            ] + [
                r["ended_ms"] or r["started_ms"] or 0 for r in runs_summary
            ]
            latest_live = max(live_rows, key=lambda r: r.get("updated_us") or 0) if live_rows else None
            latest_msg = (
                str(latest_live.get("message") or "") if latest_live else ""
            ) or latest["response_preview"]
            label = _stable_subagent_label(first["task"], session.subagent_type, aid)
            threads[aid] = {
                "agent_id": aid,
                "child_session_id": session.child_session_id,
                "subagent_type": session.subagent_type,
                "model_id": session.model_id,
                "model_tier": session.model_tier,
                "profile": session.profile if not session.requires_override else None,
                "timeout": session.timeout,
                "max_turns": session.max_turns,
                "status": (
                    "running" if any(r["status"] == "running" for r in runs_summary)
                    else ("queued" if is_live else _settled_subagent_status(latest["status"], False))
                ),
                "live": is_live,
                "label": label,
                "children": self._list_nested_subagent_threads(session),
                "run_count": len(runs_summary),
                "tool_count": sum(r["tool_count"] for r in runs_summary),
                "total_tokens": sum(token_vals) if token_vals else None,
                "started_ms": first["started_ms"],
                "ended_ms": None if is_live else latest["ended_ms"],
                "updated_ms": max(updated_candidates) if updated_candidates else 0,
                "latest_message": latest_msg[:240],
                "runs": runs_summary,
            }

        # Include freshly queued live runs whose meta sidecar is not on disk yet.
        for aid, live_rows in live_by_agent.items():
            if aid in threads:
                continue
            live_rows_sorted = sorted(live_rows, key=lambda r: (r.get("started_ms") or r.get("updated_us", 0) // 1000, r["run_id"]))
            first = live_rows_sorted[0]
            latest = live_rows_sorted[-1]
            runs_summary = [
                {
                    "run_id": str(r.get("run_id") or ""),
                    "parent_run_id": str(r.get("parent_run_id") or ""),
                    "continued_by_run_id": None,
                    "status": str(r.get("status") or "queued"),
                    "task": str(r.get("label") or r.get("task") or ""),
                    "started_ms": r.get("started_ms"),
                    "ended_ms": r.get("ended_ms"),
                    "tool_count": int(r.get("tool_count") or 0),
                    "total_tokens": r.get("total_tokens"),
                    "response_preview": str(r.get("response") or "").replace("\n", " ")[:240],
                }
                for r in live_rows_sorted
            ]
            is_live = any(str(lr.get("status") or "") in _SUBAGENT_LIVE_STATUSES for lr in live_rows)
            token_vals = [r["total_tokens"] for r in runs_summary if isinstance(r["total_tokens"], int)]
            threads[aid] = {
                "agent_id": aid,
                "child_session_id": SubagentRegistry._child_session_id(session_id, aid),
                "subagent_type": first.get("subagent_type") or first.get("agent_name") or "",
                "model_id": first.get("model_id") or "",
                "model_tier": first.get("model_tier") or "",
                "profile": first.get("profile"),
                "timeout": first.get("timeout"),
                "max_turns": first.get("max_turns"),
                "status": latest["status"],
                "live": is_live,
                "label": _stable_subagent_label(
                    str(first.get("label") or first.get("task") or ""),
                    str(first.get("subagent_type") or first.get("agent_name") or ""),
                    aid,
                ),
                "children": [],
                "run_count": len(runs_summary),
                "tool_count": sum(r["tool_count"] for r in runs_summary),
                "total_tokens": sum(token_vals) if token_vals else None,
                "started_ms": first.get("started_ms"),
                "ended_ms": None if is_live else latest.get("ended_ms"),
                "updated_ms": int((latest.get("updated_us") or 0) // 1000),
                "latest_message": str(latest.get("message") or latest.get("response") or "")[:240],
                "runs": runs_summary,
            }

        ordered = list(threads.values())
        ordered.sort(key=lambda t: (0 if t["live"] else 1, -(t["updated_ms"] or 0)))
        return ordered

    def subagent_thread(
        self, session_id: str, owner: str, agent_id: str, live_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> dict | None:
        """Read the full multi-turn conversation thread for one subagent session.

        ``live_rows`` must be a snapshot taken on the gateway loop; see
        ``list_subagent_threads``.
        """
        if not _SUBAGENT_ID_RE.fullmatch(agent_id):
            return None
        if live_rows is None:
            live_rows = self.list_subagent_runs(session_id, owner)
        live_rows = [r for r in live_rows if r.get("agent_id") == agent_id]
        live_by_run = {str(r.get("run_id") or ""): r for r in live_rows}

        session = self._load_subagent_session(session_id, owner, agent_id)
        turns: List[Dict[str, Any]] = []
        if session is not None:
            turns = _parse_subagent_turns(session, include_items=True, include_inputs=True)
            for t in turns:
                lr = live_by_run.pop(t["run_id"], None)
                if lr is None:
                    continue
                if lr.get("status"):
                    t["status"] = str(lr["status"])
                t["tool_count"] = max(int(t["tool_count"] or 0), int(lr.get("tool_count") or 0))
                if t["total_tokens"] is None and lr.get("total_tokens") is not None:
                    t["total_tokens"] = lr.get("total_tokens")
                if not t["latest_report"] and lr.get("message"):
                    t["latest_report"] = str(lr["message"])
                if not t["response"] and lr.get("response"):
                    t["response"] = str(lr["response"])
                _overlay_live_step_items(t, lr)
        elif not live_rows:
            return None

        for lr in live_by_run.values():
            synthetic: Dict[str, Any] = {
                "run_id": str(lr.get("run_id") or ""),
                "parent_run_id": str(lr.get("parent_run_id") or ""),
                "continued_from": None,
                "continued_by_run_id": None,
                "status": str(lr.get("status") or "queued"),
                "started_ms": lr.get("started_ms"),
                "ended_ms": lr.get("ended_ms"),
                "task": str(lr.get("label") or ""),
                "task_input": str(lr.get("task") or lr.get("label") or ""),
                "response": str(lr.get("response") or ""),
                "error": "",
                "latest_report": str(lr.get("message") or ""),
                "tool_count": int(lr.get("tool_count") or 0),
                "total_tokens": lr.get("total_tokens"),
                "unavailable_tools": list(lr.get("unavailable_tools") or []),
                "items": [],
            }
            _overlay_live_step_items(synthetic, lr)
            turns.append(synthetic)

        turns.sort(key=lambda t: (t["started_ms"] or 0, t["run_id"]))
        if session is not None:
            _attach_turn_feedback(session, turns)
        is_live = (
            any(str(lr.get("status") or "") in _SUBAGENT_LIVE_STATUSES for lr in live_rows)
            or _subagent_registry_live(agent_id)
        )
        if not is_live:
            for t in turns:
                t["status"] = _settled_subagent_status(str(t.get("status") or ""), False)
        token_vals = [t["total_tokens"] for t in turns if isinstance(t["total_tokens"], int)]
        first = turns[0] if turns else None
        latest = turns[-1] if turns else None
        latest_live = max(live_rows, key=lambda r: r.get("updated_us") or 0) if live_rows else None
        subagent_type = session.subagent_type if session else (latest_live.get("subagent_type") if latest_live else "")
        return {
            "agent_id": agent_id,
            "child_session_id": session.child_session_id if session else SubagentRegistry._child_session_id(session_id, agent_id),
            "subagent_type": session.subagent_type if session else (latest_live.get("subagent_type") if latest_live else ""),
            "model_id": session.model_id if session else (latest_live.get("model_id") if latest_live else ""),
            "model_tier": session.model_tier if session else (latest_live.get("model_tier") if latest_live else ""),
            "profile": (session.profile if not session.requires_override else None) if session else (latest_live.get("profile") if latest_live else None),
            "timeout": session.timeout if session else (latest_live.get("timeout") if latest_live else None),
            "max_turns": session.max_turns if session else (latest_live.get("max_turns") if latest_live else None),
            "status": (
                "running" if any(t["status"] == "running" for t in turns)
                else ("queued" if is_live else (_settled_subagent_status(latest["status"], False) if latest else "idle"))
            ),
            "live": is_live,
            "label": _stable_subagent_label(
                first["task"] if first else "",
                str(subagent_type or ""),
                agent_id,
            ),
            "children": self._list_nested_subagent_threads(session) if session else [],
            "run_count": len(turns),
            "tool_count": sum(int(t["tool_count"] or 0) for t in turns),
            "total_tokens": sum(token_vals) if token_vals else None,
            "started_ms": first["started_ms"] if first else None,
            "ended_ms": None if is_live else (latest["ended_ms"] if latest else None),
            "turns": turns,
        }

    def _list_nested_subagent_threads(self, session: SubagentSession) -> List[Dict[str, Any]]:
        """Direct children spawned by this subagent (DSH catalog descendants)."""
        nested_dir = Path(session.transcript_path).parent / "subagents"
        if not nested_dir.is_dir():
            return []
        identity = Owner(
            session.owner.user, session.owner.project, session.child_session_id, str(nested_dir.resolve()),
        )
        children: List[Dict[str, Any]] = []
        index = child_meta_index(nested_dir)
        for meta_path in index.get(session.child_session_id, ()):
            stem = meta_path.name[:-len(".meta.json")]
            if ".subagent." not in stem:
                continue
            aid = stem.rsplit(".subagent.", 1)[1]
            if not _SUBAGENT_ID_RE.fullmatch(aid):
                continue
            child = SubagentSession.load(identity, aid, meta_path.with_name(f"{stem}.jsonl"))
            if child is None:
                continue
            turns = _parse_subagent_turns(child, include_items=False)
            if not turns:
                continue
            first = turns[0]
            latest = turns[-1]
            live = _subagent_registry_live(aid)
            children.append({
                "agent_id": aid,
                "child_session_id": child.child_session_id,
                "parent_agent_id": session.agent_id,
                "subagent_type": child.subagent_type,
                "model_id": child.model_id,
                "model_tier": child.model_tier,
                "status": (
                    str(latest.get("status") or "")
                    if live else _settled_subagent_status(str(latest.get("status") or ""), False)
                ),
                "live": live,
                "label": _stable_subagent_label(str(first.get("task") or ""), child.subagent_type, aid),
                "run_count": len(turns),
                "tool_count": sum(int(t.get("tool_count") or 0) for t in turns),
                "started_ms": first.get("started_ms"),
                "ended_ms": latest.get("ended_ms"),
                "children": self._list_nested_subagent_threads(child),
            })
        children.sort(key=lambda t: (t["started_ms"] or 0, t["agent_id"]))
        return children

    def fork_subagent_thread(
        self, session_id: str, owner: str, agent_id: str, at_uuid: Optional[str] = None,
    ) -> str:
        """Copy a subagent transcript up to ``at_uuid`` into a new top-level session."""
        session = self._load_subagent_session(session_id, owner, agent_id)
        if session is None:
            raise FileNotFoundError(f"Subagent not found: {agent_id}")
        child_log = session.open_log()
        if not child_log.path.exists() or child_log.path.stat().st_size == 0:
            raise FileNotFoundError(f"Subagent transcript not found: {agent_id}")
        if at_uuid and not child_log.has_entry(at_uuid):
            raise ValueError(f"No entry {at_uuid} in subagent {agent_id}")
        from agentica.session.ids import new_session_id

        base, work_dir = self._locate_session(session_id, owner)
        new_id = new_session_id()
        entries = child_log._read_complete_entries(stop_at_uuid=at_uuid)
        if at_uuid and not any(e.get("uuid") == at_uuid for e in entries):
            raise ValueError(f"No entry {at_uuid} in subagent {agent_id}")
        branch = SessionLog(session_id=new_id, base_dir=base, work_dir=work_dir or None)
        for entry in entries:
            entry = dict(entry)
            entry["session_id"] = new_id
            if entry.get("type") == "user" and isinstance(entry.get("content"), str):
                clean, had_prefix = _strip_parent_input_prefix(entry["content"])
                if had_prefix:
                    entry["content"] = clean
            branch._append(entry)
            branch._last_uuid = entry.get("uuid")
            branch._index_user_row(entry)
            if at_uuid and entry.get("uuid") == at_uuid:
                break
        source_meta = SessionLog._read_meta(child_log.meta_path)
        fork_meta = {
            key: source_meta[key]
            for key in ("profile_name", "profile_source", "reasoning_effort_override")
            if isinstance(source_meta.get(key), str) and source_meta[key].strip()
        }
        fork_meta.update({
            "forked_from": session.child_session_id,
            "forked_at_uuid": at_uuid,
            "fork_point_uuid": at_uuid or branch._last_uuid,
            "source": RunSource.gateway.value,
        })
        branch._write_meta(fork_meta)
        turns = _parse_subagent_turns(session, include_items=False)
        title = _stable_subagent_label(
            str(turns[0]["task"]) if turns else "", session.subagent_type, agent_id,
        )
        SessionLog.rename_session(new_id, f"{title} (fork)", base_dir=base)
        branch.set_workspace_dir(self.get_session_work_dir(session_id, owner))
        return new_id

    def set_subagent_feedback(
        self, session_id: str, owner: str, agent_id: str, entry_uuid: str,
        rating: Optional[str], comment: str = "", tags: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        session = self._load_subagent_session(session_id, owner, agent_id)
        if session is None:
            raise FileNotFoundError(f"Subagent not found: {agent_id}")
        log = session.open_log()
        if not log.path.exists():
            raise FileNotFoundError(f"Subagent transcript not found: {agent_id}")
        if not log.has_entry(entry_uuid):
            raise ValueError(f"No entry {entry_uuid} in subagent {agent_id}")
        return log.set_feedback(entry_uuid, rating, comment, tags)

    async def send_subagent_input(
        self, session_id: str, owner: str, agent_id: str, message: str,
    ) -> dict[str, Any]:
        """Send a user follow-up message directly to a subagent session."""
        agent = await self._get_agent(session_id, owner=owner, for_run=False)
        return await SubagentRegistry().send_input(agent, agent_id, message, from_user=True)

    async def stop_subagent(
        self, session_id: str, owner: str, agent_id: str, run_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Stop an active subagent run for this session."""
        key = self._sk(session_id, owner)
        agent = self._cache.peek(key)
        if agent is None:
            return {"found": False, "agent_id": agent_id, "run_id": run_id}
        return SubagentRegistry().stop_task(agent, agent_id, run_id=run_id)

    def subagent_trace(self, session_id: str, owner: str, agent_id: str, run_id: str) -> dict | None:
        """Read the full redacted execution trace (tool args, outputs, thoughts) for one subagent run."""
        session = self._load_subagent_session(session_id, owner, agent_id)
        if not session:
            return None
        turns = _parse_subagent_turns(session, only_run_id=run_id, include_items=True, include_inputs=False)
        if not turns:
            return None
        turn = turns[0]
        return {
            "agent_id": agent_id,
            "run_id": run_id,
            "child_session_id": session.child_session_id,
            "subagent_type": session.subagent_type,
            "model_id": session.model_id,
            "status": turn["status"],
            "task": turn["task_input"] or turn["task"],
            "response": turn["response"],
            "started_ms": turn["started_ms"],
            "ended_ms": turn["ended_ms"],
            "items": turn["items"],
        }

    def _background_registry_is_current(
        self, session_id: str, owner: Optional[str], registry: BackgroundProcessRegistry,
    ) -> bool:
        """False once the session is deleted: its pending reports are void."""
        return self._session_background.get(self._sk(session_id, owner)) is registry

    async def _report_background_event(
        self,
        session_id: str,
        owner: Optional[str],
        registry: BackgroundProcessRegistry,
        event: BackgroundProcessCompleted,
    ) -> None:
        """Deliver a report whose durable record cannot be adopted.

        Kept because the record is written best-effort: when the completion
        write fails there is no record to claim, and dropping the event would
        bring back exactly the loss this change is about.
        """
        report = background_result_for_agent(event)
        while self._background_registry_is_current(session_id, owner, registry) and (
            self.is_session_active(session_id, owner) or _pkg().live_turn.active(session_id, self._owner(owner))
        ):
            await asyncio.sleep(BACKGROUND_IDLE_POLL_SECONDS)
        handler = self.background_report_handler
        if handler is None or not self._background_registry_is_current(session_id, owner, registry):
            return
        await handler(session_id, self._owner(owner), report)

    async def _sweep_undelivered_background(self, session_id: str, owner: Optional[str]) -> None:
        """Deliver every finished-but-unreported job for this session, once.

        Waits for the session to be idle *before* claiming, so a long busy
        period cannot expire the claim and let a second process take the same
        record. The claim itself then covers only the hand-off, which is short.
        """
        registry = self._session_background.get(self._sk(session_id, owner))
        if registry is None:
            return
        records_dir = registry.records_dir or self._session_bg_records_dir(session_id, owner)
        if not undelivered_job_records(records_dir):
            return
        while self._background_registry_is_current(session_id, owner, registry) and (
            self.is_session_active(session_id, owner) or _pkg().live_turn.active(session_id, self._owner(owner))
        ):
            await asyncio.sleep(BACKGROUND_IDLE_POLL_SECONDS)
        handler = self.background_report_handler
        if handler is None or not self._background_registry_is_current(session_id, owner, registry):
            return
        who = delivery_owner("gateway")
        # Same pacing as the CLI sweep: a session that comes back after downtime
        # can owe several reports, and they are handed over as ONE turn so the
        # phone and the page get one summary instead of one per job.
        claimed: List[Path] = []
        events: List[BackgroundProcessCompleted] = []
        texts: List[str] = []
        for path, rec in undelivered_job_records(records_dir)[:5]:
            if not claim_job_delivery(path, who):
                continue
            try:
                ingest_supervision_record(rec, owner=self._owner(owner))
            except Exception as exc:  # noqa: BLE001 - completion delivery must continue
                logger.debug(f"supervision ingest failed for {path.name}: {exc}")
            report = background_report_from_record(rec)
            if report is None:
                # Settled with nothing to say (the user stopped it): mark it
                # rather than leaving it permanently owed.
                mark_job_delivered(path, who)
                continue
            claimed.append(path)
            event = completed_from_record(rec)
            if event is None:
                # The process that started this job is gone, so its exit code was
                # never recorded. It still ended and the log still says what it
                # printed: that is a report. Marking the record without sending
                # it, as this branch used to, is the loss the sweep exists to stop.
                texts.append(report)
            else:
                events.append(event)
        if not claimed:
            return
        if events:
            texts.insert(0, render_batch_report(events))
        try:
            await handler(
                session_id, self._owner(owner), "\n\n".join(texts),
            )
        except Exception as exc:  # noqa: BLE001 - the batch stays owed, not marked
            logger.warning(f"batched background report delivery failed: {exc}")
            for path in claimed:
                note_job_delivery_failure(path)
                release_job_claim(path)
            return
        for path in claimed:
            mark_job_delivered(path, who)

    @staticmethod
    def _background_job_view(item: BackgroundProcess) -> Dict[str, Any]:
        return background_job_view_from_process(item)

    def list_background_jobs(self, session_id: str, owner: Optional[str] = None) -> List[Dict[str, Any]]:
        registry = self._session_background.get(self._sk(session_id, owner))
        records_dir = self._session_bg_records_dir(session_id, owner)
        return load_session_job_views(records_dir, registry)

    def list_all_background_jobs(self, owner: Optional[str] = None) -> List[Dict[str, Any]]:
        uid = self._owner(owner)
        views = list_all_job_views(user_id=uid)
        known = {str(v.get("id") or "") for v in views}
        prefix = self._sk("", uid)
        for key, registry in list(self._session_background.items()):
            if not key.startswith(prefix):
                continue
            sid = key[len(prefix):]
            for item in registry.list(include_finished=True):
                if item.id in known:
                    continue
                view = self._background_job_view(item)
                if not view.get("session_id"):
                    view["session_id"] = sid
                views.append(view)
                known.add(item.id)
        views.sort(key=lambda v: int(v.get("started_at_ms") or 0), reverse=True)
        return views

    def background_job_output(
        self, session_id: str, job_id: str, owner: Optional[str] = None,
        max_lines: int = 400, max_chars: int = 20000,
    ) -> Optional[Dict[str, Any]]:
        target = job_id.strip()
        if not target or target.lower() in {"all", "*"}:
            return None
        views = self.list_background_jobs(session_id, owner=owner)
        matched = next(
            (
                v for v in views
                if target in {v["id"], str(v.get("num")), f"#{v.get('num')}", str(v.get("pid"))}
            ),
            None,
        )
        if matched is None:
            return None
        log_path = str(matched.get("log_path") or "")
        return {
            **matched,
            "output": read_log_tail(log_path, max_lines=max_lines, max_chars=max_chars) if log_path else "",
            "log_path": log_path,
        }

    async def stop_background_job(
        self, session_id: str, job_id: str, owner: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        registry = self._session_background.get(self._sk(session_id, owner))
        records_dir = self._session_bg_records_dir(session_id, owner)
        uid = self._owner(owner)
        stopped = await asyncio.to_thread(stop_session_job, records_dir, job_id, registry, uid)
        if stopped is not None:
            _pkg().live_turn.bump_pulse(uid)
        return stopped

    async def stop_all_session_background_jobs(
        self, session_id: str, owner: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        registry = self._session_background.get(self._sk(session_id, owner))
        records_dir = self._session_bg_records_dir(session_id, owner)
        uid = self._owner(owner)
        stopped = await asyncio.to_thread(stop_all_session_jobs, records_dir, registry, uid)
        if stopped:
            _pkg().live_turn.bump_pulse(uid)
        return stopped

    def stop_all_background_jobs(self) -> None:
        for registry in list(self._session_background.values()):
            registry.stop_on_shutdown()

    async def reconcile_background_watches(self, owner: Optional[str] = None) -> int:
        """Re-attach orphaned ``agentica watch`` monitors after Gateway startup."""
        orphans = await asyncio.to_thread(scan_orphaned_watch_records, user_id=owner)
        seen_dirs: set[tuple[str, str, Path]] = set()
        reattached = 0
        for path, rec in orphans:
            sid = str(rec.get("session_id") or path.parent.parent.name)
            if not sid:
                continue
            # Parent layout: <projects_root>/<user_seg>/<proj_seg>/<session_id>/background/<id>.json
            user_seg = str(rec.get("user_id") or path.parent.parent.parent.parent.name) or self._owner(None)
            records_dir = path.parent
            item_key = (user_seg, sid, records_dir)
            if item_key in seen_dirs:
                continue
            seen_dirs.add(item_key)
            registry = self._background_registry(sid, user_seg, records_dir=records_dir)
            reattached += await asyncio.to_thread(registry.reconcile_watches)
        return reattached

    def active_background_job_count(self) -> int:
        return sum(registry.running_count() for registry in list(self._session_background.values()))

    def fork_session(self, session_id: str, at_uuid: Optional[str] = None, owner: Optional[str] = None) -> str:
        """Copy a session up to ``at_uuid`` (inclusive) into a new one; return its id."""
        log = self.session_log_for(session_id, owner=owner)
        if not log.path.exists() or log.path.stat().st_size == 0:
            raise FileNotFoundError(f"Session not found: {session_id}")
        if at_uuid and not log.has_entry(at_uuid):
            raise ValueError(f"No entry {at_uuid} in session {session_id}")
        from agentica.session.ids import new_session_id

        new_id = new_session_id()
        branch = log.fork(new_id, at_uuid=at_uuid)
        branch.set_source(RunSource.gateway.value)
        title = SessionLog.display_title(
            name=log.get_name(),
            first_user=strip_image_markers(log.first_user_message() or ""),
        )
        SessionLog.rename_session(new_id, f"{title} (fork)", base_dir=str(log.base_dir))
        branch.set_workspace_dir(self.get_session_work_dir(session_id, owner))
        return new_id

    def session_feedback(self, session_id: str, owner: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        return self.session_log_for(session_id, owner=owner).read_feedback()

    def set_session_feedback(
        self, session_id: str, entry_uuid: str, rating: Optional[str], comment: str = "",
        tags: Optional[List[str]] = None, owner: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        log = self.session_log_for(session_id, owner=owner)
        if not log.path.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")
        if not log.has_entry(entry_uuid):
            raise ValueError(f"No entry {entry_uuid} in session {session_id}")
        return log.set_feedback(entry_uuid, rating, comment, tags)

    def rename_session(self, session_id: str, name: str, owner: Optional[str] = None) -> None:
        """Rename a session by writing the sidecar .meta.json (SessionLog)."""
        base_dir, _work_dir = self._locate_session(session_id, owner)
        SessionLog.rename_session(session_id, name, base_dir=base_dir)

    def _schedule_title(self, session_id: str, owner: Optional[str], question: str, answer: str) -> None:
        """Name an unnamed session from its first exchange, in the background."""
        if not answer.strip():
            return
        key = (owner or "", session_id)
        if key in self._titled:
            return
        self._titled.add(key)
        log = self.session_log_for(session_id, owner=owner)
        if log.get_name():
            return
        task = asyncio.create_task(
            self._write_title(log, question, answer, self._owner(owner))
        )
        self._title_tasks.add(task)
        task.add_done_callback(self._title_tasks.discard)

    async def _write_title(self, log: SessionLog, question: str, answer: str, owner: str) -> None:
        prompt = (
            f"User:\n{strip_image_markers(question)[:2000]}\n\n"
            f"Assistant:\n{answer[:2000]}"
        )
        try:
            title = await self.side_task(_TITLE_PROMPT, prompt)
        except Exception as e:
            logger.warning(f"Session title generation failed ({log.session_id}): {e}")
            return
        title = title.splitlines()[0].strip().strip("\"'“”「」").strip() if title else ""
        if title and not log.get_name():
            log.set_name(title[:60])
            _pkg().live_turn.bump_pulse(owner)

    def archive_session(
        self, session_id: str, archived: bool = True, owner: Optional[str] = None,
    ) -> None:
        """Archive/unarchive a session by writing SessionLog sidecar metadata."""
        base_dir, _work_dir = self._locate_session(session_id, owner)
        SessionLog.archive_session(session_id, archived=archived, base_dir=base_dir)

    def pin_session(
        self, session_id: str, pinned: bool = True, owner: Optional[str] = None,
    ) -> None:
        """Pin/unpin a session (sidebar order) by writing sidecar metadata."""
        base_dir, _work_dir = self._locate_session(session_id, owner)
        SessionLog.pin_session(session_id, pinned=pinned, base_dir=base_dir)

    def mark_session_read(self, session_id: str, owner: Optional[str] = None) -> str:
        """Stamp ``last_read_at`` so the sidebar drops the unread dot."""
        base_dir, _work_dir = self._locate_session(session_id, owner)
        return SessionLog.mark_session_read(session_id, base_dir=base_dir)

    def organize_session(
        self,
        session_id: str,
        action: str,
        *,
        snoozed_until: Optional[str] = None,
        owner: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Apply a session triage/organization action and bump the owner's pulse."""
        base_dir, _work_dir = self._locate_session(session_id, owner)
        result = SessionLog.organize_session(
            session_id,
            action,
            snoozed_until=snoozed_until,
            base_dir=base_dir,
        )
        _pkg().live_turn.bump_pulse(self._owner(owner))
        return result

    def clear_session(self, session_id: str, owner: Optional[str] = None) -> bool:
        """Alias for delete_session (for compatibility)."""
        return self.delete_session(session_id, owner)

    def set_session_work_dir(
        self, session_id: str, work_dir: str, owner: Optional[str] = None,
    ) -> None:
        """Set the effective directory, keeping existing history in place."""
        key = self._sk(session_id, owner)
        base_dir, current = self._locate_session(session_id, owner)
        if key not in self._session_log_dirs:
            base_dir = self._session_base_dir(work_dir, owner)
        elif current != work_dir and (Path(base_dir) / f"{session_id}.jsonl").is_file():
            SessionLog(session_id, base_dir=base_dir).set_workspace_dir(work_dir)
        self._session_log_dirs[key] = base_dir
        self._session_work_dirs[key] = work_dir

    def has_active_subagents(self, session_id: str, owner: Optional[str] = None) -> bool:
        return self._has_active_subagents(self._sk(session_id, owner))

    def get_session_work_dir(self, session_id: str, owner: Optional[str] = None) -> str:
        """Get the working directory for a session (falls back to global base_dir)."""
        key = self._sk(session_id, owner)
        if key not in self._session_work_dirs:
            self._locate_session(session_id, owner)
        return self._session_work_dirs.get(
            key, str(settings.base_dir),
        )

    def session_workspace_dir(self, session_id: str, owner: str) -> Optional[str]:
        """Read an existing binding without treating the global default as one."""
        self._locate_session(session_id, owner)
        return self._session_work_dirs.get(self._sk(session_id, owner))

    def _session_base_dir(self, work_dir: str, owner: Optional[str] = None) -> str:
        """Resolve the SessionLog storage dir for a given project work_dir."""
        from agentica.config.project import project_base_dir

        return project_base_dir(work_dir, user_id=self._owner(owner))
