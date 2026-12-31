# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: IM menus, /project & /session pickers, /status, /model, and /ps views.
"""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agentica.config.profiles import get_active_profile_name, get_profiles
from agentica.session.catalog import Catalog, LiveState, is_system_temp_path, list_catalog
from agentica.session.log import SessionLog, local_turn_stamp
from agentica.live import PeerInfo, list_live_peers
from agentica.tools.background_processes import (
    count_running_session_jobs,
    exit_detail,
    load_session_job_views,
)

import sys
from agentica import Agent
from agentica.compression.context_usage import measure_context
from agentica.git import state as git_state
from agentica.model.usage_summary import format_cost_usd, format_tokens_short
from agentica.supervision.store import (
    get_task as get_supervision_task,
    list_tasks as list_supervision_tasks,
    query_events as query_supervision_events,
)
from agentica.tools.background_processes import list_all_job_views
from agentica.tools.supervise_tool import _fmt_eta
from agentica.utils.log import logger
from ...card_page import phone_card_base_url
from ...channels.base import Message
from .. import live_turn
from ..im_files import format_file_size
from .commands import (
    HELP_TEXT,
    ImChatState,
    ImCommand,
    MENU_COMMANDS,
    PENDING_INVALID_LIMIT,
    PendingAction,
    SESSION_PAGE_SIZE,
    WORKSPACE_PAGE_SIZE,
    _SOURCE_LABELS,
    _fmt_elapsed,
    _short_dir,
    _workspace_labels,
    parse_im_command,
)


def _pkg():
    return sys.modules["agentica_gateway.services.im_bot"]


def _clip_im_text(text: str, max_chars: Optional[int], *, single_line: bool = True) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""
    if single_line:
        norm = " ".join(raw.split())
    else:
        norm = raw
    if max_chars is None or max_chars <= 0 or len(norm) <= max_chars:
        return norm
    return norm[:max_chars].rstrip() + "…"


def _short_im_stamp(ts: Any) -> str:
    stamp = local_turn_stamp(ts)
    short_stamp = stamp[5:] if len(stamp) >= 16 else stamp
    return f"[{short_stamp}] " if short_stamp else ""


_PHASE_LABELS = {
    "starting": "准备中",
    "thinking": "思考中",
    "tool": "执行工具",
    "responding": "生成回复",
    "waiting_approval": "等待审批",
    "waiting_question": "等待确认",
}

_SV_STATUS_LABELS = {
    "running": "运行中",
    "paused": "已暂停",
    "blocked": "受阻",
    "completed": "已完成",
    "failed": "失败",
    "stopped": "已停止",
    "killed": "被终止",
}

_SUBAGENT_LIVE = frozenset({"queued", "running"})


def _watch_telemetry_bits(job: Dict[str, Any]) -> str:
    telem = job.get("telemetry")
    if not isinstance(telem, dict) or not telem:
        return ""
    bits: List[str] = []
    if "completed" in telem:
        total = telem.get("total")
        bits.append(f"{telem['completed']}/{total}" if total else str(telem["completed"]))
    if telem.get("eta_seconds"):
        eta = _fmt_eta(telem["eta_seconds"])
        if eta:
            bits.append(f"ETA {eta}")
    if telem.get("health") and telem["health"] != "running":
        bits.append(f"健康度:{telem['health']}")
    return " · ".join(bits)


def _subagent_status_icon(status: str) -> str:
    return {
        "queued": "⏳",
        "running": "🤖",
        "completed": "✅",
        "error": "❌",
        "failed": "❌",
        "cancelled": "🛑",
        "stopped": "🛑",
        "timeout": "⏱",
    }.get(status, "•")


class ImMenusMixin:
    """Command dispatch, numbered menus, /project, /session, /model, /status, /ps."""

    async def _dispatch_command(self, state: ImChatState, cmd: ImCommand, message: Message) -> str:
        if cmd.kind == "menu":
            return self._render_menu(state)
        if cmd.kind == "help":
            return HELP_TEXT + "\n\n" + self._render_model_line(state)
        if cmd.kind == "status":
            return await self._render_status(state)
        if cmd.kind == "history":
            return self._render_history(state, cmd.arg)
        if cmd.kind == "ps":
            return await self._handle_ps_command(state, cmd.arg)
        if cmd.kind == "stop_bg":
            return await self._stop_bg_command(state, cmd.arg)
        if cmd.kind == "verbose":
            state.verbose = cmd.arg == "on"
            self._save_states()
            mode_str = "详细模式（附带工具统计与思考摘要）" if state.verbose else "简洁模式（仅推送最终结论与产物文件）"
            return f"已切换为：{mode_str}"
        if cmd.kind == "project":
            if cmd.arg and Path(os.path.expanduser(cmd.arg)).is_dir():
                target_dir = os.path.realpath(os.path.expanduser(cmd.arg))
                return self._enter_workspace(state, target_dir)
            return self._open_workspace_picker(state, page=0)
        if cmd.kind == "new":
            from agentica.session.ids import new_session_id

            new_sid = new_session_id()
            self._bind_session(state, state.work_dir, new_sid)
            if cmd.arg:
                await self._submit_turn(state, message, text_override=cmd.arg)
                return ""
            return self._render_bound_banner(state, prefix="🆕 已新建并绑定会话")
        if cmd.kind == "session":
            return self._open_session_picker(state, page=0, scope="all" if cmd.arg.strip().lower() == "all" else "recent")
        if cmd.kind == "model":
            if cmd.arg:
                return await self._apply_model_choice(state, cmd.arg)
            return self._open_model_picker(state)
        if cmd.kind == "cancel":
            return await self._cancel_active_turn(state)
        return HELP_TEXT

    def _session_title(self, work_dir: str, session_id: str) -> str:
        uid = self._user_id()
        log = SessionLog(session_id=session_id, work_dir=work_dir, user_id=uid)
        return SessionLog.display_title(path=str(log.path), fallback=f"会话 {session_id[:8]}")

    def _catalog(self, work_dir: str = "", scope: str = "recent") -> Catalog:
        """This IM user's sessions, one project when ``work_dir`` is given.

        Same list and same default view as the Web sidebar
        (``agentica.session.catalog``); CLI sessions are included because a
        phone also drives terminal sessions. An attached terminal counts as
        live work, so its session is always offered.
        """
        uid = self._user_id()
        live = self._agent_service.live_state(uid) if self._agent_service is not None else LiveState()
        peers = {peer.session_id for peer in list_live_peers() if peer.session_id}
        return list_catalog(
            user_id=uid,
            work_dir=work_dir or None,
            scope=scope,
            include_cli=True,
            live=LiveState(
                running=set(live.running) | peers,
                registries=live.registries,
                approval_modes=live.approval_modes,
            ),
        )

    def _is_busy(self, session_id: str) -> bool:
        peer = self.find_live_cli_peer(session_id)
        if peer is not None and peer.busy:
            return True
        uid = self._user_id()
        if self._agent_service is not None and self._agent_service.is_session_active(session_id, owner=uid):
            return True
        return session_id in self._turn_tasks and not self._turn_tasks[session_id].done()

    def _session_bg_jobs(self, session_id: str, work_dir: str = "") -> List[Dict[str, Any]]:
        uid = self._user_id()
        if self._agent_service is not None:
            return self._agent_service.list_background_jobs(session_id, owner=uid)
        if not work_dir:
            return []
        log = SessionLog(session_id=session_id, work_dir=work_dir, user_id=uid)
        return load_session_job_views(log.base_dir / session_id / "background")

    def _running_bg_count(self, session_id: str, work_dir: str = "") -> int:
        uid = self._user_id()
        if work_dir:
            log = SessionLog(session_id=session_id, work_dir=work_dir, user_id=uid)
            bg_dir = log.base_dir / session_id / "background"
            if self._agent_service is None:
                return count_running_session_jobs(bg_dir)
        jobs = self._session_bg_jobs(session_id, work_dir)
        return sum(1 for j in jobs if j.get("status") == "running")

    def _queued_turn_count(self, session_id: str) -> int:
        q = self._queued_turns.get(session_id)
        return q.qsize() if q is not None else 0

    def _live_turn_step_line(self, session_id: str) -> str:
        turn = live_turn.active(session_id, owner=self._user_id())
        if turn is None:
            return ""
        prog = turn.progress_summary()
        elapsed = _fmt_elapsed(float(prog.get("elapsed_s") or 0.0))
        tools = int(prog.get("tool_calls") or 0)
        open_calls = prog.get("open_calls") or []
        pending_app = str(prog.get("pending_approval") or "")
        pending_q = str(prog.get("pending_question") or "")
        active_tool = str(prog.get("active_tool") or "")
        detail = str(prog.get("active_detail") or "")
        head = f"已耗时 {elapsed}" + (f" · 第 {tools} 次工具调用" if tools else "")
        if len(open_calls) > 1:
            head += f" · {len(open_calls)} 个并行工具"
        if pending_app:
            return f"{head} · ⚠️ 等待审批: {pending_app}"
        if pending_q:
            return f"{head} · ❓ 等待确认: {pending_q[:48]}"
        if active_tool:
            return f"{head} · 正在执行: {active_tool}" + (f" ({detail[:60]})" if detail else "")
        if detail:
            return f"{head} · 正在处理: {detail[:60]}"
        return head

    def _live_turn_detail_lines(
        self,
        session_id: str,
        *,
        indent: str = "  ",
        step_limit: int = 5,
        include_step_line: bool = True,
    ) -> List[str]:
        """Multi-step live execution detail lines for IM /status and /ps."""
        turn = live_turn.active(session_id, owner=self._user_id())
        if turn is None:
            return []
        prog = turn.progress_summary()
        lines: List[str] = []
        cron = prog.get("cron_job")
        user_msg = str(prog.get("user_message") or "").strip()
        if isinstance(cron, dict) and (cron.get("name") or cron.get("id")):
            lines.append(f"{indent}当前任务：⏰ 定时任务「{cron.get('name') or cron.get('id')}」")
        elif user_msg:
            lines.append(f"{indent}当前请求：{_clip_im_text(user_msg, 80)}")

        elapsed = _fmt_elapsed(float(prog.get("elapsed_s") or 0.0))
        phase = _PHASE_LABELS.get(str(prog.get("phase") or ""), str(prog.get("phase") or "运行中"))
        total_tc = int(prog.get("tool_calls") or 0)
        done_tc = int(prog.get("tool_calls_completed") or 0)
        err_tc = int(prog.get("tool_calls_errors") or 0)
        if include_step_line:
            step_line = self._live_turn_step_line(session_id)
            if step_line:
                lines.append(f"{indent}实时进度：{step_line}")
        stat_bits = [f"阶段: {phase}", f"耗时 {elapsed}"]
        if total_tc:
            tc_bit = f"工具 {done_tc}/{total_tc} 次"
            if err_tc:
                tc_bit += f"（{err_tc} 报错）"
            stat_bits.append(tc_bit)
        lines.append(f"{indent}执行概况：{' · '.join(stat_bits)}")

        open_calls = prog.get("open_calls") or []
        if open_calls:
            lines.append(f"{indent}正在执行（{len(open_calls)}）：")
            for call in open_calls[:5]:
                cname = str(call.get("name") or "tool")
                cdetail = _clip_im_text(str(call.get("detail") or ""), 64)
                celapsed = call.get("elapsed_s")
                dur_part = f" · {_fmt_elapsed(float(celapsed))}" if isinstance(celapsed, (int, float)) else ""
                detail_part = f" ({cdetail})" if cdetail else ""
                lines.append(f"{indent}  ▶ {cname}{detail_part}{dur_part}")
            if len(open_calls) > 5:
                lines.append(f"{indent}  … 其余 {len(open_calls) - 5} 个工具执行中")

        recent_steps = list(prog.get("recent_steps") or [])[-step_limit:]
        if recent_steps:
            lines.append(f"{indent}最近步骤（近 {len(recent_steps)} 步）：")
            for step in recent_steps:
                mark = "✗" if step.get("is_error") else "✓"
                sname = str(step.get("name") or "tool")
                sdetail = _clip_im_text(str(step.get("detail") or ""), 56)
                selapsed = step.get("elapsed_s")
                dur_part = f" ({_fmt_elapsed(float(selapsed))})" if isinstance(selapsed, (int, float)) else ""
                detail_part = f" {sdetail}" if sdetail else ""
                lines.append(f"{indent}  {mark} {sname}{detail_part}{dur_part}")

        last_content = str(prog.get("last_content") or "").strip()
        last_thinking = str(prog.get("last_thinking") or "").strip()
        if last_content:
            lines.append(f"{indent}💬 输出预览：{_clip_im_text(last_content, 100)}")
        elif last_thinking:
            lines.append(f"{indent}💭 思考预览：{_clip_im_text(last_thinking, 100)}")
        return lines

    def _session_subagent_rows(self, session_id: str, *, all_sessions: bool = False) -> List[Dict[str, Any]]:
        if self._agent_service is None:
            return []
        uid = self._user_id()
        raw = (
            self._agent_service.list_all_subagent_runs(owner=uid)
            if all_sessions
            else self._agent_service.list_subagent_runs(session_id, owner=uid)
        )
        rows = [dict(r) for r in raw if isinstance(r, dict)]
        if not all_sessions:
            for row in rows:
                row.setdefault("session_id", session_id)
        rows.sort(
            key=lambda r: (
                0 if str(r.get("status") or "") in _SUBAGENT_LIVE else 1,
                -(int(r.get("updated_us") or 0) or int(r.get("started_ms") or 0) * 1000),
            )
        )
        return rows

    def _all_bg_jobs(self, state: ImChatState) -> List[Dict[str, Any]]:
        uid = self._user_id()
        if self._agent_service is not None:
            raw = self._agent_service.list_all_background_jobs(owner=uid)
            jobs = [dict(j) for j in raw if isinstance(j, dict)]
            if jobs:
                return jobs
            # Fallback for lightweight test stubs that only populate per-session jobs.
            return self._session_bg_jobs(state.session_id, state.work_dir)
        return list_all_job_views(user_id=uid)

    def _supervision_tasks(
        self,
        state: ImChatState,
        *,
        all_sessions: bool = False,
        include_done: bool = False,
    ) -> List[Any]:
        uid = self._user_id()
        try:
            return list_supervision_tasks(
                user_id=uid,
                include_done=include_done,
                limit=50,
                session_id=None if all_sessions else state.session_id,
            )
        except Exception as exc:
            logger.debug("im_bot list_supervision_tasks failed: %s", exc)
            return []

    def _other_session_work_counts(self, state: ImChatState) -> Tuple[int, int, int]:
        uid = self._user_id()
        cur = state.session_id
        all_jobs = self._all_bg_jobs(state)
        other_jobs = sum(
            1
            for j in all_jobs
            if str(j.get("status") or "") in ("running", "stop_unknown")
            and str(j.get("session_id") or "")
            and str(j.get("session_id")) != cur
        )
        other_subagents = sum(
            1
            for r in self._session_subagent_rows(cur, all_sessions=True)
            if str(r.get("status") or "") in _SUBAGENT_LIVE
            and str(r.get("session_id") or "")
            and str(r.get("session_id")) != cur
        )
        other_sv = 0
        try:
            for t in list_supervision_tasks(user_id=uid, include_done=False, limit=100):
                tsid = str(t.session_id or "")
                if tsid and tsid != cur:
                    other_sv += 1
        except Exception as exc:
            logger.debug("im_bot other-session supervision count failed: %s", exc)
        return other_jobs, other_subagents, other_sv

    def _git_summary_line(self, work_dir: str, peer: Optional[PeerInfo], log: SessionLog) -> str:
        if peer is not None:
            gs = peer.git_state
            if gs.known:
                dirty = gs.dirty_line()
                return gs.summary() + (f" ({_clip_im_text(dirty, 56)})" if dirty else "")
        if work_dir and Path(work_dir).is_dir():
            gs = git_state.collect(work_dir)
            if gs.known:
                dirty = gs.dirty_line()
                return gs.summary() + (f" ({_clip_im_text(dirty, 56)})" if dirty else "")
        branch = (log._git_branch or "").strip()
        return branch

    def _render_bound_banner(self, state: ImChatState, *, prefix: str = "📌 当前控制目标") -> str:
        peer = self.find_live_cli_peer(state.session_id)
        title = self._session_title(state.work_dir, state.session_id)
        busy = self._is_busy(state.session_id)
        bg_jobs = self._session_bg_jobs(state.session_id, state.work_dir)
        running_bg = [j for j in bg_jobs if j.get("status") == "running"]
        runtime_tag = (
            f"🟢 终端在线 ({peer.name})" if peer is not None else "💻 后台共享会话"
        )
        if busy:
            status_tag = "⏳ 运行中"
        elif running_bg:
            status_tag = f"🔄 {len(running_bg)} 个后台任务运行中"
        else:
            status_tag = "空闲"
        if busy and running_bg:
            status_tag += f" · 🔄 {len(running_bg)} 个后台任务"
        lines = [
            f"{prefix}：",
            f"  项目：{_short_dir(state.work_dir)} ({state.work_dir})",
            f"  会话：{title} [{state.session_id[:8]}]",
            f"  模式：{runtime_tag} · {status_tag}",
        ]
        if peer is not None and peer.task:
            lines.append(f"  当前任务：{peer.task}")
        step_line = self._live_turn_step_line(state.session_id)
        if step_line:
            lines.append(f"  实时进度：{step_line}")
        return "\n".join(lines)

    def _render_recent_context(
        self,
        state: ImChatState,
        *,
        limit: int = 2,
        user_cap: Optional[int] = None,
        assistant_cap: Optional[int] = None,
        single_line: bool = False,
        hint_more: bool = True,
    ) -> str:
        log = SessionLog(session_id=state.session_id, work_dir=state.work_dir, user_id=self._user_id())
        turns = SessionLog.recent_turns(log.path, limit=limit)
        if not turns:
            return ""
        busy = self._is_busy(state.session_id)
        lines = [f"📝 最近对话（近 {len(turns)} 轮）："]
        last_idx = len(turns) - 1
        full_from = max(0, len(turns) - 2)
        for idx, turn in enumerate(turns):
            if idx > 0:
                lines.append("")
            # Keep the latest two Q&A turns untruncated in IM; older turns in
            # `/history N` honor caller caps (if any).
            u_cap = None if idx >= full_from else user_cap
            a_cap = None if idx >= full_from else assistant_cap
            u_stamp_tag = _short_im_stamp(turn.get("timestamp"))
            a_stamp_tag = _short_im_stamp(turn.get("assistant_timestamp"))
            who = "你（自动汇报）" if turn.get("automated") else "你"
            u_text = _clip_im_text(turn.get("user") or "", u_cap, single_line=single_line) or "（空）"
            lines.append(f"  {u_stamp_tag}{who}：{u_text}")
            a_text = _clip_im_text(turn.get("assistant") or "", a_cap, single_line=single_line)
            if a_text:
                suffix = "（未完/已中断）" if turn.get("interrupted") else ""
                lines.append(f"  {a_stamp_tag}助手：{a_text}{suffix}")
            elif idx == last_idx and busy:
                lines.append(f"  {a_stamp_tag}助手：（正在生成回复…）")
            elif turn.get("interrupted"):
                lines.append(f"  {a_stamp_tag}助手：（上轮已中断，未生成回复）")
            elif int(turn.get("tool_calls") or 0) > 0:
                lines.append(f"  {a_stamp_tag}助手：（执行了 {int(turn['tool_calls'])} 次工具调用，暂无正文回复）")
            else:
                lines.append(f"  {a_stamp_tag}助手：（暂无回复）")
        if hint_more:
            lines.append("💡 发送 /history 查看更多内容，直接发文字即可继续对话。")
        return "\n".join(lines)

    def _render_history(self, state: ImChatState, arg: str = "") -> str:
        n = 3
        raw = (arg or "").strip()
        if raw.isdigit():
            n = max(1, min(10, int(raw)))
        title = self._session_title(state.work_dir, state.session_id)
        body = self._render_recent_context(
            state,
            limit=n,
            user_cap=800,
            assistant_cap=2000,
            single_line=False,
            hint_more=False,
        )
        if not body:
            return f"📌 当前会话：{title} [{state.session_id[:8]}]\n暂无历史对话记录。"
        return f"📌 当前会话：{title} [{state.session_id[:8]}]\n\n{body}"

    def _render_menu(self, state: ImChatState) -> str:
        banner = self._render_bound_banner(state)
        lines = [banner, "", "回复数字选择操作："]
        cmds: List[str] = []
        for idx, (cmd_str, label) in enumerate(MENU_COMMANDS, 1):
            lines.append(f"  {idx}. {label} ({cmd_str})")
            cmds.append(cmd_str)
        lines.append("\n直接输入文字即可向当前会话派发任务。")
        state.set_pending(PendingAction(kind="menu", options=cmds))
        return "\n".join(lines)

    async def _render_status(self, state: ImChatState) -> str:
        uid = self._user_id()
        peer = self.find_live_cli_peer(state.session_id)
        title = self._session_title(state.work_dir, state.session_id)
        busy = self._is_busy(state.session_id)
        queued_n = self._queued_turn_count(state.session_id)
        bg_jobs = self._session_bg_jobs(state.session_id, state.work_dir)
        running_bg = [j for j in bg_jobs if j.get("status") in ("running", "stop_unknown")]
        settled_bg = [j for j in bg_jobs if j.get("status") not in ("running", "stop_unknown")]
        subagent_rows = self._session_subagent_rows(state.session_id)
        live_subagents = [r for r in subagent_rows if str(r.get("status") or "") in _SUBAGENT_LIVE]
        sv_tasks = self._supervision_tasks(state, all_sessions=False, include_done=False)
        log = SessionLog(session_id=state.session_id, work_dir=state.work_dir, user_id=uid)

        runtime_tag = (
            f"🟢 终端在线 ({peer.name}, PID {peer.pid})" if peer is not None else "💻 后台共享会话"
        )
        status_parts: List[str] = []
        if busy:
            status_parts.append("⏳ 运行中")
        if running_bg:
            status_parts.append(f"🔄 {len(running_bg)} 个后台任务运行中")
        if live_subagents:
            status_parts.append(f"🤖 {len(live_subagents)} 个子代理运行中")
        if sv_tasks:
            status_parts.append(f"🛰 {len(sv_tasks)} 个监督任务")
        if queued_n:
            status_parts.append(f"📥 排队 {queued_n} 条")
        status_tag = " · ".join(status_parts) if status_parts else "空闲"

        src_key = log.get_source() or ""
        src_label = _SOURCE_LABELS.get(src_key, src_key)
        src_tag = f" · 来源:{src_label}" if src_label else ""

        lines = [
            "📊 当前会话状态：",
            f"  项目：{_short_dir(state.work_dir)} ({state.work_dir})",
        ]
        git_line = await asyncio.to_thread(self._git_summary_line, state.work_dir, peer, log)
        if git_line:
            lines.append(f"  Git：{git_line}")
        lines.append(f"  会话：{title} [{state.session_id}]{src_tag}")
        lines.append(f"  模式：{runtime_tag} · {status_tag}")
        if peer is not None and peer.task:
            lines.append(f"  终端任务：{peer.task}")

        model_line = self._render_model_line(state)
        if model_line:
            lines.append(f"  {model_line}")
        if peer is not None and peer.model_name:
            peer_model = f"{peer.model_provider}/{peer.model_name}" if peer.model_provider else peer.model_name
            if peer_model not in model_line:
                prof_bit = f" (profile: {peer.profile_name})" if peer.profile_name else ""
                lines.append(f"  终端模型：{peer_model}{prof_bit}")

        # Context window & session totals (CLI /status parity without triggering cold agent build)
        ctx_line = ""
        if peer is not None and peer.context_window:
            used = int(peer.context_tokens or 0)
            win = int(peer.context_window)
            pct = (used / win * 100.0) if win > 0 else 0.0
            ctx_line = f"{pct:.0f}% ({format_tokens_short(used)} / {format_tokens_short(win)})"
        elif self._agent_service is not None:
            cached_agent = self._agent_service._cached_agent_for_owner(state.session_id, owner=uid)
            if isinstance(cached_agent, Agent) and cached_agent.model is not None:
                try:
                    bd = await measure_context(cached_agent)
                    if bd.window > 0:
                        ctx_line = (
                            f"{bd.percent_full:.0f}% "
                            f"({format_tokens_short(bd.total)} / {format_tokens_short(bd.window)})"
                            f" · {bd.history_messages} 条上下文消息"
                        )
                except Exception as exc:
                    logger.debug("im_bot measure_context failed: %s", exc)
            if not ctx_line:
                cfg = self._agent_service.session_model_config(state.session_id, owner=uid)
                win = int(cfg.get("context_window") or 0) if isinstance(cfg, dict) else 0
                if win > 0:
                    ctx_line = f"窗口 {format_tokens_short(win)}"
        if ctx_line:
            lines.append(f"  上下文：{ctx_line}")

        if log.path.is_file():
            size_str = format_file_size(log.path.stat().st_size)
            try:
                analysis = log.analyze(lite=True, calls=False)
                totals = analysis.get("totals") or {}
                rounds = int(totals.get("rounds") or 0)
                reqs = int(totals.get("requests") or 0)
                tcalls = int(totals.get("toolCalls") or 0)
                terrs = int(totals.get("toolErrors") or 0)
                comps = int(totals.get("compactions") or 0)
                if rounds or reqs or tcalls:
                    err_bit = f"（{terrs} 报错）" if terrs else ""
                    comp_bit = f" · 压缩 {comps} 次" if comps else ""
                    lines.append(
                        f"  统计：{rounds} 轮 · {reqs} 次请求 · {tcalls} 次工具{err_bit}{comp_bit}"
                    )
                toks = totals.get("tokens") or {}
                prompt_tok = int(toks.get("prompt") or 0)
                out_tok = int(toks.get("output") or 0)
                hit = toks.get("cacheHitPercent")
                cost = totals.get("costUsd")
                sub_cost = totals.get("subagentCostUsd")
                if prompt_tok or out_tok or cost is not None:
                    parts = [
                        f"输入 {format_tokens_short(prompt_tok)}",
                        f"输出 {format_tokens_short(out_tok)}",
                    ]
                    if isinstance(hit, (int, float)):
                        parts.append(f"缓存命中 {hit:.0f}%")
                    if isinstance(cost, (int, float)):
                        c_str = format_cost_usd(float(cost))
                        if isinstance(sub_cost, (int, float)) and sub_cost > 0:
                            c_str += f" (+子代理 {format_cost_usd(float(sub_cost))})"
                        parts.append(f"费用 {c_str}")
                    lines.append(f"  消耗：{' · '.join(parts)}")
                elapsed_ms = int(totals.get("elapsedMs") or 0)
                llm_ms = int(totals.get("llmMs") or 0)
                tool_ms = int(totals.get("toolMs") or 0)
                if elapsed_ms > 0:
                    lines.append(
                        f"  累计耗时：{_fmt_elapsed(elapsed_ms / 1000.0)}"
                        f"（LLM {_fmt_elapsed(llm_ms / 1000.0)} · 工具 {_fmt_elapsed(tool_ms / 1000.0)}）"
                    )
                mod_at = (analysis.get("file") or {}).get("modifiedAt") or ""
                mod_tag = f" · 更新 {_short_im_stamp(mod_at).strip()}" if mod_at else ""
                lines.append(f"  日志：{size_str}{mod_tag}")
            except Exception as exc:
                logger.debug("im_bot log.analyze failed: %s", exc)
                lines.append(f"  日志：{size_str}")

        from ...routes import settings as settings_routes

        mode = (
            self._agent_service.get_session_approval_mode(state.session_id, owner=uid)
            if self._agent_service is not None
            else settings_routes.approval_mode_pref(uid) or "auto"
        )
        lines.append(f"  审批：{mode}" + ("（从不询问，不会出现审批卡片）" if mode == "allow-all" else ""))
        if phone_card_base_url(_pkg().settings.host, _pkg().settings.port) is None:
            # The card page posts the decision back to this gateway, so it needs
            # an address the phone can reach; a static share link (publish_*)
            # cannot take the click.
            lines.append(
                "  审批卡片链接：不发（卡片要把点击提交回本机网关，手机连不到 127.0.0.1）；"
                "审批/提问直接回数字即可。要发链接需让手机能访问网关，并设置 AGENTICA_PUBLIC_URL"
            )
        lines.append(f"  汇报：{'详细 (/verbose)' if state.verbose else '简洁 (/concise)'}")

        # Active /goal summary
        goal = log.load_goal()
        if isinstance(goal, dict) and goal.get("objective"):
            g_obj = _clip_im_text(str(goal.get("objective") or ""), 80)
            g_st = str(goal.get("status") or "active")
            g_turns = int(goal.get("turns_used") or 0)
            g_budget = int(goal.get("turn_budget") or 0)
            budget_str = f" {g_turns}/{g_budget} 轮" if g_budget else f" {g_turns} 轮"
            lines.append(f"\n🎯 目标 [{g_st}{budget_str}]：{g_obj}")

        # Multi-step live execution trace
        live_lines = self._live_turn_detail_lines(state.session_id, indent="  ", step_limit=5)
        if live_lines:
            lines.append("\n⚡ 实时执行轨迹：")
            lines.extend(live_lines)

        # Pending approvals / questions across sessions
        attention = self._needs_attention_lines()
        if attention:
            lines.append(f"\n⚠️ 待你处理（{len(attention)}）：")
            lines.extend(attention)

        # Subagents
        if subagent_rows:
            lines.append(f"\n🤖 子代理（运行中 {len(live_subagents)} / 共 {len(subagent_rows)}，发 /ps 查看详情）：")
            now_ms = int(time.time() * 1000)
            for row in subagent_rows[:4]:
                st = str(row.get("status") or "")
                icon = _subagent_status_icon(st)
                stype = str(row.get("subagent_type") or row.get("agent_name") or "subagent")
                aid = str(row.get("agent_id") or "")
                tc = int(row.get("tool_count") or 0)
                started = int(row.get("started_ms") or 0)
                ended = int(row.get("ended_ms") or now_ms)
                dur = _fmt_elapsed(max(0.0, (ended - started) / 1000.0)) if started else ""
                cur_tool = str(row.get("tool_name") or "").strip()
                cur_info = _clip_im_text(str(row.get("info") or ""), 36)
                task_txt = _clip_im_text(str(row.get("label") or row.get("task") or ""), 44)
                act = f" → {cur_tool}" + (f"({cur_info})" if cur_info else "") if (st in _SUBAGENT_LIVE and cur_tool) else ""
                meta = " · ".join(filter(None, [stype, st, f"{tc} tools" if tc else "", dur]))
                lines.append(f"  {icon} [{aid[:12]}] {task_txt} ({meta}){act}")

        # Background jobs
        if running_bg:
            lines.append(f"\n🔄 后台任务（{len(running_bg)} 个运行中，发 /ps 查看日志或停止）：")
            now_ms = int(time.time() * 1000)
            for j in running_bg[:5]:
                dur = _fmt_elapsed(max(0.0, (now_ms - int(j.get("started_at_ms") or now_ms)) / 1000.0))
                kind = str(j.get("kind") or "command")
                pid_part = f" PID:{j.get('pid')}" if j.get("pid") else ""
                lbl = " ".join(str(j.get("label") or "").split())[:56]
                telem = _watch_telemetry_bits(j)
                prog = str(j.get("progress") or "").strip()
                tail = telem or (prog[:64] if prog else "")
                prog_part = f" → {tail}" if tail else ""
                lines.append(f"  • #{j.get('num')} [{j.get('id')} {kind}{pid_part}] {lbl} ({dur}){prog_part}")
        elif settled_bg:
            lines.append(f"\n📋 后台任务：无运行中（历史已结束 {len(settled_bg)} 个，发 /ps 查看输出）")

        # Supervision tasks
        if sv_tasks:
            lines.append(f"\n🛰 长程监督（{len(sv_tasks)} 个活跃，发 /ps <sv_id> 查看事件）：")
            for task in sv_tasks[:4]:
                st_label = _SV_STATUS_LABELS.get(task.status, task.status)
                ev_hint = ""
                try:
                    evs, _total = query_supervision_events(task.id, user_id=uid, limit=1)
                    if evs:
                        ev_hint = f" · 最新:{evs[0].kind} {_clip_im_text(evs[0].summary, 36)}"
                except Exception as exc:
                    logger.debug("im_bot query_supervision_events failed: %s", exc)
                lines.append(
                    f"  • {task.id} [{st_label}] {_clip_im_text(task.name, 40)}"
                    f" (monitors:{len(task.monitors)}){ev_hint}"
                )
        return "\n".join(lines)

    def _render_model_line(self, state: ImChatState) -> str:
        if self._agent_service is None:
            return ""
        uid = self._user_id()
        cfg = self._agent_service.session_model_config(state.session_id, owner=uid)
        if not isinstance(cfg, dict):
            return ""
        prof = cfg.get("profile") or "default"
        line = f"模型：{cfg.get('model_provider')}/{cfg.get('model_name')} (profile: {prof})"
        effort = str(cfg.get("reasoning_effort") or "").strip()
        if effort:
            line += f"，思考: {effort}"
        if cfg.get("auxiliary_model_name"):
            line += f"，子代理/辅助：{cfg.get('auxiliary_model_name')}"
        pending_sw = self._agent_service.pending_model_switch(state.session_id, owner=uid)
        if isinstance(pending_sw, dict):
            to_ep = pending_sw.get("to")
            if isinstance(to_ep, dict):
                prov = str(to_ep.get("provider") or "").strip()
                mod = str(to_ep.get("model") or "").strip()
                to_label = f"{prov}/{mod}" if prov and mod else (mod or str(to_ep.get("profile") or "").strip())
                if to_label:
                    line += f" ⏳(下轮切模→{to_label})"
        return line

    def _collect_workspace_items(self, current_dir: str) -> List[Dict[str, Any]]:
        cur_real = os.path.realpath(os.path.expanduser(current_dir)) if current_dir else ""
        base_raw = str(_pkg().settings.base_dir)
        base_real = os.path.realpath(os.path.expanduser(base_raw)) if base_raw else ""

        live_by_dir: Dict[str, PeerInfo] = {}
        for peer in list_live_peers():
            if peer.cwd:
                p_real = os.path.realpath(os.path.expanduser(peer.cwd))
                if Path(p_real).is_dir() and p_real not in live_by_dir:
                    live_by_dir[p_real] = peer

        by_dir: Dict[str, Dict[str, Any]] = {}

        def _ensure(real: str) -> Optional[Dict[str, Any]]:
            if not real or not Path(real).is_dir():
                return None
            item = by_dir.get(real)
            if item is None:
                item = {
                    "work_dir": real,
                    "mtime": 0.0,
                    "session_count": 0,
                    "hidden_count": 0,
                    "latest_sid": "",
                    "latest_name": "",
                }
                by_dir[real] = item
            return item

        _ensure(cur_real)
        for p_real in live_by_dir:
            _ensure(p_real)
        _ensure(base_real)

        catalog = self._catalog(scope="recent")
        by_project: Dict[str, List[Dict[str, Any]]] = {}
        for row in catalog.active:
            if row.get("work_dir"):
                by_project.setdefault(os.path.realpath(os.path.expanduser(row["work_dir"])), []).append(row)
        folded: Dict[str, List[float]] = {}
        for entry in catalog.folded:
            if entry.get("work_dir"):
                folded.setdefault(os.path.realpath(os.path.expanduser(entry["work_dir"])), []).append(entry["mtime"])
        for real in set(by_project) | set(folded):
            keep = real == cur_real or real == base_real or real in live_by_dir
            if not keep and is_system_temp_path(real):
                continue
            item = _ensure(real)
            if item is None:
                continue
            rows = by_project.get(real, [])
            item["session_count"] = len(rows)
            item["hidden_count"] = len(folded.get(real, []))
            item["mtime"] = max([r["mtime"] for r in rows] + folded.get(real, []))
            if rows:
                latest = max(rows, key=lambda r: r["mtime"])
                item["latest_sid"] = latest["session_id"]
                item["latest_name"] = latest["name"]

        items = list(by_dir.values())
        items.sort(
            key=lambda it: (
                it["work_dir"] == cur_real,
                it["work_dir"] in live_by_dir,
                it["mtime"],
                it["work_dir"] == base_real,
            ),
            reverse=True,
        )
        labels = _workspace_labels([it["work_dir"] for it in items])
        for it in items:
            wd = it["work_dir"]
            it["label"] = labels[wd]
            it["live_peer"] = live_by_dir.get(wd)
        return items

    def _list_workspace_choices(self, current_dir: str) -> List[str]:
        return [it["work_dir"] for it in self._collect_workspace_items(current_dir)]

    def _open_workspace_picker(self, state: ImChatState, page: int = 0) -> str:
        all_items = self._collect_workspace_items(state.work_dir)
        if not all_items:
            return "未找到可切换的项目工作区。"
        start = page * WORKSPACE_PAGE_SIZE
        if start >= len(all_items):
            page = 0
            start = 0
        page_items = all_items[start : start + WORKSPACE_PAGE_SIZE]
        has_more = (start + WORKSPACE_PAGE_SIZE) < len(all_items)
        cur_real = os.path.realpath(state.work_dir) if state.work_dir else ""
        page_note = f"，第 {page + 1} 页" if (page > 0 or has_more) else ""
        lines = [f"📂 选择要控制的项目工作区（回复数字 1..{len(page_items)}{page_note}）："]
        for idx, item in enumerate(page_items, 1):
            path = item["work_dir"]
            cur = " [当前]" if path == cur_real else ""
            peer: Optional[PeerInfo] = item.get("live_peer")
            live_tag = f" 🟢终端:{peer.name}" if peer else ""
            count = int(item.get("session_count") or 0)
            hidden = int(item.get("hidden_count") or 0)
            latest_sid = str(item.get("latest_sid") or "")
            tally = f"（{count} 个近期会话）" if count > 1 else ""
            if peer and peer.session_id:
                meta = f" · 最近：{(peer.task or self._session_title(path, peer.session_id))[:28]}{tally}"
            elif latest_sid:
                meta = f" · 最近：{str(item.get('latest_name') or '')[:28]}{tally}"
            elif hidden:
                meta = f" · {hidden} 个较早会话"
            else:
                meta = ""
            # One line per choice. WeChat renders Markdown: an indented second
            # line under "N." is folded into the neighbouring list item, which
            # printed each path glued to the next project's name.
            lines.append(f"  {idx}. {item['label']}{cur}{live_tag}{meta} · {path}")
        if has_more:
            lines.append("  0. 下一页")
        state.set_pending(
            PendingAction(
                kind="project",
                options=[it["work_dir"] for it in page_items],
                page=page,
                has_more=has_more,
            )
        )
        return "\n".join(lines)

    def _enter_workspace(self, state: ImChatState, work_dir: str) -> str:
        from agentica.session.ids import new_session_id

        real_dir = os.path.realpath(os.path.expanduser(work_dir))
        sessions, hidden = self._collect_session_items(real_dir)
        if not sessions:
            self._bind_session(state, real_dir, new_session_id())
            banner = self._render_bound_banner(state, prefix="✅ 已切换项目")
            return banner + (f"\n另有 {hidden} 个较早/归档会话，发送 /session all 查看。" if hidden else "")
        if len(sessions) == 1 and not hidden:
            self._bind_session(state, real_dir, sessions[0]["session_id"])
            banner = self._render_bound_banner(state, prefix="✅ 已切换项目")
            ctx = self._render_recent_context(state)
            if ctx:
                return f"{banner}\n\n{ctx}"
            return banner
        self._bind_session(state, real_dir, sessions[0]["session_id"])
        return self._open_session_picker(
            state,
            page=0,
            include_new=True,
            heading=f"✅ 已切换到项目 [{_short_dir(real_dir)}]，选择要挂载的会话",
        )

    def _collect_session_items(self, work_dir: str, scope: str = "recent") -> Tuple[List[Dict[str, Any]], int]:
        """``(picker items, sessions the default view leaves out)`` for one project.

        ``scope="recent"``: the catalog's default view (no archived, nothing
        older than its window unless live or pinned). ``scope="all"``: every
        listed session, archived included.
        """
        real_dir = os.path.realpath(os.path.expanduser(work_dir)) if work_dir else ""
        catalog = self._catalog(real_dir, scope=scope)
        rows = catalog.rows if scope == "all" else catalog.active
        peers = {peer.session_id: peer for peer in list_live_peers() if peer.session_id}
        items: List[Dict[str, Any]] = []
        for row in sorted(rows, key=lambda r: (r["session_id"] in peers, r["pinned"], r["mtime"]), reverse=True):
            sid = row["session_id"]
            peer = peers.get(sid)
            items.append({
                "session_id": sid,
                "work_dir": real_dir,
                "title": (peer.task if peer is not None and peer.task else row["name"]),
                "last_user": row.get("last_user") or "",
                "stamp": "已归档" if row["archived"] else local_turn_stamp(row["last_timestamp"] or row["mtime"]),
                "source": row["source"],
                "live_peer": peer,
                "background_jobs": row["background_jobs"],
                "git_branch": row.get("git_branch") or "",
                "pending_approval": row.get("pending_approval") or "",
                "pending_question": row.get("pending_question") or "",
            })
        return items, (0 if scope == "all" else catalog.hidden)

    def _open_session_picker(
        self,
        state: ImChatState,
        page: int = 0,
        *,
        include_new: bool = False,
        heading: str = "",
        scope: str = "recent",
    ) -> str:
        all_items, hidden = self._collect_session_items(state.work_dir, scope=scope)
        more_note = f"另有 {hidden} 个较早/归档会话，发送 /session all 查看。" if hidden else ""
        if not all_items:
            empty = f"当前项目 [{_short_dir(state.work_dir)}] 暂无近期会话。发送 /new 可新建会话。"
            return empty + (f"\n{more_note}" if more_note else "")
        if include_new:
            all_items = all_items + [{"new_session": True, "work_dir": state.work_dir}]
        start = page * SESSION_PAGE_SIZE
        if start >= len(all_items):
            page = 0
            start = 0
        page_items = all_items[start : start + SESSION_PAGE_SIZE]
        has_more = (start + SESSION_PAGE_SIZE) < len(all_items)

        head = heading or f"🗂 选择要挂载的会话（项目：{_short_dir(state.work_dir)}，第 {page + 1} 页）"
        lines = [f"{head}："]
        for idx, item in enumerate(page_items, 1):
            if item.get("new_session"):
                lines.append(f"  {idx}. 🆕 在此项目新建会话")
                continue
            sid = item["session_id"]
            cur = " [当前]" if sid == state.session_id else ""
            src_label = _SOURCE_LABELS.get(str(item.get("source") or ""))
            src_tag = f" [{src_label}]" if src_label else ""
            peer: Optional[PeerInfo] = item.get("live_peer")
            bg_n = int(item.get("background_jobs") or 0)
            pending_app = str(item.get("pending_approval") or "")
            pending_q = str(item.get("pending_question") or "")
            if pending_app:
                badge = f"⚠️待审批:{pending_app}"
            elif pending_q:
                badge = "❓待确认"
            elif peer is not None:
                badge = "⏳终端运行中" if peer.busy else f"🟢终端:{peer.name}"
                if bg_n:
                    badge += f"·🔄{bg_n}个后台"
            elif self._is_busy(sid):
                badge = "⏳后台运行中" + (f"·🔄{bg_n}个后台" if bg_n else "")
            elif bg_n:
                badge = f"🔄{bg_n}个后台任务"
            else:
                badge = item.get("stamp") or ""
            branch = str(item.get("git_branch") or "")
            branch_tag = f" @{branch}" if branch else ""
            badge_str = f" ({badge})" if badge else ""
            title_norm = " ".join(str(item["title"] or "").split())
            last_norm = " ".join(str(item.get("last_user") or "").split())
            last_hint = ""
            if last_norm and not title_norm.startswith(last_norm[:20]) and not last_norm.startswith(title_norm[:20]):
                last_hint = f" · 近问: {_clip_im_text(last_norm, 22)}"
            lines.append(f"  {idx}. {item['title']}{src_tag}{branch_tag}{cur}{badge_str} [{sid[:6]}]{last_hint}")
        if has_more:
            lines.append("  0. 下一页")
        if more_note:
            lines.append(more_note)
        state.set_pending(
            PendingAction(
                kind="session_with_new" if include_new else "session",
                options=page_items,
                page=page,
                has_more=has_more,
                scope=scope,
            )
        )
        return "\n".join(lines)

    def _open_model_picker(self, state: ImChatState) -> str:
        profiles = get_profiles()
        if not profiles:
            return "未在 config.yaml 中找到配置的模型 Profile。"
        uid = self._user_id()
        current_prof = (
            self._agent_service.session_profile_name(state.session_id, owner=uid)
            if self._agent_service
            else ""
        ) or get_active_profile_name()
        options: List[Tuple[str, str]] = []
        lines = ["🤖 选择当前会话使用的模型（回复数字 1..N）："]
        for idx, (name, prof) in enumerate(profiles.items(), 1):
            prov = prof.get("model_provider", "")
            mname = prof.get("model_name", "")
            label = f"{name} ({prov}/{mname})"
            cur = " [当前]" if name == current_prof else ""
            lines.append(f"  {idx}. {label}{cur}")
            options.append((name, label))
        state.set_pending(PendingAction(kind="model", options=options))
        return "\n".join(lines)

    async def _apply_model_choice(self, state: ImChatState, name: str) -> str:
        profiles = get_profiles()
        if name not in profiles:
            return f"未知模型 Profile：{name}"
        if self._agent_service is not None:
            cfg = await self._agent_service.set_session_profile(
                state.session_id, name, owner=self._user_id(),
            )
            return f"✅ 已切换模型为：{name} ({cfg.get('model_provider')}/{cfg.get('model_name')})"
        return f"✅ 已切换模型为：{name}"

    async def _handle_number(self, state: ImChatState, n: int) -> str:
        pending = state.pending
        if pending is None:
            return self._render_menu(state)

        if pending.kind == "interaction":
            return await self._handle_interaction_number(state, n)

        if n == 0:
            if pending.kind == "project" and pending.has_more:
                return self._open_workspace_picker(state, page=pending.page + 1)
            if pending.kind in ("session", "session_with_new") and pending.has_more:
                return self._open_session_picker(
                    state,
                    page=pending.page + 1,
                    include_new=(pending.kind == "session_with_new"),
                    scope=pending.scope,
                )
            if pending.kind == "bg_detail":
                back_all = pending.scope == "all"
                is_live_menu = any(
                    isinstance(opt, tuple) and opt[0] == "refresh"
                    for opt in pending.options
                )
                state.clear_pending()
                if is_live_menu:
                    return self._render_bg_jobs(state, all_sessions=back_all)
                return self._render_menu(state)
            state.clear_pending()
            return self._render_menu(state)

        idx = n - 1
        if not (0 <= idx < len(pending.options)):
            return self._on_invalid_pending(state, max_n=len(pending.options))

        kind = pending.kind
        pending_scope = pending.scope
        chosen = pending.options[idx]
        state.clear_pending()

        if kind == "bg_list":
            from_all = pending_scope == "all"
            if isinstance(chosen, tuple):
                item_kind, item_sid, item_id = chosen
                if item_kind == "sv":
                    return self._render_supervision_detail(state, str(item_id), all_sessions=from_all)
                if item_kind == "sa":
                    return self._render_subagent_detail(
                        state, str(item_id), session_id=str(item_sid), all_sessions=from_all,
                    )
                return self._render_bg_job_detail(
                    state, str(item_id), session_id=str(item_sid), all_sessions=from_all,
                )
            return self._render_bg_job_detail(state, str(chosen), all_sessions=from_all)

        if kind == "bg_detail":
            from_all = pending_scope == "all"
            action, job_id = chosen
            if isinstance(job_id, tuple):
                target_sid, target_id = job_id
            else:
                target_sid, target_id = state.session_id, str(job_id)
            if action == "refresh":
                return self._render_bg_job_detail(
                    state, target_id, session_id=target_sid, all_sessions=from_all,
                )
            if action == "stop":
                return await self._stop_bg_command(state, target_id, session_id=target_sid)
            return self._render_bg_jobs(state, all_sessions=from_all)

        if kind == "menu":
            fake_msg = Message(
                channel=state.channel,
                channel_id=state.channel_id,
                sender_id="user",
                sender_name="user",
                content=str(chosen),
                message_id="menu-select",
            )
            return await self._dispatch_command(state, parse_im_command(str(chosen)), fake_msg)

        if kind == "project":
            return self._enter_workspace(state, str(chosen))

        if kind in ("session", "session_with_new"):
            item = chosen
            if item.get("new_session"):
                from agentica.session.ids import new_session_id

                new_sid = new_session_id()
                self._bind_session(state, item["work_dir"], new_sid)
                return self._render_bound_banner(state, prefix="🆕 已新建并绑定会话")
            self._bind_session(state, item["work_dir"], item["session_id"])
            banner = self._render_bound_banner(state, prefix="✅ 已挂载会话")
            ctx = self._render_recent_context(state)
            if ctx:
                return f"{banner}\n\n{ctx}"
            return banner

        if kind == "model":
            prof_name, _ = chosen
            return await self._apply_model_choice(state, prof_name)

        return self._render_menu(state)

    def _on_invalid_pending(self, state: ImChatState, max_n: int) -> str:
        state.pending_invalid_count += 1
        if state.pending_invalid_count >= PENDING_INVALID_LIMIT:
            state.clear_pending()
            return "多次输入无效，已退出当前菜单。发送 /menu 重新打开。"
        return f"请输入有效编号（1..{max_n}），或发 0 返回菜单。"

    # ── Background jobs (/ps & /stop) ──────────────────────────────────

    @staticmethod
    def _settled_job_label(job: Dict[str, Any]) -> str:
        status = job["status"]
        label = {
            "completed": "已完成", "failed": "失败", "stopped": "已停止", "killed": "被强制终止",
            "lost": "失联", "stalled": "停滞", "unknown": "结果未知", "unwatched": "未监控",
        }.get(status, status)
        code = job.get("exit_code")
        if code is not None and status != "completed":
            return f"{label}（{exit_detail(code)}）"
        return label

    async def _handle_ps_command(self, state: ImChatState, arg: str) -> str:
        raw = (arg or "").strip()
        if raw:
            head, _, tail = raw.partition(" ")
            if head.lower() in ("all", "--all", "全部"):
                return self._render_bg_jobs(state, all_sessions=True)
            if head.lower() in ("stop", "kill", "停止") and tail.strip():
                return await self._stop_bg_command(state, tail.strip())
            if raw.startswith("sv_"):
                return self._render_supervision_detail(state, raw)
            if raw.startswith("sa_"):
                return self._render_subagent_detail(state, raw)
            return self._render_bg_job_detail(state, raw)
        return self._render_bg_jobs(state)

    def _ordered_bg_jobs(
        self,
        state: ImChatState,
        *,
        all_sessions: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        jobs = self._all_bg_jobs(state) if all_sessions else self._session_bg_jobs(state.session_id, state.work_dir)
        live = sorted(
            [j for j in jobs if j.get("status") in ("running", "stop_unknown")],
            key=lambda j: int(j.get("started_at_ms") or 0),
        )
        settled = sorted(
            [j for j in jobs if j.get("status") not in ("running", "stop_unknown")],
            key=lambda j: int(j.get("finished_at_ms") or j.get("started_at_ms") or 0),
            reverse=True,
        )
        return live, settled

    def _needs_attention_lines(self) -> List[str]:
        """Cross-session pending approvals and questions for this user."""
        uid = self._user_id()
        entries: List[str] = []
        for turn in live_turn.iter_owner(uid):
            if turn.done:
                continue
            approvals = turn.approvals.list()
            q_label = turn.pending_question_label()
            if not approvals and not q_label:
                continue
            work_dir = (
                self._agent_service.get_session_work_dir(turn.session_id, owner=uid)
                if self._agent_service is not None
                else ""
            )
            stitle = self._session_title(work_dir or "", turn.session_id)
            reason = f"⚠️ 待审批: {approvals[0].name}" if approvals else f"❓ 待确认: {q_label[:48]}"
            entries.append(f"  · {stitle} [{turn.session_id[:6]}] — {reason}")
        return entries

    def _render_bg_jobs(self, state: ImChatState, *, all_sessions: bool = False) -> str:
        title = self._session_title(state.work_dir, state.session_id)
        live_lines = self._live_turn_detail_lines(state.session_id, indent="  ", step_limit=3)
        attention = self._needs_attention_lines()
        live, settled = self._ordered_bg_jobs(state, all_sessions=all_sessions)
        shown_settled = settled[:6]
        subagents = self._session_subagent_rows(state.session_id, all_sessions=all_sessions)
        live_subagents = [r for r in subagents if str(r.get("status") or "") in _SUBAGENT_LIVE]
        settled_subagents = [r for r in subagents if str(r.get("status") or "") not in _SUBAGENT_LIVE][:3]
        shown_subagents = live_subagents + settled_subagents
        sv_tasks = self._supervision_tasks(state, all_sessions=all_sessions, include_done=False)
        queued_n = self._queued_turn_count(state.session_id)

        scope_label = "全会话" if all_sessions else f"{title} [{state.session_id[:8]}]"
        summary_bits: List[str] = []
        if live:
            summary_bits.append(f"{len(live)} 后台终端")
        if live_subagents:
            summary_bits.append(f"{len(live_subagents)} 子代理")
        if sv_tasks:
            summary_bits.append(f"{len(sv_tasks)} 长程监督")
        if queued_n:
            summary_bits.append(f"{queued_n} 排队")
        head_suffix = f"（运行中: {' · '.join(summary_bits)}）" if summary_bits else ""
        lines = [f"🖥 任务与进程 · {scope_label}{head_suffix}"]
        if attention:
            lines.append(f"\n⚠️ 待你处理（{len(attention)}）：")
            lines.extend(attention)
        if live_lines:
            lines.append("\n⏳ 当前轮次执行中：")
            lines.extend(live_lines)
        other_live_turns = (
            [t for t in live_turn.iter_owner(self._user_id()) if not t.done and t.session_id != state.session_id]
            if all_sessions
            else []
        )
        if other_live_turns:
            lines.append(f"\n⏳ 其他会话执行中（{len(other_live_turns)}）：")
            for t in other_live_turns[:4]:
                t_wd = self._agent_service.get_session_work_dir(t.session_id, owner=self._user_id()) if self._agent_service else ""
                t_title = self._session_title(t_wd or "", t.session_id)
                t_step = self._live_turn_step_line(t.session_id)
                lines.append(f"  · {t_title} [{t.session_id[:6]}] — {t_step}")
        has_items = bool(live or shown_settled or shown_subagents or sv_tasks)
        if not has_items:
            if live_lines or other_live_turns:
                lines.append("\n当前暂无独立的 background=True 后台子进程（发 /cancel 可中止当前对话轮次）。")
            else:
                lines.append("\n当前会话暂无后台任务。" if not all_sessions else "\n当前所有会话均无后台任务。")
            if not all_sessions:
                o_jobs, o_sa, o_sv = self._other_session_work_counts(state)
                other_bits = []
                if o_jobs:
                    other_bits.append(f"{o_jobs} 个后台终端")
                if o_sa:
                    other_bits.append(f"{o_sa} 个子代理")
                if o_sv:
                    other_bits.append(f"{o_sv} 个长程监督")
                if other_bits:
                    lines.append(f"💡 其他会话还有 {'、'.join(other_bits)}运行中，发送 /ps all 查看。")
            return "\n".join(lines)

        now_ms = int(time.time() * 1000)
        options: List[Any] = []

        def _sid_tag(item_sid: str) -> str:
            if all_sessions and item_sid and item_sid != state.session_id:
                return f"[会话 {item_sid[:6]}] "
            return ""

        def _fmt_item(idx: int, job: Dict[str, Any]) -> str:
            st = str(job.get("status") or "")
            icon = {"running": "🔄", "completed": "✅", "stopped": "🛑", "failed": "❌"}.get(st, "⚠️")
            end_ms = now_ms if st in ("running", "stop_unknown") else int(job.get("finished_at_ms") or job.get("started_at_ms") or now_ms)
            dur = _fmt_elapsed(max(0.0, (end_ms - int(job.get("started_at_ms") or end_ms)) / 1000.0))
            kind = str(job.get("kind") or "command")
            pid_tag = f" PID:{job.get('pid')}" if job.get("pid") else ""
            sid_tag = _sid_tag(str(job.get("session_id") or ""))
            lbl = _clip_im_text(str(job.get("label") or ""), 64)
            cmd = _clip_im_text(str(job.get("command") or ""), 64)
            cmd_bit = f" | $ {cmd}" if cmd and cmd != lbl and st in ("running", "stop_unknown") else ""
            if st == "stop_unknown":
                return f"  {idx}. {icon} {sid_tag}[#{job.get('num')} {job.get('id')} {kind}{pid_tag}] {lbl} · 停止未确认(PID仍存活) ({dur})"
            if st == "running":
                telem = _watch_telemetry_bits(job)
                prog = str(job.get("progress") or "").strip()
                tail_bits = []
                if telem:
                    tail_bits.append(telem)
                if prog:
                    tail_bits.append(f"最新: {_clip_im_text(prog, 72)}")
                tail = f" · {' | '.join(tail_bits)}" if tail_bits else ""
                return f"  {idx}. {icon} {sid_tag}[#{job.get('num')} {job.get('id')} {kind}{pid_tag}] {lbl}{cmd_bit} ({dur}){tail}"
            st_txt = self._settled_job_label(job)
            out_tail = ""
            raw_out = str(job.get("output") or "").strip()
            if raw_out:
                last_ln = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
                if last_ln:
                    out_tail = f" · 末行: {_clip_im_text(last_ln[-1], 48)}"
            return f"  {idx}. {icon} {sid_tag}[#{job.get('num')} {job.get('id')}] {lbl} · {st_txt} ({dur}){out_tail}"

        if live:
            lines.append(f"\n🔄 运行中（{len(live)}）：")
            for job in live:
                job_sid = str(job.get("session_id") or state.session_id)
                options.append(("job", job_sid, str(job["id"])))
                lines.append(_fmt_item(len(options), job))
        if shown_settled:
            lines.append(f"\n📋 最近已结束（{len(shown_settled)}）：")
            for job in shown_settled:
                job_sid = str(job.get("session_id") or state.session_id)
                options.append(("job", job_sid, str(job["id"])))
                lines.append(_fmt_item(len(options), job))

        if shown_subagents:
            lines.append(f"\n🤖 子代理（运行中 {len(live_subagents)} / 最近 {len(shown_subagents)}）：")
            for row in shown_subagents:
                aid = str(row.get("agent_id") or "")
                sub_sid = str(row.get("session_id") or state.session_id)
                options.append(("sa", sub_sid, aid))
                st = str(row.get("status") or "")
                icon = _subagent_status_icon(st)
                stype = str(row.get("subagent_type") or row.get("agent_name") or "subagent")
                model_id = str(row.get("model_id") or "")
                tc = int(row.get("tool_count") or 0)
                started = int(row.get("started_ms") or 0)
                ended = int(row.get("ended_ms") or now_ms)
                dur = _fmt_elapsed(max(0.0, (ended - started) / 1000.0)) if started else ""
                task_lbl = _clip_im_text(str(row.get("label") or row.get("task") or ""), 48)
                cur_tool = str(row.get("tool_name") or "").strip()
                cur_info = _clip_im_text(str(row.get("info") or ""), 40)
                msg_preview = _clip_im_text(str(row.get("message") or row.get("response") or ""), 48)
                act = ""
                if st in _SUBAGENT_LIVE and cur_tool:
                    act = f" · 工具: {cur_tool}" + (f"({cur_info})" if cur_info else "")
                elif msg_preview:
                    act = f" · {msg_preview}"
                meta = " · ".join(filter(None, [stype, st, model_id, f"{tc} tools" if tc else "", dur]))
                lines.append(f"  {len(options)}. {icon} {_sid_tag(sub_sid)}[{aid[:12]}] {task_lbl} ({meta}){act}")

        if sv_tasks:
            lines.append(f"\n🛰 长程监督（{len(sv_tasks)}）：")
            uid = self._user_id()
            for task in sv_tasks[:6]:
                tsid = str(task.session_id or state.session_id)
                options.append(("sv", tsid, task.id))
                st_label = _SV_STATUS_LABELS.get(task.status, task.status)
                ev_hint = ""
                try:
                    evs, _total = query_supervision_events(task.id, user_id=uid, limit=1)
                    if evs:
                        ev_hint = f" · 最新:{evs[0].kind} {_clip_im_text(evs[0].summary, 42)}"
                except Exception as exc:
                    logger.debug("im_bot query_supervision_events failed: %s", exc)
                lines.append(
                    f"  {len(options)}. 🛰 {_sid_tag(tsid)}{task.id} [{st_label}] "
                    f"{_clip_im_text(task.name, 42)} (monitors:{len(task.monitors)}){ev_hint}"
                )

        if not all_sessions:
            o_jobs, o_sa, o_sv = self._other_session_work_counts(state)
            other_bits = []
            if o_jobs:
                other_bits.append(f"{o_jobs} 个后台终端")
            if o_sa:
                other_bits.append(f"{o_sa} 个子代理")
            if o_sv:
                other_bits.append(f"{o_sv} 个长程监督")
            if other_bits:
                lines.append(f"\n💡 其他会话还有 {'、'.join(other_bits)}运行中，发送 /ps all 查看。")

        lines.append("\n回复数字 1..N 查看实时输出日志或停止任务（0 返回主菜单，/stop all 停止全部运行中后台任务）。")
        state.set_pending(
            PendingAction(
                kind="bg_list",
                options=options,
                scope="all" if all_sessions else "recent",
            )
        )
        return "\n".join(lines)

    def _render_bg_job_detail(
        self,
        state: ImChatState,
        target: str,
        *,
        session_id: Optional[str] = None,
        all_sessions: bool = False,
    ) -> str:
        if self._agent_service is None:
            return "服务尚未就绪。"
        uid = self._user_id()
        target_sid = session_id or state.session_id
        detail = self._agent_service.background_job_output(
            target_sid, target, owner=uid, max_lines=40, max_chars=1800,
        )
        if detail is None and session_id is None:
            clean_t = target.strip()
            for candidate in self._all_bg_jobs(state):
                cand_sid = str(candidate.get("session_id") or "")
                if not cand_sid:
                    continue
                if clean_t in {
                    str(candidate.get("id") or ""),
                    str(candidate.get("num")),
                    f"#{candidate.get('num')}",
                    str(candidate.get("pid")),
                }:
                    detail = self._agent_service.background_job_output(
                        cand_sid, clean_t, owner=uid, max_lines=40, max_chars=1800,
                    )
                    if detail is not None:
                        target_sid = cand_sid
                        break
        if detail is None:
            return f"未找到后台任务 `{target}`。发送 /ps 查看当前会话任务列表。"

        st = str(detail.get("status") or "")
        now_ms = int(time.time() * 1000)
        end_ms = (
            now_ms
            if st in ("running", "stop_unknown")
            else int(detail.get("finished_at_ms") or detail.get("started_at_ms") or now_ms)
        )
        dur = _fmt_elapsed(max(0.0, (end_ms - int(detail.get("started_at_ms") or end_ms)) / 1000.0))
        if st == "running":
            st_badge = f"🔄 运行中（已运行 {dur}）"
        elif st == "stop_unknown":
            st_badge = f"⚠️ 停止未确认，进程仍存活（已运行 {dur}）"
        else:
            st_badge = f"{self._settled_job_label(detail)}（耗时 {dur}）"

        label = str(detail.get("label") or "").strip()
        cmd = str(detail.get("command") or "").strip()
        kind = str(detail.get("kind") or "command")
        cwd = str(detail.get("cwd") or "").strip()
        log_path = str(detail.get("log_path") or "").strip()
        telem = _watch_telemetry_bits(detail)
        lines = [
            f"🖥 后台任务 #{detail.get('num')} [{detail.get('id')} · {kind}] · {st_badge}",
        ]
        if detail.get("pid"):
            lines[0] += f" · PID {detail.get('pid')}"
        if target_sid != state.session_id:
            lines.append(f"所属会话：{target_sid}")
        if label:
            lines.append(f"描述：{label[:160]}")
        if cwd:
            lines.append(f"目录：{cwd}")
        if cmd and cmd != label:
            flat_cmd = " ".join(cmd.split())
            lines.append(f"命令：$ {flat_cmd[:380]}{'…' if len(flat_cmd) > 380 else ''}")
        if telem:
            lines.append(f"遥测：{telem}")
        if log_path:
            lines.append(f"日志：{log_path}")

        out = str(detail.get("output") or "").strip()
        lines.append("\n── 最新输出 ──")
        lines.append(out if out else "（暂无输出）")

        if st in ("running", "stop_unknown"):
            jid = str(detail["id"])
            ref = (target_sid, jid)
            lines.append("\n回复数字操作：\n  1. 🔄 刷新最新输出\n  2. 🛑 停止该后台任务\n  0. 返回后台任务列表")
            state.set_pending(
                PendingAction(
                    kind="bg_detail",
                    options=[("refresh", ref), ("stop", ref)],
                    scope="all" if all_sessions else "recent",
                )
            )
        else:
            lines.append("\n回复数字操作：\n  1. 返回后台任务列表\n  0. 打开主菜单")
            state.set_pending(
                PendingAction(
                    kind="bg_detail",
                    options=[("back", "")],
                    scope="all" if all_sessions else "recent",
                )
            )
        return "\n".join(lines)

    def _render_subagent_detail(
        self,
        state: ImChatState,
        agent_id: str,
        *,
        session_id: Optional[str] = None,
        all_sessions: bool = False,
    ) -> str:
        clean_id = (agent_id or "").strip()
        if not clean_id or clean_id in ("sa", "sa_"):
            return f"未找到子代理 `{clean_id}`。发送 /ps 查看列表。"
        target_sid = session_id or state.session_id
        def _matches(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            return [
                r for r in candidates
                if str(r.get("agent_id") or "") == clean_id
                or (str(r.get("agent_id") or "") and str(r.get("agent_id") or "").startswith(clean_id))
            ]
        rows = _matches(self._session_subagent_rows(target_sid))
        if not rows and session_id is None:
            rows = _matches(self._session_subagent_rows(target_sid, all_sessions=True))
        if not rows:
            return f"未找到子代理 `{clean_id}`。发送 /ps 查看列表。"
        row = rows[0]
        st = str(row.get("status") or "")
        icon = _subagent_status_icon(st)
        stype = str(row.get("subagent_type") or row.get("agent_name") or "subagent")
        model_id = str(row.get("model_id") or "")
        now_ms = int(time.time() * 1000)
        started = int(row.get("started_ms") or 0)
        ended = int(row.get("ended_ms") or now_ms)
        dur = _fmt_elapsed(max(0.0, (ended - started) / 1000.0)) if started else ""
        lines = [
            f"{icon} 子代理 [{row.get('agent_id')}] · {stype} · {st}" + (f" · {dur}" if dur else ""),
        ]
        if row.get("run_id"):
            lines.append(f"Run ID：{row['run_id']}")
        if model_id:
            lines.append(f"模型：{model_id}" + (f" ({row.get('model_tier')})" if row.get("model_tier") else ""))
        lines.append(f"工具调用：{int(row.get('tool_count') or 0)} 次")
        if row.get("total_tokens"):
            lines.append(f"Tokens：{format_tokens_short(int(row['total_tokens']))}")
        if row.get("task"):
            lines.append(f"任务：{_clip_im_text(str(row['task']), 240, single_line=False)}")
        activity = row.get("activity") or []
        if activity:
            lines.append(f"\n── 最近工具活动（近 {min(6, len(activity))} 条）──")
            for step in activity[-6:]:
                if step.get("kind") == "tool":
                    mark = "▶" if step.get("status") == "running" else ("✗" if step.get("status") == "error" else "✓")
                    info = _clip_im_text(str(step.get("info") or ""), 64)
                    el = f" ({step['elapsed_ms']}ms)" if step.get("elapsed_ms") is not None else ""
                    lines.append(f"  {mark} {step.get('name')} {info}{el}".rstrip())
                elif step.get("info"):
                    lines.append(f"  • [{step.get('kind')}] {_clip_im_text(str(step['info']), 80)}")
        elif row.get("tool_name"):
            lines.append(f"当前工具：{row['tool_name']} {_clip_im_text(str(row.get('info') or ''), 80)}")
        preview = str(row.get("response") or row.get("message") or "").strip()
        if preview:
            lines.append("\n── 最新输出 ──")
            lines.append(_clip_im_text(preview, 600, single_line=False))
        lines.append("\n回复数字操作：\n  1. 返回任务列表\n  0. 打开主菜单")
        state.set_pending(
            PendingAction(
                kind="bg_detail",
                options=[("back", "")],
                scope="all" if all_sessions else "recent",
            )
        )
        return "\n".join(lines)

    def _render_supervision_detail(
        self,
        state: ImChatState,
        task_id: str,
        *,
        all_sessions: bool = False,
    ) -> str:
        uid = self._user_id()
        task = get_supervision_task(task_id, user_id=uid)
        if task is None:
            return f"未找到长程监督任务 `{task_id}`。发送 /ps 查看列表。"
        st_label = _SV_STATUS_LABELS.get(task.status, task.status)
        lines = [
            f"🛰 长程监督 {task.id} [{st_label}] · {task.name}",
            f"目标：{_clip_im_text(task.goal, 240, single_line=False)}",
        ]
        if task.session_id:
            lines.append(f"所属会话：{task.session_id}")
        if task.monitors:
            lines.append(f"\n── Monitors（{len(task.monitors)}）──")
            for m in task.monitors[:8]:
                mst = task.monitor_status.get(m.id) or "attached"
                lines.append(f"  • {m.id} [{m.kind}/{mst}] {m.label}")
        else:
            lines.append("Monitors：暂无")
        events, total_ev = query_supervision_events(task.id, user_id=uid, limit=6)
        if events:
            lines.append(f"\n── 最近事件（近 {len(events)}/{total_ev} 条）──")
            for ev in events:
                stamp = _short_im_stamp(ev.at_ms / 1000.0).strip()
                lines.append(f"  · [{stamp} {ev.kind}] {_clip_im_text(ev.summary, 90)}")
        lines.append("\n回复数字操作：\n  1. 返回任务列表\n  0. 打开主菜单")
        state.set_pending(
            PendingAction(
                kind="bg_detail",
                options=[("back", "")],
                scope="all" if all_sessions else "recent",
            )
        )
        return "\n".join(lines)

    async def _stop_bg_command(
        self,
        state: ImChatState,
        target: str,
        *,
        session_id: Optional[str] = None,
    ) -> str:
        if self._agent_service is None:
            return "服务尚未就绪。"
        uid = self._user_id()
        target_sid = session_id or state.session_id
        clean = target.strip()
        if clean.lower() in ("all", "*", "全部"):
            stopped = await self._agent_service.stop_all_session_background_jobs(target_sid, owner=uid)
            state.clear_pending()
            if not stopped:
                return "当前会话没有正在运行的后台任务。"
            unknown = [j for j in stopped if j.get("status") == "stop_unknown"]
            confirmed = [j for j in stopped if j.get("status") != "stop_unknown"]
            parts: List[str] = []
            if confirmed:
                ids = ", ".join(f"#{j.get('num')}({j.get('id')})" for j in confirmed)
                parts.append(f"🛑 已停止 {len(confirmed)} 个后台任务：{ids}")
            if unknown:
                u_ids = ", ".join(f"#{j.get('num')}({j.get('id')}, PID {j.get('pid')})" for j in unknown)
                parts.append(f"⚠️ 以下 {len(unknown)} 个任务停止未确认（SIGKILL 后进程仍存活）：{u_ids}")
            return "\n".join(parts)

        res = await self._agent_service.stop_background_job(target_sid, clean, owner=uid)
        state.clear_pending()
        if res is None:
            return f"未找到后台任务 `{clean}`。发送 /ps 查看任务列表。"
        lbl = " ".join(str(res.get("label") or "").split())[:60]
        if res.get("status") == "stop_unknown":
            return (
                f"⚠️ 已向后台任务 #{res.get('num')} [{res.get('id')}] (PID {res.get('pid')}) "
                f"发送终止信号，但进程仍存活（stop_unknown）：{lbl}"
            )
        return f"🛑 已停止后台任务 #{res.get('num')} [{res.get('id')}]：{lbl}"
