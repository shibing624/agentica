# -*- coding: utf-8 -*-
"""Token-budgeted verbatim recent context and live active-work snapshot.

Adopted from OpenCode V2 compaction lessons without duplicating transcript
messages or breaking role alternation:

- ``build_recent_context`` serializes the newest covered exchanges verbatim
  up to a token budget (default ``DEFAULT_KEEP_TOKENS = 15_000``, bounded by
  ``KEEP_WINDOW_SHARE`` of the working window). Tool outputs inside the
  recent block are clipped to ``RECENT_TOOL_OUTPUT_MAX_CHARS`` (head + tail),
  binary media becomes ``[Attached <type>]``, and literal closing tags are
  escaped so historical text cannot break out of ``<recent_context>``.
- ``build_active_work_snapshot`` captures currently live supervision tasks,
  background terminals/watches, and active subagents at compaction cut time
  (zero LLM cost), so the next window never forgets running work or duplicates
  dispatches.
"""
from __future__ import annotations

import json
import re
from typing import Any, List, Optional, Sequence, Tuple

from agentica.compression.evict import carries_tool_results, tool_result_blocks
from agentica.compression.notes import clip_head_tail
from agentica.model.message import Message
from agentica.session.rows import strip_window_preamble
from agentica.utils.tokens import count_text_tokens

# OpenCode V2 proven defaults: ~15k token verbatim tail, capped at 12% of the
# working window so smaller models still reclaim >= 85% of their window.
DEFAULT_KEEP_TOKENS = 15_000
KEEP_WINDOW_SHARE = 0.12
MIN_KEEP_TOKENS = 512

RECENT_TOOL_OUTPUT_MAX_CHARS = 1250
RECENT_TOOL_ARGS_MAX_CHARS = 240
_MAX_ACTIVE_ITEMS = 15
_PAD_MARK_PREFIX = "[pad "
# Neutralize every preamble tag (open & close) so verbatim text inside
# <recent_context> / <active_work> can never hijack carried_rows or preamble peeling.
_PREAMBLE_TAG_RE = re.compile(
    r"<(/?(?:recent_context|active_work|dropped_span|session_notes|context_window)(?=[\s>/]))",
    re.IGNORECASE,
)


def recent_keep_budget(working_window: int, keep_tokens: Optional[int] = None) -> int:
    """Compute the token budget for ``<recent_context>``.

    ``keep_tokens == 0`` explicitly disables verbatim recent context.
    """
    if keep_tokens is not None and keep_tokens <= 0:
        return 0
    requested = DEFAULT_KEEP_TOKENS if keep_tokens is None else int(keep_tokens)
    if working_window <= 0:
        return requested
    share_cap = int(working_window * KEEP_WINDOW_SHARE)
    window_cap = share_cap if share_cap >= MIN_KEEP_TOKENS else max(0, share_cap)
    return min(requested, window_cap)


def _escape_closing_tags(text: str) -> str:
    """Neutralize literal preamble tags inside historical text (injection defense)."""
    return _PREAMBLE_TAG_RE.sub(r"&lt;\1", text)


def _is_pad(text: str) -> bool:
    head = text.lstrip()[:80]
    return head.startswith(_PAD_MARK_PREFIX) or _PAD_MARK_PREFIX in head


def _render_content_blocks(content: Any) -> str:
    """Serialize text + non-text attachment blocks without raw bytes/base64."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: List[str] = []
    for block in content:
        if isinstance(block, str):
            if block.strip():
                parts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "")
        if btype in {"thinking", "redacted_thinking", "tool_result"}:
            continue
        if btype in {"text", "input_text", "output_text"}:
            txt = block.get("text")
            if isinstance(txt, str) and txt.strip():
                parts.append(txt)
        elif btype in {"image", "image_url", "input_image"}:
            parts.append("[Attached image]")
        elif btype in {"input_audio", "audio"}:
            parts.append("[Attached audio]")
        elif btype in {"file", "document", "input_file"}:
            name = block.get("filename") or block.get("name") or "file"
            parts.append(f"[Attached file: {name}]")
    return "\n".join(parts)


_FAILED_TOOL_PREFIXES = (
    "Error:",
    "Error ",
    "Tool error:",
    "Command failed",
    "Traceback (most recent call last):",
)


def _is_failed_tool_text(text: str, *, explicit_error: bool = False) -> bool:
    if explicit_error:
        return True
    head = text.lstrip()
    return head.startswith(_FAILED_TOOL_PREFIXES)


def _collect_failed_tool_call_ids(messages: Sequence[Message]) -> set[str]:
    """Return tool_call_ids whose tool result was an error."""
    failed: set[str] = set()
    for msg in messages:
        if not carries_tool_results(msg):
            continue
        if msg.role == "tool":
            raw = msg.content if isinstance(msg.content, str) else _render_content_blocks(msg.content)
            if _is_failed_tool_text(raw, explicit_error=bool(msg.tool_call_error)) and msg.tool_call_id:
                failed.add(str(msg.tool_call_id))
        for block in tool_result_blocks(msg):
            inner = block.get("content", "")
            raw = inner if isinstance(inner, str) else _render_content_blocks(inner)
            if _is_failed_tool_text(raw, explicit_error=bool(block.get("is_error"))):
                cid = block.get("tool_use_id")
                if cid:
                    failed.add(str(cid))
    return failed


def _render_tool_calls(message: Message, *, skip_call_ids: Optional[set[str]] = None) -> List[str]:
    lines: List[str] = []
    for call in message.tool_calls or []:
        if skip_call_ids and isinstance(call, dict):
            cid = call.get("id")
            if cid and str(cid) in skip_call_ids:
                continue
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            fn = call if isinstance(call, dict) else {}
        name = str(fn.get("name") or "tool")
        args = fn.get("arguments", "")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        compact_args = " ".join(args.split())
        if len(compact_args) > RECENT_TOOL_ARGS_MAX_CHARS:
            compact_args = clip_head_tail(compact_args, RECENT_TOOL_ARGS_MAX_CHARS, marker=" … ")
        lines.append(f"[Tool call: {name}({compact_args})]")
    return lines


def _render_tool_result(name: str, text: str) -> str:
    clean = text.strip()
    if len(clean) > RECENT_TOOL_OUTPUT_MAX_CHARS:
        clean = clip_head_tail(clean, RECENT_TOOL_OUTPUT_MAX_CHARS, marker="\n…[clipped]…\n")
    return f"[Tool result ({name or 'tool'})]:\n{clean}"


def _serialize_message(
    message: Message,
    *,
    include_failed_tool_calls: bool = False,
    failed_call_ids: Optional[set[str]] = None,
) -> Optional[str]:
    """Turn one conversation message into clean text for ``<recent_context>``."""
    if message.role == "system" or message._runtime_notice:
        return None
    if carries_tool_results(message):
        parts: List[str] = []
        if message.role == "tool":
            raw = message.content if isinstance(message.content, str) else _render_content_blocks(message.content)
            if raw.strip() and not _is_pad(raw):
                if include_failed_tool_calls or not _is_failed_tool_text(
                    raw, explicit_error=bool(message.tool_call_error),
                ):
                    parts.append(_render_tool_result(message.tool_name or "tool", raw))
        for block in tool_result_blocks(message):
            inner = block.get("content", "")
            raw = inner if isinstance(inner, str) else _render_content_blocks(inner)
            if raw.strip() and not _is_pad(raw):
                if include_failed_tool_calls or not _is_failed_tool_text(
                    raw, explicit_error=bool(block.get("is_error")),
                ):
                    parts.append(_render_tool_result("tool", raw))
        return "\n".join(parts) if parts else None

    if message.role == "user":
        durable = message.durable_content()
        raw = durable if isinstance(durable, str) else _render_content_blocks(durable)
        text = strip_window_preamble(raw).strip()
        if not text or _is_pad(text):
            return None
        prefix = "Automated report:" if message.automated else "User:"
        return f"{prefix}\n{text}"

    if message.role == "assistant":
        raw = _render_content_blocks(message.content).strip()
        pieces: List[str] = []
        if raw and not _is_pad(raw):
            pieces.append(f"Assistant:\n{raw}")
        pieces.extend(_render_tool_calls(
            message,
            skip_call_ids=None if include_failed_tool_calls else failed_call_ids,
        ))
        return "\n".join(pieces) if pieces else None

    return None


def _split_exchanges(messages: Sequence[Message]) -> List[Tuple[int, int]]:
    """Group messages into ``(start, end)`` exchanges starting at each real user turn."""
    starts: List[int] = []
    for i, m in enumerate(messages):
        if m.role == "user" and not m._injected and not m._runtime_notice and not carries_tool_results(m):
            starts.append(i)
    if not starts:
        return [(0, len(messages))] if messages else []
    exchanges: List[Tuple[int, int]] = []
    if starts[0] > 0:
        exchanges.append((0, starts[0]))
    for idx, s in enumerate(starts):
        e = starts[idx + 1] if idx + 1 < len(starts) else len(messages)
        exchanges.append((s, e))
    return exchanges


def build_recent_context(
    messages: Sequence[Message],
    *,
    budget_tokens: int,
    model_id: str = "gpt-4o",
    include_failed_tool_calls: bool = False,
) -> Tuple[Optional[str], int]:
    """Serialize the newest covered messages verbatim up to ``budget_tokens``.

    Returns ``(text, cut_index)`` where ``cut_index`` is the first index in
    ``messages`` included in ``text`` (or ``len(messages)`` when nothing was
    selected). Failed tool calls and their error results are excluded by
    default so stale error attempts do not pollute the next context window.

    Follows OpenCode V2's budget-cut rule:
    - Walks newest-to-oldest across serialized messages, stopping once
      ``budget_tokens`` would be exceeded.
    - When the entire covered span has >= 2 exchanges and fits inside the
      budget, keeps only the latest exchange so we do not mirror the whole
      short conversation verbatim beside the summary.
    - When even the single newest entry exceeds ``budget_tokens``, clips it
      head+tail to fit so the freshest context is still preserved.
    """
    if budget_tokens <= 0 or not messages:
        return None, len(messages)

    failed_ids = set() if include_failed_tool_calls else _collect_failed_tool_call_ids(messages)
    rendered: List[Tuple[int, str, int]] = []
    for idx, msg in enumerate(messages):
        text = _serialize_message(
            msg,
            include_failed_tool_calls=include_failed_tool_calls,
            failed_call_ids=failed_ids,
        )
        if not text:
            continue
        safe = _escape_closing_tags(text)
        toks = max(1, count_text_tokens(safe, model_id))
        rendered.append((idx, safe, toks))

    if not rendered:
        return None, len(messages)

    exchanges = _split_exchanges(messages)
    total_tokens = sum(t for _, _, t in rendered)

    # OpenCode V2 rule: if everything fits and there are >= 2 exchanges, keep
    # only the latest exchange verbatim rather than duplicating the whole window.
    if total_tokens <= budget_tokens and len(exchanges) >= 2:
        last_start, _ = exchanges[-1]
        chosen = [item for item in rendered if item[0] >= last_start]
        if chosen:
            body = "\n\n".join(text for _, text, _ in chosen)
            return body, chosen[0][0]

    # Walk newest-to-oldest accumulating up to budget_tokens.
    chosen_rev: List[Tuple[int, str, int]] = []
    used = 0
    for item in reversed(rendered):
        _, safe, toks = item
        if used + toks > budget_tokens:
            if not chosen_rev:
                # Even the single newest item exceeds budget: keep a head+tail slice.
                char_cap = max(800, budget_tokens * 3)
                clipped = clip_head_tail(safe, char_cap, marker="\n…[clipped]…\n")
                chosen_rev.append((item[0], clipped, budget_tokens))
            break
        chosen_rev.append(item)
        used += toks

    chosen = list(reversed(chosen_rev))
    if not chosen:
        return None, len(messages)
    body = "\n\n".join(text for _, text, _ in chosen)
    return body, chosen[0][0]


def build_active_work_snapshot(agent: Any) -> Optional[str]:
    """Capture live supervision tasks, background terminals, and subagents at cut time.

    Returns ``None`` when nothing is currently active (zero token overhead for
    normal sessions). Every probe is non-fatal so compaction can never fail due
    to auxiliary state lookups.
    """
    if agent is None:
        return None
    from agentica.agent.base import Agent

    if isinstance(agent, Agent):
        session_id = agent.session_id or ""
        user_id = agent.user_id
    else:
        # Lightweight test doubles may only supply session_id / user_id explicitly.
        try:
            inst = vars(agent)
        except TypeError:
            inst = {}
        cls = type(agent).__dict__
        raw_sid = inst.get("session_id")
        if not isinstance(raw_sid, str):
            cls_sid = cls.get("session_id")
            raw_sid = cls_sid if isinstance(cls_sid, str) else ""
        session_id = raw_sid
        raw_uid = inst.get("user_id")
        if raw_uid is None and "user_id" not in inst:
            cls_uid = cls.get("user_id")
            raw_uid = cls_uid if isinstance(cls_uid, str) else None
        user_id = raw_uid if isinstance(raw_uid, str) else None

    sv_lines: List[str] = []
    bg_lines: List[str] = []
    sub_lines: List[str] = []

    # 1. Active supervision tasks for this session
    if session_id:
        try:
            from agentica.supervision.store import list_tasks

            tasks = list_tasks(user_id=user_id, include_done=False, limit=10, session_id=session_id)
            for t in tasks:
                active_m = sum(1 for m in t.monitors if m.id not in t.monitor_status)
                sv_lines.append(
                    f"- `{t.id}` [{t.status}] {t.name} (active monitors: {active_m}/{len(t.monitors)})"
                )
        except Exception:
            pass

    # 2. Live background terminals / watches
    live_statuses = {"running", "unwatched", "stop_unknown"}
    if session_id:
        try:
            from agentica.tools.background_processes import load_supervision_job_views

            views = load_supervision_job_views(session_id=session_id, user_id=user_id, ingest=False)
            for jid, v in views.items():
                if len(bg_lines) >= _MAX_ACTIVE_ITEMS:
                    break
                if v.get("status") not in live_statuses:
                    continue
                label = " ".join(str(v.get("label") or v.get("command") or "").split())[:140]
                sv_tag = f" (sv: {v['supervision_task_id']})" if v.get("supervision_task_id") else ""
                bg_lines.append(f"- `{jid}` [{v.get('kind', 'command')} · {v.get('status')}] {label}{sv_tag}")
        except Exception:
            pass

    # 3. Active subagents
    try:
        from agentica.subagents import SubagentRegistry

        for snap in SubagentRegistry().list_active(agent)[:_MAX_ACTIVE_ITEMS]:
            aid = snap.get("agent_id", "")
            rid = snap.get("run_id", "")
            st = snap.get("status", "running")
            stype = snap.get("subagent_type", "")
            label = " ".join(str(snap.get("task_label") or snap.get("display_label") or "").split())[:120]
            sub_lines.append(f"- `{aid}` / `{rid}` [{stype} · {st}] {label}".rstrip())
    except Exception:
        pass

    if not sv_lines and not bg_lines and not sub_lines:
        return None

    sections = [
        "Live runtime snapshot at compaction time. If this disagrees with earlier notes, trust this list.",
    ]
    if sv_lines:
        sections.append("### Active Supervision Tasks\n" + "\n".join(sv_lines))
    if bg_lines:
        sections.append("### Running Background Terminals / Watches\n" + "\n".join(bg_lines))
    if sub_lines:
        sections.append("### Active Subagents\n" + "\n".join(sub_lines))
    return _escape_closing_tags("\n\n".join(sections))
