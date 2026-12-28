# -*- coding: utf-8 -*-
"""Read-time Trace analysis over a Session JSONL.

The disk file is the only source of truth (history + resume + observation).
This module never writes. Visualization structure is derived here so the SPA
only draws. Old sessions with no ``type=event`` rows still list entries; they
do not get a guessed timeline.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from agentica.model.cost import CostTracker
from agentica.session.rows import (
    classify_user,
    is_window_replay,
    mark_window_replays,
    row_payload,
    split_media_markers,
    strip_image_markers,
    tool_error_of,
)
from agentica.model.usage import cache_hit_percent
from agentica.utils import fast_json
from agentica.utils.string import format_file_size
from agentica.utils.tokens import count_text_tokens


_CHAT_ENTRY_TYPES = frozenset({"user", "assistant", "tool", "tool_audit", "compact_boundary"})

PROMPT_PREVIEW_LIMIT = 50
ANSWER_PREVIEW_LIMIT = 120

_FENCE_RE = re.compile(r"^(?:```|~~~)")
_TABLE_RULE_RE = re.compile(r"^\|?[\s:-]*-{3,}[\s:|-]*$")
_HR_RE = re.compile(r"^([-*_])\1{2,}$")
_HEADING_RE = re.compile(r"^#{1,6}\s+")
_QUOTE_RE = re.compile(r"^\s*>\s?")
_IMG_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_INLINE_MD_RE = re.compile(r"[*_`~]+")
_INLINE_MD_CHARS = frozenset("*_`~")


def _user_prose_text(raw_text: str) -> str:
    if "[图片:" in raw_text or "[语音" in raw_text:
        return split_media_markers(raw_text)[0]
    return raw_text


def _preview_text(text: str, limit: int = PROMPT_PREVIEW_LIMIT) -> str:
    """Collapse Markdown noise and cap at ``limit`` chars (mirrors web/src/lib/chatNav.ts)."""
    if not text:
        return ""
    kept: List[str] = []
    kept_len = 0
    in_fence = False
    line_cap = limit * 4
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.startswith("|") or _TABLE_RULE_RE.match(line):
            continue
        if _HR_RE.match(line):
            continue
        if line[0] in "#>":
            line = _QUOTE_RE.sub("", _HEADING_RE.sub("", line))
        if "](" in line:
            if "![" in line:
                line = _IMG_RE.sub(r"\1", line)
            line = _LINK_RE.sub(r"\1", line)
        elif len(line) > line_cap:
            line = line[:line_cap]
        if not _INLINE_MD_CHARS.isdisjoint(line):
            line = _INLINE_MD_RE.sub("", line)
        cleaned = " ".join(line.split())
        if not cleaned:
            continue
        kept.append(cleaned)
        kept_len += len(cleaned) + (1 if len(kept) > 1 else 0)
        if kept_len >= limit:
            break
    normalized = " ".join(kept)
    if len(normalized) > limit - 1:
        return normalized[: limit - 1].rstrip() + "…"
    return normalized


def _assistant_visible_text(entry: Dict[str, Any]) -> str:
    """User-visible text of an assistant row (mirrors web/src/lib/hydrateMessages.ts)."""
    fr = entry.get("finish_reason")
    sealed = fr == "interrupted"
    ended = sealed or fr in ("cancelled", "error")
    has_partial = ended and (sealed or isinstance(entry.get("partial_content"), str))
    if has_partial:
        partial = entry.get("partial_content")
        return partial if isinstance(partial, str) else ""
    content = entry.get("content")
    return content if isinstance(content, str) else ""


def _assistant_has_work(entry: Dict[str, Any]) -> bool:
    content = entry.get("content")
    if isinstance(content, str) and content:
        return True
    for key in ("reasoning_content", "thinking"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return True
    return bool(entry.get("tool_calls"))


def _prepare_chat_entries(entries: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return _collapse_model_switches([
        e for e in mark_window_replays([
            e for e in entries
            if _is_chat_log_entry(e)
        ])
        # A replayed assistant/tool row is a copy of one above the boundary;
        # the replayed user row stays: it carries the new window's preamble.
        if e.get("type") == "user" or not is_window_replay(e)
    ])


def chat_turn_outline(entries: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Lightweight global outline of every user turn in the session.

    Turn numbers are 1-based and match ``with_row_views`` / ``chat_turn_page``
    (including ``include_turn``), so the chat rail can show every turn upfront
    and jump straight to any unloaded turn without mixing pagination into the
    navigator UI.
    """
    rows, _, _, _ = index_chat_turns_full(entries)
    return [
        {"turn": r[0], "query": r[5], "answer": r[6]}
        for r in rows
        if r[4]
    ]


def _advance_turn_index_state(
    chat_entries: List[Dict[str, Any]],
    *,
    start_chat_index: int,
    turn: int,
    last_boundary_offset: int,
    assistant_open: bool,
    assistant_terminal: bool,
    in_turn_compact: bool,
    saw_boundary_since_last_tick: bool,
    last_outline_turn: int,
    last_tick_has_activity: bool,
    last_tick_raw_query: str,
) -> Tuple[
    List[List[Any]],
    Dict[int, str],
    List[int],
    int,
    int,
    Dict[str, Any],
]:
    """Core state machine shared by full and incremental turn-index builds.

    Returns ``(new_rows, answer_updates, shadowed_turns, next_chat_index, last_boundary_offset, state)``
    where each item in ``new_rows`` is
    ``[turn, chat_index, byte_offset, boundary_offset, in_outline, query_preview, answer_preview]``.
    """
    new_rows: List[List[Any]] = []
    rows_by_turn: Dict[int, List[Any]] = {}
    answer_updates: Dict[int, str] = {}
    shadowed_turns: List[int] = []
    chat_index = start_chat_index

    for e in chat_entries:
        idx = chat_index
        chat_index += 1
        etype = e.get("type")
        byte_off = int(e.get("_byte_offset") or 0)
        if etype == "user":
            view = classify_user(e)
            if view.starts_turn:
                turn += 1
            if view.automated:
                if view.steer and e.get("source") == "subagent" and (assistant_open or (last_outline_turn > 0 and not last_tick_has_activity)):
                    assistant_open = True
                    if last_outline_turn > 0:
                        last_tick_has_activity = True
                else:
                    assistant_open = False
                    assistant_terminal = False
                    if last_outline_turn > 0:
                        last_tick_has_activity = True
                continue
            if view.window is not None and in_turn_compact:
                in_turn_compact = False
                if view.starts_turn:
                    row = [turn, idx, byte_off, last_boundary_offset, 0, "", ""]
                    new_rows.append(row)
                    rows_by_turn[turn] = row
                continue
            if view.steer:
                assistant_open = True
                assistant_terminal = False
                if last_outline_turn > 0:
                    last_tick_has_activity = True
                continue
            if view.window is not None:
                assistant_open = False
                assistant_terminal = False
                text = _user_prose_text(view.text)
                if not text.strip() or not view.starts_turn:
                    continue
                if (
                    last_outline_turn > 0
                    and saw_boundary_since_last_tick
                    and not last_tick_has_activity
                    and last_tick_raw_query.strip() == text.strip()
                ):
                    prev_row = rows_by_turn.get(last_outline_turn)
                    if prev_row is not None:
                        prev_row[4] = 0
                    else:
                        shadowed_turns.append(last_outline_turn)
                    row = [
                        turn, idx, byte_off, last_boundary_offset, 1,
                        _preview_text(text, PROMPT_PREVIEW_LIMIT), "",
                    ]
                    new_rows.append(row)
                    rows_by_turn[turn] = row
                    last_outline_turn = turn
                    last_tick_has_activity = False
                    last_tick_raw_query = text
                    saw_boundary_since_last_tick = False
                    continue
                saw_boundary_since_last_tick = False
                row = [
                    turn, idx, byte_off, last_boundary_offset, 1,
                    _preview_text(text, PROMPT_PREVIEW_LIMIT), "",
                ]
                new_rows.append(row)
                rows_by_turn[turn] = row
                last_outline_turn = turn
                last_tick_has_activity = False
                last_tick_raw_query = text
                continue
            assistant_open = False
            assistant_terminal = False
            saw_boundary_since_last_tick = False
            text = _user_prose_text(view.text)
            row = [
                turn, idx, byte_off, last_boundary_offset, 1,
                _preview_text(text, PROMPT_PREVIEW_LIMIT), "",
            ]
            new_rows.append(row)
            rows_by_turn[turn] = row
            last_outline_turn = turn
            last_tick_has_activity = False
            last_tick_raw_query = text
            continue
        if etype == "assistant":
            if not _assistant_has_work(e):
                continue
            assistant_open = True
            has_tools = bool(e.get("tool_calls"))
            fr = e.get("finish_reason") or ""
            assistant_terminal = (not has_tools) and fr not in ("tool_calls", "tool_use")
            if last_outline_turn > 0:
                last_tick_has_activity = True
                visible = _assistant_visible_text(e)
                if visible.strip():
                    preview = _preview_text(visible, ANSWER_PREVIEW_LIMIT)
                    cur_row = rows_by_turn.get(last_outline_turn)
                    if cur_row is not None:
                        cur_row[6] = preview
                    else:
                        answer_updates[last_outline_turn] = preview
            continue
        if etype in ("tool", "tool_audit"):
            assistant_open = True
            assistant_terminal = False
            if last_outline_turn > 0:
                last_tick_has_activity = True
            continue
        if etype == "compact_boundary":
            last_boundary_offset = byte_off
            trigger = e.get("trigger") or ""
            if assistant_open and not assistant_terminal and trigger != "manual":
                in_turn_compact = True
                continue
            assistant_open = False
            assistant_terminal = False
            saw_boundary_since_last_tick = True
            continue
        if _is_model_switch_event(e):
            assistant_open = False
            assistant_terminal = False

    state = {
        "turn": turn,
        "assistant_open": assistant_open,
        "assistant_terminal": assistant_terminal,
        "in_turn_compact": in_turn_compact,
        "saw_boundary_since_last_tick": saw_boundary_since_last_tick,
        "last_outline_turn": last_outline_turn,
        "last_tick_has_activity": last_tick_has_activity,
        "last_tick_raw_query": last_tick_raw_query[:512] if last_tick_raw_query else "",
    }
    return new_rows, answer_updates, shadowed_turns, chat_index, last_boundary_offset, state


def index_chat_turns_full(
    entries: Iterable[Dict[str, Any]],
    byte_offsets: Optional[List[int]] = None,
) -> Tuple[List[Tuple[int, int, int, int, int, str, str]], int, int, Dict[str, Any]]:
    """Build the full ``session_turns`` table rows and resume state in a single pass."""
    raw_list: List[Dict[str, Any]] = []
    if byte_offsets is not None:
        for entry, off in zip(entries, byte_offsets):
            if _is_chat_log_entry(entry):
                raw_list.append({**entry, "_byte_offset": off})
    else:
        for entry in entries:
            if _is_chat_log_entry(entry):
                raw_list.append(entry)
    chat_entries = _prepare_chat_entries(raw_list)
    new_rows, _, _, total_chat, last_boundary_offset, state = _advance_turn_index_state(
        chat_entries,
        start_chat_index=0,
        turn=0,
        last_boundary_offset=-1,
        assistant_open=False,
        assistant_terminal=False,
        in_turn_compact=False,
        saw_boundary_since_last_tick=False,
        last_outline_turn=0,
        last_tick_has_activity=False,
        last_tick_raw_query="",
    )
    rows = [
        (int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]), str(r[5]), str(r[6]))
        for r in new_rows
    ]
    return rows, total_chat, last_boundary_offset, state


def index_chat_turns_delta(
    new_entries: List[Dict[str, Any]],
    new_offsets: List[int],
    *,
    start_chat_index: int,
    last_boundary_offset: int,
    state: Dict[str, Any],
) -> Tuple[
    List[Tuple[int, int, int, int, int, str, str]],
    List[Tuple[str, int]],
    int,
    int,
    Dict[str, Any],
]:
    """Incrementally index appended JSONL rows (caller ensures no compact_boundary / model_switch)."""
    chat_entries = [
        {**entry, "_byte_offset": off}
        for entry, off in zip(new_entries, new_offsets)
        if _is_chat_log_entry(entry) and (entry.get("type") == "user" or not is_window_replay(entry))
    ]
    new_rows, answer_updates, _, total_chat, new_boundary_off, new_state = _advance_turn_index_state(
        chat_entries,
        start_chat_index=start_chat_index,
        turn=int(state.get("turn") or 0),
        last_boundary_offset=last_boundary_offset,
        assistant_open=bool(state.get("assistant_open")),
        assistant_terminal=bool(state.get("assistant_terminal")),
        in_turn_compact=bool(state.get("in_turn_compact")),
        saw_boundary_since_last_tick=bool(state.get("saw_boundary_since_last_tick")),
        last_outline_turn=int(state.get("last_outline_turn") or 0),
        last_tick_has_activity=bool(state.get("last_tick_has_activity")),
        last_tick_raw_query=str(state.get("last_tick_raw_query") or ""),
    )
    upserts = [
        (int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]), str(r[5]), str(r[6]))
        for r in new_rows
    ]
    updates = [(ans, t) for t, ans in answer_updates.items()]
    return upserts, updates, total_chat, new_boundary_off, new_state


def _is_model_switch_event(entry: Any) -> bool:
    return isinstance(entry, dict) and entry.get("type") == "event" and entry.get("name") == "model_switch"


def _is_chat_log_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    return entry.get("type") in _CHAT_ENTRY_TYPES or _is_model_switch_event(entry)


def _switch_endpoint(raw: Any) -> Dict[str, str]:
    if not isinstance(raw, dict):
        return {"profile": "", "provider": "", "model": "", "effort": ""}
    return {
        "profile": str(raw.get("profile") or ""),
        "provider": str(raw.get("provider") or ""),
        "model": str(raw.get("model") or ""),
        "effort": str(raw.get("effort") or ""),
    }


def _collapse_model_switches(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge back-to-back model_switch markers that have no conversation turn between them."""
    out: List[Dict[str, Any]] = []
    for entry in entries:
        if _is_model_switch_event(entry) and out and _is_model_switch_event(out[-1]):
            prev = out[-1]
            merged_from = _switch_endpoint(prev.get("from"))
            merged_to = _switch_endpoint(entry.get("to"))
            if merged_from == merged_to:
                out.pop()
            else:
                out[-1] = {**entry, "from": prev.get("from"), "to": entry.get("to")}
            continue
        if _is_model_switch_event(entry) and _switch_endpoint(entry.get("from")) == _switch_endpoint(entry.get("to")):
            continue
        out.append(entry)
    return out

# One expandable body is a display payload, not an archive: the file keeps the
# full row either way and the SPA holds every round of the session at once.
DETAIL_CHAR_CAP = 40000
SUMMARY_CHAR_CAP = 512


def _parse_ts(value: Any) -> Optional[float]:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _ms_between(start: str, end: str) -> Optional[int]:
    a = _parse_ts(start)
    b = _parse_ts(end)
    if a is None or b is None:
        return None
    return int(round((b - a) * 1000))


def _empty_tokens() -> Dict[str, int]:
    return {"input": 0, "cacheRead": 0, "cacheWrite": 0, "output": 0}


def _token_view(tokens: Dict[str, int]) -> Dict[str, Any]:
    """Fresh / cache buckets plus the CLI footer's prompt size and hit rate.

    ``input`` is billed-fresh tokens; ``prompt`` is what the model actually
    saw (fresh + cache read + cache write). The hit percent is the same
    ``cache_hit_percent`` the status bar uses.
    """
    prompt = tokens["input"] + tokens["cacheRead"] + tokens["cacheWrite"]
    return {
        **tokens,
        "prompt": prompt,
        "cacheHitPercent": cache_hit_percent(prompt, tokens["cacheRead"]),
    }


def _clip(text: Any, cap: int) -> str:
    """One-line preview, cut at ``cap`` with a visible marker."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    flat = " ".join(text.split())
    if len(flat) <= cap:
        return flat
    return flat[:cap] + "…"


def _detail(text: Any) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    if len(text) <= DETAIL_CHAR_CAP:
        return text
    return text[:DETAIL_CHAR_CAP] + f"\n… [{len(text) - DETAIL_CHAR_CAP} more characters]"


def _pretty_json(value: Any) -> str:
    if isinstance(value, str):
        try:
            value = fast_json.loads(value)
        except (ValueError, TypeError):
            return value
    try:
        return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def _ensure_task(task_stats: Dict[int, Dict[str, Any]], ti: int) -> Dict[str, Any]:
    t = task_stats.get(ti)
    if t is None:
        t = {
            "taskIndex": ti,
            "messageFrom": -1,
            "messageTo": -1,
            "startTs": "",
            "endTs": "",
            "tokens": _empty_tokens(),
            "llmMs": 0,
        }
        task_stats[ti] = t
    return t


def analyze_entries(
    entries: Iterable[Dict[str, Any]],
    *,
    lite: bool = False,
    initial_prev_window_prompt: int = 0,
    seed_meta: Optional[Dict[str, Any]] = None,
    initial_model: Optional[str] = None,
    initial_provider: Optional[str] = None,
    initial_prev_window_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Scan a session log once and return the Trace analysis payload.

    Invariants (aligned with PenguinHarness ``analyze()``, agentica envelope):
    - Model bars are serial: start = previous serial event; first = request_begin.
    - User messages occupy no bar.
    - Tools are their own lane (callTs → approvalTs → outputTs).
    - Tasks are grouped by sequential scan, never by timestamp.
    - A new user Prompt (not steering, not during compaction) starts a Task.
    - A request that issued a tool_call continues the same Task on the next
      request_begin. ``compact_boundary`` breaks continuation and is its own Task.
    - TPS denominator is LLM duration minus approval wait.
    - Context snapshot is the last non-compaction request's buckets, not a sum.
    - elapsedMs is the sum of Task durations, not file first-to-last.

    On top of the lanes it also returns the round view the page renders:
    ``meta`` (model / tool table / system prompt size), ``rounds`` (per user
    turn: phase breakdown, counts, tokens, cost, and the expandable entry list
    with tool arguments, tool results, thinking and the system prompt resolved
    from the conversation rows) and ``totals``.

    Each round also carries ``calls``: the same turn as the page lists it —
    one row per model request (its tokens and duration folded in, so the
    ``request_begin`` / ``token_usage`` / ``request_end`` markers are not rows
    of their own) and one per tool call (arguments and result paired by id).

    ``lite`` drops every body: per-round ``entries``, each call's ``body`` and
    the lane arrays. A long session's bodies are megabytes of thinking and
    tool output, and the page shows one at a time; it fetches that one by
    index (:func:`call_body`).
    """
    messages = mark_window_replays(list(entries))
    requests: List[Dict[str, Any]] = []
    open_request: Optional[Dict[str, Any]] = None
    model_segments: List[Dict[str, Any]] = []
    tool_spans: List[Dict[str, Any]] = []
    open_spans: Dict[str, Dict[str, Any]] = {}
    prev_serial_ts: Optional[str] = None
    task_index = -1
    continuation = False
    saw_tool_call_this_request = False
    task_stats: Dict[int, Dict[str, Any]] = {}
    msg_task = [-1] * len(messages)
    pending_from: Optional[int] = None
    has_timeline = False
    reconnect_count = 0
    compaction_count = 0
    prefix_reuse_steps = 0
    prefix_reuse_hits = 0
    cache_cliff_count = 0
    prev_window_prompt = initial_prev_window_prompt
    prev_window_model: Optional[str] = initial_prev_window_model or initial_model
    open_request_inferred: Optional[Dict[str, Any]] = None
    usage_trend: List[Dict[str, Any]] = []
    # Seconds to the first streamed token, one per answered request.
    ttfts: List[float] = []
    meta: Dict[str, Any] = dict(seed_meta) if seed_meta is not None else {
        "model": None,
        "provider": None,
        "contextWindow": None,
        "cwd": None,
        "gitBranch": None,
        "version": None,
        "tools": [],
        "systemPromptTokens": 0,
    }
    if seed_meta is not None and isinstance(seed_meta.get("tools"), list):
        meta["tools"] = list(seed_meta["tools"])
    current_model: Optional[str] = initial_model
    current_provider: Optional[str] = initial_provider

    for mi, entry in enumerate(messages):
        ts = entry.get("timestamp") or ""
        entry_type = entry.get("type", "")
        event_name = entry.get("name") if entry_type == "event" else None

        if meta["cwd"] is None and entry.get("cwd"):
            meta["cwd"] = entry.get("cwd")
        if meta["gitBranch"] is None and entry.get("git_branch"):
            meta["gitBranch"] = entry.get("git_branch")
        if meta["version"] is None and entry.get("version"):
            meta["version"] = entry.get("version")
        if event_name == "session_meta":
            for src, dst in (("model", "model"), ("provider", "provider"), ("context_window", "contextWindow")):
                if entry.get(src) is not None:
                    meta[dst] = entry.get(src)
            if entry.get("model") is not None:
                current_model = str(entry.get("model") or "").strip() or None
                current_provider = str(entry.get("provider") or "").strip() or None
            elif entry.get("provider") is not None:
                current_provider = str(entry.get("provider") or "").strip() or None
        elif event_name == "model_switch":
            sw_from = _switch_endpoint(entry.get("from"))
            sw_to = _switch_endpoint(entry.get("to"))
            if sw_from["model"]:
                if meta["model"] is None:
                    meta["model"] = sw_from["model"]
                    if meta["provider"] is None and sw_from["provider"]:
                        meta["provider"] = sw_from["provider"]
                for req in requests:
                    if not req.get("model"):
                        req["model"] = sw_from["model"]
                        if sw_from["provider"]:
                            req["provider"] = sw_from["provider"]
                for ts_stat in task_stats.values():
                    if not ts_stat.get("compaction") and not ts_stat.get("model"):
                        ts_stat["model"] = sw_from["model"]
                        if sw_from["provider"]:
                            ts_stat["provider"] = sw_from["provider"]
            if sw_to["model"]:
                current_model = sw_to["model"]
                current_provider = sw_to["provider"] or None
                if prev_window_model != current_model:
                    prev_window_prompt = 0
                    prev_window_model = current_model
                if meta["model"] is None:
                    meta["model"] = current_model
                    if current_provider:
                        meta["provider"] = current_provider
        elif event_name == "tool_list_ready":
            tools = entry.get("tools")
            if isinstance(tools, list):
                meta["tools"] = [str(x) for x in tools]
        elif event_name == "system_prompt":
            meta["systemPromptTokens"] = _system_prompt_tokens(entry, meta.get("model"))
        if entry_type == "assistant":
            asst_model = str(entry.get("model") or "").strip()
            if asst_model:
                if meta["model"] is None:
                    meta["model"] = asst_model
                if task_index >= 0:
                    t = _ensure_task(task_stats, task_index)
                    if not t.get("model"):
                        t["model"] = asst_model
                    if not entry.get("tool_calls"):
                        for req in reversed(requests):
                            if req["taskIndex"] != task_index:
                                break
                            if not req.get("model") or (
                                req["model"] != asst_model and not req.get("modelExplicit")
                            ):
                                req["model"] = asst_model
                            break
            ttft = (entry.get("metrics") or {}).get("time_to_first_token")
            if isinstance(ttft, (int, float)) and ttft > 0:
                ttfts.append(float(ttft))
            if entry.get("finish_reason") in ("cancelled", "error", "interrupted"):
                open_request = None
                continuation = False
        elif event_name in ("run_completed", "run_cancelled", "run_failed"):
            open_request = None
            continuation = False

        user_view = classify_user(entry) if entry_type == "user" else None
        # A steer can arrive before the first inference. It joins the pending
        # user turn in that case, not the preceding round (or task -1).
        if user_view is not None and user_view.steer and pending_from is None and task_index >= 0:
            continuation = True

        if (user_view is not None and user_view.opens_round) or event_name == "subagent.start":
            if pending_from is None:
                pending_from = mi
            continuation = False
        if pending_from is None:
            msg_task[mi] = task_index

        if entry_type == "compact_boundary":
            compaction_count += 1
            prev_window_prompt = 0
            open_request_inferred = None
            if continuation and task_index >= 0 and entry.get("trigger") != "manual":
                # Cut between two requests of one turn (the last one issued a
                # tool call): a step of that turn, not a round of its own.
                msg_task[mi] = task_index
                continue
            continuation = False
            task_index += 1
            t = _ensure_task(task_stats, task_index)
            t["compaction"] = True
            if t["startTs"] == "" and ts:
                t["startTs"] = ts
            msg_task[mi] = task_index
            pending_from = None
            continue

        if event_name == "request_begin":
            has_timeline = True
            prev_serial_ts = ts
            if not continuation:
                task_index += 1
            saw_tool_call_this_request = False
            open_request_inferred = None
            req_model = str(entry.get("model") or "").strip() or current_model
            req_provider = (
                str(entry.get("provider") or "").strip()
                or (current_provider if not entry.get("model") else None)
            )
            open_request = {
                "beginTs": ts,
                "taskIndex": task_index,
                "index": mi,
                **({"model": req_model} if req_model else {}),
                **({"provider": req_provider} if req_provider else {}),
                **({"modelExplicit": True} if entry.get("model") else {}),
            }
            requests.append(open_request)
            t = _ensure_task(task_stats, task_index)
            if t["startTs"] == "":
                t["startTs"] = ts
            if req_model and not t.get("model"):
                t["model"] = req_model
                if req_provider:
                    t["provider"] = req_provider
            if pending_from is not None:
                for k in range(pending_from, mi):
                    msg_task[k] = task_index
                pending_from = None
            msg_task[mi] = task_index
            continue

        if event_name == "approval_decision":
            tool_call_id = entry.get("tool_call_id")
            if isinstance(tool_call_id, str):
                span = open_spans.get(tool_call_id)
                if span is not None and "approvalTs" not in span:
                    span["approvalTs"] = ts
                    decision = entry.get("decision")
                    if isinstance(decision, str):
                        span["decision"] = decision
                    recorded = entry.get("wait_s")
                    if isinstance(recorded, (int, float)) and recorded > 0:
                        wait = int(round(recorded * 1000))
                    else:
                        wait = _ms_between(span["callTs"], ts)
                    if wait is not None and wait > 0 and open_request is not None:
                        open_request["approvalWaitMs"] = (
                            open_request.get("approvalWaitMs") or 0
                        ) + wait
            continue

        if event_name == "request_end":
            status = entry.get("status") if isinstance(entry.get("status"), str) else None
            retryable = status in ("timeout", "malformed", "failed")
            prev_serial_ts = None
            continuation = saw_tool_call_this_request or retryable
            if retryable:
                reconnect_count += 1
            if open_request is not None:
                open_request["endTs"] = ts
                if entry.get("model"):
                    end_model = str(entry["model"]).strip()
                    open_request["model"] = end_model
                    open_request["modelExplicit"] = True
                    # Legacy fallback logs omitted `model` on token_usage and
                    # only recorded it on request_end. Undo any cliff inferred
                    # against the previous model's prompt window.
                    if (
                        open_request_inferred is not None
                        and open_request_inferred["prev_model"]
                        and open_request_inferred["prev_model"] != end_model
                    ):
                        prefix_reuse_steps = max(0, prefix_reuse_steps - 1)
                        if open_request_inferred["was_hit"]:
                            prefix_reuse_hits = max(0, prefix_reuse_hits - 1)
                        if open_request_inferred["was_cliff"]:
                            cache_cliff_count = max(0, cache_cliff_count - 1)
                        open_request.pop("prefixReuseRatio", None)
                        open_request.pop("cacheCliff", None)
                    prev_window_model = end_model
                if entry.get("provider"):
                    open_request["provider"] = str(entry["provider"]).strip()
                dur = _ms_between(open_request["beginTs"], ts)
                if dur is not None:
                    open_request["durationMs"] = dur
                    wait = open_request.get("approvalWaitMs") or 0
                    open_request["activeMs"] = max(0, dur - wait)
                if status is not None:
                    open_request["status"] = status
                if open_request.get("activeMs") is not None:
                    _ensure_task(task_stats, open_request["taskIndex"])["llmMs"] += (
                        open_request["activeMs"]
                    )
                open_request = None
            open_request_inferred = None
            continue

        if event_name == "token_usage":
            request = entry.get("request") if isinstance(entry.get("request"), dict) else {}
            session = entry.get("session") if isinstance(entry.get("session"), dict) else {}
            usage_trend.append({
                "ts": ts,
                "requestTotal": int(request.get("total") or 0),
                "sessionTotal": int(session.get("total") or 0),
            })
            t = _ensure_task(task_stats, task_index)
            cache_read = int(request.get("cache_read") or 0)
            cache_write = int(request.get("cache_write") or 0)
            output = int(request.get("output") or 0)
            total = int(request.get("total") or 0)
            # Sessions written before the emitter carried a disjoint `input`
            # bucket: derive it, so a cost figure is not silently zero.
            if request.get("input") is None:
                fresh_input = max(total - output - cache_read - cache_write, 0)
            else:
                fresh_input = int(request.get("input") or 0)
            curr_prompt = fresh_input + cache_read + cache_write
            ratio_val = request.get("prefix_reuse_ratio")
            req_model = (
                str(request.get("model") or "").strip()
                or (open_request.get("model") if open_request is not None else None)
                or current_model
            )
            prev_model_before = prev_window_model
            model_changed = bool(req_model and prev_model_before and req_model != prev_model_before)
            explicit_prev = int(request.get("prev_prompt") or 0)
            inferred_from_window = False
            if explicit_prev > 0:
                ref_prev_raw = explicit_prev
            elif not model_changed and prev_window_prompt > 0:
                ref_prev_raw = prev_window_prompt
                inferred_from_window = True
            else:
                ref_prev_raw = 0
            if ref_prev_raw > 0 and curr_prompt > 0:
                # Recompute from the raw counts so historical logs written before
                # the shrunken-prompt and >1.0-clamp fixes render truthfully too.
                ref_prev = min(ref_prev_raw, curr_prompt)
                reuse_ratio: Optional[float] = min(round(cache_read / ref_prev, 4), 1.0)
                is_cliff = ref_prev >= 1024 and reuse_ratio < 0.9
            elif isinstance(ratio_val, (int, float)):
                reuse_ratio = min(float(ratio_val), 1.0)
                ref_prev = 0
                is_cliff = bool(request.get("cache_cliff"))
            else:
                reuse_ratio = None
                ref_prev = 0
                is_cliff = bool(request.get("cache_cliff"))
            if open_request is not None and inferred_from_window and reuse_ratio is not None:
                open_request_inferred = {
                    "prev_model": prev_model_before,
                    "was_hit": reuse_ratio >= 0.9,
                    "was_cliff": is_cliff,
                }
            else:
                open_request_inferred = None
            if reuse_ratio is not None:
                prefix_reuse_steps += 1
                if reuse_ratio >= 0.9:
                    prefix_reuse_hits += 1
            if is_cliff:
                cache_cliff_count += 1
            if curr_prompt > 0:
                prev_window_prompt = curr_prompt
                if req_model:
                    prev_window_model = req_model
            if open_request is not None:
                open_request["tokens"] = {
                    "input": fresh_input, "cacheRead": cache_read,
                    "cacheWrite": cache_write, "output": output,
                }
                if reuse_ratio is not None:
                    open_request["prefixReuseRatio"] = reuse_ratio
                if is_cliff:
                    open_request["cacheCliff"] = True
                if isinstance(request.get("prefix_intact"), bool):
                    open_request["prefixIntact"] = request.get("prefix_intact")
                if isinstance(request.get("prefix_diverged_at"), int):
                    open_request["prefixDivergedAt"] = request.get("prefix_diverged_at")
            t["tokens"]["input"] += fresh_input
            t["tokens"]["cacheRead"] += cache_read
            t["tokens"]["cacheWrite"] += cache_write
            t["tokens"]["output"] += output
            if not t.get("compaction"):
                t["context"] = {
                    "input": fresh_input,
                    "cacheRead": cache_read,
                    "cacheWrite": cache_write,
                    "output": output,
                }
            continue

        if event_name in ("thinking", "text", "tool_call") and prev_serial_ts:
            kind = event_name
            segment: Dict[str, Any] = {
                "kind": kind,
                "startTs": prev_serial_ts,
                "endTs": ts,
                "taskIndex": task_index,
                "key": str(entry.get("uuid") or f"{kind}:{mi}"),
            }
            if kind == "tool_call":
                tool_call_id = entry.get("tool_call_id")
                if isinstance(tool_call_id, str):
                    segment["toolCallId"] = tool_call_id
                tool_name = entry.get("tool_name")
                if isinstance(tool_name, str) and tool_name:
                    segment["name"] = tool_name
            model_segments.append(segment)
            prev_serial_ts = ts
            if kind == "tool_call":
                tool_call_id = entry.get("tool_call_id")
                stop_reason = entry.get("stop_reason")
                if isinstance(tool_call_id, str):
                    saw_tool_call_this_request = True
                    if stop_reason in (None, "completed"):
                        span = {
                            "toolCallId": tool_call_id,
                            "name": segment.get("name") or "",
                            "callTs": ts,
                            "taskIndex": task_index,
                            "key": tool_call_id,
                            "index": mi,
                        }
                        open_spans[tool_call_id] = span
                        tool_spans.append(span)
            continue

        if entry_type == "tool":
            tool_call_id = entry.get("tool_call_id")
            if isinstance(tool_call_id, str):
                span = open_spans.get(tool_call_id)
                if span is not None and "outputTs" not in span:
                    span["outputTs"] = ts
            continue

    if pending_from is not None:
        if task_index < 0:
            task_index = 0
        t = _ensure_task(task_stats, task_index)
        for k in range(pending_from, len(messages)):
            if msg_task[k] < 0:
                msg_task[k] = task_index

    for mi, ti in enumerate(msg_task):
        if ti < 0:
            continue
        t = _ensure_task(task_stats, ti)
        if t["messageFrom"] < 0:
            t["messageFrom"] = mi
        t["messageTo"] = mi
        ts = messages[mi].get("timestamp") or ""
        if ts:
            t["endTs"] = ts

    tasks = [task_stats[k] for k in sorted(task_stats)]
    elapsed_ms = 0
    for t in tasks:
        dur = _ms_between(t["startTs"], t["endTs"]) if t["startTs"] else 0
        elapsed_ms += dur or 0

    rounds = _build_rounds(messages, msg_task, tasks, model_segments, tool_spans, requests, meta)
    if has_timeline and (open_request is not None or continuation) and rounds and not rounds[-1].get("compaction"):
        rounds[-1]["inFlight"] = True
    out = {
        "elapsedMs": elapsed_ms,
        "hasTimeline": has_timeline,
        "requests": requests,
        "tasks": tasks,
        "modelSegments": model_segments,
        "toolSpans": tool_spans,
        "otherSpans": [],
        "reconnectCount": reconnect_count,
        "compactionCount": compaction_count,
        "usageTrend": usage_trend,
        "messageTask": msg_task,
        "meta": meta,
        "rounds": rounds,
        "totals": _totals(
            rounds,
            requests,
            elapsed_ms,
            compaction_count,
            ttfts,
            prefix_reuse_steps=prefix_reuse_steps,
            prefix_reuse_hits=prefix_reuse_hits,
            cache_cliffs=cache_cliff_count,
        ),
    }
    if lite:
        for key in ("requests", "tasks", "modelSegments", "toolSpans", "otherSpans", "usageTrend", "messageTask"):
            out.pop(key)
        for r in rounds:
            r.pop("entries")
            for c in r["calls"]:
                c.pop("body")
    return out


def analyze_entries_incremental(
    entries: List[Dict[str, Any]],
    prev_analysis: Dict[str, Any],
    prev_entry_count: int,
) -> Dict[str, Any]:
    """Incrementally re-analyze only the trailing rounds when entries are appended.

    Freezes ``tasks[:len(tasks)-2]`` and re-runs ``analyze_entries`` starting at
    ``tasks[-2].messageFrom`` so per-turn end-of-round analysis stays O(new turn)
    instead of rescanning hundreds of prior rounds. Falls back to full
    ``analyze_entries`` whenever structural prelude/switch/compaction changes
    appear or the boundary is not clean.
    """
    prev_tasks = prev_analysis.get("tasks") or []
    prev_rounds = prev_analysis.get("rounds") or []
    prev_msg_task = prev_analysis.get("messageTask") or []
    if (
        len(prev_tasks) < 4
        or len(prev_rounds) != len(prev_tasks)
        or len(entries) < prev_entry_count
        or prev_entry_count <= 0
    ):
        return analyze_entries(entries)

    new_slice = entries[prev_entry_count:]
    for e in new_slice:
        etype = e.get("type")
        ename = e.get("name") if etype == "event" else None
        if etype == "compact_boundary" or ename in (
            "session_meta", "model_switch", "tool_list_ready", "system_prompt",
        ):
            return analyze_entries(entries)

    split_ti = len(prev_tasks) - 2
    if split_ti < 1:
        return analyze_entries(entries)
    if prev_tasks[split_ti].get("compaction") or prev_tasks[split_ti - 1].get("compaction"):
        return analyze_entries(entries)

    split_msg_idx = int(prev_tasks[split_ti].get("messageFrom", -1))
    if split_msg_idx <= 0 or split_msg_idx >= prev_entry_count:
        return analyze_entries(entries)
    if any(0 <= int(t) < split_ti for t in prev_msg_task[split_msg_idx:]):
        return analyze_entries(entries)
    prev_e = entries[split_msg_idx - 1]
    if entries[split_msg_idx].get("type") != "user":
        return analyze_entries(entries)
    if prev_e.get("type") != "assistant" and not (
        prev_e.get("type") == "event"
        and prev_e.get("name") in ("run_completed", "run_cancelled", "run_failed")
    ):
        return analyze_entries(entries)
    if any(e.get("type") == "compact_boundary" for e in entries[split_msg_idx:]):
        return analyze_entries(entries)

    prev_requests = prev_analysis.get("requests") or []
    prefix_requests = [dict(r) for r in prev_requests if r.get("taskIndex", -1) < split_ti]
    init_prev_prompt = 0
    init_prev_model = None
    for req in reversed(prefix_requests):
        toks = req.get("tokens")
        if isinstance(toks, dict):
            p = int(toks.get("input") or 0) + int(toks.get("cacheRead") or 0) + int(toks.get("cacheWrite") or 0)
            if p > 0:
                init_prev_prompt = p
                init_prev_model = req.get("model")
                break
    last_req_task = prefix_requests[-1]["taskIndex"] if prefix_requests else -1
    if any(t.get("compaction") and t.get("taskIndex", -1) > last_req_task for t in prev_tasks[:split_ti]):
        init_prev_prompt = 0
        init_prev_model = None

    init_model = None
    init_provider = None
    for req in reversed(prefix_requests):
        if req.get("model"):
            init_model = req.get("model")
            init_provider = req.get("provider")
            break
    if not init_model:
        init_model = (prev_analysis.get("meta") or {}).get("model")
        init_provider = (prev_analysis.get("meta") or {}).get("provider")

    tail = analyze_entries(
        entries[split_msg_idx:],
        initial_prev_window_prompt=init_prev_prompt,
        seed_meta=prev_analysis.get("meta"),
        initial_model=init_model,
        initial_provider=init_provider,
        initial_prev_window_model=init_prev_model or init_model,
    )

    prefix_tasks = [dict(t) for t in prev_tasks[:split_ti]]
    prefix_rounds = list(prev_rounds[:split_ti])
    prefix_segments = [dict(s) for s in (prev_analysis.get("modelSegments") or []) if s.get("taskIndex", -1) < split_ti]
    prefix_spans = [dict(s) for s in (prev_analysis.get("toolSpans") or []) if s.get("taskIndex", -1) < split_ti]
    prefix_msg_task = list(prev_msg_task[:split_msg_idx])

    for r in tail["rounds"]:
        local_ti = r["taskIndex"]
        r["taskIndex"] += split_ti
        if r.get("title") == f"Round {local_ti + 1}":
            r["title"] = f"Round {r['taskIndex'] + 1}"
        for c in r.get("calls") or []:
            if isinstance(c.get("index"), int):
                c["index"] += split_msg_idx
        for re_entry in r.get("entries") or []:
            if isinstance(re_entry.get("index"), int):
                re_entry["index"] += split_msg_idx
    for t in tail["tasks"]:
        t["taskIndex"] += split_ti
        if isinstance(t.get("messageFrom"), int) and t["messageFrom"] >= 0:
            t["messageFrom"] += split_msg_idx
        if isinstance(t.get("messageTo"), int) and t["messageTo"] >= 0:
            t["messageTo"] += split_msg_idx
    for req in tail["requests"]:
        req["taskIndex"] += split_ti
        if isinstance(req.get("index"), int):
            req["index"] += split_msg_idx
    for seg in tail["modelSegments"]:
        seg["taskIndex"] += split_ti
    for sp in tail["toolSpans"]:
        sp["taskIndex"] += split_ti
        if isinstance(sp.get("index"), int):
            sp["index"] += split_msg_idx
    shifted_msg_task = [
        (ti + split_ti if ti >= 0 else ti) for ti in tail["messageTask"]
    ]

    all_tasks = prefix_tasks + tail["tasks"]
    all_requests = prefix_requests + tail["requests"]
    all_rounds = prefix_rounds + tail["rounds"]
    all_segments = prefix_segments + tail["modelSegments"]
    all_spans = prefix_spans + tail["toolSpans"]
    all_msg_task = prefix_msg_task + shifted_msg_task

    elapsed_ms = 0
    for t in all_tasks:
        dur = _ms_between(t["startTs"], t["endTs"]) if t.get("startTs") else 0
        elapsed_ms += dur or 0

    compaction_count = sum(1 for r in all_rounds if r.get("compaction"))
    reconnect_count = sum(1 for e in entries if e.get("type") == "event" and e.get("name") == "reconnect")
    ttfts: List[float] = []
    for e in entries:
        if e.get("type") == "assistant":
            ttft = (e.get("metrics") or {}).get("time_to_first_token")
            if isinstance(ttft, (int, float)) and ttft > 0:
                ttfts.append(float(ttft))
    prefix_reuse_steps = sum(1 for req in all_requests if req.get("prefixReuseRatio") is not None)
    prefix_reuse_hits = sum(
        1 for req in all_requests
        if isinstance(req.get("prefixReuseRatio"), (int, float)) and req["prefixReuseRatio"] >= 0.9
    )
    cache_cliff_count = sum(1 for req in all_requests if req.get("cacheCliff"))

    prefix_trend_count = sum(
        1 for e in entries[:split_msg_idx]
        if e.get("type") == "event" and e.get("name") == "token_usage"
    )
    prev_trend = prev_analysis.get("usageTrend") or []
    usage_trend = [dict(x) for x in prev_trend[:prefix_trend_count]] + list(tail.get("usageTrend") or [])

    return {
        "elapsedMs": elapsed_ms,
        "hasTimeline": bool(prev_analysis.get("hasTimeline") or tail.get("hasTimeline")),
        "requests": all_requests,
        "tasks": all_tasks,
        "modelSegments": all_segments,
        "toolSpans": all_spans,
        "otherSpans": [],
        "reconnectCount": reconnect_count,
        "compactionCount": compaction_count,
        "usageTrend": usage_trend,
        "messageTask": all_msg_task,
        "meta": tail["meta"],
        "rounds": all_rounds,
        "totals": _totals(
            all_rounds,
            all_requests,
            elapsed_ms,
            compaction_count,
            ttfts,
            prefix_reuse_steps=prefix_reuse_steps,
            prefix_reuse_hits=prefix_reuse_hits,
            cache_cliffs=cache_cliff_count,
        ),
    }


def lite_view(analysis: Dict[str, Any], *, calls: bool = True) -> Dict[str, Any]:
    """The ``lite`` form of a full analysis, as a copy; ``analysis`` is untouched.

    What ``analyze_entries(..., lite=True)`` returns, derived from a result that
    is already in hand, so a caller that keeps the full analysis (bodies and
    all) can serve both the page and its per-call lookups from one scan.
    ``calls=False`` also drops every round's call list: the numbers a footer
    needs (time, tokens, cost) are on the round itself.
    """
    out = {
        k: v for k, v in analysis.items()
        if k not in ("requests", "tasks", "modelSegments", "toolSpans", "otherSpans", "usageTrend", "messageTask")
    }
    # The caller stamps session fields onto meta; do not write through to the original.
    out["meta"] = dict(analysis["meta"])
    rounds = []
    for r in analysis["rounds"]:
        slim = {k: v for k, v in r.items() if k != "entries"}
        if calls:
            slim["calls"] = [{k: v for k, v in c.items() if k != "body"} for c in r["calls"]]
        else:
            slim.pop("calls", None)
        rounds.append(slim)
    out["rounds"] = rounds
    return out


def call_body_in(analysis: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """The body of the call at log line ``index`` in a full ``analysis``, or None."""
    for r in analysis["rounds"]:
        for c in r["calls"]:
            if c["index"] == index:
                return c["body"]
    return None


def search_calls_in(analysis: Dict[str, Any], query: str, limit: int = 500) -> List[int]:
    """Indices of calls in a full ``analysis`` whose text contains ``query`` (case-insensitive).

    Searches what the page can show for a call: its summary, tool name,
    result line and every body field (arguments, result, thinking, reply).
    """
    needle = query.strip().lower()
    if not needle:
        return []
    hits: List[int] = []
    for r in analysis["rounds"]:
        for c in r["calls"]:
            texts = [c.get("summary"), c.get("toolName"), c.get("resultSummary"), c.get("model"), c.get("provider")]
            texts.extend(v for v in c["body"].values() if isinstance(v, str))
            if any(needle in t.lower() for t in texts if t):
                hits.append(c["index"])
                if len(hits) >= limit:
                    return hits
    return hits


def call_body(entries: Iterable[Dict[str, Any]], index: int) -> Optional[Dict[str, Any]]:
    """The body of the call that starts at log line ``index``, or None."""
    return call_body_in(analyze_entries(entries), index)


def search_calls(entries: Iterable[Dict[str, Any]], query: str, limit: int = 500) -> List[int]:
    """Indices of calls whose text contains ``query`` (case-insensitive)."""
    return search_calls_in(analyze_entries(entries), query, limit)


def _snippet_around(text: str, needle: str, radius_before: int = 24, radius_after: int = 56) -> str:
    flat = " ".join(text.split())
    idx = flat.lower().find(needle)
    if idx < 0:
        return _clip(flat, 80)
    start = max(0, idx - radius_before)
    end = min(len(flat), idx + len(needle) + radius_after)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(flat) else ""
    return f"{prefix}{flat[start:end]}{suffix}"


def _format_tool_calls_text(tool_calls: Any) -> str:
    if not isinstance(tool_calls, list):
        return ""
    parts: List[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "").strip()
        args = fn.get("arguments")
        arg_str = args if isinstance(args, str) else (json.dumps(args, ensure_ascii=False) if args is not None else "")
        if name or arg_str:
            parts.append(f"{name}({arg_str})" if name else arg_str)
    return " ".join(parts)


def search_conversation(
    entries: Iterable[Dict[str, Any]],
    query: str,
    max_hits: int = 8,
    *,
    title: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Match ``query`` against title, user, assistant, thinking, and tool text in a session log."""
    needle = " ".join(query.strip().lower().split())
    if not needle:
        return []
    hits: List[Dict[str, Any]] = []
    if title:
        clean_title = " ".join(str(title).split())
        if clean_title and needle in clean_title.lower():
            hits.append({
                "turn": 1,
                "role": "user",
                "kind": "title",
                "snippet": _snippet_around(clean_title, needle),
            })
            if len(hits) >= max_hits:
                return hits

    turn = 0
    seen_turn_kind: set = set()
    for e in mark_window_replays([e for e in entries if isinstance(e, dict)]):
        if is_window_replay(e) and e.get("type") != "user":
            continue
        etype = e.get("type")
        if etype == "user":
            view = classify_user(e)
            if view.automated:
                continue
            clean = strip_image_markers(view.text).strip()
            if view.starts_turn:
                turn += 1
            if not clean:
                continue
            if needle in " ".join(clean.lower().split()) and (turn, "user") not in seen_turn_kind:
                seen_turn_kind.add((turn, "user"))
                hits.append({
                    "turn": max(1, turn),
                    "role": "user",
                    "kind": "user",
                    "snippet": _snippet_around(clean, needle),
                })
        elif etype == "assistant":
            text = str(e.get("content") or "").strip()
            if text and needle in " ".join(text.lower().split()) and (turn, "assistant") not in seen_turn_kind:
                seen_turn_kind.add((turn, "assistant"))
                hits.append({
                    "turn": max(1, turn),
                    "role": "assistant",
                    "kind": "assistant",
                    "snippet": _snippet_around(text, needle),
                })
            if len(hits) >= max_hits:
                break
            reasoning = str(e.get("reasoning_content") or e.get("thinking") or "").strip()
            if reasoning and needle in " ".join(reasoning.lower().split()) and (turn, "thinking") not in seen_turn_kind:
                seen_turn_kind.add((turn, "thinking"))
                hits.append({
                    "turn": max(1, turn),
                    "role": "assistant",
                    "kind": "thinking",
                    "snippet": _snippet_around(reasoning, needle),
                })
            if len(hits) >= max_hits:
                break
            calls_text = _format_tool_calls_text(e.get("tool_calls"))
            if calls_text and needle in " ".join(calls_text.lower().split()) and (turn, "tool") not in seen_turn_kind:
                seen_turn_kind.add((turn, "tool"))
                hits.append({
                    "turn": max(1, turn),
                    "role": "assistant",
                    "kind": "tool",
                    "snippet": _snippet_around(calls_text, needle),
                })
        elif etype in ("tool", "tool_audit"):
            tname = str(e.get("tool_name") or "").strip()
            body = str(e.get("content") or "").strip()
            blob = f"{tname}: {body}" if (tname and body) else (tname or body)
            if blob and needle in " ".join(blob.lower().split()) and (turn, "tool") not in seen_turn_kind:
                seen_turn_kind.add((turn, "tool"))
                hits.append({
                    "turn": max(1, turn),
                    "role": "assistant",
                    "kind": "tool",
                    "snippet": _snippet_around(blob, needle),
                })
        if len(hits) >= max_hits:
            break
    return hits


def _include_shadowed_question(entries: List[Dict[str, Any]], start: int) -> int:
    """Pull the unanswered question re-logged by the boundary at ``start``.

    The row immediately before an auto compact is logged again behind the
    new window's preamble. A page that starts at the boundary would leave
    that first copy on the previous page, and the chat then shows it twice.
    A reply between the question and the boundary means it was answered.
    """
    if start <= 0 or entries[start].get("type") != "compact_boundary":
        return start
    tail_user = None
    for entry in entries[start + 1:]:
        if entry.get("type") == "compact_boundary":
            break
        if entry.get("type") == "user" and classify_user(entry).starts_turn:
            tail_user = entry
            break
    if tail_user is None:
        return start
    tail_prose = classify_user(tail_user).text.strip()
    if not tail_prose:
        return start
    prev = entries[start - 1]
    if prev.get("type") != "user":
        return start
    prev_view = classify_user(prev)
    if prev_view.automated or prev_view.steer or prev_view.text.strip() != tail_prose:
        return start
    return start - 1


def with_row_views(
    entries: Iterable[Dict[str, Any]], turns_before: int = 0, *, projected: bool = False,
) -> List[Dict[str, Any]]:
    """Copies of ``entries`` whose user and tool rows carry ``row`` (``rows.row_payload``).

    A user row a person's turn starts at also gets ``row["turn"]``: its 1-based
    number from the start of the log, given ``turns_before`` turns precede
    ``entries``. Search hits and "jump to turn" use the same number.

    The Web client draws from ``row`` and never parses ``content`` itself.
    """
    out: List[Dict[str, Any]] = []
    turn = turns_before
    for e in entries:
        payload = row_payload(e) if isinstance(e, dict) else None
        if payload is None:
            out.append(e)
            continue
        if e.get("type") == "user" and classify_user(e).starts_turn:
            turn += 1
            payload["turn"] = turn
        row = {**e, "row": payload}
        if projected:
            row.pop("content", None)  # Chat already consumes row.text, images and steers.
        out.append(row)
    return out


def _turn_boundary_start(chat_entries: List[Dict[str, Any]], start: int) -> Tuple[int, int]:
    """Walk ``start`` left over leading markers belonging to the turn at ``start``.

    Returns ``(adjusted_start, absorbed_turns)`` so backward, forward, and
    windowed pages always cut on identical boundaries without duplicating or
    stranding compact boundaries, model switches, or shadowed questions.
    """
    while start > 0 and (
        chat_entries[start - 1].get("type") == "compact_boundary"
        or _is_model_switch_event(chat_entries[start - 1])
        or (
            chat_entries[start - 1].get("type") == "user"
            and classify_user(chat_entries[start - 1]).is_pure_window
        )
    ):
        start -= 1
    attached = _include_shadowed_question(chat_entries, start)
    if attached < start:
        absorbed = 1 if (
            chat_entries[attached].get("type") == "user"
            and classify_user(chat_entries[attached]).starts_turn
        ) else 0
        return attached, absorbed
    return start, 0


def chat_turn_page(
    entries: Iterable[Dict[str, Any]],
    turns: int,
    before: Optional[int] = None,
    include_turn: Optional[int] = None,
    *,
    after: Optional[int] = None,
    around_turn: Optional[int] = None,
    projected: bool = False,
    turns_offset: int = 0,
) -> Dict[str, Any]:
    """One turn-aligned page or window of conversation rows for the chat view.

    Drops ``type="event"`` trace markers (which ``eventsToChatMsgs`` ignores)
    and supports four turn-aligned modes:
    - default tail: last ``turns`` user turns;
    - ``before``: backwards page of ``turns`` user turns ending at ``before``;
    - ``after``: forwards page of ``turns`` user turns starting at ``after``;
    - ``around_turn``: bounded window of ``turns`` user turns anchored around
      1-based ``around_turn`` (one turn of leading context when available),
      so jumping to turn 1 of a huge session never ships the whole log.
    """
    chat_entries = _prepare_chat_entries(entries)
    total = len(chat_entries)
    all_turn_starts = [
        i for i in range(total)
        if chat_entries[i].get("type") == "user" and classify_user(chat_entries[i]).starts_turn
    ]

    if around_turn is not None:
        n_turns = len(all_turn_starts)
        if n_turns <= turns:
            start = 0
            end = total
            older_turns = 0
        else:
            clamped = max(1, min(around_turn, n_turns))
            win_start_idx = max(0, min(clamped - 2, n_turns - turns))
            win_end_idx = min(n_turns, win_start_idx + turns)
            if win_start_idx == 0:
                start = 0
                older_turns = 0
            else:
                start, absorbed = _turn_boundary_start(chat_entries, all_turn_starts[win_start_idx])
                older_turns = win_start_idx - absorbed
            if win_end_idx >= n_turns:
                end = total
            else:
                end, _ = _turn_boundary_start(chat_entries, all_turn_starts[win_end_idx])
                if end <= start:
                    end = all_turn_starts[win_end_idx]
    elif after is not None:
        start = min(total, max(0, after))
        older_turns = sum(1 for i in all_turn_starts if i < start)
        future_starts = [i for i in all_turn_starts if i >= start]
        if len(future_starts) <= turns:
            end = total
        else:
            end, _ = _turn_boundary_start(chat_entries, future_starts[turns])
            if end <= start:
                end = future_starts[turns]
    else:
        end = min(total, max(0, before)) if before is not None else total
        turn_starts = [i for i in all_turn_starts if i < end]
        # How many turns before `end` the page keeps: at least `turns`, and enough
        # to take in `include_turn` plus the turn before it.
        keep = turns
        if include_turn is not None and include_turn >= 1:
            keep = max(keep, len(turn_starts) - max(0, include_turn - 2))
        if len(turn_starts) <= keep:
            start = 0
            older_turns = 0
        else:
            start, absorbed = _turn_boundary_start(chat_entries, turn_starts[-keep])
            older_turns = len(turn_starts) - keep - absorbed

    return {
        "offset": start,
        "limit": end - start,
        "total": total,
        "events": with_row_views(chat_entries[start:end], older_turns + turns_offset, projected=projected),
        "has_more": start > 0,
        "next_before": start,
        "has_newer": end < total,
        "next_after": end,
        "older_turns": older_turns + turns_offset,
        "interrupted": _tail_is_interrupted(chat_entries[:end]) if end == total else False,
    }


def _tail_is_interrupted(entries: List[Dict[str, Any]]) -> bool:
    last_replayable: Optional[Dict[str, Any]] = None
    for entry in entries:
        etype = entry.get("type")
        if etype == "compact_boundary":
            last_replayable = None
            continue
        if etype in ("user", "assistant", "tool", "tool_audit"):
            last_replayable = entry
    return bool(
        last_replayable is not None
        and last_replayable.get("type") == "assistant"
        and last_replayable.get("finish_reason") == "interrupted"
    )


# ---------------------------------------------------------------------------
# Round view — what the Trace page draws per user turn.
#
# The lifecycle events are timestamps without bodies (a `thinking` row says
# only "reasoning ended here"), and the bodies live in the conversation rows
# that the same turn wrote. Pairing them is done here, once, so the SPA never
# has to guess which assistant message a marker belongs to: within a task the
# k-th `thinking` event is the k-th assistant row carrying reasoning, and the
# same for `text`. Tool calls need no counting — they carry the id.
# ---------------------------------------------------------------------------


def _round_indices(msg_task: List[int], task_count: int) -> Dict[int, List[int]]:
    """Group message indices by task, giving unassigned rows to a neighbour.

    The prelude events (`session_meta`, `tool_list_ready`, `system_prompt`) and
    anything else written before the turn's first `request_begin` scan as task
    -1, because the user row that opens the task is persisted later. They
    belong on screen to the round they configured, so they attach forward to
    the next task that does exist.
    """
    owner = list(msg_task)
    next_task = -1
    for mi in range(len(owner) - 1, -1, -1):
        if owner[mi] >= 0:
            next_task = owner[mi]
        elif next_task >= 0:
            owner[mi] = next_task
    if task_count > 0:
        last = task_count - 1
        for mi, ti in enumerate(owner):
            if ti < 0:
                owner[mi] = last
    grouped: Dict[int, List[int]] = {}
    for mi, ti in enumerate(owner):
        if ti >= 0:
            grouped.setdefault(ti, []).append(mi)
    return grouped


def _tool_call_arguments(messages: List[Dict[str, Any]]) -> Dict[str, Tuple[str, str]]:
    """Map tool_call_id → (tool name, raw argument string) over the whole file."""
    out: Dict[str, Tuple[str, str]] = {}
    for entry in messages:
        if entry.get("type") != "assistant":
            continue
        for tc in entry.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            call_id = tc.get("id") or tc.get("tool_call_id")
            if not call_id:
                continue
            out[str(call_id)] = (
                str(tc.get("tool_name") or fn.get("name") or ""),
                str(fn.get("arguments") or ""),
            )
    return out


def _pair_markers(messages: List[Dict[str, Any]], indices: List[int]) -> Dict[int, int]:
    """Resolve `thinking` / `text` event rows to the assistant row they describe."""
    paired: Dict[int, int] = {}
    for name, field in (("thinking", "reasoning_content"), ("text", "content")):
        events = [
            mi for mi in indices
            if messages[mi].get("type") == "event" and messages[mi].get("name") == name
        ]
        bodies = [
            mi for mi in indices
            if messages[mi].get("type") == "assistant"
            and isinstance(messages[mi].get(field), str)
            and messages[mi][field].strip()
        ]
        for ev_mi, body_mi in zip(events, bodies):
            paired[ev_mi] = body_mi
    return paired


def _system_prompt_tokens(entry: Dict[str, Any], model_id: Optional[str] = None) -> int:
    """Token count for a ``system_prompt`` event.

    New logs store ``tokens`` at write time. Older logs only have the string
    (and a ``chars`` field we no longer display); recount from content.
    """
    tokens = entry.get("tokens")
    if isinstance(tokens, int) and tokens >= 0:
        return tokens
    content = entry.get("content") or ""
    if not isinstance(content, str) or not content:
        return 0
    return count_text_tokens(content, model_id or "gpt-4o")


# Subagent steps carried in a ``task`` row; a 50-turn run lists 50 tools.
TASK_STEP_CAP = 60
TASK_RESULT_CAP = 20000
_SUBAGENT_LINKS = {
    "agent_id": "agentId",
    "run_id": "runId",
    "parent_run_id": "parentRunId",
    "child_run_id": "childRunId",
    "continued_from": "continuedFrom",
    "continued_by_run_id": "continuedByRunId",
    "active_run_id": "activeRunId",
    "message_id": "messageId",
    "message_ids": "messageIds",
}


def _tool_call_summary(tool_name: str, raw_args: str) -> str:
    """Readable one-line summary for a trace tool_call row.

    ``execute`` / shell calls prefer their human-readable ``description`` over
    raw JSON brackets (falling back to ``command``), matching the chat view.
    Full JSON arguments stay intact in ``row["detail"]``.
    """
    if tool_name in ("execute", "bash", "shell") and raw_args:
        try:
            parsed = json.loads(raw_args)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            desc = str(parsed.get("description") or "").strip()
            if desc:
                return f"{tool_name} {_clip(desc, SUMMARY_CHAR_CAP)}"
    return f"{tool_name} {_clip(raw_args, SUMMARY_CHAR_CAP)}".strip()


def _task_call_fields(raw_args: Any) -> Optional[Dict[str, Any]]:
    """``task`` arguments the Trace page shows as a header, not as JSON."""
    from agentica.tools.builtin_task_tool import DEFAULT_TASK_ROLE

    try:
        args = fast_json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except (ValueError, TypeError):
        return None
    if not isinstance(args, dict):
        return None
    out = {
        "description": str(args.get("description") or ""),
        "subagentType": str(args.get("subagent_type") or DEFAULT_TASK_ROLE),
    }
    for src, dst in (
        ("prompt", "prompt"),
        ("timeout", "timeout"),
        ("max_turns", "maxTurns"),
        ("background", "background"),
        ("model_tier", "modelTier"),
        ("model", "model"),
    ):
        if args.get(src) not in (None, ""):
            out[dst] = args[src]
    return out


def _task_result_fields(content: Any) -> Optional[Dict[str, Any]]:
    """A task result or background receipt, flattened for display.

    Parsed here rather than in the page: ``detail`` is capped at
    DETAIL_CHAR_CAP, and a long subagent report would cut the JSON in half.
    """
    try:
        data = fast_json.loads(content) if isinstance(content, str) else content
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if "success" not in data and not (
        data.get("agent_id") and data.get("run_id") and (data.get("status") or data.get("delivery"))
    ):
        return None
    steps = []
    for step in data.get("tool_calls_summary") or []:
        if isinstance(step, dict):
            steps.append({"name": str(step.get("name") or ""), "info": _clip(step.get("info") or "", 200)})
    status = data.get("status") or ""
    if not status and not data.get("delivery"):
        status = "completed" if data.get("success") else "error"
    out: Dict[str, Any] = {
        "success": bool(data.get("success", data.get("delivery") or status == "completed")),
        "status": str(status),
        "subagentType": str(data.get("subagent_type") or ""),
        "subagentName": str(data.get("subagent_name") or data.get("subagent_type") or ""),
        "toolCount": int(data.get("tool_count") or len(steps)),
        "steps": steps[:TASK_STEP_CAP],
        "stepsTruncated": max(0, len(steps) - TASK_STEP_CAP),
        "result": _detail(str(data.get("result") or ""))[:TASK_RESULT_CAP],
        "error": str(data.get("error") or ""),
    }
    elapsed = data.get("execution_time")
    if elapsed is None:
        elapsed = data.get("elapsed_seconds")
    if isinstance(elapsed, (int, float)):
        out["executionMs"] = int(round(elapsed * 1000))
    for src, dst in (
        *_SUBAGENT_LINKS.items(),
        ("child_session_id", "childSessionId"),
        ("transcript_path", "transcriptPath"),
        ("model", "model"),
        ("model_tier", "modelTier"),
        ("profile", "profile"),
        ("timeout", "timeout"),
        ("max_turns", "maxTurns"),
        ("unavailable_tools", "unavailableTools"),
        ("background", "background"),
        ("auto_notify", "autoNotify"),
        ("delivery", "delivery"),
        ("partial", "partial"),
        ("wait_timed_out", "waitTimedOut"),
        ("pending_input_count", "pendingInputCount"),
    ):
        if data.get(src) not in (None, ""):
            out[dst] = data[src]
    if isinstance(data.get("token_usage"), dict):
        from agentica.model.cost import CostTracker

        tu = data["token_usage"]
        raw_models = tu.get("models")
        items = raw_models if isinstance(raw_models, list) and raw_models else [tu]
        parsed_models: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_m = str(item.get("model") or tu.get("model") or data.get("model") or "").strip()
            norm_m = CostTracker._normalise(raw_m) if raw_m else "subagent"
            parsed_models.append({
                "model": norm_m,
                "apiCalls": int(item.get("api_calls") or 0),
                "inputTokens": int(item.get("input_tokens") or 0),
                "freshInputTokens": int(item.get("fresh_input_tokens") or 0),
                "cacheReadTokens": int(item.get("cache_read_tokens") or 0),
                "cacheWriteTokens": int(item.get("cache_write_tokens") or 0),
                "outputTokens": int(item.get("output_tokens") or 0),
                "cacheHitPercent": item.get("cache_hit_percent"),
                "costUsd": float(item.get("cost_usd") or 0.0),
            })
        if parsed_models:
            out["tokenUsage"] = parsed_models
            out["totalTokens"] = sum(m["inputTokens"] + m["outputTokens"] for m in parsed_models)
    return out


def _resolve_legacy_task_model(
    subagent_type: str,
    explicit_tier: str,
    meta: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    """Resolve ``(model_label, model_tier)`` for a ``task`` row when older logs did not record ``model``."""
    from agentica.subagents import get_subagent_config

    cfg = get_subagent_config(subagent_type)
    tier = (
        explicit_tier
        if explicit_tier in ("auxiliary", "main")
        else (cfg.model_tier if cfg is not None else "auxiliary")
    )
    meta_dict = meta or {}
    main_model = str(meta_dict.get("model") or "").strip()
    main_provider = str(meta_dict.get("provider") or "").strip().lower()
    if not main_model:
        return "", tier
    main_label = f"{main_provider}/{main_model}" if main_provider and "/" not in main_model else main_model
    if tier == "main":
        return main_label, "main"
    try:
        from agentica.config.profiles import get_profiles

        for prof in get_profiles().values():
            if not isinstance(prof, dict) or prof.get("model_name") != main_model:
                continue
            aux = prof.get("auxiliary_model")
            if isinstance(aux, dict) and aux.get("model_name"):
                aux_name = str(aux["model_name"]).strip()
                aux_prov = str(aux.get("model_provider") or prof.get("model_provider") or "").strip().lower()
                return (f"{aux_prov}/{aux_name}" if aux_prov and "/" not in aux_name else aux_name), "auxiliary"
    except Exception:
        pass
    return main_label, tier


def _entry_row(
    messages: List[Dict[str, Any]],
    mi: int,
    paired: Dict[int, int],
    consumed: set,
    args_by_id: Dict[str, Tuple[str, str]],
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    entry = messages[mi]
    entry_type = entry.get("type", "")
    ts = entry.get("timestamp") or ""
    row: Dict[str, Any] = {"index": mi, "ts": ts, "summary": "", "detail": ""}

    if entry_type == "event":
        name = entry.get("name") or "event"
        row["kind"] = name
        if name == "session_meta":
            row["summary"] = " · ".join(
                str(x) for x in (entry.get("model"), entry.get("provider")) if x
            )
            row["detail"] = _pretty_json({
                k: entry.get(k) for k in ("model", "provider", "context_window", "tool_count")
            })
        elif name == "tool_list_ready":
            tools = entry.get("tools") if isinstance(entry.get("tools"), list) else []
            row["summary"] = f"{entry.get('count') or len(tools)} tools"
            row["detail"] = "\n".join(str(t) for t in tools)
        elif name == "system_prompt":
            content = entry.get("content") or ""
            row["summary"] = f"{_system_prompt_tokens(entry)} tokens"
            row["detail"] = _detail(content)
        elif name == "model_switch":
            sw_from = _switch_endpoint(entry.get("from"))
            sw_to = _switch_endpoint(entry.get("to"))
            left = "/".join(x for x in (sw_from["provider"], sw_from["model"]) if x) or sw_from["profile"]
            right = "/".join(x for x in (sw_to["provider"], sw_to["model"]) if x) or sw_to["profile"]
            if sw_to["effort"] and sw_to["effort"] != sw_from["effort"]:
                right = f"{right} ({sw_to['effort']})" if right else sw_to["effort"]
            row["summary"] = f"{left} → {right}" if (left or right) else ""
            row["detail"] = _pretty_json({"from": entry.get("from"), "to": entry.get("to")})
        elif name == "request_end":
            row["summary"] = f"status={entry.get('status') or 'unknown'}"
        elif name == "token_usage":
            request = entry.get("request") if isinstance(entry.get("request"), dict) else {}
            row["summary"] = " ".join(f"{k}={v}" for k, v in request.items())
            row["detail"] = _pretty_json(request)
        elif isinstance(name, str) and name.startswith("subagent."):
            links = {dst: entry[src] for src, dst in _SUBAGENT_LINKS.items() if entry.get(src)}
            row.update(links)
            row["summary"] = " · ".join(str(v) for v in (
                name, entry.get("agent_id"), entry.get("run_id"), entry.get("status"),
            ) if v)
            row["detail"] = _pretty_json(links)
        elif name == "approval_decision":
            decision = entry.get("decision") or ""
            tool = entry.get("tool") or ""
            row["toolCallId"] = str(entry.get("tool_call_id") or "")
            wait_s = entry.get("wait_s")
            grant = entry.get("grant") if isinstance(entry.get("grant"), dict) else None
            parts = [str(decision), str(tool)]
            if isinstance(wait_s, (int, float)):
                parts.append(f"{wait_s:.2f}s")
            if grant and grant.get("scope") == "similar":
                label = (
                    grant.get("command_class")
                    or grant.get("tool")
                    or (grant.get("paths") or [None])[0]
                )
                if label:
                    parts.append(f"similar={label}")
            row["summary"] = " ".join(p for p in parts if p).strip()
            detail = {
                k: entry[k]
                for k in (
                    "tool", "tool_call_id", "decision", "wait_s", "mode",
                    "question", "preview", "options", "similar_label",
                    "arguments", "grant",
                )
                if k in entry and entry[k] is not None
            }
            row["detail"] = _pretty_json(detail) if detail else ""
        elif name == "tool_call":
            call_id = str(entry.get("tool_call_id") or "")
            tool_name, raw_args = args_by_id.get(call_id, ("", ""))
            row["toolName"] = entry.get("tool_name") or tool_name
            row["toolCallId"] = call_id
            if isinstance(entry.get("model"), str) and entry["model"].strip():
                row["toolModel"] = entry["model"].strip()
            row["summary"] = _tool_call_summary(row["toolName"], raw_args)
            row["detail"] = _detail(_pretty_json(raw_args)) if raw_args else ""
            if row["toolName"] == "task":
                task = _task_call_fields(raw_args)
                if task is not None:
                    fallback_model, fallback_tier = _resolve_legacy_task_model(
                        task["subagentType"],
                        str(task.get("modelTier") or "").strip().lower(),
                        meta,
                    )
                    resolved_model = row.get("toolModel") or str(task.get("model") or "") or fallback_model
                    if resolved_model:
                        row["toolModel"] = resolved_model
                    if fallback_tier:
                        row["toolModelTier"] = fallback_tier
                    row["task"] = task
                    if task["description"]:
                        row["summary"] = f"task {_clip(task['description'], SUMMARY_CHAR_CAP)}"
        elif name in ("thinking", "text"):
            body_mi = paired.get(mi)
            if body_mi is not None:
                field = "reasoning_content" if name == "thinking" else "content"
                body = messages[body_mi].get(field) or ""
                row["summary"] = _clip(body, SUMMARY_CHAR_CAP)
                row["detail"] = _detail(body)
        return row

    if entry_type == "user":
        view = classify_user(entry)
        content = view.text
        if view.steer:
            row["steer"] = True
        if entry.get("source"):
            row["source"] = entry["source"]
        if entry.get("message_id"):
            row["messageId"] = entry["message_id"]
        if view.automated:
            # Reports may open a round or steer it. Neither is user input.
            row["kind"] = "automated"
        elif view.is_pure_window:
            row["kind"] = "compact_boundary"
            content = entry.get("content") or ""
        else:
            row["kind"] = "steering" if view.steer else "user"
        row["summary"] = _clip(content, SUMMARY_CHAR_CAP)
        row["detail"] = _detail(content)
        return row

    if entry_type == "assistant":
        if mi in consumed:
            return None
        # No `text` / `thinking` marker claimed this row: either a session
        # recorded before the events existed, or a turn whose events were lost.
        # Showing the message itself is the only honest option.
        content = entry.get("content") or ""
        reasoning = entry.get("reasoning_content") or ""
        row["kind"] = "assistant"
        if isinstance(entry.get("model"), str) and entry["model"].strip():
            row["model"] = entry["model"].strip()
        row["summary"] = _clip(content or reasoning, SUMMARY_CHAR_CAP)
        row["detail"] = _detail(f"{reasoning}\n\n---\n\n{content}" if reasoning and content else (content or reasoning))
        return row

    if entry_type in ("tool", "tool_audit"):
        content = entry.get("content") or ""
        row["kind"] = "tool_result"
        row["toolName"] = entry.get("tool_name") or ""
        row["toolCallId"] = entry.get("tool_call_id") or ""
        row["isError"] = tool_error_of(entry)
        row["summary"] = _clip(content, SUMMARY_CHAR_CAP)
        row["detail"] = _detail(content)
        if row["toolName"] in ("task", "get_task_result", "send_input", "stop_task"):
            task = _task_result_fields(content)
            if task is not None:
                if not task.get("agentId"):
                    fallback_model, fallback_tier = _resolve_legacy_task_model(
                        task["subagentType"],
                        str(task.get("modelTier") or "").strip().lower(),
                        meta,
                    )
                    if not task.get("model") and fallback_model:
                        task["model"] = fallback_model
                    if not task.get("modelTier") and fallback_tier:
                        task["modelTier"] = fallback_tier
                if task.get("model"):
                    row["toolModel"] = task["model"]
                if task.get("profile"):
                    row["toolModelTier"] = "profile"
                elif task.get("modelTier"):
                    row["toolModelTier"] = task["modelTier"]
                row["task"] = task
                head = task["subagentName"] or task.get("agentId") or "task"
                body = task["error"] if not task["success"] and task["error"] else task["result"]
                state = task.get("delivery") or task["status"]
                row["summary"] = _clip(" · ".join(filter(None, (head, state, body))), SUMMARY_CHAR_CAP)
        metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
        seconds = metrics.get("time")
        if isinstance(seconds, (int, float)):
            row["durationMs"] = int(round(seconds * 1000))
        return row

    if entry_type == "compact_boundary":
        summary = entry.get("summary") or ""
        row["kind"] = "compact_boundary"
        row["summary"] = _clip(summary, SUMMARY_CHAR_CAP)
        row["detail"] = _detail(summary)
        return row

    if entry_type == "goal":
        row["kind"] = "goal"
        row["detail"] = _pretty_json(entry.get("goal"))
        row["summary"] = _clip(row["detail"], SUMMARY_CHAR_CAP)
        return row

    return None


def _phase_breakdown(
    task: Dict[str, Any],
    model_segments: List[Dict[str, Any]],
    tool_spans: List[Dict[str, Any]],
    duration_ms: int,
) -> Dict[str, int]:
    """Split a round's wall clock into the phases the timeline bar stacks.

    `other` is the remainder — queueing, compression, the runner's own work —
    and is a residual rather than a measurement, so it is clamped at zero: a
    streamed reply and a parallel tool batch genuinely overlap, and the bar
    must not go negative when they do.
    """
    kind_to_phase = {"thinking": "thinking", "text": "text", "tool_call": "toolArgs"}
    phases = {"thinking": 0, "text": 0, "toolArgs": 0, "toolWait": 0, "toolExec": 0, "other": 0}
    ti = task["taskIndex"]
    for seg in model_segments:
        if seg["taskIndex"] != ti:
            continue
        phase = kind_to_phase.get(seg["kind"])
        if phase is None:
            continue
        phases[phase] += _ms_between(seg["startTs"], seg["endTs"]) or 0
    for span in tool_spans:
        if span["taskIndex"] != ti:
            continue
        approval_ts = span.get("approvalTs")
        if approval_ts:
            phases["toolWait"] += _ms_between(span["callTs"], approval_ts) or 0
        output_ts = span.get("outputTs")
        if output_ts:
            phases["toolExec"] += _ms_between(approval_ts or span["callTs"], output_ts) or 0
    phases["other"] = max(0, duration_ms - sum(phases.values()))
    return phases


def _merge_subagent_buckets(items: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge per-model subagent usage dicts using CostTracker's normalised model ids."""
    from agentica.model.cost import CostTracker

    by_model: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for tu in items:
        if not isinstance(tu, dict):
            continue
        raw_m = str(tu.get("model") or "").strip()
        model = CostTracker._normalise(raw_m) if raw_m else "subagent"
        bucket = by_model.get(model)
        if bucket is None:
            bucket = {
                "model": model,
                "apiCalls": 0,
                "inputTokens": 0,
                "freshInputTokens": 0,
                "cacheReadTokens": 0,
                "cacheWriteTokens": 0,
                "outputTokens": 0,
                "costUsd": 0.0,
            }
            by_model[model] = bucket
            order.append(model)
        bucket["apiCalls"] += int(tu.get("apiCalls") or 0)
        bucket["inputTokens"] += int(tu.get("inputTokens") or 0)
        bucket["freshInputTokens"] += int(tu.get("freshInputTokens") or 0)
        bucket["cacheReadTokens"] += int(tu.get("cacheReadTokens") or 0)
        bucket["cacheWriteTokens"] += int(tu.get("cacheWriteTokens") or 0)
        bucket["outputTokens"] += int(tu.get("outputTokens") or 0)
        bucket["costUsd"] += float(tu.get("costUsd") or 0.0)

    return [
        {
            **by_model[m],
            "cacheHitPercent": cache_hit_percent(by_model[m]["inputTokens"], by_model[m]["cacheReadTokens"]),
            "costUsd": round(by_model[m]["costUsd"], 6),
        }
        for m in order
    ]


def _aggregate_subagent_usage(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate per-model subagent usage from ``task`` tool_result rows in one round."""
    items: List[Dict[str, Any]] = []
    for e in entries:
        # Polling an existing result is not another execution.
        if e.get("kind") != "tool_result" or e.get("toolName") != "task":
            continue
        task = e.get("task")
        if not isinstance(task, dict):
            continue
        tu = task.get("tokenUsage")
        if isinstance(tu, list):
            items.extend(tu)
        elif isinstance(tu, dict):
            items.append(tu)
    return _merge_subagent_buckets(items)


def _build_rounds(
    messages: List[Dict[str, Any]],
    msg_task: List[int],
    tasks: List[Dict[str, Any]],
    model_segments: List[Dict[str, Any]],
    tool_spans: List[Dict[str, Any]],
    requests: List[Dict[str, Any]],
    meta: Dict[str, Any],
) -> List[Dict[str, Any]]:
    grouped = _round_indices(msg_task, len(tasks))
    args_by_id = _tool_call_arguments(messages)
    model_id = meta.get("model")
    rounds: List[Dict[str, Any]] = []

    for task in tasks:
        ti = task["taskIndex"]
        indices = grouped.get(ti, [])
        paired = _pair_markers(messages, indices)
        consumed = set(paired.values())
        entries: List[Dict[str, Any]] = []
        task_calls = {}
        for mi in indices:
            row = _entry_row(messages, mi, paired, consumed, args_by_id, meta)
            if row is None:
                continue
            entries.append(row)
            if row.get("toolName") != "task" or not row.get("task") or not row.get("toolCallId"):
                continue
            call_id = row["toolCallId"]
            if row["kind"] == "tool_call":
                task_calls[call_id] = row
            elif row["kind"] == "tool_result" and call_id in task_calls:
                # Receipts preserve the actual role when an older call omitted it.
                call = task_calls.pop(call_id)
                role = row["task"]["subagentType"]
                if role and role != call["task"]["subagentType"]:
                    call["task"]["subagentType"] = role
                    for key in ("toolModel", "toolModelTier"):
                        if key in row:
                            call[key] = row[key]

        duration_ms = (_ms_between(task["startTs"], task["endTs"]) or 0) if task["startTs"] else 0
        task_requests = [r for r in requests if r["taskIndex"] == ti]
        tool_results = [
            messages[mi] for mi in indices if messages[mi].get("type") == "tool"
        ]
        tool_errors = sum(1 for r in tool_results if tool_error_of(r))
        tokens = task["tokens"]
        title = next((e["summary"] for e in entries if e["kind"] == "user"), "")
        automated = not title and any(e["kind"] == "automated" for e in entries)
        if automated:
            title = next(e["summary"] for e in entries if e["kind"] == "automated")
        if not title:
            title = "Context compaction" if task.get("compaction") else f"Round {ti + 1}"

        llm_ms = task["llmMs"]
        spans_by_id = {s["toolCallId"]: s for s in tool_spans if s["taskIndex"] == ti}
        round_models: List[str] = []
        round_providers: Dict[str, str] = {}
        if not task.get("compaction"):
            for req in task_requests:
                rm = req.get("model")
                if isinstance(rm, str) and rm:
                    if rm not in round_models:
                        round_models.append(rm)
                    rp = req.get("provider")
                    if isinstance(rp, str) and rp and rm not in round_providers:
                        round_providers[rm] = rp
            for mi in indices:
                msg = messages[mi]
                if msg.get("type") == "assistant" and isinstance(msg.get("model"), str) and msg["model"].strip():
                    rm = msg["model"].strip()
                    if rm not in round_models:
                        round_models.append(rm)
            if not round_models:
                fallback_m = task.get("model") or model_id
                if isinstance(fallback_m, str) and fallback_m:
                    round_models.append(fallback_m)
                    fallback_p = task.get("provider") or meta.get("provider")
                    if isinstance(fallback_p, str) and fallback_p:
                        round_providers[fallback_m] = fallback_p
        round_model = round_models[-1] if round_models else None
        round_provider = round_providers.get(round_model) if round_model else None
        # The reply bubble the chat draws for this round ends at its last
        # assistant / tool row and carries that row's uuid: the footer is
        # matched by it, not by counting bubbles.
        reply_uuid = next(
            (
                str(messages[mi]["uuid"]) for mi in reversed(indices)
                if messages[mi].get("type") in ("assistant", "tool", "tool_audit") and messages[mi].get("uuid")
            ),
            "",
        )
        round_row: Dict[str, Any] = {
            "taskIndex": ti,
            "replyUuid": reply_uuid,
            "title": title,
            "automated": automated,
            "compaction": bool(task.get("compaction")),
            "startTs": task["startTs"],
            "endTs": task["endTs"],
            "durationMs": duration_ms,
            "llmMs": llm_ms,
            "requests": len(task_requests),
            "waitMs": sum(r.get("approvalWaitMs") or 0 for r in task_requests),
            "toolCalls": sum(1 for s in tool_spans if s["taskIndex"] == ti),
            "toolResults": len(tool_results),
            "toolErrors": tool_errors,
            "tokens": _token_view(tokens),
            "costUsd": _cost(round_model or model_id, tokens),
            "tps": (tokens["output"] / (llm_ms / 1000)) if llm_ms > 0 else 0.0,
            "phases": _phase_breakdown(task, model_segments, tool_spans, duration_ms),
            "calls": _round_calls(
                entries,
                task_requests,
                spans_by_id,
                fallback_model=round_model,
                fallback_provider=round_provider,
            ),
            "entries": entries,
        }
        if round_model:
            round_row["model"] = round_model
            if round_provider:
                round_row["provider"] = round_provider
            if len(round_models) > 1:
                round_row["models"] = round_models
        sub_usage = _aggregate_subagent_usage(entries)
        if sub_usage:
            round_row["subagentUsage"] = sub_usage
        cliff_reqs = [req for req in task_requests if req.get("cacheCliff")]
        if cliff_reqs:
            last_cliff = cliff_reqs[-1]
            round_row["cacheCliff"] = True
            if last_cliff.get("prefixReuseRatio") is not None:
                round_row["prefixReuseRatio"] = last_cliff.get("prefixReuseRatio")
            if isinstance(last_cliff.get("prefixIntact"), bool):
                round_row["prefixIntact"] = last_cliff.get("prefixIntact")
            if isinstance(last_cliff.get("prefixDivergedAt"), int):
                round_row["prefixDivergedAt"] = last_cliff.get("prefixDivergedAt")
        rounds.append(round_row)
    return rounds


# Rows the call list never shows: the prelude is in ``meta``, and the request
# markers are folded into the model call they open and close.
_FOLDED_KINDS = {"session_meta", "tool_list_ready", "request_begin", "request_end", "token_usage"}


def _round_calls(
    entries: List[Dict[str, Any]],
    requests: List[Dict[str, Any]],
    spans_by_id: Dict[str, Dict[str, Any]],
    *,
    fallback_model: Optional[str] = None,
    fallback_provider: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """A round as the Trace page lists it: prompts, model calls, tool calls.

    A model call is one request: its thinking and reply bodies, tokens and
    duration. A tool call is the call and its result paired by id, with the
    approval wait split from the run. Bodies sit under ``body`` so the lite
    payload can drop them in one place.
    """
    by_begin = {r["index"]: r for r in requests if "index" in r}
    calls: List[Dict[str, Any]] = []
    tools: Dict[str, Dict[str, Any]] = {}
    tc_refs: Dict[str, Dict[str, Any]] = {}
    model: Optional[Dict[str, Any]] = None

    for e in entries:
        kind = e["kind"]
        if kind == "request_begin":
            req = by_begin.get(e["index"], {})
            req_model = req.get("model") or fallback_model
            req_provider = req.get("provider") or (fallback_provider if req_model == fallback_model else None)
            model = {
                "kind": "model",
                "index": e["index"],
                "ts": e["ts"],
                "startTs": req.get("beginTs") or e["ts"],
                "endTs": req.get("endTs") or "",
                "summary": "",
                "durationMs": req.get("durationMs"),
                "waitMs": req.get("approvalWaitMs") or 0,
                "status": req.get("status") or "",
                "tokens": _token_view(req["tokens"]) if req.get("tokens") else None,
                "toolCalls": 0,
                **({"model": req_model} if req_model else {}),
                **({"provider": req_provider} if req_provider else {}),
                "body": {"thinking": "", "text": "", "toolCalls": []},
            }
            calls.append(model)
            continue
        if kind in _FOLDED_KINDS:
            continue
        if kind in ("thinking", "text") and model is not None:
            body = model["body"]
            body[kind] = f"{body[kind]}\n\n{e['detail']}" if body[kind] else e["detail"]
            if kind == "text" or not model["summary"]:
                model["summary"] = e["summary"]
            continue
        if kind == "tool_call":
            call_id = e.get("toolCallId") or ""
            span = spans_by_id.get(call_id, {})
            row = {
                "kind": "tool",
                "index": e["index"],
                "ts": e["ts"],
                "startTs": e["ts"],
                "endTs": span.get("outputTs") or "",
                "toolName": e.get("toolName") or "",
                "toolCallId": call_id,
                "summary": e["summary"],
                "isError": False,
                "durationMs": None,
                "waitMs": (_ms_between(span["callTs"], span["approvalTs"]) or 0) if span.get("approvalTs") else 0,
                "decision": span.get("decision") or "",
                "body": {"args": e["detail"], "result": "", "approval": ""},
            }
            if e.get("task"):
                row["body"]["taskCall"] = e["task"]
            if e.get("toolModel"):
                row["toolModel"] = e["toolModel"]
            if e.get("toolModelTier"):
                row["toolModelTier"] = e["toolModelTier"]
            if model is not None:
                model["toolCalls"] += 1
                tc_ref = {
                    "index": e["index"],
                    "toolCallId": call_id,
                    "toolName": e.get("toolName") or "",
                    "summary": e["summary"],
                    "args": e["detail"],
                    "resultSummary": "",
                    "isError": False,
                    "durationMs": None,
                }
                if row.get("toolModel"):
                    tc_ref["toolModel"] = row["toolModel"]
                if row.get("toolModelTier"):
                    tc_ref["toolModelTier"] = row["toolModelTier"]
                model["body"]["toolCalls"].append(tc_ref)
                if call_id:
                    tc_refs[call_id] = tc_ref
            tools[call_id] = row
            calls.append(row)
            continue
        if kind == "approval_decision":
            row = tools.get(e.get("toolCallId") or "")
            if row is not None:
                row["body"]["approval"] = e["detail"]
            continue
        if kind == "tool_result":
            call_id = e.get("toolCallId") or ""
            row = tools.get(call_id)
            if row is None:
                # Logs older than the tool_call event: the result is all there is.
                row = {
                    "kind": "tool", "index": e["index"], "ts": e["ts"], "startTs": "", "endTs": "",
                    "toolName": e.get("toolName") or "", "toolCallId": call_id, "summary": "",
                    "isError": False, "durationMs": None, "waitMs": 0, "decision": "",
                    "body": {"args": "", "result": "", "approval": ""},
                }
                tools[call_id] = row
                calls.append(row)
            row["isError"] = bool(e.get("isError"))
            row["resultSummary"] = e["summary"]
            row["body"]["result"] = e["detail"]
            if e.get("task"):
                row["body"]["taskResult"] = e["task"]
                for key in _SUBAGENT_LINKS.values():
                    if key in e["task"]:
                        row[key] = e["task"][key]
            if e.get("toolModel"):
                row["toolModel"] = e["toolModel"]
            if e.get("toolModelTier"):
                row["toolModelTier"] = e["toolModelTier"]
            if e.get("durationMs") is not None:
                row["durationMs"] = e["durationMs"]
            elif row["startTs"] and row["endTs"]:
                row["durationMs"] = _ms_between(row["startTs"], row["endTs"])
            tc_ref = tc_refs.get(call_id)
            if tc_ref is not None:
                tc_ref["resultSummary"] = e["summary"]
                tc_ref["isError"] = bool(e.get("isError"))
                tc_ref["durationMs"] = row["durationMs"]
                if row.get("toolModel"):
                    tc_ref["toolModel"] = row["toolModel"]
                if row.get("toolModelTier"):
                    tc_ref["toolModelTier"] = row["toolModelTier"]
            continue
        # user / steering / system_prompt / assistant (pre-event logs) /
        # compact_boundary / goal: a row of their own, body as is.
        if kind == "assistant" and not e["detail"].strip():
            # Carried only tool calls, which are rows already.
            continue
        row_entry: Dict[str, Any] = {
            "kind": kind,
            "index": e["index"],
            "ts": e["ts"],
            "summary": e["summary"],
            **{key: e[key] for key in ("steer", "source", *_SUBAGENT_LINKS.values()) if key in e},
            "body": {"text": e["detail"]},
        }
        if kind == "assistant":
            asst_m = e.get("model") or fallback_model
            if asst_m:
                row_entry["model"] = asst_m
                if asst_m == fallback_model and fallback_provider:
                    row_entry["provider"] = fallback_provider
        calls.append(row_entry)
    return calls


def _cost(model_id: Optional[str], tokens: Dict[str, int]) -> Optional[float]:
    """USD estimate from the shared pricing table, or None without a model id."""
    if not model_id:
        return None
    tracker = CostTracker()
    return tracker.record(
        model_id=model_id,
        input_tokens=tokens.get("input", 0),
        output_tokens=tokens.get("output", 0),
        cache_read_tokens=tokens.get("cacheRead", 0),
        cache_write_tokens=tokens.get("cacheWrite", 0),
    )


def _totals(
    rounds: List[Dict[str, Any]],
    requests: List[Dict[str, Any]],
    elapsed_ms: int,
    compaction_count: int,
    ttfts: List[float],
    *,
    prefix_reuse_steps: int = 0,
    prefix_reuse_hits: int = 0,
    cache_cliffs: int = 0,
) -> Dict[str, Any]:
    tokens = _empty_tokens()
    for r in rounds:
        for key in tokens:
            tokens[key] += r["tokens"].get(key, 0)
    llm_ms = sum(r["llmMs"] for r in rounds)
    # Each call's own run time; parallel calls each count, as in the CLI.
    tool_ms = sum(
        c.get("durationMs") or 0 for r in rounds for c in r["calls"] if c["kind"] == "tool"
    )
    costs = [r["costUsd"] for r in rounds if r["costUsd"] is not None]
    tool_results = sum(r["toolResults"] for r in rounds)
    tool_errors = sum(r["toolErrors"] for r in rounds)
    out: Dict[str, Any] = {
        "rounds": sum(1 for r in rounds if not r["compaction"]),
        "requests": len(requests),
        "toolCalls": sum(r["toolCalls"] for r in rounds),
        "toolOk": tool_results - tool_errors,
        "toolErrors": tool_errors,
        "compactions": compaction_count,
        "cacheCliffs": cache_cliffs,
        "prefixReuseSteps": prefix_reuse_steps,
        "prefixReuseHits": prefix_reuse_hits,
        "tokens": _token_view(tokens),
        "elapsedMs": elapsed_ms,
        "llmMs": llm_ms,
        "toolMs": tool_ms,
        "ttftMs": int(round(sum(ttfts) / len(ttfts) * 1000)) if ttfts else None,
        "waitMs": sum(r["waitMs"] for r in rounds),
        "costUsd": sum(costs) if costs else None,
        "tps": (tokens["output"] / (llm_ms / 1000)) if llm_ms > 0 else 0.0,
    }
    merged_sub = _merge_subagent_buckets(
        row for r in rounds for row in (r.get("subagentUsage") or [])
    )
    if merged_sub:
        out["subagentUsage"] = merged_sub
        out["subagentCostUsd"] = round(sum(r["costUsd"] for r in merged_sub), 6)
    return out


def last_completed_round(entries: Iterable[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The latest non-compaction round — same numbers the Trace page draws.

    Chat footer used to invent its own clock (gateway wall time around
    ``chat_stream``), so tok/s and duration disagreed with View trace.
    """
    rounds = [
        r for r in analyze_entries(entries).get("rounds") or []
        if not r.get("compaction") and not r.get("inFlight")
    ]
    return rounds[-1] if rounds else None


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000_000:
        v = n / 1_000_000_000
        return f"{int(v)}B" if v == int(v) else f"{v:.1f}B"
    if n >= 1_000_000:
        v = n / 1_000_000
        return f"{int(v)}M" if v == int(v) else f"{v:.1f}M"
    if n >= 1_000:
        v = n / 1_000
        return f"{int(v)}K" if v == int(v) else f"{v:.1f}K"
    return str(int(n))


def _fmt_ms(ms: int) -> str:
    from agentica.utils.timer import format_long_duration

    if ms < 1000:
        return f"{ms}ms"
    seconds = ms / 1000
    if seconds < 60:
        return f"{seconds:.1f}s"
    total = int(seconds)
    if total >= 86_400:
        return format_long_duration(total)
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        text = f"{hours}h"
        if minutes:
            text += f"{minutes}m"
        if secs:
            text += f"{secs}s"
        return text
    return f"{minutes}m{secs}s" if secs else f"{minutes}m"


def _fmt_cost(value: Optional[float]) -> str:
    if value is None:
        return "—"
    if 0 < value < 0.00005:
        return "<$0.0001"
    if value < 0.00995:
        return f"${value:.4f}"
    return f"${value:.2f}"


def format_trace_text(analysis: Dict[str, Any], *, round_n: Optional[int] = None) -> str:
    """Plain-text Trace report shared by CLI ``/trace`` and SDK ``format_trace``.

    ``round_n`` is 1-based into ``analysis["rounds"]``. ``None`` prints the
    session overview (Web Trace header + round list).
    """
    lines: List[str] = []
    file_info = analysis.get("file") or {}
    name = file_info.get("name") or ""
    sid = analysis.get("session_id") or ""
    if name and sid:
        lines.append(f"Trace  {name} ({sid})")
    elif sid:
        lines.append(f"Trace  {sid}")
    else:
        lines.append("Trace")
    path = file_info.get("path") or ""
    size = file_info.get("sizeBytes")
    if path:
        size_s = f"  ({format_file_size(size)})" if isinstance(size, int) and size else ""
        lines.append(f"  File: {path}{size_s}")
    meta = analysis.get("meta") or {}
    model = " / ".join(str(x) for x in (meta.get("provider"), meta.get("model")) if x)
    loc = " · ".join(str(x) for x in (model, meta.get("cwd"), meta.get("gitBranch")) if x)
    if loc:
        lines.append(f"  {loc}")
    totals = analysis.get("totals") or {}
    tok = totals.get("tokens") or {}
    err = totals.get("toolErrors") or 0
    err_s = f" ({err} err)" if err else ""
    lines.append(
        f"  Totals: {totals.get('rounds', 0)} rounds · "
        f"{_fmt_tokens(tok.get('prompt') or 0)} in / {_fmt_tokens(tok.get('output') or 0)} out · "
        f"{_fmt_cost(totals.get('costUsd'))} · "
        f"{totals.get('toolCalls', 0)} tools{err_s} · "
        f"{_fmt_ms(totals.get('elapsedMs') or 0)}"
    )
    if not analysis.get("hasTimeline"):
        lines.append("  (no event timeline — older session; rounds still listed)")
    rounds = analysis.get("rounds") or []
    if round_n is None:
        if rounds:
            lines.append("")
        for i, round_row in enumerate(rounds, 1):
            rtok = round_row.get("tokens") or {}
            title = " ".join(str(round_row.get("title") or f"Round {i}").split())
            if len(title) > 72:
                title = title[:69] + "…"
            mark = " [compact]" if round_row.get("compaction") else ""
            rm = round_row.get("model")
            model_mark = f" [{rm}]" if rm and not round_row.get("compaction") else ""
            lines.append(f"  {i:>3}.{mark}{model_mark} {title}")
            lines.append(
                f"       {_fmt_ms(round_row.get('durationMs') or 0)}  "
                f"{_fmt_tokens(rtok.get('prompt') or 0)}/{_fmt_tokens(rtok.get('output') or 0)}  "
                f"{_fmt_cost(round_row.get('costUsd'))}  "
                f"{round_row.get('toolCalls') or 0} tools"
            )
        if rounds:
            lines.append("")
            lines.append("  /trace <n>  round detail · /export  copy jsonl")
        return "\n".join(lines)

    if round_n < 1 or round_n > len(rounds):
        raise IndexError(f"round {round_n} is out of range (1–{len(rounds) or 0})")
    round_row = rounds[round_n - 1]
    rtok = round_row.get("tokens") or {}
    title = " ".join(str(round_row.get("title") or f"Round {round_n}").split())
    lines.append("")
    lines.append(f"  Round {round_n}: {title}")
    lines.append(
        f"  {_fmt_ms(round_row.get('durationMs') or 0)}  "
        f"llm {_fmt_ms(round_row.get('llmMs') or 0)}  "
        f"{_fmt_tokens(rtok.get('prompt') or 0)} in / {_fmt_tokens(rtok.get('output') or 0)} out  "
        f"{_fmt_cost(round_row.get('costUsd'))}  "
        f"{round_row.get('toolCalls') or 0} tools"
    )
    phases = round_row.get("phases") or {}
    phase_bits = [
        f"{key} {_fmt_ms(int(ms))}"
        for key, ms in phases.items()
        if ms
    ]
    if phase_bits:
        lines.append("  phases: " + " · ".join(phase_bits))
    lines.append("")
    for entry in round_row.get("entries") or []:
        kind = entry.get("kind") or "entry"
        summary = entry.get("summary") or ""
        err_mark = " ERR" if entry.get("isError") else ""
        lines.append(f"  [{kind}]{err_mark} {summary}")
        detail = entry.get("detail") or ""
        if detail and detail != summary:
            for detail_line in detail.splitlines()[:40]:
                lines.append(f"      {detail_line}")
            extra = detail.count("\n") + 1 - 40
            if extra > 0:
                lines.append(f"      … [{extra} more lines]")
    return "\n".join(lines)
