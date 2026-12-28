# -*- coding: utf-8 -*-
"""Keyword search over session-log rows, plus a user-question index.

``search_session`` ranks by independent terms: CJK runs become overlapping
bigrams so 工单号 hits 「工单 ZX-41827」. That is search, not intent
detection — do not add language phrase lists to decide "the caller wants
a browse".

User questions are the index. Every search result carries the newest
user turns (cap + char budget). Empty query returns only that index.
Window preambles (``<context_window>``) are skipped because we injected
them, not because of the words they contain.
"""
import json
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set

from agentica.session.rows import classify_user
from agentica.session.log import local_turn_stamp

ITEM_ROLES = ("user", "assistant", "tool")

# Newest-first user-question index attached to every search_session result.
USER_QUESTION_LIMIT = 20
USER_QUESTION_SNIPPET_CHARS = 160
USER_QUESTION_BUDGET_CHARS = 2400

_TOKEN = re.compile(r"[A-Za-z0-9_./:-]+|[\u4e00-\u9fff]+")
_CJK = re.compile(r"^[\u4e00-\u9fff]+$")
_STOP = frozenset({
    "the", "a", "an", "is", "to", "of", "and", "or", "in", "for", "on",
    "this", "that", "with", "from", "what", "which", "how",
    "dump", "read", "background", "unrelated", "noted",
    "什么", "多少", "哪个", "哪些", "怎么", "如何", "这次", "只答",
})


def search_terms(query: str) -> Set[str]:
    """Phrase plus independent tokens. CJK 工单号 → 工单号, 工单, 单号."""
    q = (query or "").strip()
    terms: Set[str] = set()
    if q:
        terms.add(q.casefold())
    for part in _TOKEN.findall(q):
        folded = part.casefold()
        if len(folded) < 2 or folded in _STOP:
            continue
        terms.add(folded)
        if _CJK.fullmatch(part) and len(part) >= 2:
            for i in range(len(part) - 1):
                terms.add(part[i:i + 2])
    if not terms and q:
        terms.add(q.casefold())
    return terms


def _distinctive(term: str) -> bool:
    return any(ch.isdigit() for ch in term) or "/" in term or "_" in term or "-" in term


def normalize_role(role: str) -> str:
    want = (role or "").strip().lower()
    if not want:
        return ""
    if want not in ITEM_ROLES:
        raise ValueError(f"role must be one of {', '.join(ITEM_ROLES)}")
    return want


def _prose(entry: Dict) -> str:
    """What the row says, as searchable prose.

    A user row is read through ``log_rows`` (preamble and steer prefix gone);
    every other row is its own text.
    """
    if entry.get("type") == "user":
        return classify_user(entry).text
    return _entry_text(entry)


def _entry_text(entry: Dict) -> str:
    content = entry.get("content", "")
    text = content if isinstance(content, str) else str(content)
    etype = entry.get("type", "")
    if etype == "assistant":
        parts = [text] if text else []
        reasoning = str(entry.get("reasoning_content") or entry.get("thinking") or "").strip()
        if reasoning:
            parts.append(reasoning)
        call_parts: List[str] = []
        for tc in entry.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = str(fn.get("name") or "").strip()
            args = fn.get("arguments")
            arg_str = (
                args
                if isinstance(args, str)
                else (json.dumps(args, ensure_ascii=False) if args is not None else "")
            )
            if name or arg_str:
                call_parts.append(f"{name}({arg_str})" if name else arg_str)
        if call_parts:
            parts.append(" ".join(call_parts))
        return "\n".join(parts)
    elif etype in ("tool", "tool_audit"):
        tname = entry.get("tool_name", "")
        if tname:
            return f"{tname}: {text}" if text else str(tname)
    return text


def drop_shadowed_by_boundary(entries: List[Dict]) -> List[Dict]:
    """Drop pre-boundary rows that its own preserved tail re-logged.

    ``append_post_compact_messages`` re-appends the preserved tail after a
    ``compact_boundary`` — including a turn the runner already flushed
    mid-flight. ``load()`` replays only post-boundary rows, so the duplicate is
    invisible there, but both copies sit in this list.

    The shadowed row is the last ``user`` row **in the window being closed**
    whose *stripped* prose matches the first ``user`` row after the boundary;
    ``assistant`` / ``tool`` rows in that same span were re-logged with the
    tail. The pre-boundary copies stay in the JSONL; this drops them from
    search/index only. Call this while ``compact_boundary`` rows are still
    in the list (``_conversation_rows``), not again after they are filtered.

    Two things make this work past the first cut. Compare *stripped* prose on
    both sides, because from the second cut on the row being shadowed is
    itself a previously-folded preamble row (``is_window_preamble`` was true,
    and its raw text no longer equals the bare question). And stop the
    backward scan at the previous boundary, because the preserved tail comes
    from the current window — a byte-identical question in an *older* window
    is a real repeat, not a shadow, and must stay in the index.
    """
    drop: set = set()
    for pos, entry in enumerate(entries):
        if entry.get("type") != "compact_boundary":
            continue
        tail: List[Dict] = []
        for later in entries[pos + 1:]:
            if later.get("type") == "compact_boundary":
                break
            tail.append(later)
        tail_user = next((e for e in tail if e.get("type") == "user"), None)
        if tail_user is None:
            continue
        tail_prose = _prose(tail_user)
        if not tail_prose.strip():
            continue
        # Same window only: scan back to the previous boundary.
        window_start = 0
        for i in range(pos - 1, -1, -1):
            if entries[i].get("type") == "compact_boundary":
                window_start = i + 1
                break
        shadow = next(
            (
                i
                for i in range(pos - 1, window_start - 1, -1)
                if entries[i].get("type") == "user"
                and _prose(entries[i]).strip() == tail_prose.strip()
            ),
            None,
        )
        if shadow is None:
            continue
        drop.add(shadow)
        for i in range(shadow + 1, pos):
            if entries[i].get("type") in ("assistant", "tool", "tool_audit"):
                drop.add(i)
    if not drop:
        return entries
    return [e for i, e in enumerate(entries) if i not in drop]


def snippet_head(content: str, width: int = USER_QUESTION_SNIPPET_CHARS) -> str:
    """One-line snippet that keeps both ends. The ask sits at the end.

    A long user turn is usually pasted material first and the question last
    (「…贴了一大段日志… 咋办？」). Head-only clipping left the paste and threw
    the question away, so the index that answers 「前面问了啥」 listed the
    setup instead of what was actually asked.
    """
    flat = content.strip().replace("\n", " ")
    if len(flat) <= width:
        return flat
    body = max(2, width - len(" … "))
    head = max(1, body * 2 // 3)
    tail = max(1, body - head)
    return flat[:head].rstrip() + " … " + flat[-tail:].lstrip()


def score_content(content: str, query: str, terms: Iterable[str]) -> int:
    blob = content.casefold()
    phrase = query.strip().casefold()
    score = 0
    if phrase and phrase in blob:
        score += 10
    for term in terms:
        if term == phrase:
            continue
        if term in blob:
            score += 3 if _distinctive(term) else 1
    return score


def snippet_for(content: str, query: str, terms: Sequence[str], width: int = 200) -> str:
    blob = content.casefold()
    phrase = query.strip().casefold()
    idx = blob.find(phrase) if phrase else -1
    if idx < 0:
        for term in terms:
            idx = blob.find(term)
            if idx >= 0:
                break
    if idx < 0:
        idx = 0
    start = max(0, idx - 40)
    flat = content.strip().replace("\n", " ")
    out = ("…" if start else "") + flat[start:start + width]
    if start + width < len(flat):
        out += "…"
    return out


def rank_entries(
    entries: List[Dict],
    query: str,
    limit: int,
    *,
    recent_windows: Optional[int] = None,
) -> List[Dict]:
    """Score conversation rows; highest first, then later rows win ties."""
    q = (query or "").strip()
    terms = search_terms(q)
    if not q or not terms:
        return []
    max_window = max((int(e.get("_window_id") or 1) for e in entries), default=1)
    min_window = max(1, max_window - recent_windows + 1) if recent_windows and recent_windows > 0 else 1
    scored: List[tuple] = []
    for i, entry in enumerate(entries):
        win_id = int(entry.get("_window_id") or 1)
        if win_id < min_window:
            continue
        content = _prose(entry)
        if not content.strip():
            continue
        sc = score_content(content, q, terms)
        if sc <= 0:
            continue
        # Lightweight window recency bonus: recent windows break ties and lift
        # newer decisions when keyword relevance is close, without overriding
        # strong exact-phrase or distinctive-identifier hits.
        recency_bonus = (win_id / max_window) * 1.5 if max_window > 1 else 0.0
        scored.append((sc + recency_bonus, sc, win_id, i, entry, content))
    scored.sort(key=lambda x: (-x[0], -x[3]))
    hits: List[Dict] = []
    for _, raw_sc, win_id, _, entry, content in scored[:limit]:
        etype = entry.get("type", "")
        if etype == "tool_audit":
            etype = "tool"
        hit: Dict = {
            "uuid": entry.get("uuid", ""),
            "type": etype,
            "snippet": snippet_for(content, q, list(terms)),
            "score": raw_sc,
            "timestamp": entry.get("timestamp", ""),
        }
        if entry.get("_window_id") is not None:
            hit["window_id"] = win_id
        if entry.get("_turn_no"):
            hit["turn"] = int(entry["_turn_no"])
        hits.append(hit)
    return hits


def list_user_questions(
    entries: List[Dict],
    limit: int = USER_QUESTION_LIMIT,
    snippet_width: int = USER_QUESTION_SNIPPET_CHARS,
    budget_chars: int = USER_QUESTION_BUDGET_CHARS,
) -> List[Dict]:
    """Newest user turns. Skip only the window preamble we inject.

    Automated turns (job reports, peer messages, background-command
    completions) stay in the list — the model did read them — but they cannot
    take the whole budget: a window that finished 20 background jobs answered
    "what did the person ask" with 20 job reports and no question. Half the
    slots are held for prose a person wrote, and an automated hit carries
    ``automated`` so the caller can label it.
    """
    cap = min(USER_QUESTION_LIMIT, max(1, int(limit)))
    automated_cap = max(1, cap // 2)
    hits: List[Dict] = []
    used = 0
    automated = 0
    for entry in reversed(entries):
        if entry.get("type") != "user":
            continue
        is_automated = entry.get("automated") is True
        if is_automated and automated >= automated_cap:
            continue
        text = _prose(entry)
        if not text.strip():
            continue
        snippet = snippet_head(text, snippet_width)
        if hits and used + len(snippet) > budget_chars:
            break
        hit = {
            "uuid": entry.get("uuid", ""),
            "type": "user",
            "snippet": snippet,
            "timestamp": entry.get("timestamp", ""),
        }
        if is_automated:
            hit["automated"] = True
            automated += 1
        hits.append(hit)
        used += len(snippet)
        if len(hits) >= cap:
            break
    return hits
