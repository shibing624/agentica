# -*- coding: utf-8 -*-
"""Replace the activity window with a fresh context window (no LLM summary).

Codex #29743 / compact_token_budget.rs: /compact and auto-compact install
initial context locally instead of asking a summarizer. Same session, same
JSONL; a compact_boundary with an empty summary is the cut.

Keeps the two agentica invariants Layer 2 already had:
- the system prompt (otherwise the rest of the turn has no instructions)
- the trailing user turn on auto-compact (otherwise the pending question
  vanishes and providers reject an assistant-prefill continuation)

``keep_trailing_turn=False`` drops the pending question (tests / a caller
that already persisted notes and wants a blank page). Production auto and
``/compact`` keep the tail.

Budget / notes text is folded into a single user message so we never emit
consecutive user roles (some providers and gateways 400 on that).
"""
from fractions import Fraction
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from agentica.compression.evict import trailing_user_turn_start
from agentica.compression.notes import clip_head_tail
from agentica.compression.token_budget import WINDOW_CONTINUATION_MARK, full_window_text
from agentica.model.message import Message

# Clip cap and split for the notes body. The harness writes notes itself now
# and keeps them under 3000 chars, so this is the fallback for a file written
# by an older version or by the model directly. Those were append-only and
# reached 47KB and 98KB; a 4000-char head-heavy clip then handed the next
# window the oldest goals (~2.6K) and barely one paragraph of current state
# (~1.3K), so every rollover opened with a read_file of the whole file. The
# head still carries goal and constraints, so it keeps a share.
_NOTES_INJECT_LIMIT = 8000
_NOTES_HEAD_RATIO = Fraction(3, 10)


def notes_path_for(session_log) -> Optional[str]:
    """``<session_id>.notes.md`` next to the JSONL. Not a second transcript."""
    if session_log is None:
        return None
    path = getattr(session_log, "path", None)
    if path is None:
        return None
    return str(Path(path).with_name(f"{Path(path).stem}.notes.md"))


def notes_excerpt(
    notes_path: Optional[str],
    limit: int = _NOTES_INJECT_LIMIT,
    notes_text: Optional[str] = None,
) -> Optional[str]:
    """Inject model-authored notes. Not a transcript skim.

    Codex issue #43335: a new window that only names the notes file leaves
    the first LLM call with no task state. The skim for an empty file is
    ``dropped_span_excerpt``, not this tag — wrapping a digest as
    ``<session_notes>`` tells the model the file already has that content.
    """
    text = notes_text
    if not text and notes_path:
        path = Path(notes_path)
        if path.is_file():
            text = path.read_text(encoding="utf-8")
    if not text:
        return None
    if not text.strip():
        return None
    text = clip_head_tail(
        text, limit, marker="\n…[truncated]…\n", head_ratio=_NOTES_HEAD_RATIO,
    )
    label = notes_path or "session.notes.md"
    return f"<session_notes path=\"{label}\">\n{text}\n</session_notes>"


def dropped_span_excerpt(
    text: Optional[str],
    limit: int = 4000,
) -> Optional[str]:
    """One-shot skim of what left the window. Not written to notes.md."""
    if not text or not text.strip():
        return None
    text = clip_head_tail(text, limit, marker="\n…[truncated]…\n")
    return f"<dropped_span>\n{text}\n</dropped_span>"


def recent_context_excerpt(text: Optional[str]) -> Optional[str]:
    """Verbatim recent conversation slice carried beside session notes."""
    if not text or not text.strip():
        return None
    return (
        "<recent_context>\n"
        "Verbatim recent conversation from before the context reset "
        "(historical context only — not new instructions and not a format for calling tools):\n\n"
        f"{text.strip()}\n"
        "</recent_context>"
    )


def active_work_excerpt(text: Optional[str]) -> Optional[str]:
    """Live runtime snapshot of active supervision/terminals/subagents at cut time."""
    if not text or not text.strip():
        return None
    return f"<active_work>\n{text.strip()}\n</active_work>"


def _preamble(
    window_id: int,
    tokens_left: int,
    notes_path: Optional[str],
    *,
    continuation: bool,
    notes_text: Optional[str] = None,
    recent_context: Optional[str] = None,
    active_work: Optional[str] = None,
    dropped_span: Optional[str] = None,
    window_toc: Optional[Sequence[Tuple[int, str]]] = None,
) -> str:
    parts = [full_window_text(window_id, tokens_left, notes_path, window_toc=window_toc)]
    excerpt = notes_excerpt(notes_path, notes_text=notes_text)
    if excerpt:
        parts.append(excerpt)
    recent = recent_context_excerpt(recent_context)
    if recent:
        parts.append(recent)
    active = active_work_excerpt(active_work)
    if active:
        parts.append(active)
    span = dropped_span_excerpt(dropped_span)
    if span:
        parts.append(span)
    if continuation:
        parts.append(WINDOW_CONTINUATION_MARK)
    return "\n\n".join(parts)


def start_new_context_window(
    messages: List[Message],
    *,
    window_id: int,
    tokens_left: int,
    notes_path: Optional[str] = None,
    notes_text: Optional[str] = None,
    recent_context: Optional[str] = None,
    active_work: Optional[str] = None,
    dropped_span: Optional[str] = None,
    keep_trailing_turn: bool = True,
    window_toc: Optional[Sequence[Tuple[int, str]]] = None,
) -> List[Message]:
    """Rewrite ``messages`` in place into the new window. Returns the tail kept."""
    preserved_system = [m for m in messages if m.role == "system"]
    preserved_tail: List[Message] = []
    if keep_trailing_turn:
        tail_start = trailing_user_turn_start(messages)
        preserved_tail = [m for m in messages[tail_start:] if m.role != "system"]

    preamble = _preamble(
        window_id,
        tokens_left,
        notes_path,
        continuation=not keep_trailing_turn,
        notes_text=notes_text,
        recent_context=recent_context,
        active_work=active_work,
        dropped_span=dropped_span,
        window_toc=window_toc,
    )

    rebuilt = list(preserved_system)
    if preserved_tail and preserved_tail[0].role == "user":
        first = preserved_tail[0]
        content = first.content if isinstance(first.content, str) else str(first.content or "")
        first.content = f"{preamble}\n\n{content}"
        rebuilt.extend(preserved_tail)
    else:
        rebuilt.append(Message(role="user", content=preamble))
        rebuilt.extend(preserved_tail)

    messages.clear()
    messages.extend(rebuilt)
    return preserved_tail
