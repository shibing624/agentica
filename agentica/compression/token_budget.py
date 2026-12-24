# -*- coding: utf-8 -*-
"""Model-visible context-window budget (Codex TokenBudget, post-#27438).

#27438 injected remaining tokens at 25/50/75% usage crossings. Later Codex
replaced that with a once-per-window remaining-token reminder plus a
full-window identity block on each new window. Fragments are separate
user messages, never folded into the frozen system prefix — a per-turn
oil-gauge in the system message would reprice the whole conversation.
"""
from typing import List, Optional, Sequence, Tuple

from agentica.model.message import Message


CONTEXT_WINDOW_OPEN = "<context_window>\n"
CONTEXT_WINDOW_CLOSE = "\n</context_window>"

# Idle /compact leaves this mark so the next user turn can fold the preamble
# into that request (avoids consecutive user roles on some providers / gateways).
WINDOW_CONTINUATION_MARK = (
    "New context window started. "
    "Continue from session notes and search_session."
)

# Reminder fires once per window when remaining tokens drop to this share
# of the working window (Codex: reminder_threshold_tokens; we derive it).
REMINDER_REMAINING_RATIO = 0.25


def reminder_threshold(working_window: int) -> int:
    """Tokens remaining at which the once-per-window reminder fires."""
    if working_window <= 0:
        return 0
    return max(1, int(working_window * REMINDER_REMAINING_RATIO))


def tokens_remaining(context_tokens: int, working_window: int) -> int:
    if working_window <= 0:
        return 0
    return max(0, working_window - max(0, context_tokens))


def _format_window_toc(
    window_toc: Optional[Sequence[Tuple[int, str]]],
    max_chars: int = 2000,
) -> List[str]:
    if not window_toc:
        return []
    header = "Window index (oldest -> newest):"
    used = len(header)
    selected: List[str] = []
    # Walk newest-first so trimming to max_chars drops the oldest windows, not the latest.
    for wid, topic in reversed(window_toc):
        if len(selected) >= 20:
            break
        clean = " ".join((topic or "").split())[:100]
        if not clean:
            continue
        item = f"- W{wid}: {clean}"
        if used + len(item) + 1 > max_chars:
            break
        selected.append(item)
        used += len(item) + 1
    if not selected:
        return []
    selected.reverse()
    return [header, *selected]


def full_window_text(
    window_id: int,
    tokens_left: int,
    notes_path: Optional[str] = None,
    window_toc: Optional[Sequence[Tuple[int, str]]] = None,
) -> str:
    """Full-context metadata for a freshly opened window.

    Only advertises the recovery paths that exist. Without a session log there
    is no notes file to keep current and ``search_session`` has nothing to
    read (``context_tool`` answers "No session log on this agent"), so naming
    either one sends the model after a tool that cannot help. What remains is
    the carried digest, which is self-contained.

    A reset is stated only when there is something to recover from (Codex
    #29256 carries ``Previous context window id`` for the same reason). Every
    fragment used to say only ``Current context window N``, so after a cut the
    model could not tell a first window from a fifth and read the recovery
    advice below as boilerplate. When a session log is attached, ``window_id``
    advances monotonically past prior ``compact_boundary`` entries on resume;
    without a log, it is per-process and starts at 1.
    """
    lines = [f"Current context window {window_id}."]
    if window_id > 1 and notes_path:
        lines.append(
            "This window follows a context reset: the earlier turns are not here."
        )
    lines.append(f"You have {tokens_left} tokens left in this context window.")
    if notes_path:
        lines.append("Recover prior facts with search_session.")
        lines.append(
            "Session notes (goals, constraints, IDs, decisions) are rewritten "
            f"automatically whenever the window rolls over: {notes_path}"
        )
    lines.extend(_format_window_toc(window_toc))
    return CONTEXT_WINDOW_OPEN + "\n".join(lines) + CONTEXT_WINDOW_CLOSE


def remaining_text(tokens_left: int) -> str:
    """Threshold reminder — remaining tokens only.

    It no longer asks the model to update the notes: the harness writes them
    itself when the window is cut (``notes_author``).
    """
    return (
        CONTEXT_WINDOW_OPEN
        + f"You have {tokens_left} tokens left in this context window."
        + CONTEXT_WINDOW_CLOSE
    )


def window_message(
    window_id: int,
    tokens_left: int,
    notes_path: Optional[str] = None,
) -> Message:
    return Message(
        role="user",
        content=full_window_text(window_id, tokens_left, notes_path),
    )


def remaining_message(tokens_left: int) -> Message:
    return Message(role="user", content=remaining_text(tokens_left))


def is_context_window_message(message: Message) -> bool:
    if message.role != "user":
        return False
    content = message.content
    if not isinstance(content, str):
        return False
    return content.startswith(CONTEXT_WINDOW_OPEN)


def is_pending_window_preamble(message: Message) -> bool:
    """True for the idle-/compact placeholder that must ride the next request."""
    if not is_context_window_message(message):
        return False
    return WINDOW_CONTINUATION_MARK in message.content


def fold_window_preamble(message: Message, preamble: str) -> None:
    """Put the new-window prompt on the next user turn, in place."""
    content = message.content if isinstance(message.content, str) else str(message.content or "")
    message.content = f"{preamble}\n\n{content}" if content.strip() else preamble
