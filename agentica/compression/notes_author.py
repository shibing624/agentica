"""Harness-authored session notes, written on every window cut.

The notes file is standing state for the next window: goals, constraints,
IDs, decisions. It used to be the model's own job, prompted by a 95%
token-budget nudge with the window cut postponed behind it. That failed in
three ways: the model often did not write it, it had to be told where the
file lived, and a cut that fell inside a long tool loop could not deliver the
nudge at all.

The harness writes it instead, from one request on the same model over the
same messages, right before the cut. System prompt, transcript, tools,
tool_choice and thinking configuration are exactly what the window's last
request used, so the request reads the prompt cache instead of paying for
the context again; only the trailing instruction is new. Tools are not run:
this pass reads the window and writes prose, it does not continue the task.
"""
import asyncio
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from agentica.compression.new_window import _NOTES_HEAD_RATIO, _NOTES_INJECT_LIMIT
from agentica.compression.notes import clip_head_tail
from agentica.model.message import Message
from agentica.utils.log import logger

NOTES_AUTHOR_TIMEOUT_SECONDS = 120.0
NOTES_HISTORY_MAX_ENTRIES = 20

_INSTRUCTIONS = """Write the session notes file for the next context window.

This context window is about to be replaced by a fresh one. Do not continue
the task and do not call tools: your whole reply is saved as the notes file
and injected at the top of the next window.

Organize the notes into exactly two markdown sections:

## Standing Facts & Constraints
- constraints, standing rules, and preferences the user stated
- identifiers that cannot be re-derived: paths, ports, branch names, ticket
  or order numbers, commit hashes, service names
- architecture decisions made and why, so they are not re-litigated
(Preserve standing facts and constraints across rollovers unless explicitly
superseded or retracted by the user.)

## Active Working State
- the user's current goal in their own terms, and how far it got
- what is still open, blockers, and the next concrete step

Facts only, as markdown bullets, under 3000 characters. No narration of the
steps taken: the full transcript stays in the session log and search_session
can find it. Reply with the file contents only."""

_REVISE = """

The notes file already has this content. Your reply replaces it, so carry
forward `## Standing Facts & Constraints` unchanged unless explicitly superseded,
drop completed items from `## Active Working State`, and fold in what happened since:

<current_notes>
{existing}
</current_notes>"""

_FOCUS = """

Prioritize preserving the following focus areas requested for this handover:

<compaction_focus>
{focus}
</compaction_focus>"""


def notes_instruction(
    notes_path: str,
    custom_instructions: Optional[str] = None,
) -> str:
    path = Path(notes_path)
    existing = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    base = _INSTRUCTIONS
    if custom_instructions and custom_instructions.strip():
        base = base + _FOCUS.format(focus=custom_instructions.strip()[:1000])
    if not existing:
        return base
    # An append-only file from an older version can be 98KB. Sent whole, at
    # 95% of the window, the request overflows and the file never gets the
    # rewrite that would shrink it. Clipped the same way as its injection.
    existing = clip_head_tail(
        existing, _NOTES_INJECT_LIMIT, marker="\n…[truncated]…\n", head_ratio=_NOTES_HEAD_RATIO,
    )
    return base + _REVISE.format(existing=existing)


def notes_history_path_for(notes_path: str) -> Path:
    p = Path(notes_path)
    name = p.name[:-9] if p.name.endswith(".notes.md") else p.stem
    return p.with_name(f"{name}.notes.history.jsonl")


def _snapshot_existing_notes(path: Path) -> None:
    """Save a bounded pre-overwrite snapshot of ``path`` to ``.notes.history.jsonl``."""
    if not path.is_file():
        return
    try:
        old_text = path.read_text(encoding="utf-8")
    except OSError:
        return
    if not old_text.strip():
        return
    hist_path = notes_history_path_for(str(path))
    record = json.dumps(
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "chars": len(old_text),
            "content": old_text,
        },
        ensure_ascii=False,
    )
    lines: List[str] = []
    if hist_path.is_file():
        try:
            lines = [ln for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except OSError:
            lines = []
    lines.append(record)
    if len(lines) > NOTES_HISTORY_MAX_ENTRIES:
        lines = lines[-NOTES_HISTORY_MAX_ENTRIES:]
    fd, tmp_hist = tempfile.mkstemp(dir=str(hist_path.parent), prefix=".notes-hist-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        os.replace(tmp_hist, hist_path)
    except BaseException:
        Path(tmp_hist).unlink(missing_ok=True)
        raise


def write_notes_atomically(notes_path: str, text: str, *, snapshot: bool = False) -> None:
    """Write via one rename, so a crash cannot leave a half-written file.

    The file is injected as ``<session_notes>`` at every later cut; a torn
    write would be carried into each following window.
    """
    path = Path(notes_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if snapshot:
        _snapshot_existing_notes(path)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".notes-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


async def author_session_notes(
    messages: List[Message],
    model,
    notes_path: Optional[str],
    *,
    custom_instructions: Optional[str] = None,
) -> Optional[str]:
    """Have ``model`` rewrite the notes file from ``messages``; returns the text.

    Returns None and leaves the file untouched when there is no notes file to
    write (SDK agent without a session), no user turn to take notes on, or
    the bounded request fails, times out, or comes back empty. The
    ``<dropped_span>`` skim still rides along as the fallback carrier.
    """
    if not notes_path or not any(m.role == "user" for m in messages):
        return None

    request = [
        *messages,
        Message(
            role="user",
            content=notes_instruction(notes_path, custom_instructions=custom_instructions),
        ),
    ]
    run_tools = model.run_tools
    model.run_tools = False
    parts: List[str] = []

    async def collect() -> None:
        async for chunk in model.response_stream(request):
            if chunk.content:
                parts.append(chunk.content)

    try:
        # Streamed like every turn of the loop: the Anthropic SDK refuses a
        # non-streaming request whose max_tokens could run past ten minutes.
        # Notes improve the handover but are not allowed to pin the cut when
        # this auxiliary request stalls; the local digest is always available.
        await asyncio.wait_for(collect(), timeout=NOTES_AUTHOR_TIMEOUT_SECONDS)
    except Exception as exc:
        logger.warning(f"Session notes not written ({type(exc).__name__}: {exc}); the digest carries the window")
        return None
    finally:
        model.run_tools = run_tools

    text = "".join(parts).strip()
    if not text:
        logger.warning("Session notes request returned no text; the digest carries the window")
        return None
    write_notes_atomically(notes_path, text + "\n", snapshot=True)
    logger.info(f"Session notes written by the harness: {len(text)} chars -> {notes_path}")
    return text
