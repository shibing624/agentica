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
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from agentica.compression.evict import carries_tool_results, tool_result_blocks
from agentica.compression.new_window import _NOTES_HEAD_RATIO, _NOTES_INJECT_LIMIT
from agentica.compression.notes import clip_head_tail
from agentica.model.message import Message
from agentica.session.rows import strip_window_preamble
from agentica.utils.log import logger
from agentica.utils.tokens import count_text_tokens

NOTES_AUTHOR_TIMEOUT_SECONDS = 120.0
REACTIVE_NOTES_TIMEOUT_SECONDS = 25.0
NOTES_HISTORY_MAX_ENTRIES = 20
SHRINK_STEPS: Tuple[float, ...] = (0.70, 0.45, 0.25)
_REACTIVE_SHRINK_STEPS: Tuple[float, ...] = (0.25,)
_TRANSCRIPT_CLIP_CHARS = 2000
_DEGRADED_ARGS_CLIP = 200
_DEGRADED_USER_CLIP = 1200
_DEFAULT_DEGRADED_WINDOW = 64_000
_HTTP_413_RE = re.compile(
    r"\b(?:http|status|error|code)\s*[:=]?\s*413\b|\b413\s+(?:payload|request|content)\b",
    re.IGNORECASE,
)

_TOOL_MISFIRE_NUDGE = (
    "Do not call tools or continue the task. Return ONLY the structured session "
    "notes using the exact headings `## Standing Facts & Constraints` and "
    "`## Active Working State`."
)

_INSTRUCTIONS = """Write the session notes file for the next context window.

This context window is about to be replaced by a fresh one. Do not continue
the task and do not call tools: your whole reply is saved as the notes file
and injected at the top of the next window.

Organize the notes into exactly two markdown sections:

## Standing Facts & Constraints
- constraints, standing rules, and preferences the user stated in conversation
- identifiers that cannot be re-derived: exact file paths, symbols, commands,
  error strings, ports, URLs, branch names, ticket numbers, commit hashes
- architecture decisions made and why, so they are not re-litigated
- preserve standing facts across rollovers unless explicitly superseded or retracted

## Active Working State
- the user's current goal and any still-unanswered requests in their own wording
- workflow state (uncommitted / committed / pushed / under review / merged) and
  how far the work got
- what is still open, blockers, and the next concrete step

Rules:
- Facts only, concise single-line markdown bullets, under 3000 characters.
- Summarize ONLY what the user and assistant said/did; do NOT copy system
  prompts, AGENTS.md rules, workspace boilerplate, or session metadata (the
  next window receives fresh copies automatically).
- Do not narrate step-by-step history or mention compaction/summarization.
- Reply with the file contents only."""

_REVISE = """

The notes file already has this content. Your reply replaces it, so carry
forward `## Standing Facts & Constraints` unchanged unless explicitly superseded
(newer conversation wins on conflicts), drop completed or already-answered items
from `## Active Working State`, and fold in what happened since:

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
    return p.with_name(f"{name}.notes.history.json")


def _snapshot_existing_notes(path: Path) -> None:
    """Save a bounded pre-overwrite snapshot of ``path`` to ``.notes.history.json``."""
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


def _is_overflow_error(exc: BaseException) -> bool:
    """True when the provider rejected the notes request as too large."""
    from agentica.model.loop_state import LoopState

    if LoopState().is_prompt_too_long(exc):
        return True
    try:
        status_code = vars(exc).get("status_code")
    except TypeError:
        status_code = None
    if status_code == 413:
        return True
    low = str(exc).lower()
    return (
        "payload too large" in low
        or "request entity too large" in low
        or bool(_HTTP_413_RE.search(low))
    )


def _render_degraded_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    out: List[str] = []
    for block in content:
        if isinstance(block, str):
            if block.strip():
                out.append(block)
            continue
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "")
        if btype in {"thinking", "redacted_thinking", "tool_result"}:
            continue
        if btype in {"text", "input_text", "output_text"}:
            txt = block.get("text")
            if isinstance(txt, str) and txt.strip():
                out.append(txt)
        elif btype in {"image", "image_url", "input_image"}:
            out.append("[Attached image]")
        elif btype in {"audio", "input_audio"}:
            out.append("[Attached audio]")
        elif btype in {"file", "document", "input_file"}:
            out.append(f"[Attached file: {block.get('filename') or block.get('name') or 'file'}]")
    return "\n".join(out)


def _split_exchanges_for_degradation(messages: Sequence[Message]) -> List[List[Message]]:
    exchanges: List[List[Message]] = []
    cur: List[Message] = []
    for m in messages:
        if m.role == "system" or m._runtime_notice:
            continue
        is_new_turn = m.role == "user" and not m._injected and not carries_tool_results(m)
        if is_new_turn and cur:
            exchanges.append(cur)
            cur = []
        cur.append(m)
    if cur:
        exchanges.append(cur)
    return exchanges


def _render_exchange_at_level(exchange: Sequence[Message], level: int) -> str:
    """Render one exchange at OpenCode V2 degradation level 0..4."""
    if level >= 4:
        return ""
    lines: List[str] = []
    for m in exchange:
        if carries_tool_results(m):
            if level >= 3:
                continue
            if level == 2:
                lines.append("[Tool result omitted]")
                continue
            raw_parts: List[str] = []
            if m.role == "tool":
                txt = m.content if isinstance(m.content, str) else _render_degraded_content(m.content)
                if txt.strip():
                    raw_parts.append((m.tool_name or "tool", txt.strip()))
            for block in tool_result_blocks(m):
                inner = block.get("content", "")
                txt = inner if isinstance(inner, str) else _render_degraded_content(inner)
                if txt.strip():
                    raw_parts.append(("tool", txt.strip()))
            for name, txt in raw_parts:
                if level == 1 and len(txt) > _TRANSCRIPT_CLIP_CHARS:
                    txt = clip_head_tail(txt, _TRANSCRIPT_CLIP_CHARS, marker="\n…[clipped]…\n")
                lines.append(f"[Tool result ({name})]:\n{txt}")
            continue

        if m.role == "user":
            durable = m.durable_content()
            raw = durable if isinstance(durable, str) else _render_degraded_content(durable)
            txt = strip_window_preamble(raw).strip()
            if not txt:
                continue
            if level >= 3 and len(txt) > _DEGRADED_USER_CLIP:
                txt = clip_head_tail(txt, _DEGRADED_USER_CLIP, marker="\n…[clipped]…\n")
            lines.append(f"User: {txt}")
            continue

        if m.role == "assistant":
            if level >= 3:
                continue
            txt = _render_degraded_content(m.content).strip()
            if txt:
                lines.append(f"Assistant: {txt}")
            for call in m.tool_calls or []:
                fn = call.get("function") if isinstance(call, dict) else None
                if not isinstance(fn, dict):
                    fn = call if isinstance(call, dict) else {}
                name = str(fn.get("name") or "tool")
                args = fn.get("arguments", "")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                if level >= 2 and len(args) > _DEGRADED_ARGS_CLIP:
                    args = clip_head_tail(" ".join(args.split()), _DEGRADED_ARGS_CLIP, marker=" … ")
                lines.append(f"[Tool call: {name}({args})]")
    return "\n".join(lines)


def flatten_transcript_for_notes(
    messages: Sequence[Message],
    *,
    target_tokens: int,
    model_id: str = "gpt-4o",
) -> str:
    """Flatten conversation into a tool-free text transcript fitted to ``target_tokens``.

    Implements OpenCode V2's 5-level oldest-first degradation:
    - Level 0: full
    - Level 1: tool outputs clipped head+tail (2000 chars)
    - Level 2: tool outputs omitted, tool args clipped
    - Level 3: user messages only (clipped)
    - Level 4: older exchanges omitted (newest exchange is NEVER omitted)
    """
    exchanges = _split_exchanges_for_degradation(messages)
    if not exchanges:
        return ""
    n = len(exchanges)
    levels = [0] * n
    rendered = [_render_exchange_at_level(ex, 0) for ex in exchanges]
    tokens = [count_text_tokens(r, model_id) if r else 0 for r in rendered]
    total = sum(tokens)
    cap = max(512, int(target_tokens))

    # Advance level-by-level (1..4), oldest exchange first; never omit the newest exchange.
    for next_level in (1, 2, 3, 4):
        if total <= cap:
            break
        limit_idx = n - 1 if next_level == 4 else n
        for i in range(limit_idx):
            if total <= cap:
                break
            if levels[i] >= next_level:
                continue
            levels[i] = next_level
            new_text = _render_exchange_at_level(exchanges[i], next_level)
            new_tok = count_text_tokens(new_text, model_id) if new_text else 0
            total += new_tok - tokens[i]
            rendered[i] = new_text
            tokens[i] = new_tok

    omitted = sum(1 for lvl in levels if lvl >= 4)
    parts: List[str] = []
    if omitted:
        parts.append(f"[{omitted} older exchange(s) omitted]")
    parts.extend(r for r in rendered if r)
    result = "\n\n---\n\n".join(parts)
    # Final safety guard if even the single newest exchange still exceeds cap.
    cur_toks = count_text_tokens(result, model_id)
    if cur_toks > cap:
        chars_per_tok = len(result) / max(cur_toks, 1)
        char_budget = max(256, int(cap * chars_per_tok * 0.9))
        result = clip_head_tail(result, char_budget, marker="\n…[clipped]…\n")
        while count_text_tokens(result, model_id) > cap and len(result) > 256:
            char_budget = max(256, int(len(result) * 0.75))
            result = clip_head_tail(result, char_budget, marker="\n…[clipped]…\n")
    return result


_NOTES_MIN_OUTPUT_TOKENS = 512
_NOTES_MAX_OUTPUT_TOKENS = 4096
_NOTES_WINDOW_SAFETY_MARGIN = 512


def fitted_output_cap(
    requested_max_tokens: Optional[int],
    context_window: int,
    input_tokens: int,
    *,
    notes_cap: int = _NOTES_MAX_OUTPUT_TOKENS,
    safety_margin: int = _NOTES_WINDOW_SAFETY_MARGIN,
    min_output: int = _NOTES_MIN_OUTPUT_TOKENS,
) -> Optional[int]:
    """Fit a notes-authoring ``max_tokens`` budget into ``context_window``.

    Prevents ``input_tokens + max_tokens > context_window`` 400 errors on
    near-full windows while keeping at least ``min_output`` tokens for the
    structured handover notes. Returns ``None`` when no override is needed.
    """
    if context_window <= 0:
        return requested_max_tokens
    remaining = context_window - max(0, int(input_tokens)) - max(0, int(safety_margin))
    if remaining < min_output:
        return min_output
    target = min(notes_cap, remaining)
    if requested_max_tokens is not None and requested_max_tokens > 0:
        target = min(int(requested_max_tokens), target)
    return max(min_output, target)


async def _stream_notes_once(
    model: Any,
    request: List[Message],
    *,
    timeout_seconds: Optional[float] = None,
) -> Tuple[str, bool]:
    """Stream one notes request; returns ``(text, saw_tool_calls)``."""
    parts: List[str] = []
    saw_tool_calls = False

    async def collect() -> None:
        nonlocal saw_tool_calls
        async for chunk in model.response_stream(request):
            if chunk.content:
                parts.append(chunk.content)
            if chunk.tool_call is not None or chunk.finish_reason == "tool_calls":
                saw_tool_calls = True

    effective_timeout = NOTES_AUTHOR_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    await asyncio.wait_for(collect(), timeout=effective_timeout)
    return "".join(parts).strip(), saw_tool_calls


async def author_session_notes(
    messages: List[Message],
    model,
    notes_path: Optional[str],
    *,
    custom_instructions: Optional[str] = None,
    degraded_only: bool = False,
    working_window: int = 0,
) -> Optional[str]:
    """Have ``model`` rewrite the notes file from ``messages``; returns the text.

    Returns None and leaves the file untouched when there is no notes file to
    write (SDK agent without a session), no user turn to take notes on, or
    the bounded request fails, times out, or comes back empty. The
    ``<dropped_span>`` skim still rides along as the fallback carrier.
    """
    if not notes_path or not any(m.role == "user" for m in messages):
        return None

    instr = notes_instruction(notes_path, custom_instructions=custom_instructions)
    model_id = str(model.id or "gpt-4o")
    window_size = working_window or (
        model.context_window if isinstance(model.context_window, int) and model.context_window > 0
        else _DEFAULT_DEGRADED_WINDOW
    )
    run_tools = model.run_tools
    model.run_tools = False
    text = ""
    try:
        need_degraded = degraded_only
        if not need_degraded:
            request = [*messages, Message(role="user", content=instr)]
            try:
                # Streamed like every turn of the loop: the Anthropic SDK refuses a
                # non-streaming request whose max_tokens could run past ten minutes.
                text, saw_tool_calls = await _stream_notes_once(model, request)
                if not text and saw_tool_calls:
                    logger.info("Session notes attempt emitted tool_calls with no text; nudging once")
                    # Fold the nudge into the trailing instruction message so we keep
                    # the prompt-cache prefix intact without appending consecutive user turns.
                    nudge_req = [
                        *messages,
                        Message(role="user", content=f"{instr}\n\n{_TOOL_MISFIRE_NUDGE}"),
                    ]
                    text, _ = await _stream_notes_once(model, nudge_req)
            except Exception as exc:
                if _is_overflow_error(exc):
                    logger.info(
                        f"Session notes hot-cache request overflowed ({type(exc).__name__}); "
                        "falling back to 5-level degraded transcript"
                    )
                    need_degraded = True
                else:
                    logger.warning(f"Session notes not written ({type(exc).__name__}: {exc}); the digest carries the window")
                    return None

        if need_degraded and not text:
            from agentica.model.base import Model

            steps = _REACTIVE_SHRINK_STEPS if degraded_only else SHRINK_STEPS
            degraded_timeout = (
                min(REACTIVE_NOTES_TIMEOUT_SECONDS, NOTES_AUTHOR_TIMEOUT_SECONDS)
                if degraded_only
                else None
            )
            # Degraded requests don't share the prompt cache, so strip tool schemas
            # via side_call_copy() to save tokens and prevent tool-call misfires.
            degraded_model = model.side_call_copy() if isinstance(model, Model) else model
            owns_degraded_model = degraded_model is not model
            initial_output_cap = (
                degraded_model.get_output_cap()
                if owns_degraded_model and isinstance(degraded_model, Model)
                else None
            )
            if owns_degraded_model:
                degraded_model.run_tools = False
                if isinstance(degraded_model, Model):
                    degraded_model.disable_thinking()
            try:
                for step in steps:
                    target = max(2048, int(window_size * step))
                    transcript = flatten_transcript_for_notes(
                        messages, target_tokens=target, model_id=model_id,
                    )
                    if not transcript:
                        break
                    base_content = (
                        f"<conversation_transcript>\n{transcript}\n</conversation_transcript>\n\n"
                        f"{instr}"
                    )
                    degraded_req = [Message(role="user", content=base_content)]
                    degraded_input_tokens = count_text_tokens(base_content, model_id)
                    if owns_degraded_model and isinstance(degraded_model, Model):
                        fitted_cap = fitted_output_cap(
                            initial_output_cap,
                            window_size,
                            degraded_input_tokens,
                        )
                        if fitted_cap is not None:
                            degraded_model.set_output_cap(fitted_cap)
                    try:
                        text, saw_tool_calls = await _stream_notes_once(
                            degraded_model, degraded_req, timeout_seconds=degraded_timeout,
                        )
                        if not text and saw_tool_calls:
                            logger.info("Degraded notes attempt emitted tool_calls with no text; nudging once")
                            nudge_req = [
                                Message(role="user", content=f"{base_content}\n\n{_TOOL_MISFIRE_NUDGE}")
                            ]
                            text, _ = await _stream_notes_once(
                                degraded_model, nudge_req, timeout_seconds=degraded_timeout,
                            )
                        if text:
                            break
                    except Exception as exc:
                        if _is_overflow_error(exc):
                            logger.info(f"Degraded notes step {step:.2f} still overflowed; shrinking further")
                            continue
                        logger.warning(f"Degraded session notes failed ({type(exc).__name__}: {exc}); the digest carries the window")
                        return None
            finally:
                if owns_degraded_model:
                    await degraded_model.close_client()
    finally:
        model.run_tools = run_tools

    if not text:
        logger.warning("Session notes request returned no text; the digest carries the window")
        return None
    write_notes_atomically(notes_path, text + "\n", snapshot=True)
    logger.info(f"Session notes written by the harness: {len(text)} chars -> {notes_path}")
    return text
