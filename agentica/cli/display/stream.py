# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: StreamDisplayManager: live tool/response rendering during a run
"""

import json
import os
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .activity import tool_category
from .live_blocks import LIVE_MAX_ROWS, LiveToolBlock, LiveToolResult, LiveToolStore
from .status_bar import format_turn_clock

from rich.markup import escape as rich_escape
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.text import Text

from agentica.cli.runtime import TOOL_ICONS
from agentica.model.usage_summary import (
    ProviderUsageSummary,
    format_cost_usd,
    format_turn_usage_summary,
)
from agentica.config.profiles import get_setting
from agentica.tools.patch import parse_patch_envelope

from .console import (
    _strip_internal_tool_notices,
    remember_truncated,
)
from .messages import _has_markdown, build_file_diff
from .tool_format import (
    HANDOFF_TOOLS,
    LIVE_EXECUTE_WRAP_ROWS,
    _display_tool_impl,
    _wrap_command_lines,
    format_execute_expand,
    format_tool_display,
    patch_file_paths,
)

# Opening/closing fence line: 0-3 spaces, then 3+ backticks or tildes.
_FENCE_LINE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_RICH_MARKUP = re.compile(r"\[/?[^\]]+\]")


def _strip_rich_markup(text: str) -> str:
    """Drop Rich style tags; keep literal ``[...]`` in the payload."""
    try:
        return Text.from_markup(text).plain.strip()
    except Exception:
        return _RICH_MARKUP.sub("", text).strip()


def _parse_fence_line(line: str) -> Optional[Tuple[str, int, str]]:
    """Return ``(char, count, rest)`` if ``line`` is a fence marker."""
    match = _FENCE_LINE.match(line)
    if match is None:
        return None
    marker = match.group(2)
    return marker[0], len(marker), match.group(3)


def _safe_commit_end(text: str) -> int:
    """Largest offset that can be printed as Markdown without later rewrite.

    A blank line outside a fence ends a block. A closing fence line also
    ends a block. Commit only when leftover remains after that boundary —
    the last block may still grow.
    """
    if not text:
        return 0
    in_fence = False
    fence_char = ""
    fence_len = 0
    last_boundary = 0
    offset = 0
    length = len(text)
    while offset < length:
        newline_at = text.find("\n", offset)
        if newline_at == -1:
            break
        line = text[offset:newline_at]
        if line.endswith("\r"):
            line = line[:-1]
        if in_fence:
            parsed = _parse_fence_line(line)
            if (
                parsed is not None
                and parsed[0] == fence_char
                and parsed[1] >= fence_len
                and parsed[2].strip() == ""
            ):
                in_fence = False
                last_boundary = newline_at + 1
        else:
            parsed = _parse_fence_line(line)
            if parsed is not None:
                in_fence = True
                fence_char = parsed[0]
                fence_len = parsed[1]
            elif not line.strip():
                last_boundary = newline_at + 1
        offset = newline_at + 1
    if 0 < last_boundary < length:
        return last_boundary
    return 0


def _is_background_execute(tool_args: Optional[dict], result_str: str = "") -> bool:
    """True when this execute call/result is a detached background start."""
    bg = (tool_args or {}).get("background")
    if bg is True or bg == "true" or bg == 1 or bg == "1":
        return True
    return str(result_str).startswith("Started background command")


def _coerce_ask_options(value) -> Optional[List[str]]:
    if not isinstance(value, list) or not value:
        return None
    return [str(item) for item in value]


def _parse_ask_user_exchange(
    result_str: str, tool_args: Optional[dict] = None,
) -> Optional[Tuple[str, str, Optional[List[str]]]]:
    """Pull ``(prompt, response, options)`` out of an ask result.

    Returns None for anything that isn't that payload — a select-mode error
    dict, or a tool of the same name from elsewhere — so the caller can fall
    back to the generic result renderer instead of showing a blank exchange.
    ``options`` prefer the result JSON (the lasting record); older payloads
    that omitted them fall back to the call's ``tool_args``.
    """
    try:
        payload = json.loads(result_str)
    except ValueError:
        return None
    if not isinstance(payload, dict) or "response" not in payload:
        return None
    options = _coerce_ask_options(payload.get("options"))
    if options is None and tool_args:
        options = _coerce_ask_options(tool_args.get("options"))
    response = str(payload.get("response", ""))
    if payload.get("timed_out") is True:
        response = f"(no answer within {payload.get('waited_seconds', '?')}s)"
    return (
        str(payload.get("prompt", "")),
        response,
        options,
    )


def _fetch_url_count_summary(result_content: str) -> str:
    """Count the fetched document, not the one-line JSON envelope.

    ``fetch_url`` returns ``json.dumps({url, content, save_path})`` with no
    indent, so ``splitlines()`` on the tool result is always 1.
    """
    text = str(result_content).strip()
    if not text:
        return ""
    content = text
    truncated = False
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        raw = payload.get("content")
        if isinstance(raw, str):
            content = raw
            truncated = raw.endswith("... (content truncated)")
        error = payload.get("error")
        if error and not str(content).strip():
            return str(error).replace("\n", " ").strip()
    n = len(str(content).splitlines()) if str(content).strip() else 0
    if n == 0:
        return "empty"
    label = "1 line" if n == 1 else f"{n} lines"
    if truncated:
        label += ", truncated"
    return label


class StreamDisplayManager:
    """Manages CLI output display state for streaming responses."""

    # Subagent rendering verbosity. Three explicit modes (see PR notes):
    #   "all"     — default. Show ``tool_started`` only (one line per call,
    #               consecutive same-tool dedup, ``[N]`` prefix when multiple
    #               subagents are concurrently active). Final response shown.
    #   "verbose" — also show ``tool_completed`` with elapsed time.
    #   "off"     — silent during execution; only the final response summary
    #               at ``subagent.end`` is shown.
    SUBAGENT_VERBOSITIES = ("all", "verbose", "off")

    def __init__(self, console_instance, subagent_verbosity: str = "all",
                 work_dir: Optional[Path] = None,
                 on_live_change: Optional[Callable[[], None]] = None,
                 model_resolver: Optional[Callable[[str, dict], Optional[str]]] = None):
        self.console = console_instance
        # Display-only: maps (tool_name, tool_args) to the model the call will
        # run, so the ``task`` call line can name it. Supplied
        # by the CLI (``Agent.describe_tool_model``); None in tests and in the
        # SDK path, where the label is simply left off.
        self._model_resolver = model_resolver
        configured_work_dir = (work_dir or Path.cwd()).expanduser().absolute()
        self._work_dir_input = configured_work_dir
        self._work_dir = configured_work_dir.resolve()
        self._raw_console = console_instance
        self._assistant_console = console_instance
        self._term_width = min(console_instance.width or 80, 120)
        if subagent_verbosity not in self.SUBAGENT_VERBOSITIES:
            subagent_verbosity = "all"
        self._subagent_verbosity = subagent_verbosity
        self._cli_markdown_mode = str(get_setting("cli_markdown", "auto") or "auto").lower()
        if self._cli_markdown_mode not in {"off", "auto", "on"}:
            self._cli_markdown_mode = "auto"
        self._turn_started_at = None
        # Populated by ``finalize()`` from its kwargs, then read back by
        # ``_build_turn_summary()``. Kept as instance state (rather than
        # threaded as params through the render helper) because the summary
        # is built inside ``finalize`` after the last render step and it's
        # cleaner than yet another positional-args tuple.
        self._summary_turn_no: int | None = None
        self._summary_delta_tokens: int | None = None
        self._summary_delta_cost_usd: float | None = None
        self._summary_usage: ProviderUsageSummary | None = None
        self._thinking_buffer = ""
        self._thinking_console = None
        self.on_live_change = on_live_change
        self.reset()

    def reset(self):
        """Reset state for a new response."""
        self.in_thinking = False
        self.thinking_shown = False
        self.tool_count = 0
        self.in_tool_section = False
        self.response_started = False
        self.has_content_output = False
        self._response_buffer = []
        # Buffer for the CURRENT response segment — the run of assistant text
        # since the last boundary (tool call / thinking start) or turn start.
        # Complete Markdown blocks are committed live; the incomplete tail is
        # flushed by ``_flush_segment`` at the next thinking/tool boundary, or
        # by ``finalize`` when it is the final answer.
        self._segment_text = ""
        self._committed_len = 0
        self._turn_started_at = None
        # Populated by ``finalize()`` from its kwargs, then read back by
        # ``_build_turn_summary()``. Kept as instance state (rather than
        # threaded as params through the render helper) because the summary
        # is built inside ``finalize`` after the last render step and it's
        # cleaner than yet another positional-args tuple.
        self._summary_turn_no: int | None = None
        self._summary_delta_tokens: int | None = None
        self._summary_delta_cost_usd: float | None = None
        self._summary_usage: ProviderUsageSummary | None = None
        self._thinking_buffer = ""
        self._thinking_console = None
        # Set of "task" tool_call_ids (or just a counter) for which we have
        # already streamed live subagent steps; the after-completion summary
        # in display_tool_result() should be suppressed in that case.
        self._subagent_live_shown = 0
        # Per-run state for batch prefixes + consecutive-tool dedup.
        # ``_subagent_index`` maps run_id → 1-based slot. Slots are reclaimed
        # at ``subagent.end`` so a long-lived parent can run many batches
        # without leaking. ``_subagent_last_tool`` stores the previous
        # (tool_name, info) per run_id to suppress consecutive duplicates
        # (e.g. an agent retrying the same read_file call).
        self._subagent_index: "OrderedDict[str, int]" = OrderedDict()
        self._subagent_last_tool: Dict[str, tuple] = {}
        self._next_subagent_slot: int = 0
        # File content captured at write-tool START time (before mutation) so
        # completion can render one real old→new file diff. Keyed by tool call
        # ID when available, otherwise by the raw file_path argument.
        self._write_old: Dict[str, Optional[str]] = {}
        # apply_patch can mutate several files atomically, so retain every
        # target's action and pre-call content for one combined real diff.
        self._patch_old: Dict[str, List[Tuple[str, str, Optional[str]]]] = {}
        # Insertion-ordered live tool blocks. Unfinished ones render in the
        # prompt_toolkit window; a finished prefix is flushed as whole
        # call+result blocks so a sibling cannot split execute's call from
        # its body. See ``LiveToolStore``.
        self._live = LiveToolStore()
        self._flushed_ids: set = set()
        # Truncated blocks are cleared at the start of each user turn in
        # display_user_message(), NOT here. Clearing here would wipe the
        # user's just-remembered long query (display_user_message runs before
        # the manager is created), which used to make Ctrl+O show only tool
        # results and never the folded query.

    def _print_plain(self, text: str) -> None:
        for line in text.split("\n"):
            self._assistant_console.print(line, highlight=False, markup=False)

    def _print_markdown(self, text: str) -> None:
        if not text.strip():
            return
        md_width = max(20, (self._raw_console.width or 80) - 4)
        self._assistant_console.print(Markdown(text), width=md_width)

    def _flush_committed_markdown(self) -> None:
        """Print complete Markdown blocks; leave the incomplete tail buffered."""
        if not self._should_render_markdown(self._segment_text):
            return
        pending = self._segment_text[self._committed_len:]
        boundary = _safe_commit_end(pending)
        if boundary <= 0:
            return
        self._print_markdown(pending[:boundary])
        self._committed_len += boundary

    def _flush_segment(self):
        """Emit whatever of the current segment is still buffered, then reset.

        Called at every boundary that produces its own live output —
        ``start_thinking`` and ``start_tool_section``. Reaching such a
        boundary proves the preceding assistant text was a *mid-turn
        preamble* (not the final answer), so we print it now, right before
        the thinking / tool output, preserving the LLM's native emission
        order. Complete Markdown blocks may already have been committed;
        only the remainder is flushed here.
        """
        if not self._segment_text:
            return
        remaining = self._segment_text[self._committed_len:]
        if remaining:
            if self._should_render_markdown("".join(self._response_buffer)):
                self._print_markdown(remaining)
            else:
                self._print_plain(remaining)
        self._segment_text = ""
        self._committed_len = 0

    def start_thinking(self):
        """Start thinking section."""
        if not self.thinking_shown:
            # Any assistant text buffered before this thinking block is a
            # mid-turn preamble (the model spoke, then thought). Flush it as
            # plain text FIRST so it appears above the thinking, matching the
            # LLM's native ``text → thinking`` emission order instead of being
            # held back until the next tool call.
            self._flush_segment()
            self._raw_console.print()
            self.thinking_shown = True
            self.in_thinking = True

    def stream_thinking(self, content: str):
        """Stream thinking content with line-buffered output."""
        self._thinking_buffer += content
        while "\n" in self._thinking_buffer:
            line, self._thinking_buffer = self._thinking_buffer.split("\n", 1)
            self._raw_console.print(line, style="italic dim magenta", highlight=False, markup=False)

    def end_thinking(self):
        """End thinking section."""
        if self.in_thinking:
            # Flush thinking buffer
            if self._thinking_buffer:
                self._raw_console.print(self._thinking_buffer, style="italic dim magenta", highlight=False, markup=False)
                self._thinking_buffer = ""
            self.in_thinking = False
            self.response_started = False

    def start_tool_section(self):
        """Start tool section.

        Tool calls are part of the assistant's response, so they must render
        UNDER the ``╭─ Response ─╮`` header exactly like the text does. When a
        turn leads with a tool call and no preamble text (very common — the
        model often goes straight to a tool), the box hasn't been opened yet,
        so open it here. Without this the *first* tool call prints bare above
        the box while later tool calls (which follow some text) sit inside it —
        the sporadic first-tool-before-response inconsistency.
        """
        if not self.in_tool_section:
            if self.in_thinking:
                self.end_thinking()
            # Any assistant text buffered so far is now known to be a
            # mid-turn preamble (the model paused to call a tool). Flush
            # it to the screen as plain text so the user can read what the
            # model said before the tool call runs.
            self._flush_segment()
            if not self.response_started:
                self.console.print()
                if self._turn_started_at is None:
                    self._turn_started_at = time.monotonic()
                self.response_started = True
            elif self.has_content_output:
                self.console.print()
            self.in_tool_section = True

    def display_tool(self, tool_name: str, tool_args: dict,
                     tool_call_id: Optional[str] = None):
        """Register a live tool block. Nothing is printed to scrollback yet.

        Every tool call counts toward the per-turn total reported in the closing
        separator (``… · N tools``), INCLUDING read-only / write-diff tools whose
        call line is deferred to completion. Otherwise a turn that only ran
        ``read_file`` / ``grep`` / ``write_file`` etc. would show "0 tools" and
        confuse the user — the visible tool calls and the reported count must
        agree.

        The running call is shown in the prompt_toolkit live window. Scrollback
        receives the whole block (call + result, or a merged one-liner for
        ``_DEFERRED_TOOLS`` / write-diff) only when this block is at the head
        of the finished prefix.
        """
        # Count every tool call up front, before any deferred-print early
        # return, so the turn summary's "N tools" matches what the user saw.
        self.tool_count += 1
        tc_id = tool_call_id or f"_anon:{self.tool_count}"
        if tool_name == "apply_patch":
            self._capture_patch_before_call(tool_args, tc_id)
        elif tool_name in self._WRITE_DIFF_TOOLS:
            self._capture_file_before_call(tool_name, tool_args, tc_id)
        # Flush any preamble now so live tools don't sit above unspoken text.
        # Do not print a spacer/call line — tests and the live window both
        # require start to be silent.
        if self.in_thinking:
            self.end_thinking()
        self._flush_segment()
        if self._turn_started_at is None:
            self._turn_started_at = time.monotonic()
        self._live.start(tc_id, tool_name, tool_args or {})
        self._notify_live()

    def compose_live(self, spinner: str = "⠋") -> List[str]:
        """Plain-text rows for the prompt_toolkit live window (capped)."""
        lines: List[str] = []
        width = max(40, int(getattr(self.console, "width", 80) or 80))
        for block in self._live.blocks():
            spin = spinner if not block.finished else "✓"
            icon = TOOL_ICONS.get(block.tool_name, TOOL_ICONS["default"])
            params = self._format_call(block.tool_name, block.tool_args)
            head = f"  {spin} [{tool_category(block.tool_name)}] {icon} {block.tool_name}"
            if block.tool_name == "execute" and params:
                wrap_width = max(24, width - len(head) - 1)
                wrapped = _wrap_command_lines(params, wrap_width)
                shown = wrapped[:LIVE_EXECUTE_WRAP_ROWS]
                omitted = len(wrapped) - len(shown)
                if shown:
                    lines.append(f"{head} {shown[0]}")
                    lines.extend(f"     {extra}" for extra in shown[1:])
                else:
                    lines.append(head)
                if omitted:
                    lines.append(f"     … +{omitted} lines")
            else:
                if "\n" in params:
                    params = params.split("\n", 1)[0] + "…"
                if len(params) > 80:
                    params = params[:77] + "..."
                if params:
                    head += f" {params}"
                lines.append(head)
            for sub in block.sub_lines:
                plain = _strip_rich_markup(sub)
                if len(plain) > 80:
                    plain = plain[:77] + "..."
                lines.append(f"     {plain}")
        if len(lines) <= LIVE_MAX_ROWS:
            return lines
        hidden = len(lines) - (LIVE_MAX_ROWS - 1)
        return lines[: LIVE_MAX_ROWS - 1] + [f"  … +{hidden} more"]

    def _notify_live(self) -> None:
        if self.on_live_change is not None:
            self.on_live_change()

    def _format_call(self, tool_name: str, tool_args: dict) -> str:
        """``format_tool_display`` plus the model this call will run.

        The resolver is optional and one call line must never fail because a
        model could not be named — a raising resolver would take the whole
        turn's rendering with it, so a miss just means no label.
        """
        return format_tool_display(
            tool_name, tool_args, work_dir=self._work_dir_input,
            model_label=self._model_label(tool_name, tool_args),
        )

    def _model_label(self, tool_name: str, tool_args: dict) -> Optional[str]:
        """Model this call will run, when the session can say.

        Asked only for the tools that print it. Resolution is not free — it
        reads config.yaml — and this runs on every live-window repaint.
        """
        if self._model_resolver is None or tool_name not in HANDOFF_TOOLS:
            return None
        try:
            return self._model_resolver(tool_name, tool_args or {})
        except Exception:
            return None

    def _match_live(self, tool_name: str, tool_call_id: Optional[str]) -> Optional[str]:
        if tool_call_id and tool_call_id in self._live:
            return tool_call_id
        if tool_call_id:
            return None
        return self._live.find_unfinished(tool_name)

    def _drain_live_prefix(self) -> None:
        for block in self._live.drain_prefix():
            self._flush_live_block(block)
        self._notify_live()

    def abandon_live(self) -> None:
        """Flush leftover live blocks on cancel / turn end (call line only if unfinished)."""
        leftover = self._live.drain_all()
        if not leftover:
            self._notify_live()
            return
        for block in leftover:
            self._flush_live_block(block, unfinished=not block.finished)
        self._notify_live()

    def _flush_live_block(self, block: LiveToolBlock, *, unfinished: bool = False) -> None:
        """Print one whole tool block to scrollback: call then result, in order."""
        self._flushed_ids.add(block.tool_call_id)
        self.start_tool_section()
        tool_name = block.tool_name
        tool_args = block.tool_args
        if unfinished:
            _display_tool_impl(
                self._assistant_console, tool_name, tool_args, self.tool_count,
                tool_call_id=block.tool_call_id, work_dir=self._work_dir_input,
                model_label=self._model_label(tool_name, tool_args),
            )
            return
        result = block.result
        if result is None:
            _display_tool_impl(
                self._assistant_console, tool_name, tool_args, self.tool_count,
                tool_call_id=block.tool_call_id, work_dir=self._work_dir_input,
                model_label=self._model_label(tool_name, tool_args),
            )
            return
        elapsed_str = self._fmt_elapsed(result.elapsed, tool_name=tool_name)
        if tool_name in self._DEFERRED_TOOLS:
            self._display_deferred_merged(
                tool_name, result.tool_args or tool_args, result.content,
                result.is_error, elapsed_str,
            )
            return
        if tool_name == "apply_patch":
            self._display_patch_summary(
                result.content, result.is_error, elapsed_str,
                result.tool_args or tool_args, block.tool_call_id,
                result.tool_display_meta,
            )
            return
        if tool_name in self._WRITE_DIFF_TOOLS:
            self._display_write_merged(
                tool_name, result.tool_args or tool_args, result.content,
                result.is_error, elapsed_str, block.tool_call_id,
                result.tool_display_meta,
            )
            return
        _display_tool_impl(
            self._assistant_console, tool_name, tool_args, self.tool_count,
            tool_call_id=block.tool_call_id, work_dir=self._work_dir_input,
            model_label=self._model_label(tool_name, tool_args),
        )
        for line in block.sub_lines:
            self._assistant_console.print(line)
        self._emit_tool_result(
            tool_name,
            result.content,
            is_error=result.is_error,
            elapsed=result.elapsed,
            tool_args=result.tool_args or tool_args,
            tool_call_id=block.tool_call_id,
            tool_display_meta=result.tool_display_meta,
        )

    def _resolve_diff_path(self, raw_path: str) -> Path:
        """Resolve display-only paths against the file tool's work directory."""
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = self._work_dir / path
        return path

    def _display_path(self, raw_path: str) -> str:
        """Return a normalized path relative to the configured work directory."""
        if not raw_path:
            return ""
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = self._work_dir_input / path
        lexical_path = Path(os.path.abspath(path))
        for work_root in (self._work_dir_input, self._work_dir):
            try:
                return lexical_path.relative_to(work_root).as_posix()
            except ValueError:
                continue
        # Outside the work dir: keep the path the caller wrote, not the
        # basename. Collapse ``..`` lexically (``normpath``) but never
        # ``resolve`` — on macOS that turns /tmp into /private/tmp. Matches
        # tool_format._shorten_path so the two renderers agree.
        if str(raw_path).startswith("~"):
            return str(raw_path)
        if not Path(raw_path).expanduser().is_absolute():
            # A relative path that escaped the root (``../sibling/x.py``) reads
            # better as written than re-anchored to an absolute one.
            return str(raw_path)
        return Path(os.path.normpath(path)).as_posix()

    def _shorten_workdir_text(self, content: str) -> str:
        """Replace absolute work-dir paths in tool output with relative paths."""
        roots = {str(self._work_dir_input), str(self._work_dir)}
        shortened = content
        for root in sorted(roots, key=len, reverse=True):
            if shortened == root:
                shortened = "."
            else:
                shortened = shortened.replace(root + os.sep, "")
        return shortened

    @staticmethod
    def _read_diff_path(path: Path) -> Optional[str]:
        """Read a small text file for display-only diffing."""
        try:
            if path.is_file() and path.stat().st_size < 512_000:
                return path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            pass
        return None

    def _capture_file_before_call(self, tool_name: str, tool_args: dict,
                                  tool_call_id: Optional[str] = None) -> None:
        """Capture a write target before execution for a real result diff."""
        fp = tool_args.get("file_path")
        if not fp:
            return
        key = tool_call_id or str(fp)
        path = self._resolve_diff_path(str(fp))
        self._write_old[key] = self._read_diff_path(path) if path.exists() else ""

    def _capture_patch_before_call(self, tool_args: dict,
                                   tool_call_id: Optional[str] = None) -> None:
        """Capture every apply_patch target before its atomic mutation."""
        patch = tool_args.get("patch")
        if not isinstance(patch, str):
            return
        try:
            operations = parse_patch_envelope(patch)
        except ValueError:
            return
        key = tool_call_id or patch
        self._patch_old[key] = [
            (
                operation.path,
                operation.action,
                None if operation.action == "add" else self._read_diff_path(
                    self._resolve_diff_path(operation.path)
                ),
            )
            for operation in operations
        ]

    # Per-tool minimum display time (seconds). ``execute`` gets a higher bar:
    # compiles/test runs legitimately take seconds, so anything under 10s
    # isn't worth reporting.
    _MIN_ELAPSED_DISPLAY = {"execute": 10.0}
    _MIN_ELAPSED_DEFAULT = 1.0

    @classmethod
    def _fmt_elapsed(cls, elapsed: Optional[float], tool_name: Optional[str] = None) -> str:
        """Format elapsed seconds; fast calls render nothing.

        Only SLOW tool calls surface a duration — a fast ``grep`` /
        ``read_file`` reporting ``(13ms)`` is pure noise. Cutoffs are per-tool
        (``_MIN_ELAPSED_DISPLAY``, default 1s); ``execute`` hides anything
        under 10s.

        - None / negative → ''            (no measurement available)
        - < cutoff        → ''            (fast — not worth reporting)
        - < 10s           → ' (N.NNs)'    e.g. ' (1.23s)'
        - >= 10s          → ' (N.Ns)'     e.g. ' (12.3s)'
        """
        cutoff = cls._MIN_ELAPSED_DISPLAY.get(tool_name or "", cls._MIN_ELAPSED_DEFAULT)
        if elapsed is None or elapsed < cutoff:
            return ""
        if elapsed < 10.0:
            return f" ({elapsed:.2f}s)"
        return f" ({elapsed:.1f}s)"

    @staticmethod
    def _result_count_summary(tool_name: str, result_content: str) -> str:
        """One-word count summary for a deferred read-only tool's result."""
        if tool_name == "fetch_url":
            return _fetch_url_count_summary(result_content)
        if not result_content:
            return "no matches" if tool_name == "grep" else ""
        # read_file appends a "[Showing lines A-B of N total lines]" footer
        # only when truncated; the span encodes the exact content returned,
        # so count from that rather than the wrapped string (which would
        # inflate the number with the footer line). Anchor to the FINAL line
        # and the "[Showing lines" prefix — a bare "N-M" search can
        # false-match identical text in file content.
        if tool_name == "read_file":
            lines = str(result_content).rstrip().splitlines()
            if lines and re.match(r"\[File metadata: .+\]$", lines[-1]):
                lines = lines[:-1]
                while lines and lines[-1] == "":
                    lines = lines[:-1]
            tail = lines[-1] if lines else ""
            m = re.match(r"\[Showing lines (\d+)-(\d+) of \d+ total lines\]$", tail)
            if m:
                # Clamp reads past EOF (range start > end) to 0.
                n = max(0, int(m.group(2)) - int(m.group(1)) + 1)
                return f"{n} lines"
            # Empty file or past-EOF offset: a one-line notice, not numbered content.
            if re.match(r"^(?:File is empty:|Offset \d+ is beyond end of file:)", str(result_content)):
                return "0 lines"
            n = len(lines)
            return f"{n} lines" if n else ""
        n = len(str(result_content).splitlines())
        if n == 0:
            return "no matches" if tool_name == "grep" else ""
        if tool_name == "grep":
            return f"{n} lines"
        if tool_name == "glob":
            return f"{n} files"
        if tool_name == "web_search":
            return f"{n} results"
        return f"{n} lines"

    def _display_deferred_merged(self, tool_name: str, tool_args: dict,
                                 result_content: str, is_error: bool,
                                 elapsed_str: str) -> None:
        """Print the single merged line for a deferred read-only tool.

        Format: ``  {icon} {name} {params} - {count} {elapsed}``
        (errors surface a truncated message instead of the count).
        """
        icon = TOOL_ICONS.get(tool_name, TOOL_ICONS["default"])
        params = self._format_call(tool_name, tool_args)
        line = f"  {icon} [bold magenta]{tool_name}[/bold magenta]"
        if params:
            line += f" [dim]{rich_escape(params)}[/dim]"
        if is_error:
            err = str(result_content).replace("\n", " ").strip()
            line += f" [dim]- error: {rich_escape(err)}{elapsed_str}[/dim]"
        else:
            summary = self._result_count_summary(tool_name, result_content)
            if summary:
                line += f" [dim]- {summary}{elapsed_str}[/dim]"
            else:
                line += f" [dim]{elapsed_str}[/dim]"
        self._assistant_console.print(line)

    def _display_patch_summary(self, result_content: str, is_error: bool,
                               elapsed_str: str, tool_args: dict,
                               tool_call_id: Optional[str] = None,
                               tool_display_meta: Optional[dict] = None) -> None:
        """Render apply_patch as one summary plus its real multi-file diff."""
        icon = TOOL_ICONS.get("apply_patch", TOOL_ICONS["default"])
        content = self._shorten_workdir_text(str(result_content).strip())
        key = tool_call_id or tool_args.get("patch", "")
        old_files = self._patch_old.pop(key, [])
        changes = (tool_display_meta or {}).get("files") or []
        raw_paths = [str(change.get("path") or "") for change in changes if change.get("path")]
        if not raw_paths:
            raw_paths = [raw_path for raw_path, _, _ in old_files]
        if not raw_paths:
            raw_paths = patch_file_paths(str(tool_args.get("patch", "") or ""))
        path_part = ", ".join(
            p for p in (self._display_path(raw) for raw in raw_paths) if p
        )
        line = f"  {icon} [bold magenta]apply_patch[/bold magenta]"
        if path_part:
            line += f" [dim]{rich_escape(path_part)}[/dim]"
        if is_error:
            self._assistant_console.print(line + f" [dim]- error{elapsed_str}[/dim]")
            # Preflight reports name the failing file/hunk at the head — show
            # every line, no tail window.
            self._display_full_result_lines(
                content.splitlines() or ["Unknown patch error"],
                is_error=True, elapsed_str="",
            )
            return

        summary, _, details = content.partition("\n")
        summary = re.sub(r"^Successfully applied patch to ", "Edited ", summary)
        self._assistant_console.print(
            line + f" [dim]- {rich_escape(summary)}{elapsed_str}[/dim]"
        )
        if changes:
            files = [
                (change.get("path", ""), change.get("action", "update"),
                 change.get("before"), change.get("after"))
                for change in changes
            ]
        else:
            files = [
                (raw_path, action, old_content,
                 "" if action == "delete" else self._read_diff_path(self._resolve_diff_path(raw_path)))
                for raw_path, action, old_content in old_files
            ]
        diffs = []
        for raw_path, action, old_content, new_content in files:
            if action == "add" and old_content is None:
                old_content = ""
            if action == "delete" and new_content is None:
                new_content = ""
            diff_text = build_file_diff(
                old_content,
                new_content,
                self._display_path(raw_path),
            )
            if diff_text:
                diffs.append(diff_text)
        if diffs:
            self._assistant_console.print(
                Syntax("\n".join(diffs) + "\n", "diff", theme="monokai",
                       line_numbers=False, word_wrap=True)
            )
            return

        detail_lines = details.splitlines()
        file_lines = []
        while detail_lines and re.match(r"^[MAD] .+ \(\+\d+ -\d+\)$", detail_lines[0]):
            file_lines.append(detail_lines.pop(0))
        for index, file_line in enumerate(file_lines):
            branch = "└" if index == len(file_lines) - 1 else "├"
            self._assistant_console.print(
                f"    {branch} {file_line}", style="dim", highlight=False, markup=False
            )
        if detail_lines:
            self._assistant_console.print(
                "\n".join(detail_lines), style="dim", highlight=False, markup=False
            )

    def _display_write_merged(self, tool_name: str, tool_args: dict,
                              result_content: str, is_error: bool,
                              elapsed_str: str,
                              tool_call_id: Optional[str] = None,
                              tool_display_meta: Optional[dict] = None) -> None:
        """One summary line + the FULL old→new diff for write_file.

        Keeps the existing created/updated line-count summary and renders the
        same git-style real-file diff. For a brand-new file the
        old side is empty. Successful diffs are never folded.
        """
        icon = TOOL_ICONS.get(tool_name, TOOL_ICONS["default"])
        raw_path = str(tool_args.get("file_path", ""))
        display_path = self._display_path(raw_path)
        new_content = str(tool_args.get("content", ""))
        result_str = str(result_content)
        key = tool_call_id or tool_args.get("file_path", "")
        old_content = self._write_old.pop(key, None)

        line = f"  {icon} [bold magenta]{tool_name}[/bold magenta]"
        if display_path:
            line += f" [dim]{rich_escape(display_path)}[/dim]"
        if is_error:
            line += f" [dim]- error{elapsed_str}[/dim]"
            self._assistant_console.print(line)
            err_lines = self._shorten_workdir_text(result_str).strip().splitlines() or [""]
            self._display_full_result_lines(err_lines, is_error=True, elapsed_str="")
            return

        changes = (tool_display_meta or {}).get("files") or []
        if changes:
            change = changes[0]
            old_content = change.get("before")
            new_content = change.get("after")
            display_path = self._display_path(str(change.get("path") or raw_path))
        if old_content is None and changes and changes[0].get("action") == "add":
            old_content = ""
        diff_text = build_file_diff(old_content, new_content, display_path)
        n_lines = len(new_content.splitlines())
        verb = "created" if "Created" in result_str else "updated"
        unit = "line" if n_lines == 1 else "lines"
        line += f" [dim]- ✓ {verb} {n_lines} {unit}{elapsed_str}[/dim]"
        self._assistant_console.print(line)
        if not diff_text:
            return
        # Render the FULL diff so the user always sees the complete file change,
        # never folded behind Ctrl+O. word_wrap keeps long single lines (e.g.
        # CHANGELOG entries) from being cropped at the console edge.
        self._assistant_console.print(Syntax(diff_text + "\n", "diff", theme="monokai",
                                  line_numbers=False, word_wrap=True))

    # Read-only tools whose call line is deferred to completion so the call
    # line and result summary collapse into ONE line, e.g.
    # ``  🔎 grep 'pat' in path - 5 lines``. No separate result footer.
    _DEFERRED_TOOLS = frozenset({"glob", "grep", "read_file", "web_search", "fetch_url"})

    # Single-file write tools: call line is deferred to completion and rendered
    # as one summary line plus the real pre/post unified diff. apply_patch is
    # handled separately from the executor's multi-file result summary.
    _WRITE_DIFF_TOOLS = frozenset({"write_file"})

    # Tools whose success result is pure noise on success. The call line itself
    # already tells the user what happened; errors are still surfaced.
    _SUPPRESS_RESULT_TOOLS = frozenset({"write_todos"})

    # wait: short multi-line status
    # whose Log:/Command:/path lines must stay intact. Never fold behind Ctrl+O
    # or the default 120-char ellipsis. ``task`` is NOT here — its result is
    # JSON with a live-stream dedup path (``_display_task_result``).
    _FULL_RESULT_TOOLS = frozenset({"wait"})

    # Human-in-the-loop. Their result is the only durable record of the
    # exchange — the question widget lives in the prompt_toolkit layout and is
    # gone the moment the user answers — so it replays both sides in full.
    _ASK_USER_TOOLS = frozenset({"ask_user_question"})

    # Max result lines shown inline before folding (per-tool overrides below).
    _DEFAULT_MAX_RESULT_LINES = 4
    # execute: show up to this many lines inline; beyond that, a tail-only
    # window (codex-style) with the head collapsed into a single dim hint
    # line — the tail carries the command's final status / exception, which
    # is what the user needs at a glance.
    _EXECUTE_MAX_INLINE_LINES = 10
    _EXECUTE_TAIL_LINES = 6
    _EXECUTE_ERROR_TAIL_LINES = 12
    _EXECUTE_DIAGNOSTIC_TAIL_LINES = 8

    def display_tool_result(self, tool_name: str, result_content: str,
                            is_error: bool = False, elapsed: Optional[float] = None,
                            tool_args: Optional[dict] = None,
                            tool_call_id: Optional[str] = None,
                            tool_display_meta: Optional[dict] = None):
        """Finish a live block and prefix-flush whole blocks to scrollback.

        Callers that never called ``display_tool`` (unit tests rendering one
        result at a time) still take the immediate-print path.
        """
        if tool_call_id and tool_call_id in self._flushed_ids:
            return
        matched = self._match_live(tool_name, tool_call_id)
        if matched is not None:
            if matched in self._flushed_ids:
                return
            self._live.finish(
                matched,
                LiveToolResult(
                    content="" if result_content is None else str(result_content),
                    is_error=is_error,
                    elapsed=elapsed,
                    tool_args=tool_args,
                    tool_display_meta=tool_display_meta,
                ),
            )
            self._drain_live_prefix()
            return
        if len(self._live) > 0:
            # Result id did not match any live start. Print call+result now so
            # the body cannot land before a later abandon_live call line.
            self._flush_live_block(
                LiveToolBlock(
                    tool_call_id=tool_call_id or f"_orphan:{self.tool_count}",
                    tool_name=tool_name,
                    tool_args=dict(tool_args) if tool_args else {},
                    finished=True,
                    result=LiveToolResult(
                        content="" if result_content is None else str(result_content),
                        is_error=is_error,
                        elapsed=elapsed,
                        tool_args=tool_args,
                        tool_display_meta=tool_display_meta,
                    ),
                )
            )
            return
        self._emit_tool_result(
            tool_name, result_content, is_error=is_error, elapsed=elapsed,
            tool_args=tool_args, tool_call_id=tool_call_id,
            tool_display_meta=tool_display_meta,
        )

    def _emit_tool_result(self, tool_name: str, result_content: str,
                          is_error: bool = False, elapsed: Optional[float] = None,
                          tool_args: Optional[dict] = None,
                          tool_call_id: Optional[str] = None,
                          tool_display_meta: Optional[dict] = None):
        """Render a tool result body. The live path prints the call line first."""
        elapsed_str = self._fmt_elapsed(elapsed, tool_name=tool_name)

        if tool_name in self._DEFERRED_TOOLS:
            self.start_tool_section()
            self._display_deferred_merged(
                tool_name, tool_args or {}, result_content, is_error, elapsed_str
            )
            return

        if tool_name == "apply_patch":
            self.start_tool_section()
            self._display_patch_summary(
                result_content, is_error, elapsed_str, tool_args or {}, tool_call_id,
                tool_display_meta,
            )
            return

        if tool_name in self._WRITE_DIFF_TOOLS:
            self.start_tool_section()
            self._display_write_merged(
                tool_name, tool_args or {}, result_content, is_error,
                elapsed_str, tool_call_id, tool_display_meta
            )
            return

        # Suppress noisy success results; the call line is enough.
        if tool_name in self._SUPPRESS_RESULT_TOOLS and not is_error:
            return

        if not result_content:
            self._assistant_console.print(f"    [dim]⎿ done{elapsed_str}[/dim]")
            return

        if tool_name in {"task", "send_input", "stop_task", "get_task_result"}:
            self._display_task_result(result_content, is_error, tool_name=tool_name)
            return

        result_str = _strip_internal_tool_notices(str(result_content))

        if tool_name in ("grep", "glob", "execute", "read_file"):
            cwd = str(Path.cwd())
            if cwd in result_str:
                result_str = result_str.replace(cwd + "/", "").replace(cwd, ".")

        if tool_name == "supervise":
            self._display_supervise_result(result_str, is_error=is_error, elapsed_str=elapsed_str)
            return

        lines = result_str.splitlines()

        # execute: foreground uses a tail-only window; background start text is
        # status + Log: path (same class as wait) and goes FULL.
        if tool_name == "execute":
            if _is_background_execute(tool_args, result_str):
                self._display_full_result_lines(lines, is_error=is_error, elapsed_str=elapsed_str)
                return
            exit_code = (tool_display_meta or {}).get("exit_code")
            is_diagnostics = exit_code is not None and exit_code != 0 and not is_error
            if is_error:
                tail = self._EXECUTE_ERROR_TAIL_LINES
            elif is_diagnostics:
                tail = self._EXECUTE_DIAGNOSTIC_TAIL_LINES
            else:
                tail = self._EXECUTE_TAIL_LINES
            command = str((tool_args or {}).get("command") or "")
            stash_key = f"execute:{tool_call_id}" if tool_call_id else None
            self._display_tail_window(
                lines, tail,
                inline=self._EXECUTE_MAX_INLINE_LINES,
                prefix="    ⎿ ", cont_prefix="      ",
                style="dim red" if is_error else "dim yellow" if is_diagnostics else "dim",
                error_prefix="    ⎿ ⚠ " if (is_error or is_diagnostics) else None,
                truncated_title="execute",
                full_content=format_execute_expand(command, result_str),
                elapsed_str=elapsed_str,
                stash_key=stash_key,
            )
            if stash_key:
                # Command was folded earlier but this result fit inline —
                # attach the output to that block so Ctrl+O is one exchange.
                remember_truncated(
                    "execute",
                    format_execute_expand(command, result_str),
                    key=stash_key,
                    only_replace=True,
                )
            return

        if tool_name in self._FULL_RESULT_TOOLS:
            self._display_full_result_lines(lines, is_error=is_error, elapsed_str=elapsed_str)
            return

        if tool_name in self._ASK_USER_TOOLS and not is_error:
            exchange = _parse_ask_user_exchange(result_str, tool_args)
            if exchange is not None:
                self._display_ask_user_exchange(*exchange, elapsed_str=elapsed_str)
                return

        if is_error:
            # Every tool except execute emits single-message errors whose cause
            # sits at the START — show the whole thing. execute keeps its tail
            # window because command output can be arbitrarily long.
            self._display_full_result_lines(lines, is_error=True, elapsed_str=elapsed_str)
            return

        style = "dim"
        prefix = "    ⎿ "
        cont_prefix = "      "

        max_lines = self._DEFAULT_MAX_RESULT_LINES
        max_line_width = 120

        display_lines = lines[:max_lines]
        for i, line in enumerate(display_lines):
            if len(line) > max_line_width:
                line = line[:max_line_width - 3] + "..."
            p = prefix if i == 0 else cont_prefix
            self._assistant_console.print(
                f"{p}{line}", style=style, highlight=False, markup=False
            )

        remaining = len(lines) - max_lines
        if remaining > 0:
            self._assistant_console.print(
                f"{cont_prefix}... ({remaining} more lines · Ctrl+O to expand)", style="dim italic"
            )
            brief = self._format_call(tool_name, tool_args or {})
            header = f"{tool_name} {brief}".rstrip()
            remember_truncated(
                f"Tool output · {tool_name}",
                f"{header}\n\n{result_str}" if header else result_str,
            )
        if elapsed_str:
            self._assistant_console.print(f"{cont_prefix}{elapsed_str.lstrip()}", style="dim")

    # supervise digests are ordered panels (header → status → active monitors →
    # settled → recent events → file paths). The generic path folds them to four
    # clipped lines, which hides every monitor row — the whole point of the call.
    _SUPERVISE_MAX_LINES = 60
    _SUPERVISE_MAX_WIDTH = 160

    def _display_supervise_result(self, result_str: str, *, is_error: bool, elapsed_str: str) -> None:
        """Render a supervise digest as a panel, folding only beyond 60 lines."""
        lines = result_str.splitlines()
        if is_error:
            self._display_full_result_lines(lines, is_error=True, elapsed_str=elapsed_str)
            return
        prefix = "    ⎿ "
        cont_prefix = "      "
        shown = lines[: self._SUPERVISE_MAX_LINES]
        for i, line in enumerate(shown):
            if len(line) > self._SUPERVISE_MAX_WIDTH:
                line = line[: self._SUPERVISE_MAX_WIDTH - 3] + "..."
            stripped = line.strip()
            style = "dim"
            if stripped.startswith("## "):
                style = "bold"
                line = stripped[3:]
            elif stripped.startswith("### "):
                style = "dim bold"
                line = stripped[4:]
            p = prefix if i == 0 else cont_prefix
            self._assistant_console.print(
                f"{p}{line}", style=style, highlight=False, markup=False
            )
        remaining = len(lines) - len(shown)
        if remaining > 0:
            self._assistant_console.print(
                f"{cont_prefix}... ({remaining} more lines · Ctrl+O to expand)", style="dim italic"
            )
            remember_truncated("Tool output · supervise", result_str)
        if elapsed_str:
            self._assistant_console.print(f"{cont_prefix}{elapsed_str.lstrip()}", style="dim")

    def _display_ask_user_exchange(
        self, prompt: str, response: str,
        options: Optional[List[str]] = None, *, elapsed_str: str
    ) -> None:
        """Replay a human-in-the-loop question and the user's answer, unclipped.

        Both sides go into the transcript so scrolling back weeks later still
        shows what the agent asked and what the user chose to do about it.
        Offered choices belong under Q — without them the answer is an orphan
        label. The answer is the user's own words, printed as typed.
        """
        cont_prefix = "      "
        # Both sides are free text — a model-written question or a typed answer
        # containing "[bold]" is content, not styling, and rich would eat it.
        body_lines = prompt.splitlines() or [""]
        self._assistant_console.print(
            f"    ⎿ Q: {body_lines[0]}", style="dim", highlight=False, markup=False
        )
        for line in body_lines[1:]:
            self._assistant_console.print(
                f"{cont_prefix}   {line}", style="dim", highlight=False, markup=False
            )
        if options:
            for i, opt in enumerate(options, 1):
                self._assistant_console.print(
                    f"{cont_prefix}   {i}. {opt}",
                    style="dim", highlight=False, markup=False,
                )
        answer_lines = response.splitlines() or [""]
        self._assistant_console.print(
            f"{cont_prefix}A: {answer_lines[0]}", style="dim", highlight=False, markup=False
        )
        for line in answer_lines[1:]:
            self._assistant_console.print(
                f"{cont_prefix}   {line}", style="dim", highlight=False, markup=False
            )
        if elapsed_str:
            self._assistant_console.print(f"{cont_prefix}{elapsed_str.lstrip()}", style="dim")

    def _display_full_result_lines(
        self, lines: List[str], *, is_error: bool, elapsed_str: str
    ) -> None:
        """Print every result line without width or line-count truncation."""
        style = "dim"
        prefix = "    ⎿ " if not is_error else "    ⎿ ⚠ "
        cont_prefix = "      "
        for i, line in enumerate(lines):
            p = prefix if i == 0 else cont_prefix
            # Literal text: error messages and status output contain [brackets]
            # that must not be parsed as Rich markup or fuzzy-highlighted.
            self._assistant_console.print(f"{p}{line}", style=style,
                                          markup=False, highlight=False)
        if elapsed_str:
            self._assistant_console.print(f"{cont_prefix}{elapsed_str.lstrip()}", style="dim")

    def _display_tail_window(self, lines: List[str], tail: int,
                             *, inline: int = 0,
                             prefix: str, cont_prefix: str, style: str,
                             error_prefix: Optional[str] = None,
                             truncated_title: str, full_content: str,
                             elapsed_str: str = "",
                             max_line_width: int = 120,
                             stash_key: Optional[str] = None) -> None:
        """Render a tail-only window with the head folded (codex-style).

        Output up to ``inline`` lines is shown in full. Longer output keeps
        only the last ``tail`` lines — the tail carries the command's final
        status / exception, which is what the user needs at a glance — and
        folds the head into one leading dim ``… +N lines (Ctrl+O to expand)``
        hint. The full content is still remembered for Ctrl+O expansion.
        """
        n = len(lines)
        hidden = 0 if n <= inline else max(0, n - tail)
        show = lines[hidden:]

        if hidden > 0:
            self._assistant_console.print(
                f"{error_prefix or prefix}… +{hidden} lines (Ctrl+O to expand)",
                style="dim italic",
            )
            remember_truncated(truncated_title, full_content, key=stash_key)
            first_prefix = cont_prefix
        else:
            first_prefix = error_prefix or prefix

        for i, line in enumerate(show):
            if len(line) > max_line_width:
                line = line[:max_line_width - 3] + "..."
            p = first_prefix if i == 0 else cont_prefix
            self._assistant_console.print(
                f"{p}{line}", style=style, highlight=False, markup=False
            )
        if elapsed_str:
            self._assistant_console.print(f"{cont_prefix}{elapsed_str.lstrip()}", style="dim")
    
    def _display_task_result(self, result_content: str, is_error: bool = False, *, tool_name: str = "task"):
        """Display subagent task result.

        When live subagent events were already streamed via ``handle_event``,
        skip the per-tool summary (avoid duplication) and just print a brief
        execution-summary footer.
        """
        try:
            data = json.loads(result_content)
        except (ValueError, TypeError):
            self._assistant_console.print(
                f"    ⎿ {result_content}", style="dim",
                highlight=False, markup=False,
            )
            return

        # A background submission is a receipt, not a completion. In a mixed
        # batch it must not consume the live recap of a foreground sibling.
        if tool_name != "task" or data.get("background"):
            keys = ("agent_id", "run_id", "delivery", "status", "current_tool")
            parts = [str(data[k]) for k in keys if data.get(k)]
            if data.get("found") is False:
                parts.append("not found")
            if data.get("auto_notify") is False:
                parts.append("auto-notify off")
            if data.get("wait_timed_out"):
                parts.append("wait timed out")
            if data.get("reports"):
                parts.extend(data["reports"])
            elif data.get("latest_report"):
                parts.append(data["latest_report"])
            if data.get("error"):
                parts.append(str(data["error"]))
            if data.get("result"):
                parts.append(str(data["result"]))
            text = " · ".join(parts) or result_content
            if len(text) > 300 or "\n" in text:
                text = " ".join(text.split())[:300] + "… (Ctrl+O to expand)"
                remember_truncated(f"Tool output · {tool_name}", result_content)
            self._assistant_console.print(
                f"    ⎿ {text}", style="dim red" if is_error or data.get("error") else "dim",
                highlight=False, markup=False,
            )
            return

        success = data.get("success", False)
        tool_summary = data.get("tool_calls_summary", [])
        exec_time = data.get("execution_time")
        tool_count = data.get("tool_count", len(tool_summary))

        if not success:
            error_msg = data.get("error", "Unknown error")
            self._assistant_console.print(
                f"    ⎿ ⚠ {error_msg}", style="dim",
                highlight=False, markup=False,
            )
            if self._subagent_live_shown > 0:
                self._subagent_live_shown -= 1
            return

        # Live events already rendered the tool calls + final response — only
        # print a one-line summary footer to avoid duplicating output.
        if self._subagent_live_shown > 0:
            self._subagent_live_shown -= 1
            summary_parts = []
            if tool_count > 0:
                summary_parts.append(f"{tool_count} tool uses")
            if exec_time is not None:
                summary_parts.append(format_turn_clock(float(exec_time)))
            if summary_parts:
                self._assistant_console.print(
                    f"    [dim italic]⎿ task done ({', '.join(summary_parts)})[/dim italic]"
                )
            return

        # Fallback (no live callback registered): render the recap.
        max_shown = 8
        for i, tc in enumerate(tool_summary[:max_shown]):
            name = tc.get("name", "")
            info = tc.get("info", "")
            if len(info) > 90:
                info = info[:87] + "..."
            if i == 0:
                self._assistant_console.print(f"    ⎿ ", end="", style="dim")
            else:
                self._assistant_console.print(f"      ", end="")
            self._assistant_console.print(f"{name}", end="", style="dim bold")
            if info:
                self._assistant_console.print(
                    f" {info}", style="dim", highlight=False, markup=False
                )
            else:
                self._assistant_console.print(style="dim")

        if len(tool_summary) > max_shown:
            remaining = len(tool_summary) - max_shown
            self._assistant_console.print(f"      ... and {remaining} more tool calls", style="dim italic")

        summary_parts = []
        if tool_count > 0:
            summary_parts.append(f"{tool_count} tool uses")
        if exec_time is not None:
            summary_parts.append(f"cost: {format_turn_clock(float(exec_time))}")
        if summary_parts:
            summary_str = ", ".join(summary_parts)
            self._assistant_console.print(f"    [dim italic]Execution Summary: {summary_str}[/dim italic]")

    # ------------------------------------------------------------------
    # Live event rendering (subagent progress + compaction)
    # ------------------------------------------------------------------

    # Indent prefix for subagent inner steps; visually nests them under the
    # parent ``task`` tool call line.
    _SUB_INDENT = "    └─ "
    _SUB_CONT_INDENT = "       "

    def handle_event(self, event: dict) -> None:
        """Dispatch a runtime event from the agent (subagent / compression).

        Subagent lines hang on the parent live ``task`` block when one is
        still open, so they flush with that block instead of splitting it.
        Tests (and ``--print``) that never opened a live block still print
        immediately, matching the previous behaviour.
        """
        et = event.get("type", "")
        if et.startswith("subagent."):
            run_id = event.get("run_id")
            parent_id = None
            if et in {"subagent.queued", "subagent.start"} and not event.get("background"):
                parent_id = (
                    self._live.bind_run(run_id, task=event.get("task"))
                    if run_id else None
                )
            else:
                parent_id = self._live.parent_for_run(run_id)
            lines = self._subagent_event_lines(et, event)
            if parent_id and lines:
                for line in lines:
                    self._live.attach_sub_line(parent_id, line)
                self._notify_live()
                return
            if parent_id is not None:
                self._notify_live()
                return
            for line in lines:
                self._assistant_console.print(line)
        elif et.startswith("compact."):
            self._handle_compact_event(et, event)

    def _subagent_prefix(self, run_id: Optional[str]) -> str:
        """Return ``[N] `` if multiple subagents are concurrently active.

        Single-subagent runs render with no numeric prefix to avoid noise.
        """
        if not run_id or len(self._subagent_index) < 2:
            return ""
        slot = self._subagent_index.get(run_id)
        return f"[dim]\\[{slot}][/dim] " if slot is not None else ""

    def _handle_subagent_event(self, et: str, event: dict) -> None:
        for line in self._subagent_event_lines(et, event):
            self._assistant_console.print(line)

    def _subagent_event_lines(self, et: str, event: dict) -> List[str]:
        verbosity = self._subagent_verbosity
        run_id = event.get("run_id")
        lines: List[str] = []
        identity = " ".join(str(event[k]) for k in ("agent_id", "run_id") if event.get(k))
        label = f"[dim cyan]{rich_escape(identity)}[/dim cyan] " if event.get("agent_id") else ""
        # Background events can outlive the entire parent turn. A numeric slot
        # only makes sense while nested under the original foreground call.
        prefix = label if event.get("background") else self._subagent_prefix(run_id)

        if et in {"subagent.queued", "subagent.input", "subagent.message"}:
            if verbosity != "off":
                detail = event.get("message") if et == "subagent.message" else event.get("delivery")
                text = et.removeprefix("subagent.")
                if detail:
                    text += f": {detail}"
                lines.append(f"{self._SUB_INDENT}{label}[dim]{rich_escape(text)}[/dim]")
        elif et == "subagent.start":
            if not event.get("background"):
                self._subagent_live_shown += 1
                self._next_subagent_slot += 1
                if run_id:
                    self._subagent_index[run_id] = self._next_subagent_slot
                    self._subagent_last_tool.pop(run_id, None)

            if verbosity == "off":
                return lines

            agent_name = rich_escape(str(event.get("agent_name", "Subagent") or "Subagent"))
            # Full task text — truncating here hides the brief the parent wrote.
            task = str(event.get("task", "") or "").strip()
            max_turns = event.get("max_turns")
            tool_call_limit = event.get("tool_call_limit")
            budget = ""
            if max_turns is not None and tool_call_limit is not None:
                budget = f" [turns≤{max_turns}, calls≤{tool_call_limit}]"
            elif max_turns is not None:
                budget = f" [turns≤{max_turns}]"
            budget = rich_escape(budget)
            # Show which model is actually running the subagent: whether a task
            # went to the cheap auxiliary model or the main one is the single
            # most useful thing to know when judging its output.
            model_id = event.get("model_id")
            model_note = (
                f" [dim]({rich_escape(str(model_id))})[/dim]" if model_id else ""
            )
            prefix = (
                f"{self._SUB_INDENT}{self._subagent_prefix(run_id)}{label}"
                f"[dim cyan]⮕ {agent_name}[/dim cyan]{model_note}"
            )
            if not task:
                lines.append(f"{prefix}[dim]{budget}[/dim]")
            elif "\n" in task:
                lines.append(f"{prefix}[dim]{budget}[/dim]")
                for line in task.splitlines():
                    lines.append(
                        f"{self._SUB_INDENT}  [dim italic]{rich_escape(line)}[/dim italic]"
                    )
            else:
                lines.append(
                    f"{prefix} [dim italic]{rich_escape(task)}[/dim italic][dim]{budget}[/dim]"
                )

        elif et == "subagent.tool_started":
            if verbosity == "off":
                return lines
            tool_name = event.get("tool_name", "")
            info = event.get("info", "") or ""
            # Consecutive same-(tool, args) dedup: an agent that retries the
            # exact same call (or a stuck loop) shouldn't produce N identical
            # CLI lines. Only suppress when the previous tool from THIS run
            # had the same key — different runs / interleaved tools still
            # render normally.
            key = (tool_name, info)
            if run_id and self._subagent_last_tool.get(run_id) == key:
                return lines
            if run_id:
                self._subagent_last_tool[run_id] = key
            if len(info) > 100:
                info = info[:97] + "..."
            line = (
                f"{self._SUB_INDENT}{prefix}"
                f"[dim magenta]{rich_escape(str(tool_name))}[/dim magenta]"
            )
            if info:
                line += f" [dim]{rich_escape(info)}[/dim]"
            lines.append(line)

        elif et == "subagent.tool_completed":
            # Default ``all`` mode is tool-first: completion is hidden because
            # the started line already told the user "agent is doing X".
            # Verbose mode adds completion + elapsed for debugging.
            if verbosity != "verbose":
                # Always surface errors though — silent failures are worse
                # than slightly noisier output.
                if not event.get("is_error"):
                    return lines
            tool_name = event.get("tool_name", "")
            info = event.get("info", "") or ""
            if len(info) > 100:
                info = info[:97] + "..."
            is_error = event.get("is_error", False)
            elapsed_str = self._fmt_elapsed(event.get("elapsed"), tool_name=tool_name)
            if is_error:
                lines.append(
                    f"{self._SUB_INDENT}{prefix}"
                    f"[dim red]⚠ {rich_escape(str(tool_name))}[/dim red] "
                    f"[dim]{rich_escape(info)}[/dim]"
                )
                return lines
            line = (
                f"{self._SUB_INDENT}{prefix}"
                f"[dim green]✓ {rich_escape(str(tool_name))}[/dim green]"
            )
            if info:
                line += f" [dim]{rich_escape(info)}[/dim]"
            if elapsed_str:
                line += f"[dim]{elapsed_str}[/dim]"
            lines.append(line)

        elif et == "subagent.end":
            # Reclaim the slot before rendering so the prefix on the final
            # line reflects the active count after this subagent exits.
            if run_id:
                self._subagent_index.pop(run_id, None)
                self._subagent_last_tool.pop(run_id, None)

            response = event.get("response", "") or ""
            status = event.get("status", "")
            if response or status:
                preview = f"{status} {response}".replace("\n", " ").strip()
                if len(preview) > 200:
                    preview = preview[:197] + "..."
                # Final response is shown in every mode (including ``off``):
                # it's the actual answer the parent agent will consume.
                lines.append(
                    f"{self._SUB_INDENT}{label}[dim cyan]⤷[/dim cyan] "
                    f"[dim italic]{rich_escape(preview)}[/dim italic]"
                )

        return lines

    def _handle_compact_event(self, et: str, event: dict) -> None:
        # Pruning only shortens old tool-result bodies and leaves the call
        # visible in the transcript. Keep it silent; surface only the heavier
        # compaction stages that change conversation structure.
        if et == "compact.prune":
            return
        if et in ("compact.start", "compact.end"):
            # Spinner phase only (stream_loop._make_compact_phase_handler).
            return

        is_main_agent = event.get("is_main_agent") is True
        prefix = "  " if is_main_agent else "    "
        if et == "compact.auto":
            before = event.get("before", 0)
            after = event.get("after", 0)
            elapsed = event.get("elapsed", 0.0)
            notes_line = (
                "Session notes were rewritten from the closing window."
                if event.get("notes_authored")
                else "Session notes were not rewritten; a skim of the closing window was carried instead."
            )
            if is_main_agent:
                count = event.get("compaction_count")
                if isinstance(count, int) and count >= 2:
                    self._assistant_console.print(
                        f"{prefix}[bold yellow]⚠ Context has been auto-compacted {count} times.[/bold yellow]"
                    )
                    self._assistant_console.print(
                        f"{prefix}[yellow]Earlier turns left the window; use search_session, "
                        "or /new for a focused fresh session.[/yellow]"
                    )
                else:
                    self._assistant_console.print(
                        f"{prefix}[bold yellow]⚠ Context was automatically compacted "
                        "near the model limit.[/bold yellow]"
                    )
                    self._assistant_console.print(
                        f"{prefix}[yellow]Long sessions may become less accurate; "
                        "use /new for a focused fresh session.[/yellow]"
                    )
                self._assistant_console.print(f"{prefix}[dim]{notes_line}[/dim]")
                return
            self._assistant_console.print(
                f"{prefix}[dim yellow]🗜 compact (auto / new window)[/dim yellow] "
                f"[dim]{before} → {after} msgs ({elapsed:.1f}s)[/dim]"
            )
        elif et == "compact.reactive":
            before = event.get("before", 0)
            after = event.get("after", 0)
            elapsed = event.get("elapsed", 0.0)
            if is_main_agent:
                self._assistant_console.print(
                    f"{prefix}[bold yellow]⚠ Context exceeded the model limit and was "
                    "compacted before retrying.[/bold yellow]"
                )
                self._assistant_console.print(
                    f"{prefix}[yellow]Long sessions may become less accurate; "
                    "use /new for a focused fresh session.[/yellow]"
                )
                return
            self._assistant_console.print(
                f"{prefix}[dim yellow]🗜 compact (reactive · prompt_too_long)[/dim yellow] "
                f"[dim]{before} → {after} msgs ({elapsed:.1f}s)[/dim]"
            )
    
    def end_tool_section(self):
        """End tool section."""
        if self.in_tool_section:
            self.in_tool_section = False
            self.response_started = False
    
    def start_response(self):
        """Start the assistant response section."""
        if not self.response_started:
            if self.in_thinking:
                self.end_thinking()
            if self.in_tool_section:
                self.end_tool_section()
            self.console.print()
            if self._turn_started_at is None:
                self._turn_started_at = time.monotonic()
            self.response_started = True

    def stream_response(self, content: str):
        """Buffer response content and commit complete Markdown blocks live.

        Tokens accumulate in ``_segment_text``. Complete blocks (a blank line
        or a closed fence, with leftover after them) are printed as Markdown
        immediately so the user sees headings / lists / code as they close.
        The incomplete tail stays buffered until:

        * the next thinking / tool boundary (``_flush_segment``), or
        * ``finalize``, where it is the final answer.

        The spinner ("⠋ answering… 3s") stays on the status bar the whole
        time. Incomplete blocks are not redrawn, so there is no
        flash-erase-redraw.
        """
        self.start_response()
        self._response_buffer.append(content)
        self._segment_text += content
        self.has_content_output = True
        self._flush_committed_markdown()

    def _should_render_markdown(self, text: str) -> bool:
        if self._cli_markdown_mode == "on":
            return True
        if self._cli_markdown_mode == "off":
            return False
        return _has_markdown(text)

    def _build_turn_summary(self) -> str:
        """Compose the compact summary shown in the closing separator.

        Format (Plan A):

            #N · HH:MM:SS · Xs · +Tk · +$C · N tools

        Field order and meaning:

        * ``#N``       — 1-based turn number within the session. Only shown
                         when caller supplied ``turn_no`` to :meth:`finalize`;
                         acts as a scrollback anchor ("see turn #7").
        * ``HH:MM:SS`` — Wall-clock time the turn ended. Always shown.
        * duration   — Net execution time (LLM + tools), NOT the wall-clock
                         seen in the status bar's ``⏱``. Under a minute it keeps
                         a tenth (``12.3s``); past that it is ``8m1s`` / ``5m13s``,
                         never a raw ``480.6s``. The two clocks differ by CLI
                         overhead (render / disk / callbacks) — that gap is
                         real and intentional; see docs.
        * ``+Tk``      — Net new tokens this turn (fresh input + cache writes +
                         output), excluding only re-read cache. ``K`` suffix
                         when ≥ 1_000, else raw. Omitted when caller didn't
                         pass ``delta_tokens``.
        * ``+$C``      — Delta USD cost for this turn, at 4 decimals below one
                         cent (``<$0.0001`` when smaller still, unsigned).
                         Omitted when caller didn't pass ``delta_cost_usd`` or
                         the cost is 0 (avoid noise for free/local models).
        * ``N tools``  — Tool calls executed this turn. Omitted when 0.

        The design principle: the closing separator carries **per-turn API
        consumption** (immutable history), while the status bar carries the
        **current session context occupancy** plus session cost/time. Prompt
        tokens resent within a tool loop belong only to the former.
        """
        parts: list[str] = []
        if self._summary_turn_no is not None:
            parts.append(f"#{self._summary_turn_no}")
        parts.append(time.strftime("%H:%M:%S", time.localtime()))
        if self._turn_started_at is not None:
            elapsed = time.monotonic() - self._turn_started_at
            parts.append(format_turn_clock(elapsed))
        if self._summary_usage is not None:
            usage_text = format_turn_usage_summary(self._summary_usage)
            if usage_text:
                parts.append(usage_text)
        elif self._summary_delta_tokens is not None and self._summary_delta_tokens > 0:
            dt = self._summary_delta_tokens
            if dt >= 1000:
                parts.append(f"+{dt / 1000:.1f}K")
            else:
                parts.append(f"+{dt}")
        if self._summary_delta_cost_usd is not None and self._summary_delta_cost_usd > 0:
            parts.append(format_cost_usd(self._summary_delta_cost_usd, signed=True))
        if self.tool_count > 0:
            parts.append(f"{self.tool_count} tool{'s' if self.tool_count != 1 else ''}")
        return " " + " · ".join(parts) + " "

    def finalize(
        self,
        turn_no: int | None = None,
        delta_tokens: int | None = None,
        delta_cost_usd: float | None = None,
        usage_summary: ProviderUsageSummary | None = None,
    ):
        """Finalize the assistant turn: flush buffers and draw the closing rule.

        Compact dim separator with this turn's cost:

            ──── #7 · 20:29:29 · 6.4s · +3.2K · +$0.08 · 4 tools ────

        Args:
            turn_no: 1-based turn number within the session. Rendered as
                ``#N`` at the head of the summary. When ``None`` the field
                is omitted — useful for tests or synthetic turns that have
                no meaningful ordinal.
            delta_tokens: Net new tokens added by this turn — fresh input plus
                cache writes plus output, excluding re-read cache. Rendered as
                ``+Tk`` (``+3.2K`` when ≥ 1000, ``+42`` else). Omitted when
                ``None`` or ``<= 0``. Ignored when ``usage_summary`` is
                supplied.
            delta_cost_usd: USD cost incurred by this turn. Rendered as ``+$C``
                via ``format_cost_usd``, so a sub-cent turn keeps 4 decimals
                instead of collapsing to ``+$0.00``. Omitted when ``None`` or
                ``<= 0`` so free/local models show nothing at all.
            usage_summary: Provider-reported per-turn usage parts. When
                supplied, the leading ``+Tk`` field is derived from it as the
                same net-new figure (fresh input + cache writes + output),
                followed by an input/cache/output split.

        The caller (interactive loop) is expected to source ``delta_*``
        from the per-run ``cost_tracker`` (which is itself per-``run()``
        scoped in agentica, so its totals ARE the per-turn deltas — no
        snapshotting needed here).
        """
        self._summary_turn_no = turn_no
        self._summary_delta_tokens = delta_tokens
        self._summary_delta_cost_usd = delta_cost_usd
        self._summary_usage = usage_summary

        if self.in_thinking:
            self.end_thinking()
        self.abandon_live()
        if self.in_tool_section:
            self.end_tool_section()

        if self.has_content_output:
            # ``full_text`` (whole turn) drives the render-mode decision so
            # a code fence anywhere in the turn still upgrades the tail to
            # Markdown. Already-committed blocks stay in scrollback; only
            # the incomplete tail is rendered here.
            full_text = "".join(self._response_buffer)
            remaining = self._segment_text[self._committed_len:]
            if remaining:
                if self._should_render_markdown(full_text):
                    self._print_markdown(remaining)
                else:
                    self._print_plain(remaining)
            self._segment_text = ""
            self._committed_len = 0

        # Draw the closing separator only if this turn actually produced
        # output (tool calls, streamed text, or thinking). A no-op turn
        # shouldn't leave a stray separator floating on the screen.
        #
        # The separator is a fixed-width string ``──── SUMMARY ────`` rather
        # than a ``rich.rule.Rule`` because Rule spans the full console width
        # at render time. If the user resizes the terminal afterwards, old
        # Rules already in scrollback keep their original width and look off.
        # A fixed short separator is width-agnostic — it looks the same at
        # 80 cols and at 200 cols, before and after resize.
        if self.has_content_output or self.tool_count > 0:
            summary = self._build_turn_summary().strip()
            edge = "─" * 4
            self.console.print(f"[dim]{edge} {summary} {edge}[/dim]")
