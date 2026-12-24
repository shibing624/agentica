# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: prompt_toolkit TUI setup, keybindings, and resize handling
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from prompt_toolkit.application import Application, run_in_terminal
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.filters import Condition
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import FormattedTextControl, HSplit, Layout, Window
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.layout.processors import Processor, Transformation
from prompt_toolkit.styles import Style as PTStyle
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import TextArea

from agentica.cli.approvals import (
    approval_decision_from_key,
    complete_approval,
    interrupt_approvals,
    is_approval_request,
)
from agentica.cli.commands.context import CONCURRENT_CMDS, PendingQueue
from agentica.cli.commands.registry import COMMAND_HANDLERS, COMMAND_REGISTRY
from agentica.cli.interactive.complete import (
    is_slash_command_line,
    rank_slash_commands,
    slash_command_rows,
    slash_command_token,
)
from agentica.cli.display import (
    build_status_bar_fragments,
    display_user_message,
    get_file_completions,
    get_truncated_blocks,
)
from agentica.cli.display.live_blocks import LIVE_MAX_ROWS
from agentica.cli.display.live_counts import (
    active_subagent_count,
    active_supervision_count,
    active_terminal_count,
)
from agentica.cli.runtime import get_console, history_file
from agentica.utils.log import logger
from agentica.utils.string import replace_invalid_utf8

from .attachments import (
    _try_attach_clipboard_image,
    annotate_paste_refs,
    peel_image_input,
    queue_item_preview,
)
from .console_io import (
    _ask_active,
    _cprint,
    _open_in_pager,
    _toggle_output_pause,
    _tty_write_lock,
)
from .session_state import SessionState


class Utf8FileHistory(FileHistory):
    """FileHistory that will not crash the event loop on illegal UTF-8 input."""

    def store_string(self, string: str) -> None:
        super().store_string(replace_invalid_utf8(string))


def _take_buffer_text(buf) -> str:
    """Read the input buffer, replacing code points that cannot be UTF-8."""
    text = replace_invalid_utf8(buf.text)
    if text != buf.text:
        buf.text = text
    return text


# ==================== TUI setup ====================


def _registered_slash_names(skills_registry) -> set:
    names = set(COMMAND_HANDLERS)
    if skills_registry is not None:
        names.update(skills_registry.auto_commands())
    return names


def _should_steer_mid_run(text: str, images, skills_registry=None) -> bool:
    """Plain mid-run Enter steers, including pasted images plus a caption.

    Only a *registered* single-segment slash command stays queued
    (``/cron``). A path with another slash (``/var/folders/...png``,
    ``/apdcephfs_qy3/share_.../Qwen3.5-4B-Base``) is ordinary input, not a
    command. Images used to queue because steer was text-only; they now
    ride ``Agent.steer(images=)``.
    """
    return not is_slash_command_line(text, _registered_slash_names(skills_registry))


def _steer_or_queue(state: SessionState, pending_queue: PendingQueue, text: str, payload, images=None) -> bool:
    """Route mid-run Enter: steer the live run, queue on refusal.

    Returns True when the text (and optional images) was accepted as steering.
    A False from ``steer()`` means the run ended between the UI's
    ``agent_running`` check and the call (the TOCTOU gap ``Agent.steer``
    documents) — the payload falls back to the queue rather than being dropped.
    """
    agent = state.current_agent
    steer_kwargs = {}
    if images:
        steer_kwargs["images"] = images
    if agent is not None and agent.steer(annotate_paste_refs(text), **steer_kwargs):
        # Pasted-block bookkeeping is per message. Only the idle turn used to
        # clear it, so a mid-run paste left its entry behind and the *next*
        # typed line was labelled "(1 pasted block, N lines total)" with
        # nothing pasted in it. A refused steer deliberately keeps the list:
        # the payload is about to be queued and that turn still owns it.
        state.pasted_files.clear()
        return True
    pending_queue.put(payload)
    return False


def _queue_next_turn(state: SessionState, pending_queue: PendingQueue, text: str):
    """Queue the current input as the next turn and consume attachments."""
    text, images = peel_image_input(text, state.attached_images)
    state.attached_images.clear()
    payload = (text, images) if images else text
    pending_queue.put(payload)
    return payload, images


class _CleanResizeApplication(Application):
    """Application that collapses its bottom frame during terminal resize.

    In non-full-screen mode prompt_toolkit erases its bottom frame (spinner /
    hint / queue / rule / input box / status bar) using a *relative* cursor
    offset (``renderer._cursor_pos``). On resize the terminal reflows the whole
    visible area (including the scrollback transcript printed via patch_stdout)
    at the new width, so that recorded offset becomes stale: the default
    ``_on_resize`` moves the cursor up by the old row count and erases the
    wrong region, leaving ghost copies of the frame stacked in the scrollback.
    A full ``erase_screen`` does not help here because ESC[2J only clears the
    visible viewport, while ghost rows have already been reflowed *into* the
    scrollback where no escape sequence can reach them.

    Strategy: during a resize burst we hide the tall parts of the bottom frame
    (input prompt, queue bar and status bar) via ``tui_state["_resize_collapsed"]``
    and pin the input area to a single row, so that at most one row can be
    reflowed into scrollback per SIGWINCH. A short debounce timer restores the
    full frame once the user stops resizing.

    The transcript stays in the terminal's native scrollback, so scrolling up
    still shows prior output.
    """

    #: How long to keep the frame collapsed after the last SIGWINCH. Tuned so
    #: that continuous drag-resize keeps everything collapsed, while a single
    #: resize restores the spinner/rule within a quarter second.
    _RESIZE_DEBOUNCE_SEC: float = 0.25
    tui_state: dict | None = None

    def _on_resize(self) -> None:
        tui_state = self.tui_state
        if tui_state is not None:
            tui_state["_resize_collapsed"] = True
            # Cancel any pending restore timer and re-arm it. Repeated SIGWINCH
            # events (e.g. while the user is dragging the terminal edge) keep
            # bumping the deadline forward, so we only restore once the burst
            # has clearly ended.
            prev_handle = tui_state.pop("_resize_restore_handle", None)
            if prev_handle is not None:
                try:
                    prev_handle.cancel()
                except Exception:
                    pass
            try:
                loop = asyncio.get_event_loop()
                tui_state["_resize_restore_handle"] = loop.call_later(
                    self._RESIZE_DEBOUNCE_SEC,
                    self._restore_after_resize,
                )
            except Exception:
                # No running loop yet — restore immediately so we don't leave
                # the frame permanently collapsed.
                tui_state["_resize_collapsed"] = False

        # Still do the normal erase+redraw so the (now 1-row) frame lands in
        # a sane place. renderer.erase resets _cursor_pos and _last_screen,
        # forcing a fresh non-diff redraw at the new dimensions.
        renderer = self.renderer
        renderer.erase(leave_alternate_screen=False)
        self._request_absolute_cursor_position()
        self._redraw()

    def _restore_after_resize(self) -> None:
        tui_state = self.tui_state
        if tui_state is None:
            return
        tui_state["_resize_collapsed"] = False
        tui_state.pop("_resize_restore_handle", None)
        # Force a clean, non-diff repaint. A plain invalidate() would diff the
        # restored (full) frame against the collapsed (1-row) screen and redraw
        # the full frame below where the collapsed row landed — pushing the
        # collapsed row plus the old frame into scrollback as extra ghosts.
        # Erase with an absolute-cursor resync first, then redraw, so the
        # restored frame paints in exactly one correct position.
        try:
            renderer = self.renderer
            renderer.erase(leave_alternate_screen=False)
            self._request_absolute_cursor_position()
            self._redraw()
        except Exception as e:
            # Terminal I/O boundary: a failed repaint only leaves a cosmetic bad
            # frame (no data at risk), but log it so the cause is diagnosable.
            logger.debug(f"resize restore repaint failed: {e}")


# Trailing hint line under an armed ask_user_question prompt. Ctrl+\ (SIGQUIT →
# hard exit, installed in app.py) is advertised *only* here: prompt_toolkit's
# raw_mode clears ISIG, so the key is an inert 0x1c byte while the event loop is
# healthy. It becomes a real signal only inside run_in_terminal's cooked_mode
# window — which is where a loop starved by background writes gets stuck while
# an answer is pending. So this prompt is the one place the hint is true.
_ASK_KEY_HINT = "    Enter to answer · Ctrl+C to cancel · Ctrl+\\ if frozen"
_ASK_MULTI_HINT = (
    "    Enter to answer — comma-separate to pick several, e.g. 1,3 · Ctrl+C to cancel"
)

# The idle countdown is shown only for its last stretch: a clock ticking for
# five minutes is noise, the last 20 seconds are a warning.
IDLE_COUNTDOWN_SECONDS = 20


def _idle_countdown_line(req) -> str:
    remaining = req.idle_remaining()
    if remaining is None or remaining > IDLE_COUNTDOWN_SECONDS:
        return ""
    action = "skipping this call" if req.kind == "approval" else "continuing without an answer"
    return f"    {action} in {max(0, int(remaining + 0.999))}s · any key to stay"

# Claude Code confirms Ctrl+D inside this window (its double-press helper
# defaults to 800ms). One press is the terminal's EOF and fires by accident;
# the second press inside the window is the exit. The hint lives in
# ``tui_state["exit_hint"]`` and the status bar paints it in the spinner slot.
CTRL_D_EXIT_WINDOW_SECONDS = 0.8
CTRL_D_EXIT_HINT = "Press Ctrl+D again to exit"


def handle_ctrl_d(state, tui_state, *, now: float, schedule, exit_app) -> None:
    """Arm or complete the double Ctrl+D exit.

    The first press only shows :data:`CTRL_D_EXIT_HINT`. A second press within
    :data:`CTRL_D_EXIT_WINDOW_SECONDS` exits. ``schedule(delay, fn)`` runs
    ``fn`` on the UI loop so the hint disappears when the window expires;
    a later press starts over.
    """
    armed_at = state.last_ctrl_d
    # Compare against the deadline taken from the arming timestamp. Subtracting
    # the window from ``now`` misses a press that lands on the edge: the two
    # sums are not the same float.
    if armed_at > 0 and now <= armed_at + CTRL_D_EXIT_WINDOW_SECONDS:
        state.last_ctrl_d = 0.0
        tui_state["exit_hint"] = ""
        state.should_exit = True
        exit_app()
        return
    state.last_ctrl_d = now
    tui_state["exit_hint"] = CTRL_D_EXIT_HINT

    def _expire() -> None:
        if state.last_ctrl_d != now:
            return
        state.last_ctrl_d = 0.0
        tui_state["exit_hint"] = ""

    schedule(CTRL_D_EXIT_WINDOW_SECONDS, _expire)


def _ask_prompt_text(req) -> str:
    """Plain text shown above the input box while a question is armed."""
    prompt = req.prompt.rstrip("\n")
    if req.kind == "approval":
        return prompt
    parts = [f"  ? {prompt}"]
    if req.options:
        parts.append("")
        for i, opt in enumerate(req.options, 1):
            parts.append(f"    {i}. {opt}")
    parts.append(_ASK_MULTI_HINT if req.multi_select else _ASK_KEY_HINT)
    return "\n".join(parts)


def _ask_prompt_lines(req) -> list[str]:
    text = _ask_prompt_text(req)
    return text.split("\n") if text else [""]


def _input_prompt_fragments(req) -> list[tuple[str, str]]:
    """prompt_toolkit fragments for the inline ask/approval widget.

    Approval cards are one FormattedText block so the last option (deny)
    is not stolen as a hint line with an extra leading newline — that
    extra row used to clip deny off the reserved height.
    """
    text = _ask_prompt_text(req)
    if req.kind == "approval":
        frags = [("class:input-prompt", text)]
        countdown = _idle_countdown_line(req)
        if countdown:
            frags.append(("class:hint", f"\n{countdown}"))
        return frags
    body, _, hint = text.rpartition("\n")
    frags = [
        ("class:input-prompt", body),
        ("class:hint", f"\n{hint}"),
    ]
    countdown = _idle_countdown_line(req)
    if countdown:
        frags.append(("class:hint", f"\n{countdown}"))
    return frags


def _count_input_visual_rows(
    lines: list[str],
    *,
    width: int,
    first_line_prefix_width: int = 0,
) -> int:
    """Visual rows a wrap_lines TextArea occupies for ``lines``.

    prompt_toolkit prepends the prompt via BeforeInput (first logical line
    only) and wraps by display width (``get_cwidth``), not ``len()``. A
    ``len(line) // (width - 2)`` count hid the first visual row of CJK
    input until another ~width characters arrived.
    """
    if width <= 0:
        return 1
    total_rows = 0
    for i, line in enumerate(lines):
        display = get_cwidth(line)
        if i == 0:
            display += first_line_prefix_width
        total_rows += max(1, -(-display // width))
    return max(1, total_rows)


def _live_tool_window_height(n_lines: int, *, asking: bool) -> int:
    """Rows for the live tool window above the input box.

    An armed ask/approval prompt needs every option visible. The live
    cap (``LIVE_MAX_ROWS``) would otherwise keep 12 rows reserved above
    the question and clip the list the user is answering.
    """
    if asking or n_lines <= 0:
        return 0
    return min(LIVE_MAX_ROWS, n_lines)


def _setup_tui(
    state: SessionState,
    skills_registry,
    tui_state: dict,
    pending_queue: PendingQueue,
    image_counter_ref: list,
    dispatch_cmd=None,
):
    """Build the prompt_toolkit Application with fixed-bottom input area."""

    _image_counter_ref = image_counter_ref

    class AgenticaCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if text.startswith("/"):
                # A second slash is a filesystem path, not a command query.
                # Leaving the menu open rewrites the buffer on Tab.
                if slash_command_token(text) is None:
                    return
                parts = text.split(None, 1)
                if len(parts) >= 2:
                    cmd = parts[0].lower()
                    if skills_registry:
                        skill_cmds = skills_registry.auto_commands()
                        skill = skill_cmds.get(cmd)
                        if skill and skill.argument_hint:
                            yield Completion(
                                skill.argument_hint,
                                start_position=0,
                                display=skill.argument_hint,
                                display_meta="argument",
                            )
                    return
                skill_rows = []
                if skills_registry:
                    for slug, skill in skills_registry.auto_commands().items():
                        desc = skill.description[:50] if skill.description else ""
                        skill_rows.append((slug, f"{slug} ({skill.name})", desc))
                rows = slash_command_rows(
                    ((name, desc) for name, (_, desc) in COMMAND_REGISTRY.items()),
                    skill_rows,
                )
                for name, display, meta in rank_slash_commands(text, rows):
                    yield Completion(
                        name,
                        start_position=-len(text),
                        display=display,
                        display_meta=meta,
                    )
                return
            m = re.search(r"@([\w./-]*)$", text)
            if m:
                partial = m.group(1)
                for comp in get_file_completions(text):
                    yield Completion(comp, start_position=-len(partial), display=comp)

    kb = KeyBindings()
    is_approval = Condition(lambda: is_approval_request(state.input_request))
    not_approval = Condition(lambda: not is_approval_request(state.input_request))

    def _finish_approval(event, decision):
        complete_approval(state, decision, app=event.app)
        event.app.current_buffer.reset()
        tui_state["spinner_text"] = (
            "Denied" if decision in ("deny", "deny_prefix") else "Approved"
        )

    def _approval_from_key(event, key: str) -> None:
        req = state.input_request
        if not is_approval_request(req):
            return
        decision = approval_decision_from_key(key, req.options)
        if decision is None:
            return
        _finish_approval(event, decision)

    @kb.add("y", filter=is_approval, eager=True)
    def _approval_yes(event):
        _approval_from_key(event, "y")

    @kb.add("1", filter=is_approval, eager=True)
    def _approval_yes_1(event):
        _approval_from_key(event, "1")

    @kb.add("p", filter=is_approval, eager=True)
    def _approval_prefix(event):
        _approval_from_key(event, "p")

    @kb.add("2", filter=is_approval, eager=True)
    def _approval_prefix_2(event):
        _approval_from_key(event, "2")

    @kb.add("escape", filter=is_approval, eager=True)
    def _approval_deny(event):
        _approval_from_key(event, "esc")

    @kb.add("3", filter=is_approval, eager=True)
    def _approval_deny_3(event):
        _approval_from_key(event, "3")

    @kb.add("n", filter=is_approval, eager=True)
    def _approval_deny_n(event):
        _approval_from_key(event, "n")

    @kb.add("x", filter=is_approval, eager=True)
    def _approval_deny_prefix(event):
        _approval_from_key(event, "x")

    @kb.add("4", filter=is_approval, eager=True)
    def _approval_deny_prefix_4(event):
        _approval_from_key(event, "4")

    @kb.add("escape", "enter")
    def _newline(event):
        event.current_buffer.insert_text("\n")

    @kb.add("c-j")
    def _newline2(event):
        event.current_buffer.insert_text("\n")

    @kb.add("c-d", eager=True)
    def _exit_app(event):
        def _schedule(delay, fn):
            loop = event.app.loop
            if loop is None:
                return

            def _fire():
                fn()
                if event.app.is_running:
                    event.app.invalidate()

            loop.call_later(delay, _fire)

        handle_ctrl_d(
            state,
            tui_state,
            now=time.monotonic(),
            schedule=_schedule,
            exit_app=event.app.exit,
        )
        event.app.invalidate()

    @kb.add("c-c")
    def _handle_ctrl_c(event):
        now = time.time()
        if state.agent_running:
            if now - state.last_ctrl_c < 2.0:
                _cprint("\n⚡ Force exiting... session summary will be shown below.")
                state.should_exit = True
                event.app.exit()
                return
            state.last_ctrl_c = now
            _ask_active[0] = False
            _cprint("\n⚡ Interrupting agent... (press Ctrl+C again to force exit)")
            # If the agent is currently blocked in a ask_user_question tool call, the
            # asyncio task.cancel() route alone won't help: the tool runs on a
            # worker thread waiting on a queue.Queue.get(), and Python threads
            # can't be interrupted from asyncio. We must wake that thread by
            # putting a sentinel on the queue; the tool callback raises
            # AgentCancelledError, which the agent runtime unwinds cleanly.
            pending_req = state.input_request
            if is_approval_request(pending_req):
                interrupt_approvals(state)
                tui_state["spinner_text"] = "Denied pending approval"
                event.app.current_buffer.reset()
            elif pending_req is not None:
                cancelled = pending_req.cancel()
                logger.info(f"[ask] ctrl-c cancel: cancelled={cancelled}")
                if state.input_request is pending_req:
                    state.input_request = None
                tui_state["spinner_text"] = (
                    "Cancelled pending answer" if cancelled else "Answer prompt already closed"
                )
                # Clear whatever the user was typing into the answer field so
                # the next prompt starts fresh.
                try:
                    event.app.current_buffer.reset()
                except Exception:
                    pass
            state.current_agent.cancel()
            state.approval_registry.revoke_turn_grants()
            # Pause any active standing goal so the post-turn hook doesn't
            # auto-requeue a continuation right after the user cancelled.
            if state.goal_manager is not None and state.goal_manager.is_active():
                state.goal_manager.pause(reason="user-interrupted")
        elif event.app.current_buffer.text:
            event.app.current_buffer.reset()
            event.app.invalidate()
        elif state.attached_images:
            state.attached_images.clear()
            event.app.invalidate()
        else:
            if now - state.last_ctrl_c < 2.0:
                state.should_exit = True
                event.app.exit()
            else:
                state.last_ctrl_c = now
                tui_state["spinner_text"] = "Press Ctrl+C again to exit"
                event.app.invalidate()

    @kb.add("escape", "p", filter=not_approval)
    def _toggle_transcript_pause(event):
        paused, buffered_lines = _toggle_output_pause()
        tui_state["output_paused"] = paused
        if paused:
            tui_state["spinner_text"] = "Output paused · browse history · Alt+P to resume"
        else:
            tui_state["spinner_text"] = (
                f"Output resumed · flushed {buffered_lines} line(s)"
                if buffered_lines
                else "Output resumed"
            )
        event.app.invalidate()

    @kb.add("escape", "escape", filter=not_approval)
    def _rewind_shortcut(event):
        """Esc-Esc -> run ``/rewind list`` (Claude-Code-style rewind entry)."""
        if dispatch_cmd is not None:
            dispatch_cmd("/rewind", "list")
            event.app.invalidate()

    @kb.add("enter")
    def _handle_enter(event):
        raw_text = _take_buffer_text(event.app.current_buffer)
        text = raw_text.strip()
        has_images = bool(state.attached_images)

        # If the agent is waiting on a ask_user_question tool request, route this line
        # straight to the request's result queue (unblocking the agent thread)
        # instead of treating it as a new turn. Empty input is allowed here so
        # the user can accept a default/blank answer.
        if state.input_request is not None:
            req = state.input_request
            if req.kind == "approval":
                decision = approval_decision_from_key(text, req.options)
                if decision is None:
                    return
                _finish_approval(event, decision)
                return
            submitted = req.submit(raw_text)
            logger.info(
                f"[ask] enter submit: submitted={submitted} text={raw_text[:60]!r}"
            )
            if state.input_request is req:
                state.input_request = None
            if submitted:
                tui_state["spinner_text"] = "Submitted answer"
            else:
                tui_state["spinner_text"] = "Answer prompt already closed"
            event.app.current_buffer.reset(append_to_history=True)
            event.app.invalidate()
            return

        if not text and not has_images:
            return

        text, images = peel_image_input(text, state.attached_images)
        state.attached_images.clear()
        if not text and not images:
            return
        payload = (text, images) if images else text

        # Concurrent command dispatch — runs immediately even when agent is busy
        if state.agent_running and text.startswith("/") and dispatch_cmd:
            first_word = text.split()[0].lower()
            if first_word in CONCURRENT_CMDS:
                cmd_parts = text.split(maxsplit=1)
                cmd_args = cmd_parts[1] if len(cmd_parts) > 1 else ""
                threading.Thread(
                    target=dispatch_cmd,
                    args=(first_word, cmd_args),
                    daemon=True,
                ).start()
                event.app.current_buffer.reset(append_to_history=True)
                event.app.invalidate()
                return

        # BTW side question — dispatch concurrently even when agent is busy
        if text.startswith("/btw ") and dispatch_cmd:
            cmd_args = text[5:].strip()
            if cmd_args:
                threading.Thread(
                    target=dispatch_cmd,
                    args=("/btw", cmd_args),
                    daemon=True,
                ).start()
                event.app.current_buffer.reset(append_to_history=True)
                event.app.invalidate()
                return

        # Mid-run default: plain text STEERS the current run. Most follow-ups
        # typed while the agent works are corrections or extra context ("not
        # that file", "the error is actually 503") — queueing them until the
        # run ends means the agent finishes on stale assumptions and the next
        # turn is rework. Steering lands at the next tool-batch boundary
        # instead. Boundaries:
        # - a *registered* slash command keeps its meaning (skill auto-commands
        #   and non-concurrent commands stay queued as next-turn prompts;
        #   concurrent commands and /btw already returned above). A Unix path
        #   like ``/var/folders/...png`` is not a command — it is peeled into
        #   an image attachment plus caption, same as an idle turn.
        # - pasted / dropped images steer with the caption (vision on the next
        #   inference). A registered slash command still queues.
        # - steer() refused (run ended in the TOCTOU gap) falls back to the
        #   queue; steer accepted but never drained (typed during the final
        #   inference) is promoted to a queued turn when the run ends. The
        #   message is never lost either way.
        if state.agent_running and _should_steer_mid_run(text, images, skills_registry):
            if _steer_or_queue(state, pending_queue, text, payload, images=images):
                # Honest copy: acceptance only means "buffered for the next
                # inference boundary" — if the run finishes first, the text is
                # promoted to a queued turn and app.py says so explicitly then.
                display_user_message(text, images=images)
                get_console().print(
                    "  Steered the current query. Tip: Tab or /queue queues a request."
                )
            event.app.current_buffer.reset(append_to_history=True)
            event.app.invalidate()
            return

        # Idle agent (or queued fallback): the message runs as a new turn and
        # is shown live in the bottom ``Queued (N):`` bar. The queue bar
        # already renders queued items with timestamps, so we deliberately do
        # NOT also print a notice into the chat stream — that would interleave
        # with the running AI response box.
        pending_queue.put(payload)

        event.app.current_buffer.reset(append_to_history=True)
        event.app.invalidate()

    @kb.add("tab", eager=True)
    def _handle_tab(event):
        buf = event.current_buffer
        if buf.complete_state or (buf.suggestion and buf.suggestion.text):
            _accept_or_complete(event)
            return
        raw_text = _take_buffer_text(buf)
        text = raw_text.strip()
        if not state.agent_running or state.input_request is not None or not text:
            _accept_or_complete(event)
            return
        _payload, images = _queue_next_turn(state, pending_queue, text)
        display_user_message(text, images=images)
        get_console().print(
            "  Queued the next request. Enter steers the current query."
        )
        buf.reset(append_to_history=True)
        event.app.invalidate()

    def _accept_or_complete(event):
        buf = event.current_buffer
        if buf.complete_state:
            completion = buf.complete_state.current_completion
            if completion is None:
                buf.go_to_completion(0)
                completion = buf.complete_state and buf.complete_state.current_completion
            if completion:
                buf.apply_completion(completion)
        elif buf.suggestion and buf.suggestion.text:
            buf.insert_text(buf.suggestion.text)
        else:
            buf.start_completion()

    @kb.add("right", eager=True)
    def _handle_right(event):
        buf = event.current_buffer
        if buf.complete_state or (buf.suggestion and buf.suggestion.text):
            _accept_or_complete(event)
        else:
            buf.cursor_right()

    @kb.add("up")
    def _history_up(event):
        event.app.current_buffer.auto_up(count=event.arg)

    @kb.add("down")
    def _history_down(event):
        event.app.current_buffer.auto_down(count=event.arg)

    @kb.add(Keys.BracketedPaste, eager=True)
    def _handle_paste(event):
        pasted = replace_invalid_utf8(
            (event.data or "").replace("\r\n", "\n").replace("\r", "\n")
        )
        if _try_attach_clipboard_image(state.attached_images, _image_counter_ref):
            event.app.invalidate()
        if pasted:
            line_count = pasted.count("\n")
            buf = event.current_buffer
            if line_count >= 5 and not buf.text.strip().startswith("/"):
                from agentica.cli.runtime import CACHE_DIR

                paste_dir = Path(CACHE_DIR) / "pastes"
                paste_dir.mkdir(parents=True, exist_ok=True)
                state.paste_counter += 1
                ts = datetime.now().strftime("%H%M%S")
                paste_file = paste_dir / f"paste_{state.paste_counter}_{ts}.txt"
                paste_file.write_text(pasted, encoding="utf-8")
                state.pasted_files.append((paste_file, line_count + 1))
                placeholder = f"[Pasted text #{state.paste_counter}: {line_count + 1} lines -> {paste_file}]"
                prefix = ""
                if buf.cursor_position > 0 and buf.text[buf.cursor_position - 1] != "\n":
                    prefix = "\n"
                buf.insert_text(prefix + placeholder)
            else:
                buf.insert_text(pasted)

    @kb.add("c-v")
    def _handle_ctrl_v(event):
        if _try_attach_clipboard_image(state.attached_images, _image_counter_ref):
            event.app.invalidate()

    @kb.add("escape", "v")
    def _handle_alt_v(event):
        if _try_attach_clipboard_image(state.attached_images, _image_counter_ref):
            event.app.invalidate()

    @kb.add("c-o")
    def _expand_last_truncated(event):
        """Expand truncated blocks in a pager (CC-style expand/hide).

        Opens EVERY block folded during the current run (user input, tool
        output, edit/write diffs) in one pager so the user can scroll through
        all of it — not just the most recent one. Press ``Ctrl+O`` or ``Esc``
        to return; the terminal is restored, giving expand/hide semantics
        without flooding the inline transcript.
        """
        blocks = get_truncated_blocks()
        if not blocks:
            return
        # Single block → keep its own title; many → one combined view.
        if len(blocks) == 1:
            title = blocks[0].get("title", "Content")
            content = blocks[0].get("content", "")
        else:
            title = f"Expanded blocks ({len(blocks)})"
            parts = []
            for b in blocks:
                bt = b.get("title", "Content")
                bc = b.get("content", "")
                parts.append(f"=== {bt} · {len(bc.splitlines())} lines ===\n{bc}")
            content = "\n\n".join(parts)

        def _paged():
            # Hold the TTY write lock for the whole pager session so the
            # background streaming thread can't print over `less`.
            with _tty_write_lock:
                _open_in_pager(title, content)

        run_in_terminal(_paged)
        event.app.invalidate()

    class _PlaceholderProcessor(Processor):
        def __init__(self, get_text):
            self._get_text = get_text

        def apply_transformation(self, transformation_input):
            if not transformation_input.document.text and transformation_input.lineno == 0:
                text = self._get_text()
                if text:
                    return Transformation(
                        fragments=transformation_input.fragments + [("class:placeholder", text)]
                    )
            return Transformation(fragments=transformation_input.fragments)

    def _get_placeholder():
        if state.input_request is not None:
            if state.input_request.kind == "approval":
                opts = set(state.input_request.options or [])
                if "allow_file_edit" in opts:
                    return "y allow editing these files for this turn · p only this step · esc/n deny"
                parts = ["y proceed"]
                if "allow_prefix" in opts:
                    parts.append("p don't ask again")
                parts.append("esc/n deny")
                if "deny_prefix" in opts:
                    parts.append("x deny similar")
                return " · ".join(parts)
            return "Type your answer, then Enter · Ctrl+C to abort"
        if state.agent_running:
            return "Enter to steer · Tab to queue next · Ctrl+C to cancel"
        return "Enter to send · Ctrl+J newline · / commands · @ files"

    def _get_prompt():
        if state.agent_running:
            return [("class:prompt-working", "~ ")]
        return [("class:prompt", "❯ ")]

    def _get_status_bar():
        tw = shutil.get_terminal_size().columns
        spinner = tui_state.get("spinner_text", "")
        # An armed Ctrl+D confirm replaces the spinner glyph for its window,
        # so the hint stays visible while the spinner thread keeps rewriting
        # spinner_text. The hint uses that same left slot, idle or running.
        exit_hint = tui_state.get("exit_hint") or ""
        if exit_hint:
            spinner = exit_hint
        # spinner_text is set while the agent is producing output. Its
        # presence is the "working" signal for the bar. The exit hint is
        # the exception: it occupies the slot (and the active style) without
        # a live run, for the confirm window only.
        agent = state.current_agent
        session_id = str(agent.session_id or "") if agent is not None else ""
        user_id = agent.user_id if agent is not None else None
        return build_status_bar_fragments(
            model_name=tui_state.get("model_name", ""),
            model_provider=tui_state.get("model_provider", ""),
            profile_name=tui_state.get("profile_name", ""),
            thinking_mode=tui_state.get("thinking_mode", ""),
            work_dir=tui_state.get("work_dir", ""),
            git_branch=tui_state.get("git_branch", ""),
            peer_name=tui_state.get("peer_name", ""),
            context_tokens=tui_state.get("context_tokens", 0),
            context_window=tui_state.get("context_window", 128000),
            cost_usd=tui_state.get("cost_usd", 0.0),
            active_seconds=tui_state.get("active_seconds", 0.0),
            last_turn_seconds=tui_state.get("last_turn_seconds", 0.0),
            spinner_text=spinner,
            terminal_width=tw,
            agent_running=bool(spinner),
            background_terminal_count=active_terminal_count(
                state.background_processes.records_dir,
                state.background_processes,
                session_id or None,
            ),
            subagent_count=active_subagent_count(agent),
            supervision_task_count=active_supervision_count(session_id, user_id),
            goal_tokens_used=tui_state.get("goal_tokens_used"),
            goal_token_budget=tui_state.get("goal_token_budget"),
        )

    history_dir = os.path.dirname(history_file)
    if history_dir:
        os.makedirs(history_dir, exist_ok=True)

    _MAX_INPUT_ROWS = 8

    def _get_input_height() -> Dimension:
        widget = input_area
        if widget is None:
            return Dimension(min=1, max=1, preferred=1)
        # During a resize burst collapse the input box to exactly one row so the
        # whole bottom frame shrinks to a single line. This caps how much of the
        # frame the terminal can reflow into scrollback as ghost rows (see
        # _CleanResizeApplication). _resize_collapsed is set by _on_resize and
        # cleared by _restore_after_resize.
        if tui_state.get("_resize_collapsed"):
            return Dimension(min=1, max=1, preferred=1)
        # Count *visual* rows the same way prompt_toolkit wraps: display
        # width (get_cwidth) with the BeforeInput prompt on the first
        # logical line only. ``len(line) // (term_width - 2)`` hid the
        # first wrapped row of CJK until another ~width characters arrived.
        try:
            term_width = shutil.get_terminal_size((80, 24)).columns
        except OSError:
            term_width = 80
        prefix_width = sum(get_cwidth(text) for _style, text in _get_prompt())
        total_rows = _count_input_visual_rows(
            list(widget.buffer.document.lines),
            width=max(1, term_width),
            first_line_prefix_width=prefix_width,
        )
        needed = min(_MAX_INPUT_ROWS, total_rows)
        # IMPORTANT: pin min == max == preferred == needed (a fixed size, not
        # a range). prompt_toolkit's HSplit dimension solver treats `max` as
        # "how far this child may grow to soak up spare terminal rows", not
        # just a content cap: once every child hits its `preferred` size, a
        # second pass keeps growing children (up to their `max`) to fill the
        # rest of the reported terminal height. With `max=_MAX_INPUT_ROWS`
        # that inflated the input box to a full 8 rows of blank padding any
        # time the terminal had spare height, then the renderer had to jump
        # the cursor back up to the real (much higher) row — desyncing the
        # redraw and making already-typed lines appear to vanish/duplicate.
        # A fixed dimension (min=max=preferred) gives the box exactly the
        # rows its content needs, every render, with no room for the solver
        # to expand it. Growth beyond `_MAX_INPUT_ROWS` is handled by the
        # TextArea's own internal scrolling, which keeps the cursor line
        # visible.
        return Dimension(min=needed, max=needed, preferred=needed)

    input_area = TextArea(
        height=_get_input_height,
        prompt=_get_prompt,
        style="class:input-area",
        multiline=True,
        wrap_lines=True,
        history=Utf8FileHistory(history_file),
        completer=AgenticaCompleter(),
        complete_while_typing=True,
        auto_suggest=AutoSuggestFromHistory(),
    )
    input_processors = input_area.control.input_processors
    if input_processors is not None:
        input_processors.append(_PlaceholderProcessor(_get_placeholder))

    from prompt_toolkit.layout.containers import ConditionalContainer

    status_bar = ConditionalContainer(
        Window(content=FormattedTextControl(_get_status_bar), height=1, wrap_lines=False),
        filter=Condition(
            lambda: tui_state.get("statusbar_visible", True)
            and not tui_state.get("_resize_collapsed")
        ),
    )

    def _get_spinner_fragments():
        if tui_state.get("output_paused"):
            return [
                (
                    "class:spinner",
                    "  Output paused · browse history · Alt+P to resume",
                )
            ]
        text = tui_state.get("spinner_text", "")
        if not text:
            return []
        return [("class:spinner", f"  {text}")]

    # ── ask_user_question prompt widget ──
    # When the agent parks on a ask_user_question/confirm tool it sets
    # state.input_request. We render the question here, as part of the layout
    # on the main prompt_toolkit thread, instead of having the background
    # agent thread call print_formatted_text(). In a non-full-screen app that
    # background print triggers run_in_terminal (CPR + full redraw), which
    # races the spinner's invalidate() and desyncs the input cursor so the
    # box stops echoing keystrokes. Rendering inline in the layout removes
    # that race entirely.
    def _get_input_prompt_fragments():
        req = state.input_request
        if req is None:
            return []
        return _input_prompt_fragments(req)

    input_prompt_widget = ConditionalContainer(
        Window(
            content=FormattedTextControl(_get_input_prompt_fragments),
            wrap_lines=True,
            dont_extend_height=True,
        ),
        filter=Condition(
            lambda: state.input_request is not None
            and not tui_state.get("_resize_collapsed")
        ),
    )

    def _get_queue_bar():
        pairs = pending_queue.peek_all_with_timestamps()
        if not pairs:
            return []
        frags = [("class:queue-label", f"  Queued ({len(pairs)}): ")]
        for i, (item, ts) in enumerate(pairs[:3]):
            text = queue_item_preview(item)
            preview = text[:40] + ("..." if len(text) > 40 else "")
            ts_str = time.strftime("%H:%M:%S", time.localtime(ts))
            if i > 0:
                frags.append(("class:queue-dim", "  |  "))
            frags.append(("class:queue-time", f"({ts_str}) "))
            frags.append(("class:queue-dim", preview))
        if len(pairs) > 3:
            frags.append(("class:queue-dim", f"  ... +{len(pairs) - 3} more"))
        return frags

    queue_bar = ConditionalContainer(
        Window(content=FormattedTextControl(_get_queue_bar), height=1, wrap_lines=False),
        filter=Condition(
            lambda: not pending_queue.empty()
            and not tui_state.get("_resize_collapsed")
        ),
    )

    def _get_live_tool_fragments():
        lines = tui_state.get("live_tool_lines") or []
        if not lines:
            return []
        frags = []
        for i, line in enumerate(lines):
            if i:
                frags.append(("", "\n"))
            frags.append(("class:live-tool", line))
        return frags

    def _get_live_tool_height():
        return _live_tool_window_height(
            len(tui_state.get("live_tool_lines") or []),
            asking=state.input_request is not None,
        )

    live_tool_window = ConditionalContainer(
        Window(
            content=FormattedTextControl(_get_live_tool_fragments),
            height=_get_live_tool_height,
            wrap_lines=False,
        ),
        filter=Condition(
            lambda: _get_live_tool_height() > 0
            and not tui_state.get("_resize_collapsed")
        ),
    )

    # Completions sit in the HSplit *above* the input, not as a ycursor
    # Float. The TUI is non-fullscreen and pinned to the bottom of the
    # terminal, so a menu that opens downward has nowhere to go (one status
    # bar row, or zero) and is clipped. Growing the bottom frame upward is
    # the same trick the live tool window already uses.
    completions_menu = CompletionsMenu(
        max_height=16,
        display_arrows=True,
        extra_filter=Condition(lambda: not tui_state.get("_resize_collapsed")),
    )

    # NOTE: no ``input_rule`` and no standalone ``spinner_widget`` here.
    # The transcript already ends with a separator; an extra rule above
    # the input would stack another one. The spinner text is folded into
    # the leftmost segment of ``status_bar`` (see ``build_status_bar_fragments``)
    # so we never occupy a full extra row for it. Unfinished tool calls sit
    # in ``live_tool_window`` until their whole block flushes.
    body = HSplit([
        live_tool_window,
        input_prompt_widget,
        queue_bar,
        completions_menu,
        input_area,
        status_bar,
    ])
    layout = Layout(body)

    style = PTStyle.from_dict(
        {
            "input-area": "bg:#20203a #F8F8F2 bold",
            "placeholder": "#555555 italic",
            "prompt": "#FFD700 bold",
            "prompt-working": "#888888 italic",
            "hint": "#555555 italic",
            "queue-label": "#FFD700 bold",
            "queue-dim": "#8B8682 italic",
            "queue-time": "#8FBC8F",
            "spinner": "#FFD700 italic",
            "live-tool": "#8FBC8F italic",
            "input-prompt": "#FFD700 bold",
            "sb": "bg:#1a1a2e #C0C0C0",
            "sb-strong": "bg:#1a1a2e #FFD700 bold",
            "sb-dim": "bg:#1a1a2e #8B8682",
            "sb-spin": "bg:#1a1a2e #FFD700 italic",
            # Agent-running variants: same foreground palette, one shade
            # darker background (#0f0f1a instead of #1a1a2e) so the bar
            # visually "cools down" while work is in progress. Numeric fields
            # keep updating — this is intentional, users often watch tokens
            # and cost tick during long turns.
            "sb-active": "bg:#0f0f1a #C0C0C0",
            "sb-strong-active": "bg:#0f0f1a #FFD700 bold",
            "sb-dim-active": "bg:#0f0f1a #8B8682",
            "sb-spin-active": "bg:#0f0f1a #FFD700 italic",
            "completion-menu": "bg:#1a1a2e #FFF8DC",
            "completion-menu.completion": "bg:#1a1a2e #FFF8DC",
            "completion-menu.completion.current": "bg:#333355 #FFD700",
        }
    )

    app = _CleanResizeApplication(
        layout=layout,
        key_bindings=kb,
        style=style,
        full_screen=False,
        mouse_support=False,
    )
    # Attached so _on_resize can flip the collapse flag and schedule the
    # debounce timer without needing to override __init__.
    app.tui_state = tui_state

    # Any key while a question or approval card is up means someone is there:
    # restart its idle clock.
    def _note_activity(_event) -> None:
        req = state.input_request
        if req is not None:
            req.touch()

    app.key_processor.before_key_press += _note_activity

    return app


__all__ = [
    '_CleanResizeApplication',
    '_ASK_KEY_HINT',
    '_ASK_MULTI_HINT',
    '_ask_prompt_lines',
    '_ask_prompt_text',
    '_count_input_visual_rows',
    '_input_prompt_fragments',
    '_live_tool_window_height',
    '_setup_tui',
    'CTRL_D_EXIT_HINT',
    'CTRL_D_EXIT_WINDOW_SECONDS',
    'handle_ctrl_d',
]
