# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: run_interactive wiring: process loop, spinner, and app lifecycle
"""

from __future__ import annotations

import os
import queue
import threading
import time
import weakref
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import uuid4

from prompt_toolkit.application import run_in_terminal
from prompt_toolkit.patch_stdout import patch_stdout

from agentica.git import state as git_state
from agentica import config
from agentica.cli.approvals import (
    approval_decision_from_key,
    build_interactive_approve,
    complete_approval,
    human_wait_timeout,
    interrupt_approvals,
    is_approval_request,
    visible_approval_decisions,
)
from agentica.cli.commands.context import (
    IMAGE_EXTENSIONS,
    CommandContext,
    PendingQueue,
)
from agentica.cli.commands.goal import _sync_goal_budget_tui
from agentica.cli.commands.registry import COMMAND_HANDLERS, echo_command_invocation
from agentica.cli.commands.session import (
    display_resumed_transcript,
    hydrate_resumed_session,
    print_interrupted_resume_notice,
)
from agentica.cli.display import (
    StreamDisplayManager,
    display_peer_messages,
    display_user_message,
    inject_file_contents,
    parse_file_mentions,
    print_header,
)
from agentica.config.prefs import apply_session_cli_prefs, sync_view_prefs_to_tui
from agentica.cli.runtime import (
    configure_tools,
    create_agent,
    get_console,
    set_active_console,
)
from agentica.cli.session_resume import enter_work_dir, prepare_startup_resume
from agentica.cli.setup import apply_named_profile_to_agent_config, session_profile
from agentica.cli.worktree_binding import WorktreeBinder
from agentica.config.profiles import get_setting, set_project_profile
from agentica.notify import (
    install_sink as install_notify_sink,
)
from agentica.notify import (
    set_attach_endpoint,
    set_idle_provider,
)


def _close_agent_safely(agent) -> None:
    """Release a replaced interactive Agent's MCP/browser resources from either sync or async context."""
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        loop.create_task(agent.close())
        return
    try:
        agent.close_sync(timeout=2.0)
    except Exception:
        pass
from agentica.live import PeerSession, format_for_model
from agentica.run.response import AgentCancelledError
from agentica.shell_hooks import (
    emit_request_resolved,
    emit_session_ended,
    emit_session_started,
)
from agentica.skills import get_skill_registry, load_system_skills
from agentica.subagents.loader import load_all_agents
from agentica.tools.ask_user_question_tool import (
    AskUserQuestionTimeout,
    set_default_ask_user_question_callback,
)
from agentica.utils.log import logger, restore_console_logging, suppress_console_logging
from agentica.utils.string import replace_invalid_utf8
from agentica.workspace import Workspace

from .ask_hook import start_hook_ask
from .attachments import (
    PASTE_REF_RE,
    _deduplicate_image_attachments,
    _detect_file_drop,
    note_leading_text_file,
    unpack_queue_payload,
)
from .btw import (
    SUBAGENT_COMPLETION_PREFIX,
    _print_background_completion,
    _run_btw_concurrent,
    hand_to_agent,
    promote_late_steer,
)
from .console_io import (
    ChatConsole,
    _ask_active,
    _ask_state_lock,
    _clear_output_pause,
    _install_sigquit_escape,
    _open_in_pager,
    _print_interactive_exit_summary,
    _restore_sigquit_escape,
    _tty_write_lock,
)
from .goal_hook import _maybe_continue_goal
from .session_state import (
    SessionState,
    _InputRequest,
)
from .stream_loop import (
    _BRAILLE_SPINNER,
    _waiting_for_input_text,
    _process_stream_response,
    _read_git_branch,
    _refresh_live_status,
    _render_spinner_text,
    _seed_context_tokens,
    _status_thinking_mode,
)
from .tui import IDLE_COUNTDOWN_SECONDS, _setup_tui


def _print_supervision_changes(state: SessionState, seen_status: Dict[str, str]) -> None:
    """Print one line per supervision task whose status changed since the last pass.

    Web shows this through the supervision pane's live polling; the CLI used to
    write the store and stay silent, so a multi-day task could fail without the
    terminal ever saying so. Only transitions print — the first pass records the
    baseline, so resuming a session with old tasks cannot flood the screen.
    """
    from agentica.cli.runtime import get_console
    from agentica.supervision.store import list_tasks, query_events

    agent = state.current_agent
    if agent is None:
        return
    session_id = str(agent.session_id or "")
    if not session_id:
        return
    user_id = agent.user_id
    try:
        # Every session's tasks: a supervision task outlives the session that
        # created it, and its transition is still news. Foreign tasks are
        # tagged with the session they came from.
        tasks = list_tasks(user_id=user_id, include_done=True, limit=50)
    except Exception:
        return
    con = get_console()
    for task in tasks:
        previous = seen_status.get(task.id)
        seen_status[task.id] = task.status
        if previous is None or previous == task.status:
            continue
        detail = ""
        latest, _ = query_events(task.id, user_id, limit=1)
        if latest:
            summary = " ".join((latest[0].summary or "").split())
            if summary:
                detail = f" — {latest[0].kind}: {summary[:160]}"
        con.print()
        origin = ""
        task_sid = str(getattr(task, "session_id", "") or "")
        if task_sid and task_sid != session_id:
            origin = f"[other session: {task_sid}] "
        con.print(
            f"🛰 {origin}Supervision {task.id} ({task.name}): {previous} → {task.status}{detail}",
            markup=False, highlight=False,
        )


def _ingest_cli_supervision(state: SessionState, *, seen_status: Optional[Dict[str, str]] = None) -> None:
    """Ingest live watch telemetry/events for the current CLI session.

    ``seen_status`` (task_id → last printed status) additionally turns task
    status transitions into one printed notice line.
    """
    from agentica.tools.background_processes import delivery_owner, ingest_supervision_records

    ingest_supervision_records(
        state.background_processes.records_dir,
        owner=delivery_owner("cli"),
    )
    if seen_status is not None:
        _print_supervision_changes(state, seen_status)


# How many finished-job reports a quiet session holds for its next prompt.
# Unbounded accumulation is a leak for a long-lived terminal that is never
# spoken to again; 50 is far more than one sitting produces.
MAX_PENDING_BACKGROUND_REPORTS = 50

# ==================== Main entry ====================


def _cli_log_file() -> Tuple[Optional[str], Optional[str]]:
    """This CLI process's log file and its level, read at call time.

    ``agentica.cli.main`` assigns the daily ``logs/<date>-<pid>.log`` path onto
    ``agentica.config`` *after* this module is imported, so binding the constant
    with a module-level ``from agentica.config import AGENTICA_LOG_FILE`` freezes
    the SDK default (empty) and every peer would publish "no log file".
    """
    path = config.AGENTICA_LOG_FILE or None
    return path, config.AGENTICA_LOG_LEVEL if path else None


def _resume_session_cli_prefs(agent_config: dict) -> dict:
    """Read the ``cli`` block of the session being resumed, or ``{}``.

    Called after :func:`prepare_startup_resume` has settled the id and the
    directory its transcript lives in, so a session resumed from elsewhere
    still finds its own sidecar. A missing sidecar (an older session, or one
    that never had a toggle changed) is not an error — it means "fall back to
    this work_dir's preferences", which the caller already applied.
    """
    session_id = agent_config.get("session_id")
    if not session_id or not agent_config.get("_resume_requested"):
        return {}
    from agentica.session.log import SessionLog

    log = SessionLog(
        str(session_id),
        base_dir=agent_config.get("session_base_dir"),
        work_dir=agent_config.get("work_dir"),
        user_id=agent_config.get("user_id"),
    )
    return log.get_cli_prefs()


def _visible_peer_name_for_status_bar(
    peer_session: Optional[PeerSession],
    agent,
    show_peer_name: Optional[bool] = None,
) -> str:
    """Return this session's short peer name for the status bar.

    ``/peername on`` always shows it; ``off`` hides it. Unset keeps the
    automatic rule: only when another live session shares this cwd, or this
    session is a fork the user is likely to compare with its source.
    """
    if peer_session is None:
        return ""
    if show_peer_name is False:
        return ""
    if show_peer_name is True:
        return peer_session.name

    if agent is not None and agent._session_log is not None:
        if agent._session_log.get_forked_from():
            return peer_session.name

    current_cwd = peer_session.info.cwd
    for peer in peer_session.list_peers():
        if peer.cwd == current_cwd:
            return peer_session.name
    return ""


def _maybe_start_cron(state: SessionState, agent_config, extra_tools,
                      workspace, skills_registry) -> None:
    """Start the cron scheduler daemon thread if settings.cron.enabled is true.

    Idempotent: does nothing if a thread is already running. Failures are logged
    but never block CLI startup.
    """
    if state.cron_thread is not None and state.cron_thread.is_alive():
        return
    try:
        from agentica.config.profiles import get_setting
        if not bool(get_setting("cron.enabled", False)):
            return
        interval = int(get_setting("cron.interval", 60) or 60)
        from agentica.cron.cli_runner import (
            CliAgentRunner,
            build_cli_agent_factory,
            start_cron_thread,
        )
        factory = build_cli_agent_factory(
            agent_config, extra_tools, workspace, skills_registry)
        runner = CliAgentRunner(factory)
        thread, stop_event = start_cron_thread(runner, interval=interval)
        state.cron_thread = thread
        state.cron_stop_event = stop_event
        try:
            from agentica.cli.runtime import get_console
            get_console().print(
                f"[dim]cron scheduler started (interval={interval}s). "
                f"Use /cron to manage jobs.[/dim]")
        except Exception:
            pass
    except Exception as e:  # noqa: BLE001
        from agentica.utils.log import logger
        logger.warning(f"failed to start cron scheduler: {e}")


def _stop_cron(state: SessionState) -> None:
    """Signal the cron daemon thread to stop. Safe to call when not running."""
    if state.cron_stop_event is not None:
        state.cron_stop_event.set()


def should_steer_report(agent_running: bool, quiet: bool) -> bool:
    """Whether a finished-job report goes into the current run right now.

    A running agent takes it as steering regardless of the setting: that costs
    no extra turn and the result is useful mid-task, which is the whole point of
    watching a long command. Only an *idle* agent is what ``quiet`` protects —
    waking one buys a model turn nobody asked for, to restate a completion the
    user already saw printed.
    """
    return agent_running or not quiet


def route_background_report(
    state,
    report: str,
    *,
    quiet: bool,
    max_wakes: Optional[int],
    hand_to_agent,
    try_steer=None,
    max_pending: int = MAX_PENDING_BACKGROUND_REPORTS,
) -> None:
    """Deliver a finished-job report to the agent, or hold it for the next turn.

    A running agent is steered regardless of ``quiet`` or ``max_wakes``. An idle
    session wakes unless ``quiet`` is set or the consecutive wake budget is
    spent; held reports ride in front of the next user-authored turn, bounded
    so an unattended session cannot accumulate strings forever.
    """
    from agentica.tools.background_processes import report_wake_allowed

    running = state.agent_running
    if running and try_steer is not None:
        if try_steer(report):
            return
        # The runner closed its window before the UI observed the turn end.
        # A replacement turn is a wake, even in this narrow race.
        running = False
    if should_steer_report(running, quiet) and (
        running or report_wake_allowed(state.background_report_wakes, max_wakes)
    ):
        if not running:
            state.background_report_wakes += 1
        hand_to_agent(report, automated=True)
        return
    state.pending_background_reports.append(report)
    overflow = len(state.pending_background_reports) - max_pending
    if overflow > 0:
        del state.pending_background_reports[:overflow]
        state.pending_background_reports_dropped += overflow


_CLI_SUBAGENT_EVENT_UNSUBS: Dict[int, Callable[[], None]] = {}


def _bind_subagent_callbacks(
    state: SessionState, pending_queue: PendingQueue, *, quiet: bool, max_wakes: Optional[int],
) -> None:
    """Bind the interactive host, never a particular turn's stream callback."""
    parent = state.current_agent
    if parent is None:
        return
    session_id = parent.session_id
    try:
        parent_ref = weakref.ref(parent)
    except TypeError:
        parent_ref = lambda: parent  # type: ignore[assignment]

    def _selected() -> bool:
        target = parent_ref()
        return (
            target is not None
            and not state.should_exit
            and state.current_agent is target
            and target.session_id == session_id
        )

    async def _idle_approve(fc):
        from agentica.agent.approvals import classify

        if not _selected() or parent._cancelled:
            return "deny"
        route = classify(parent.tool_config.permission_mode, fc, state.approval_grants, work_dir=parent.work_dir)
        return "allow" if route == "allow" else "deny"

    def _event(event: dict) -> None:
        target = parent_ref()
        if target is not None and event.get("background") and _selected():
            try:
                state.subagent_events.put_nowait((target, event))
            except queue.Full:
                try:
                    state.subagent_events.get_nowait()
                except queue.Empty:
                    pass
                try:
                    state.subagent_events.put_nowait((target, event))
                except queue.Full:
                    pass

    def _queue(text: str, *, automated: bool) -> None:
        hand_to_agent(state, pending_queue, text, automated=automated, parent_session_id=session_id)

    def _steer(text: str) -> bool:
        return parent.steer(
            text, relayed=True, automated=True, source="subagent",
            message_id=f"{SUBAGENT_COMPLETION_PREFIX}{uuid4()}",
        )

    def _report(text: str) -> None:
        with state.background_report_lock:
            if not _selected():
                return
            route_background_report(
                state, text, quiet=quiet, max_wakes=max_wakes, hand_to_agent=_queue,
                try_steer=_steer,
            )

    parent_key = id(parent)
    prev_unsub = _CLI_SUBAGENT_EVENT_UNSUBS.pop(parent_key, None)
    if prev_unsub is not None:
        prev_unsub()
    subscribe = getattr(parent, "subscribe", None)
    if callable(subscribe):
        unsub = subscribe(_event, channel="subagent")
        _CLI_SUBAGENT_EVENT_UNSUBS[parent_key] = unsub
        try:
            weakref.finalize(parent, _CLI_SUBAGENT_EVENT_UNSUBS.pop, parent_key, None)
        except TypeError:
            pass
    parent._subagent_idle_approve = _idle_approve
    parent._subagent_report_callback = _report if state.background_processes.delivers_results else None


def _drain_subagent_events(state: SessionState, display: StreamDisplayManager) -> int:
    """Render queued progress on the notifier thread, outside asks and approvals."""
    delivered = 0
    while True:
        try:
            parent, event = state.subagent_events.get_nowait()
        except queue.Empty:
            return delivered
        if state.current_agent is parent:
            display.handle_event(event)
            delivered += 1


def _apply_interactive_command_result(
    state,
    agent_config: dict,
    tui_state: dict,
    result: dict,
) -> tuple[Optional[object], Optional[List[str]]]:
    """Apply command handler results onto interactive CLI state and close replaced agents."""
    previous_agent = state.current_agent
    if "work_dir" in result:
        # /resume moved us into the directory the session was started in.
        # The handler already chdir'd; everything downstream reads work_dir
        # from agent_config or the status bar, so both must follow.
        agent_config["work_dir"] = result["work_dir"]
        tui_state["work_dir"] = result["work_dir"]
        tui_state["git_branch"] = _read_git_branch(result["work_dir"])
    transition = result.get("session_transition")
    with state.background_report_lock:
        if "current_agent" in result:
            state.current_agent = result["current_agent"]
        if transition is not None:
            state.pending_background_reports.clear()
            state.pending_background_reports_dropped = 0
            state.background_report_wakes = 0
    if "current_agent" in result:
        # Counts only compactions observed for the currently selected CLI
        # agent. A new, cleared, or resumed agent starts a fresh count.
        tui_state["compaction_count"] = 0
        tui_state["model_name"] = agent_config.get("model_name", "")
        tui_state["model_provider"] = agent_config.get("model_provider", "")
        tui_state["profile_name"] = session_profile(
            agent_config, agent_config.get("work_dir") or os.getcwd()
        )[0]
        tui_state["thinking_mode"] = _status_thinking_mode(
            state.current_agent, agent_config
        )
        tui_state["cost_usd"] = 0.0
        # A fresh agent (/clear, /model) carries a fresh system prompt and
        # tool set — re-measure rather than dropping the bar to zero.
        _seed_context_tokens(state.current_agent, tui_state)
    if state.peer_session is not None and (
        "current_agent" in result or "work_dir" in result
    ):
        # Keep the live peer record in sync with /resume (new session_id
        # and possibly a new cwd/project dir) so other terminals can still
        # address this process and dig into the right transcript.
        peer_updates = {
            "session_id": state.current_agent.session_id if state.current_agent else None,
            "git_branch": tui_state.get("git_branch"),
        }
        if "work_dir" in result:
            peer_updates["cwd"] = result["work_dir"]
        state.peer_session.publish(**peer_updates)
        tui_state["peer_name"] = _visible_peer_name_for_status_bar(
            state.peer_session, state.current_agent, tui_state.get("show_peer_name"),
        )
    if "session_started_at" in result:
        tui_state["session_started_at"] = result["session_started_at"]
        tui_state["active_seconds"] = 0.0
        tui_state["total_api_calls"] = 0
    if result.get("model_switched"):
        tui_state["model_name"] = agent_config.get("model_name", "")
        tui_state["model_provider"] = agent_config.get("model_provider", "")
        tui_state["profile_name"] = session_profile(
            agent_config, agent_config.get("work_dir") or os.getcwd()
        )[0]
        tui_state["thinking_mode"] = _status_thinking_mode(
            state.current_agent, agent_config
        )
        _seed_context_tokens(state.current_agent, tui_state)
    if "goal_manager" in result:
        state.goal_manager = result["goal_manager"]
        gs = state.goal_manager.load() if state.goal_manager is not None else None
        state.goal_tokens_baseline = gs.tokens_used if gs is not None and gs.status != "cleared" else 0
        _sync_goal_budget_tui(tui_state, state.goal_manager)
    if transition is not None:
        if previous_agent is not None:
            emit_session_ended(previous_agent, reason=transition["reason"])
        emit_session_started(
            state.current_agent,
            source=transition["source"],
            profile=tui_state["profile_name"],
        )
    if "current_agent" in result and previous_agent is not None and previous_agent is not state.current_agent:
        _close_agent_safely(previous_agent)
    return result.get("skills_registry"), result.get("extra_tool_names")


def run_interactive(
    agent_config: dict,
    extra_tool_names: Optional[List[str]] = None,
    workspace: Optional[Workspace] = None,
    skills_registry=None,
):
    """Run the interactive CLI with fixed-bottom input area TUI."""

    if agent_config.get("debug"):
        restore_console_logging("DEBUG", color=False)
    else:
        suppress_console_logging()

    perm_mode = agent_config.get("permissions", "allow-all")

    extra_tools = configure_tools(extra_tool_names) if extra_tool_names else None

    # Holder lets the ask_user_question_callback (built now, needed by create_agent)
    # reach `state` / `app`, which are created further below. The agent calls
    # the callback on the background process_loop thread; it parks on a queue
    # while the main prompt_toolkit thread feeds the typed line back via
    # _handle_enter. This replaces the tool's default bare input() which
    # deadlocks against prompt_toolkit's stdin ownership.
    _ui_holder: dict = {}

    def _tui_ask_user_question_callback(
        prompt: str,
        options: Optional[List[str]] = None,
        multi_select: bool = False,
    ) -> str:
        state_ref = _ui_holder.get("state")
        app_ref = _ui_holder.get("app")
        # Fallback to bare input if the TUI isn't up yet (shouldn't happen in
        # normal flow, but keeps the callback safe).
        if state_ref is None or app_ref is None:
            return input(f"{prompt}\nYour response: ").strip()

        request_id = str(uuid4())
        req = _InputRequest(
            prompt=prompt,
            options=options,
            multi_select=multi_select,
            hook_request_id=request_id,
        )
        logger.info(
            f"[ask] armed: prompt={str(prompt)[:80]!r} options={bool(options)}"
        )

        # Arm the request and repaint. The prompt text itself is rendered by
        # the layout's input_prompt_widget on the main thread (see
        # _get_input_prompt_fragments). We deliberately do NOT print it from
        # this background agent thread: in a non-full-screen app that would go
        # through run_in_terminal (CPR + full redraw) and race the spinner's
        # invalidate(), desyncing the input cursor so the box stops echoing
        # keystrokes while the agent waits for an answer.
        #
        # Whatever the user had half-typed in the input buffer stays exactly
        # where it was — the user can Ctrl+U / backspace it out if they want a
        # clean answer field. Deciding that for them would silently change the
        # meaning of their keystrokes.
        with _ask_state_lock:
            state_ref.input_request = req
            _ask_active[0] = True
            # A slash command (e.g. /resume, /cron) asks between turns, when
            # agent_running is False. Only a question armed *during* a run may
            # be aborted by that run ending, or those prompts would cancel
            # themselves on the first watchdog poll.
            armed_during_run = state_ref.agent_running
        app_ref.invalidate()

        # An agent's question gives up after the configured stretch of keyboard
        # silence (any key restarts it). A slash command's prompt is the user's
        # own action in progress, so it never expires.
        timeout_s = human_wait_timeout()
        if armed_during_run and timeout_s > 0:
            req.idle_timeout = timeout_s
            req.touch()

        # Offer the same question to the user's hook command, if one is
        # configured. Armed *after* the slot above, deliberately: the widget only
        # polls `state_ref.input_request`, so a hook offered the question first
        # would not be shown while it ran. Polled from the watchdog loop below,
        # which also means the terminal's own answer is checked first every
        # cycle — a typed line and a hook answer arriving together are settled by
        # the slot, exactly as two typed lines would be.
        hook = start_hook_ask(
            prompt,
            options,
            session_id=state_ref.current_agent.session_id,
            work_dir=state_ref.current_agent.work_dir,
            request_id=request_id,
        )

        # Block the agent thread until the user submits a line, or Ctrl+C
        # puts the CANCELLED sentinel on the queue to release us. We poll with
        # a short timeout (watchdog) instead of a bare get(): a bare get()
        # parks this worker thread forever, so any desync — input_request
        # pointing at a different req (e.g. a nested vision trial run that
        # re-asked), or the turn returning without resolving us — would hang
        # the turn permanently with no recovery. On each empty poll we
        # re-validate: re-arm if overwritten, abort if the run ended.
        answer = None
        timed_out = False
        try:
            while True:
                try:
                    answer = req.result.get(timeout=1.0)
                    break
                except queue.Empty:
                    if state_ref.should_exit or (armed_during_run and not state_ref.agent_running):
                        logger.info("[ask] watchdog: run ended, aborting prompt")
                        answer = _InputRequest.CANCELLED
                        break
                    remaining = req.idle_remaining()
                    if remaining is not None and remaining <= 0:
                        # Resolve the slot first: a line typed this very moment
                        # either wins (and is used) or is dropped, never both.
                        if req.cancel():
                            timed_out = True
                            break
                        answer = req.result.get_nowait()
                        break
                    if remaining is not None and remaining <= IDLE_COUNTDOWN_SECONDS:
                        app_ref.invalidate()  # repaint the countdown
                    if state_ref.input_request is not req:
                        logger.info("[ask] watchdog: re-arming after overwrite")
                        state_ref.input_request = req
                        app_ref.invalidate()
                    if hook is not None:
                        # `poll` delivers into the slot, so the answer is taken
                        # from the slot rather than from the hook directly — one
                        # delivery path for a typed answer and a hook answer.
                        if hook.poll(req):
                            answer = req.result.get_nowait()
                            break
                        if not hook.still_useful:
                            hook.stop()
                            hook = None
                    continue
        finally:
            if hook is not None:
                hook.stop()
            with _ask_state_lock:
                _ask_active[0] = False
                if state_ref.input_request is req:
                    state_ref.input_request = None

        if timed_out:
            logger.info(f"[ask] resolved: TIMEOUT after {timeout_s:.0f}s")
            emit_request_resolved(
                state_ref.current_agent,
                request_id=request_id,
                event="needs.input",
                decided_by="timeout",
            )
            app_ref.invalidate()
            raise AskUserQuestionTimeout(timeout_s)
        if answer is _InputRequest.CANCELLED:
            # Propagate as AgentCancelledError so the agent runtime unwinds
            # cleanly. Any layer between us and the agent that catches Exception
            # will still respect this because AgentCancelledError subclasses
            # Exception but is explicitly re-raised by the tool infra.
            logger.info("[ask] resolved: CANCELLED")
            emit_request_resolved(
                state_ref.current_agent,
                request_id=request_id,
                event="needs.input",
                decided_by="cancelled",
            )
            raise AgentCancelledError("ask_user_question aborted by user (Ctrl+C)")
        answer_text = str(answer)
        logger.info(f"[ask] resolved: answer={answer_text[:80]!r}")
        emit_request_resolved(
            state_ref.current_agent,
            request_id=request_id,
            event="needs.input",
            decided_by=req.resolved_by or "terminal",
        )

        # Handed over exactly as typed. Mapping "3" to that option's text was
        # the last thing standing between the user's keystrokes and the model,
        # and the model is better placed to read them: the question and the
        # numbered options travel with the answer in the tool result, so it
        # resolves "3", "C", "the last one" and "the cheap one" from the same
        # list the user was looking at.
        return answer_text

    # Both answer paths are the same callback: the user's hook command is offered
    # the question from inside it (see the watchdog loop above), so a hook answer
    # and a typed answer are delivered through one slot and one delivery path.
    #
    # This used to be a ``wrap_ask_callback`` around the TUI callback. That
    # wrapper asked the desktop first and only then called the terminal, so a
    # desktop that did not answer blocked the typed prompt out entirely — the
    # terminal could not be used while the desktop was thinking.
    _cli_ask_user_question_callback = _tui_ask_user_question_callback

    # The process registry belongs to the CLI session and must exist before
    # the first agent is built because ExecuteTool receives this shared
    # instance during create_agent().
    state = SessionState()
    # A background command's result is the agent's own pending work, so it is
    # delivered by default; set `deliver_background_results: false` in
    # config.yaml for a session that must never wake up on its own. Set before
    # the first agent: the execute tool's prose says where results go.
    state.background_processes.delivers_results = bool(
        get_setting("deliver_background_results", True)
    )
    # "wakeup" (default): a finished job may open a turn on its own, so a
    # long-running command can hand its result straight back and the agent keeps
    # working. "quiet": still print every completion, still steer a *running*
    # turn, but never wake an idle session — the report rides in front of the
    # next thing the user asks for. Same trade as dsh's completionDelivery.
    quiet_mode = str(get_setting("background_report_mode", "wakeup")).strip().lower() == "quiet"
    # How many turns reports may open in a row on an idle session before they
    # stop waking it; unset = no limit. Read here so a bad value fails at
    # startup rather than at the first finished job.
    from agentica.tools.background_processes import max_report_wakes

    max_report_wakes_setting = max_report_wakes()
    cli_approve = build_interactive_approve(state, _ui_holder)
    # Publish this terminal in the peer directory before the first agent exists:
    # the messaging tools are built from this object, and the identity must
    # survive agent rebuilds (/resume, /model) so in-flight messages still land.
    # `agentica resume <id>` may name a session recorded in another directory.
    # Settle that before anything derives state from the cwd — the peer identity,
    # the agent's work_dir and the session storage all depend on the answer.
    if agent_config.get("_resume_requested") and not prepare_startup_resume(
        agent_config,
        user_id=agent_config.get("user_id") or (workspace.user_id if workspace else None),
        printer=get_console().print,
    ):
        return
    resume_profile = agent_config.pop("_resume_session_profile_name", None)
    agent_config.pop("_resume_session_profile_source", None)
    resume_effort = agent_config.pop("_resume_session_effort_override", None)
    if resume_profile and agent_config.get("_model_config_explicit"):
        # Explicit startup flags apply to this process, not the saved selection.
        agent_config["_skip_session_profile_persist"] = True
    elif resume_profile:
        try:
            apply_named_profile_to_agent_config(agent_config, resume_profile, source="session", effort_override=resume_effort)
        except ValueError as exc:
            agent_config["_skip_session_profile_persist"] = True
            get_console().print(
                f"[yellow]Session profile '{resume_profile}' is unavailable: {exc}. "
                "Using the current project/global profile instead.[/yellow]"
            )
        else:
            set_project_profile(agent_config.get("work_dir") or os.getcwd(), resume_profile)

    # Saved CLI toggles for the session we just settled on. The sidecar wins
    # over this work_dir's project.json: a resumed session is a specific view
    # of the code, and one directory can hold several sessions that disagreed.
    # A flag the user typed for *this* run still beats both (see apply_cli_prefs).
    if agent_config.get("_resume_requested"):
        resumed_prefs = _resume_session_cli_prefs(agent_config)
        if resumed_prefs:
            apply_session_cli_prefs(agent_config, resumed_prefs)
        # The tier handed to create_agent below was read before the merge, and
        # passing a stale one freezes the session at the startup default.
        perm_mode = agent_config.get("permissions", perm_mode)
        # Same reason for the tools, except that the agent below is still to be
        # built — so extending the list is enough. Only the names this run did
        # not already load are instantiated, or configure_tools would print
        # "Loaded additional tool" for something already in the schema. Names
        # outside the registry were filtered out by normalize_cli_prefs.
        resumed_tools = (agent_config.get("_cli_prefs") or {}).get("extra_tools") or []
        new_tool_names = [name for name in resumed_tools if name not in (extra_tool_names or [])]
        if new_tool_names:
            extra_tool_names = list(extra_tool_names or []) + new_tool_names
            extra_tools = list(extra_tools or []) + configure_tools(new_tool_names)

    # `--worktree <task>`: start this session in its own checkout. Settled after
    # resume (which may have moved us) and before anything derives state from the
    # directory — the peer record, the profile and the session storage all read
    # it below. A failure ends the session instead of falling back to the shared
    # checkout: someone who asked for isolation is worse off silently editing the
    # same files as three other sessions.
    requested_worktree = agent_config.pop("worktree", None)
    started_in_worktree = False
    if requested_worktree:
        from agentica.git.worktree import WorktreeError
        from agentica.git.worktree import ensure as ensure_worktree

        try:
            bound = ensure_worktree(agent_config.get("work_dir") or os.getcwd(), requested_worktree)
        except WorktreeError as exc:
            get_console().print(f"[bold red]--worktree {requested_worktree}: {exc}[/bold red]")
            return
        if not enter_work_dir(bound.path):
            get_console().print(f"[bold red]Cannot enter {bound.path}[/bold red]")
            return
        agent_config["work_dir"] = bound.path
        started_in_worktree = True
        get_console().print(
            f"[dim]Worktree {bound.branch_short}: {bound.path}[/dim]"
        )

    peer_cwd = agent_config.get("work_dir") or os.getcwd()
    peer_user_id = agent_config.get("user_id") or (workspace.user_id if workspace else None)
    peer_workspace_path = str(workspace.path) if workspace is not None else None
    peer_memory_path = None
    if workspace is not None:
        peer_memory_path = str(workspace._get_user_memory_md())
    peer_log_file, peer_log_level = _cli_log_file()
    peer_profile, _ = session_profile(agent_config, peer_cwd)
    state.peer_session = PeerSession(
        cwd=peer_cwd,
        git_branch=_read_git_branch(peer_cwd),
        session_id=agent_config.get("session_id"),
        user_id=peer_user_id,
        workspace_path=peer_workspace_path,
        memory_path=peer_memory_path,
        log_file=peer_log_file,
        log_level=peer_log_level,
        profile_name=peer_profile or None,
        model_provider=agent_config.get("model_provider"),
        model_name=agent_config.get("model_name"),
    )
    state.peer_session.publish()
    # Per-task worktrees: built before the first agent (the tool is created
    # during create_agent) and shared with every rebuild. Isolation is a
    # directory other tools take as work_dir / path; this session stays put.
    # The getters are deliberate: `state.current_agent` is replaced by /model
    # and /resume, and `tui_state` does not exist yet at this line.
    worktree_binder = WorktreeBinder(agent_config=agent_config)
    if started_in_worktree:
        worktree_binder.mark_entered()
    current_agent = create_agent(
        agent_config, extra_tools, workspace, skills_registry,
        # A person is at this terminal, so the question tool belongs here.
        include_ask_user_question=True,
        ask_user_question_callback=_cli_ask_user_question_callback,
        background_process_registry=state.background_processes,
        permission_mode=perm_mode,
        peer_session=state.peer_session,
        worktree_binder=worktree_binder,
        approve=cli_approve,
    )
    # create_agent assigns a session_id when the config did not; publish it so
    # other terminals can address / resume this conversation by that id.
    if state.peer_session is not None:
        state.peer_session.publish(session_id=current_agent.session_id)
    state.current_agent = current_agent

    # User/project files fail softly per definition; invalid packaged defaults
    # surface because they indicate a broken installation.
    load_all_agents()

    con = get_console()

    # Print header BEFORE entering TUI
    print_header(
        agent_config["model_provider"],
        agent_config["model_name"],
        work_dir=agent_config.get("work_dir"),
        extra_tools=extra_tool_names,
        session_id=current_agent.session_id,
    )

    if workspace and workspace.exists():
        con.print(f"  Workspace: [green]{workspace.path}[/green]")

    # A job the scheduler or its own run paused is waiting on a person; say so
    # once at startup instead of leaving it to be found in /cron.
    from rich.markup import escape
    from agentica.cron.jobs import list_jobs
    for job in list_jobs(include_disabled=True):
        if job.paused_reason:
            con.print(
                f"  [yellow]Scheduled job '{escape(job.name)}' ({job.id}) paused: "
                f"{escape(job.paused_reason)}[/yellow]  [dim]/cron resume {job.id}[/dim]"
            )

    if agent_config.get("_resume_requested"):
        if current_agent._session_log is None or not current_agent._session_log.exists():
            con.print(f"[bold red]No session found: {current_agent.session_id}[/bold red]")
            return
        _, runs_built = hydrate_resumed_session(
            current_agent,
            agent_config.get("_resume_at_uuid"),
        )
        display_resumed_transcript(
            current_agent.working_memory.runs,
            current_agent.session_id or "",
        )
        con.print(
            f"[green]Resumed session: {current_agent.session_id}"
            f" — restored {runs_built} runs into context[/green]"
        )
        if not agent_config.get("_resume_at_uuid"):
            print_interrupted_resume_notice(con, current_agent._session_log)

    # Always scan installed skills for auto-commands
    if skills_registry is None or len(skills_registry) == 0:
        load_system_skills()
        scanned = get_skill_registry()
        if len(scanned) > 0:
            skills_registry = scanned

    if skills_registry and len(skills_registry) > 0:
        skill_cmds = skills_registry.auto_commands()
        if skill_cmds:
            cmds_str = ", ".join(skill_cmds.keys())
            con.print(f"  Skills: [cyan]{len(skills_registry)} loaded[/cyan] (commands: {cmds_str})")
    if extra_tool_names:
        # A tool that joined the schema because project.json remembered it must
        # say so, or the user cannot tell an inherited `/tools add` from a
        # built-in appearing out of nowhere.
        con.print(f"  Extra tools: [cyan]{', '.join(extra_tool_names)}[/cyan]")
    if perm_mode != "allow-all":
        con.print(f"  Permissions: [yellow]{perm_mode}[/yellow]")
    con.print()

    status_work_dir = agent_config.get("work_dir") or os.getcwd()
    tui_state = {
        "model_name": agent_config.get("model_name", ""),
        "model_provider": agent_config.get("model_provider", ""),
        "profile_name": session_profile(agent_config, status_work_dir)[0],
        "thinking_mode": _status_thinking_mode(current_agent, agent_config),
        "work_dir": status_work_dir,
        "git_branch": _read_git_branch(status_work_dir),
        "peer_name": "",
        "context_tokens": 0,
        # Overwritten by the seed below from the measurement itself; this is
        # only the fallback for a model that never reported a window.
        "context_window": current_agent.model.context_window if current_agent.model else 128000,
        "provider_window": current_agent.model.context_window if current_agent.model else 128000,
        "cost_usd": 0.0,
        "active_seconds": 0.0,
        "last_turn_seconds": 0.0,
        "spinner_text": "",
        # Overwritten below from the saved preferences. Seeded with the
        # defaults so the status bar and the reasoning stream never read a
        # missing key.
        "show_reasoning": True,
        "statusbar_visible": True,
        "session_start": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "session_started_at": time.monotonic(),
        "total_api_calls": 0,
        "compaction_count": 0,
        "debug": bool(agent_config.get("debug")),
        "goal_token_budget": None,
        "goal_tokens_used": 0,
    }
    sync_view_prefs_to_tui(tui_state, agent_config)
    tui_state["peer_name"] = _visible_peer_name_for_status_bar(
        state.peer_session, current_agent, tui_state.get("show_peer_name"),
    )
    _seed_context_tokens(current_agent, tui_state)

    # Cron control surface for the /cron daemon on|off command. We expose
    # start/stop closures via tui_state so the slash command can toggle the
    # live scheduler thread without reaching into module internals.
    def _start_cron():
        _maybe_start_cron(state, agent_config, extra_tools, workspace, skills_registry)
        return state.cron_thread is not None and state.cron_thread.is_alive()

    def _stop_cron_cb():
        _stop_cron(state)
        state.cron_thread = None
        state.cron_stop_event = None

    tui_state["cron_start"] = _start_cron
    tui_state["cron_stop"] = _stop_cron_cb
    tui_state["cron_is_running"] = lambda: (
        state.cron_thread is not None and state.cron_thread.is_alive())

    # Start the cron scheduler in a daemon thread when enabled in settings.
    # Default OFF: scheduled agent runs cost tokens, so the user must opt in
    # (via `agentica setup`, config.yaml settings.cron.enabled, or `/cron daemon on`).
    _maybe_start_cron(state, agent_config, extra_tools, workspace, skills_registry)

    pending_queue = PendingQueue()
    _bind_subagent_callbacks(state, pending_queue, quiet=quiet_mode, max_wakes=max_report_wakes_setting)
    # Keep a mutable list wrapper for image_counter (needed by _try_attach_clipboard_image)
    _image_counter_ref = [0]

    def _open_history_pager(title: str, content: str) -> None:
        """Schedule a blocking pager on prompt_toolkit's terminal owner."""

        def _paged():
            with _tty_write_lock:
                _open_in_pager(title, content)

        def _schedule():
            run_in_terminal(_paged)

        if app.loop is not None:
            app.loop.call_soon_threadsafe(_schedule)

    def _build_ctx() -> CommandContext:
        """Build a CommandContext from current session state."""
        return CommandContext(
            agent_config=agent_config,
            current_agent=state.current_agent,
            extra_tools=extra_tools,
            extra_tool_names=extra_tool_names,
            workspace=workspace,
            skills_registry=skills_registry,
            tui_state=tui_state,
            pending_queue=pending_queue,
            agent_running=state.agent_running,
            attached_images=state.attached_images,
            image_counter=_image_counter_ref,
            bg_tasks=state.bg_tasks,
            bg_task_counter=state.bg_task_counter,
            background_processes=state.background_processes,
            peer_session=state.peer_session,
            goal_manager=state.goal_manager,
            goal_lock=state.goal_lock,
            worktree_binder=worktree_binder,
            ask_user_question_callback=_cli_ask_user_question_callback,
            open_pager_callback=_open_history_pager,
            on_permission_mode_change=state.approval_registry.revoke_turn_grants,
            approve=cli_approve,
        )

    def _dispatch_concurrent_cmd(cmd: str, cmd_args: str):
        """Dispatch a command — called from _handle_enter for concurrent execution."""
        # Special handling for /btw — run concurrently
        if cmd == "/btw":
            question = cmd_args.strip()
            if question and state.current_agent:
                _run_btw_concurrent(state.current_agent, question, tui_state)
            return

        handler = COMMAND_HANDLERS.get(cmd)
        if handler:
            # Single source of command-header echo. Individual handlers no
            # longer print their own titles — see commands.echo_command_invocation.
            echo_command_invocation(cmd, cmd_args)
            ctx = _build_ctx()
            result = handler(ctx, cmd_args)
            if isinstance(result, dict):
                _apply_command_result(result)

    def _apply_command_result(result: dict):
        """Apply side effects from command handler results."""
        nonlocal skills_registry, extra_tool_names
        new_skills, new_extra_tools = _apply_interactive_command_result(
            state, agent_config, tui_state, result
        )
        if "current_agent" in result:
            _bind_subagent_callbacks(state, pending_queue, quiet=quiet_mode, max_wakes=max_report_wakes_setting)
        if new_skills is not None:
            skills_registry = new_skills
        if new_extra_tools is not None:
            extra_tool_names = new_extra_tools

    app = _setup_tui(
        state,
        skills_registry,
        tui_state,
        pending_queue,
        image_counter_ref=_image_counter_ref,
        dispatch_cmd=_dispatch_concurrent_cmd,
    )

    # Activate ChatConsole for TUI — all get_console() calls now return this
    chat_console = ChatConsole()
    set_active_console(chat_console)

    # Wire the ask_user_question callback holder now that state/app/console all exist,
    # so the ask_user_question tool reads via the TUI instead of a blocking input().
    _ui_holder["state"] = state
    _ui_holder["app"] = app

    # Also register the callback as the process-wide default so ANY
    # AskUserQuestionTool without an explicit callback (a subagent spawned
    # mid-turn, a cron job, a regression) routes through the TUI instead of
    # deadlocking on bare input() while pt owns stdin.
    set_default_ask_user_question_callback(_cli_ask_user_question_callback)

    # External notify sink: this is the interactive CLI, so there *is* a person
    # at the terminal — the only surface where waiting on a desktop decision is
    # meaningful. Installed once here; the decision is made once, not per turn.
    # It is off unless the user turned it on (`settings.notify.enabled`).
    install_notify_sink()

    # "Done" on the notify wire means "you can come back now", which is only
    # true when nothing else is queued. Several messages typed in a row each run
    # as their own turn, so without this the display announces the first one
    # finished while the rest are still going to run.
    # peek_all() rather than len(): PendingQueue exposes no __len__, and the
    # sink treats a raising probe as "idle" — so getting this wrong would
    # disable the check silently instead of failing loudly.
    set_idle_provider(lambda: not pending_queue.peek_all())

    # ── Background thread: process input queue and run agent ──

    def process_loop():
        nonlocal skills_registry
        while not state.should_exit:
            try:
                payload = pending_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if payload is None:
                continue

            if payload == "__CANCEL__":
                continue

            # If agent is currently running, re-queue
            if state.agent_running:
                pending_queue.put(payload)
                time.sleep(0.1)
                continue

            # Unpack payload
            queued = unpack_queue_payload(payload)
            subagent_report = queued.parent_session_id is not None
            if subagent_report and (
                state.current_agent is None or queued.parent_session_id != state.current_agent.session_id
            ):
                continue
            user_input = queued.text
            submit_images = list(queued.images)
            is_btw = queued.is_btw
            # Text nobody typed here: already printed on arrival, and none of
            # the input line's affordances apply to it.
            already_shown = queued.is_relayed
            skill_to_invoke = None

            user_input = replace_invalid_utf8(user_input).strip()
            if not user_input and not submit_images:
                continue

            if not user_input and submit_images:
                user_input = "What do you see in this image?"

            # A leading image is an attachment. A leading text file is injected
            # into the model prompt below; unlike the old ``@`` rewrite, the
            # text-file path stays exactly as entered.
            dropped_text_file = None
            dropped = None if subagent_report else _detect_file_drop(user_input)
            if dropped and dropped["is_image"]:
                submit_images.append(dropped["path"])
                user_input = dropped["remainder"] or f"[User attached image: {dropped['path'].name}]"
            elif not subagent_report:
                user_input, dropped_text_file = note_leading_text_file(user_input)

            # Slash commands
            first_word = user_input.split()[0].lower() if user_input else ""
            skill_cmds = skills_registry.auto_commands() if skills_registry else {}
            # A slash command is a shortcut for the human at this keyboard, so
            # only typed input dispatches one. Relayed text (a peer message, a
            # finished job's report) stays plain text, so a sender cannot run a
            # command in this session by putting one in a message.
            # Until now it held only by accident: `format_for_model` happens to
            # prefix an authority header, so the first word was never `/compact`.
            is_command = not already_shown and (
                first_word in COMMAND_HANDLERS or first_word in skill_cmds
            )
            if is_command:
                cmd_parts = user_input.split(maxsplit=1)
                cmd = cmd_parts[0].lower()
                cmd_args = cmd_parts[1] if len(cmd_parts) > 1 else ""

                handler = COMMAND_HANDLERS.get(cmd)
                if handler:
                    echo_command_invocation(cmd, cmd_args)
                    ctx = _build_ctx()
                    try:
                        result = handler(ctx, cmd_args)
                    except Exception as e:
                        con.print(f"  [red]Command error: {e}[/red]")
                        app.invalidate()
                        continue
                    if result == "EXIT":
                        state.should_exit = True
                        if app.is_running:
                            app.exit()
                        break
                    if isinstance(result, dict):
                        _apply_command_result(result)
                    # Sync bg_task_counter back from ctx
                    state.bg_task_counter = ctx.bg_task_counter
                    app.invalidate()
                    continue
                else:
                    # Skill auto-command dispatch. The rendered body is built
                    # later, against the LLM payload only — ``user_input`` stays
                    # as typed so the transcript shows `/skill-name args` instead
                    # of the whole SKILL.md.
                    matched_skill = skill_cmds.get(cmd)
                    if matched_skill:
                        skill_to_invoke = matched_skill

            # Expand paste references
            # A report is already model-facing text, not a terminal paste or
            # an instruction to attach the files its evidence mentions.
            paste_refs = [] if subagent_report else list(PASTE_REF_RE.finditer(user_input))
            # A pasted block is recorded BOTH as a ``[Pasted text #N: ...]``
            # placeholder in the buffer (matched by ``paste_refs``) and as an
            # entry in ``state.pasted_files`` by the bracketed-paste handler.
            # The two are 1:1, so counting both double-counts — a single pasted
            # block would wrongly render as "2 pasted blocks". Derive both the
            # block count and the line total from ``state.pasted_files`` only
            # (it already carries accurate per-block line counts); ``paste_refs``
            # is used solely to expand the placeholders into the real content.
            n_pasted_blocks = len(state.pasted_files)
            n_pasted_lines = sum(n for _, n in state.pasted_files) if state.pasted_files else 0
            if paste_refs:

                def _expand_ref(m):
                    p = Path(m.group(1))
                    if p.exists():
                        return replace_invalid_utf8(
                            p.read_text(encoding="utf-8", errors="replace")
                        )
                    return m.group(0)

                expanded = PASTE_REF_RE.sub(_expand_ref, user_input)
                user_input = expanded
            if not subagent_report:
                state.pasted_files.clear()

            # Split display from payload: the transcript keeps the typed line,
            # the model gets the skill body. Expanding here (after paste
            # expansion, before @-mention handling) keeps the payload byte-for-
            # byte what it was when it owned ``user_input``.
            llm_input = user_input
            if skill_to_invoke is not None and skills_registry is not None:
                llm_input = skills_registry.expand_invocation(user_input) or user_input

            prompt_text, mentioned_files = (llm_input, []) if subagent_report else parse_file_mentions(llm_input)
            if dropped_text_file is not None and dropped_text_file not in mentioned_files:
                mentioned_files.append(dropped_text_file)
            # @-mentioned image files are multimodal attachments, not text to
            # inject — reading a jpg as utf-8 yields garbage / a decode error.
            image_mentions = [f for f in mentioned_files if f.suffix.lower() in IMAGE_EXTENSIONS]
            if image_mentions:
                mentioned_files = [f for f in mentioned_files if f not in image_mentions]
                submit_images.extend(image_mentions)
            final_input = inject_file_contents(prompt_text, mentioned_files)

            submit_images = _deduplicate_image_attachments(submit_images)

            if not is_btw and not already_shown:
                display_user_message(
                    user_input,
                    pasted_blocks=n_pasted_blocks,
                    pasted_lines=n_pasted_lines,
                    images=submit_images,
                )
                # After the typed line, not before: `/handoff` is the request,
                # "Skill activated" is a status under it. Printing earlier put
                # the notice above the input panel.
                if skill_to_invoke is not None:
                    get_console().print(
                        f"  Skill activated: {skill_to_invoke.name}"
                    )

            # Reports held back by `background_report_mode: quiet` ride in front
            # of the turn the user just asked for. Prepended to the model payload
            # only: the displayed line stays what they typed, and the reported
            # completions were already printed when they happened. A relayed or
            # automated turn is not a person starting work, so it does not pick
            # them up — otherwise a report would wake the agent it was held for.
            if not queued.is_automated and not already_shown:
                with state.background_report_lock:
                    if state.pending_background_reports:
                        held = "\n\n".join(state.pending_background_reports)
                        state.pending_background_reports.clear()
                        if state.pending_background_reports_dropped:
                            held += (
                                f"\n\n[{state.pending_background_reports_dropped} earlier "
                                "background report(s) were dropped — this is not the whole "
                                "history of what finished while you were away.]"
                            )
                            state.pending_background_reports_dropped = 0
                        final_input = f"{held}\n\n{final_input}"

            turn_images = submit_images if submit_images else None

            # BTW: ephemeral side question (when agent is NOT running, via queue)
            if is_btw:
                _run_btw_concurrent(state.current_agent, final_input, tui_state)
                continue

            # Run agent
            state.local_user_turn = not (already_shown or queued.is_automated)
            # A person asking something ends any streak of report-woken turns:
            # `background_report_max_wakes` bounds a run of them, not a session.
            with state.background_report_lock:
                if not queued.is_automated:
                    state.background_report_wakes = 0
                state.agent_running = True
            # Publish what this terminal is working on so another session's
            # agent can pick it as a message target without guessing.
            # An automated turn (peer message, job report) is not the user's task.
            if state.peer_session is not None and not queued.is_automated:
                state.peer_session.publish(task=" ".join(user_input.split())[:240])
            app.invalidate()
            _process_stream_response(
                state.current_agent,
                final_input,
                tui_state,
                images=turn_images,
                work_dir=agent_config.get("work_dir"),
                automated_input=queued.is_automated,
                ticket_id=queued.ticket_id,
            )
            with state.background_report_lock:
                state.agent_running = False
            state.local_user_turn = False
            tui_state["spinner_text"] = ""
            # Belt-and-braces: if an ask-user-question request is still armed
            # when the agent turn returns (e.g. an unusual error path in a
            # tool), unblock it so the callback thread can exit and clear the
            # slot before the next turn.
            if state.input_request is not None:
                try:
                    state.input_request.cancel()
                except Exception:
                    pass
                state.input_request = None
            interrupt_approvals(state)

            # Steering typed during the run's final inference never reached the
            # model — the window closed before the next drain. Promote it to a
            # queued next turn (never drop it). Runs BEFORE the goal hook so
            # the user's text preempts an automated continuation lap, same as
            # any other queued user input.
            promoted = promote_late_steer(state, pending_queue)
            if promoted:
                count = f"({len(promoted)} messages) " if len(promoted) > 1 else ""
                con.print(
                    f"  Current task finished before using the guidance "
                    f"{count}· queued as the next turn."
                )

            # Standing-goal hook: decide whether to enqueue a continuation
            # for the next turn. Honors user-priority and cancel semantics.
            _maybe_continue_goal(state, pending_queue, tui_state)

            app.invalidate()

    process_thread = threading.Thread(target=process_loop, daemon=True)
    process_thread.start()

    # ── Spinner refresh thread ──
    # One braille spinner cycles through all phases (thinking / reasoning /
    # tool / answering) so the glyph is always turning while the agent is
    # alive — the user can tell a live process (spinner turning, elapsed
    # climbing) from a hung one (spinner frozen) at a glance.
    _frame_idx = [0]

    def spinner_loop():
        while not state.should_exit:
            try:
                if not (state.agent_running and app.is_running):
                    time.sleep(0.3)
                    continue
                # Agent parked on a question or approval card: replace the stale
                # "🔧 tool (Ns)" phase with a "waiting (Ns)" line so the user knows
                # it's their turn and for how long. The prompt is rendered inside
                # the layout, so repainting is safe; it happens only when a
                # displayed second changes, not at spinner speed. The turn clock
                # in the status bar keeps running too.
                req = state.input_request
                if req is not None:
                    _req_start = tui_state.get("_turn_request_start")
                    if _req_start is not None:
                        _refresh_live_status(
                            tui_state, state.current_agent, _req_start,
                            tui_state.get("_turn_cost_baseline", 0.0),
                            tui_state.get("_turn_active_baseline", 0.0),
                            tui_state.get("_turn_calls_baseline", 0),
                            tui_state.get("_turn_goal_tokens_baseline", 0),
                        )
                    changed = False
                    waiting = _waiting_for_input_text(req)
                    if tui_state.get("spinner_text") != waiting:
                        tui_state["spinner_text"] = waiting
                        changed = True
                    live = tui_state.get("live_display")
                    if live is not None:
                        lines = live.compose_live("⏸")
                        if tui_state.get("live_tool_lines") != lines:
                            tui_state["live_tool_lines"] = lines
                            changed = True
                    if changed:
                        app.invalidate()
                    time.sleep(0.2)
                    continue
                phase = tui_state.get("_phase", "thinking")
                base = tui_state.get("_spinner_base", "")
                start = tui_state.get("_phase_start") or time.monotonic()
                elapsed = time.monotonic() - start
                tui_state["spinner_text"] = _render_spinner_text(
                    _frame_idx[0], phase, base, elapsed
                )
                # Refresh live status-bar fields (tokens / cost / time) every tick.
                # The cost_tracker is updated by the model layer on every LLM call,
                # so this picks up new token/cost totals within ~120ms of any API
                # call returning — including right after each tool completes and the
                # next "decide what to do" call lands. Time fields tick smoothly.
                # Guarded by ``_turn_request_start`` being set (only valid mid-turn);
                # the stream loop clears it at turn end.
                _req_start = tui_state.get("_turn_request_start")
                if _req_start is not None:
                    _refresh_live_status(
                        tui_state, state.current_agent, _req_start,
                        tui_state.get("_turn_cost_baseline", 0.0),
                        tui_state.get("_turn_active_baseline", 0.0),
                        tui_state.get("_turn_calls_baseline", 0),
                        tui_state.get("_turn_goal_tokens_baseline", 0),
                    )
                frame = _BRAILLE_SPINNER[_frame_idx[0]]
                tui_state["_live_spinner"] = frame
                live = tui_state.get("live_display")
                if live is not None:
                    tui_state["live_tool_lines"] = live.compose_live(frame)
                _frame_idx[0] = (_frame_idx[0] + 1) % len(_BRAILLE_SPINNER)
                app.invalidate()
                time.sleep(0.12)
            except Exception:
                logger.warning("spinner refresh failed", exc_info=True)
                time.sleep(0.12)

    spinner_thread = threading.Thread(target=spinner_loop, daemon=True)
    spinner_thread.start()

    def _hand_to_agent(text: str, *, automated: bool = False, ticket_id: Optional[str] = None) -> str:
        return hand_to_agent(state, pending_queue, text, automated=automated, ticket_id=ticket_id)

    def _inject_from_outside(
        text: str, *, automated: bool = False, ticket_id: Optional[str] = None,
    ) -> str:
        """Take a line handed in by an external client (the attach socket).

        Echoed first, and that is not decoration: relayed input is deliberately
        not echoed the way typed text is (``hand_to_agent`` tags it
        ``__RELAYED__``), which is right when the caller prints its own arrival
        block — but this caller is another program, so without this the terminal
        would show an answer to a question that is nowhere on screen.

        ``automated`` comes from the client: the IM bridge relays a line the
        user wrote (False), while a scheduled job or a finished background job's
        report is nobody's typed words (True). The flag must reach both the echo
        and the turn, or the terminal shows and records a human question nobody
        asked.

        Returns where the text went (``steered`` / ``queued``): the attach layer
        waits for the turn that carries it, and only the injector knows which turn
        that is.
        """
        try:
            from agentica.cli.display.messages import display_attached_user_message

            display_attached_user_message(text, automated=automated)
            if app.is_running:
                app.invalidate()
        except Exception as exc:
            # Display must never be the reason an injected line is lost.
            logger.debug(f"attach: could not echo the incoming line: {exc}")
        return _hand_to_agent(text, automated=automated, ticket_id=ticket_id)

    def _request_cancel() -> None:
        """Cancel the running turn — what ``session/cancel`` means here.

        ``Agent.cancel`` is documented as safe from another thread (it sets the
        flag and schedules ``task.cancel`` on the run loop), which is exactly the
        position an attach client is in.
        """
        agent = state.current_agent
        if agent is None:
            return
        logger.info("[attach] cancel requested by an external client")
        agent.cancel()
        state.approval_registry.revoke_turn_grants()

    def _last_answer_text(session_state) -> Optional[str]:
        """This session's last answer, or None.

        Read from the run response rather than the transcript: it is the text the
        model actually produced for that turn, already assembled, and it costs
        nothing to hand back to a client that asked a question.
        """
        agent = session_state.current_agent
        if agent is None:
            return None
        content = agent.run_response.content
        if content is None:
            return None
        text = str(content).strip()
        return text or None

    def _event_is_settled(event) -> bool:
        """True when the record this event came from already knows the job ended.

        Two things this must not do. It must not read the *current* session's
        records dir (the user may have switched sessions since): the event names
        its own record. And it must not settle for "the file exists" — the
        start-time record exists too, and the completion write is best-effort,
        so a present-but-unfinished record can never be adopted by the sweep and
        the event is the only thing that can still deliver it.
        """
        from agentica.tools.background_processes import record_file_is_settled

        return record_file_is_settled(getattr(event, "record_path", ""))

    def _hand_report_to_agent(report: str) -> None:
        """Give a finished-job report to the agent, or hold it for the next turn."""
        with state.background_report_lock:
            route_background_report(
                state,
                report,
                quiet=quiet_mode,
                max_wakes=max_report_wakes_setting,
                hand_to_agent=_hand_to_agent,
            )

    def _deliver_finished_jobs() -> int:
        """Deliver every finished job this session owes a report for, once.

        The durable records are the source, not this process's completion queue:
        a job whose owner process died has a record here and no event anywhere,
        and a job started by the gateway has a record but never was in this
        queue. Reading the records (and claiming one before reporting it) means
        the CLI, the gateway and IM cannot each deliver the same report, and
        that a report survives the process that started it.
        """
        from agentica.tools.background_processes import (
            completed_from_record,
            deliver_undelivered_jobs,
            delivery_owner,
            ingest_supervision_records,
            render_batch_report,
        )

        registry = state.background_processes

        def _print(rec, report):
            """One completion block per terminal: watching N jobs means N lines."""
            event = completed_from_record(rec)
            if event is not None and not event.stop_requested:
                _print_background_completion(
                    event, current_session_id=str(getattr(state.current_agent, "session_id", "") or ""),
                )

        def _deliver_batch(pairs):
            """Hand the whole pass to the agent once, not once per job.

            Several jobs settling together used to queue one agent turn each, so
            the user paid for N turns to be told what N printed blocks already
            said. The report still names every job, so folding them costs no
            information — only the turns.
            """
            if not registry.delivers_results or not pairs:
                return
            events = [completed_from_record(rec) for rec, _ in pairs]
            live = [event for event in events if event is not None and not event.stop_requested]
            if not live:
                return
            _hand_report_to_agent(render_batch_report(live))

        return deliver_undelivered_jobs(
            registry.records_dir, _print, owner=delivery_owner("cli"),
            deliver_batch=_deliver_batch,
        )

    def background_completion_loop():
        from agentica.tools.background_processes import (
            delivery_owner,
            mark_job_delivered,
            render_batch_report,
        )

        idle_ticks = 0
        # task_id → status printed last, so only transitions produce a notice.
        supervision_seen: Dict[str, str] = {}
        # One renderer on this thread, with its own Rich buffer. No access to
        # live blocks (or a console buffer) owned by a foreground turn.
        subagent_display = StreamDisplayManager(
            ChatConsole(), subagent_verbosity="verbose" if tui_state.get("debug") else "all",
        )
        # Held, not consumed, while an ask/approval is on screen: dropping the
        # event there would lose the report outright, because the sweep can only
        # adopt records whose completion write landed.
        pending_events: List = []
        while not state.should_exit:
            try:
                # A wakeup, not the delivery source: the record on disk is what
                # gets delivered, so this queue only tells us when to look.
                pending_events.append(state.background_processes.wait_completed(timeout=0.2))
                idle_ticks = 0
            except queue.Empty:
                idle_ticks += 1

            with _ask_state_lock:
                if _ask_active[0] or state.input_request is not None:
                    continue
                delivered = _drain_subagent_events(state, subagent_display)
                unrecorded = []
                for event in pending_events:
                    if event.stop_requested or _event_is_settled(event):
                        # Settled: the sweep owns it, whichever process gets
                        # there first. Stopped: nobody owes a report.
                        continue
                    # The record is missing or unusable (no transcript at all,
                    # or the best-effort completion write failed). The sweep
                    # cannot see this job, so the event has to deliver it.
                    _print_background_completion(
                        event, current_session_id=str(getattr(state.current_agent, "session_id", "") or ""),
                    )
                    unrecorded.append(event)
                    if getattr(event, "record_path", ""):
                        # Mark the record this event came from, so returning to
                        # that session later does not deliver it a second time.
                        mark_job_delivered(event.record_path, delivery_owner("cli"))
                    delivered += 1
                # One agent turn for the whole batch, same as the sweep: the
                # printed blocks above are the per-terminal account, this is the
                # single hand-over.
                if unrecorded and state.background_processes.delivers_results:
                    _hand_report_to_agent(render_batch_report(unrecorded))
                pending_events = []
                # Immediately when something finished here, and every ~5s
                # otherwise to adopt jobs that finished while no terminal was
                # watching.
                if idle_ticks and idle_ticks % 25 == 0:
                    _ingest_cli_supervision(state, seen_status=supervision_seen)
                if idle_ticks == 0 or idle_ticks % 25 == 0:
                    delivered += _deliver_finished_jobs()
            if delivered and app.is_running:
                app.invalidate()

    background_completion_thread = threading.Thread(
        target=background_completion_loop,
        daemon=True,
        name="background_completion_notifier",
    )
    background_completion_thread.start()

    def peer_message_loop():
        """Keep this terminal discoverable and take messages while idle.

        While a run is active the Runner drains the same mailbox between tool
        batches, so the message reaches the agent mid-task; this loop must not
        race it for those messages, hence the ``agent_running`` skip.

        Accepted messages are printed by ``peer_session.on_drain`` (shared with
        the mid-run path) so both paths show the same receipt.
        """
        peers = state.peer_session
        if peers is None:
            return
        while not state.should_exit:
            time.sleep(1.0)
            agent = state.current_agent
            try:
                # Everything a peer reads about this session that can change
                # under it is published from the same values the status bar
                # renders, on every tick rather than at each mutation site:
                # `/model <name>`, `/model --clear` and `/config set` all change
                # the model, so a record kept current by pushes goes stale the
                # day a fourth path forgets to. Empty strings publish as
                # "unset" rather than being skipped, so clearing works too;
                # heartbeat itself only writes when one of these differs.
                #
                # Git state rides the same tick (agentica/git/state.py caches
                # for CACHE_TTL, so this is not three subprocesses per second).
                # It is what lets another session read "who is behind main and
                # who has that file dirty" instead of asking.
                git = git_state.collect(tui_state["work_dir"])
                peers.heartbeat(
                    session_id=agent.session_id if agent is not None else None,
                    profile_name=tui_state["profile_name"],
                    model_provider=tui_state["model_provider"],
                    model_name=tui_state["model_name"],
                    busy=state.agent_running,
                    context_tokens=tui_state["context_tokens"],
                    context_window=tui_state["context_window"],
                    provider_window=tui_state.get("provider_window"),
                    git_branch=git.branch,
                    head_sha=git.head_sha,
                    base_ref=git.base_ref,
                    repo_root=git.repo_root,
                    ahead=git.ahead,
                    behind=git.behind,
                    dirty_files=list(git.dirty_files),
                    dirty_count=git.dirty_count,
                )
                tui_state["peer_name"] = _visible_peer_name_for_status_bar(
                    peers, agent, tui_state.get("show_peer_name"),
                )
            except OSError:
                logger.warning("peer heartbeat failed", exc_info=True)
            if state.agent_running:
                continue
            try:
                messages = peers.drain()
            except OSError:
                logger.warning("draining the peer mailbox failed", exc_info=True)
                continue
            if not messages:
                continue
            # Mailbox mail is another process talking, never the user typing.
            _hand_to_agent(format_for_model(messages), automated=True)
            if app.is_running:
                app.invalidate()

    def _on_peer_drain(messages) -> None:
        display_peer_messages(messages)
        if app.is_running:
            app.invalidate()

    if state.peer_session is not None:
        state.peer_session.on_drain = _on_peer_drain

    peer_message_thread = threading.Thread(
        target=peer_message_loop,
        daemon=True,
        name="peer_message_notifier",
    )
    peer_message_thread.start()

    def _pending_interaction_snapshot(session_state) -> Optional[dict]:
        req = session_state.input_request
        if req is None or req.resolved:
            return None
        req_id = req.hook_request_id or req.approval_id or ""
        if is_approval_request(req):
            if req.approval_pending.local_only:
                return None
            options = list(visible_approval_decisions(req.options))
        else:
            options = list(req.options) if req.options else []
        return {
            "requestId": req_id,
            "kind": req.kind,
            "prompt": req.prompt,
            "options": options,
        }

    def _answer_pending_interaction(answer_text: str, request_id: Optional[str] = None) -> bool:
        req = state.input_request
        if req is None or req.resolved:
            return False
        current_id = req.hook_request_id or req.approval_id or ""
        if request_id and current_id and request_id != current_id:
            return False
        if is_approval_request(req):
            if req.approval_pending.local_only:
                return False
            decision = approval_decision_from_key(answer_text, req.options)
            if decision is None:
                return False
            return complete_approval(state, decision, app=app)
        ok = req.submit(answer_text, source="attach")
        if ok and app.is_running:
            app.invalidate()
        return ok

    # Attach point: let an external program (a desktop app, a pet, a script the
    # user runs) send a message into *this* session as the user. JSON-RPC over a
    # unix socket, because the TUI owns stdin/stdout so ACP's stdio transport
    # cannot be used here. One socket per session, so connecting to it names the
    # session — no names to collide, no prefixes to be ambiguous about, and no
    # cwd matching (which symlinks make treacherous).
    #
    # On by default, and every failure is non-fatal: without the
    # socket the terminal behaves exactly as before, there is just no attach
    # point.
    attach_server = None
    try:
        from agentica.live.attach import AttachServer, attach_enabled

        # No config dict passed: this is a global settings toggle, read the same
        # way the CLI's other toggles are (see _maybe_start_cron above).
        if not attach_enabled():
            raise RuntimeError("settings.attach_enabled is off")

        attach_server = AttachServer(
            state.peer_session.peer_id,
            inject=_inject_from_outside,
            is_running=lambda: state.agent_running,
            # A getter, not a snapshot: ``/resume`` and ``/fork`` swap the session
            # underneath this CLI, and a value captured here would reject the id
            # the client just read from the presence record.
            session_id=lambda: (
                state.current_agent.session_id if state.current_agent else None
            ),
            # ``session/cancel`` calls ``Agent.cancel()``, which stops the turn.
            # It is not Ctrl+C's whole handler: the key also prints an interrupt
            # notice and arms the double-press that exits the CLI.
            cancel=_request_cancel,
            # The last answer, for a client that would otherwise have to read the
            # transcript to see what its prompt produced.
            answer=lambda: _last_answer_text(state),
            answer_interaction=_answer_pending_interaction,
            snapshot=lambda: {
                "cwd": state.current_agent.work_dir if state.current_agent else None,
                "busy": state.agent_running,
                "pendingInteraction": _pending_interaction_snapshot(state),
            },
        )
        attach_server.start()
        if attach_server.listening:
            # Publish the path so a client reads it from the presence record
            # instead of recomputing it (uid / TMPDIR / override) and silently
            # looking in the wrong place.
            state.peer_session.publish(attach_socket=str(attach_server.path))
            # Same fact on the notify channel: a consumer reachable over HTTP
            # gets the path in ``transport`` instead of having to locate and
            # parse the presence record (which needs a python3 that can import
            # agentica — a launchd-started .app has none).
            set_attach_endpoint(str(attach_server.path), state.peer_session.peer_id)
    except Exception as exc:
        logger.debug(f"attach: not serving ({exc})")
        attach_server = None

    emit_session_started(
        state.current_agent,
        source="resume" if agent_config.get("_resume_requested") else "startup",
        profile=tui_state["profile_name"],
    )

    # ── Run the TUI ──
    # Install a SIGQUIT hard-escape. When the main prompt_toolkit event loop is
    # blocked (the ask_user_question freeze bug: background run_in_terminal
    # writes starve the loop so Ctrl+C / Ctrl+D keybindings never fire), the
    # only escape that does NOT depend on the loop being responsive is an
    # OS-level signal. SIGQUIT (Ctrl+\) is delivered to the main thread and its
    # handler runs asynchronously between bytecodes, so it works even when the
    # pt keybindings can't. Keybinding-based escapes (double Ctrl+C → app.exit)
    # can't help here because the keybindings themselves won't fire.
    def _hard_exit(signum, frame):
        try:
            os.write(2, b"\n[agentica] hard exit (signal)\n")
        except Exception:
            pass
        os._exit(1)

    sigquit_installation = _install_sigquit_escape(_hard_exit)

    try:
        with patch_stdout():
            app.run()
    except (EOFError, KeyboardInterrupt, BrokenPipeError, InterruptedError):
        pass
    finally:
        state.should_exit = True
        # Close the attach point first: it hands the user's own text into this
        # session, so it must stop accepting before the session starts tearing
        # down. Leaving the socket behind would let a client connect and write
        # into a session that is going away.
        if attach_server is not None:
            try:
                attach_server.stop()
            except Exception:
                pass
            # The notify envelope must not keep advertising a socket that is
            # gone: a consumer that connects after teardown would hit a dead
            # path and read that as "the session is not running".
            set_attach_endpoint(None, None)
        if state.current_agent is not None:
            emit_session_ended(state.current_agent, reason="exit")
            try:
                state.current_agent.close_sync(timeout=3.0)
            except Exception:
                pass
        # Kick Langfuse's ~2s atexit shutdown (span flush + consumer-thread
        # joins) onto a daemon thread NOW so it overlaps with our own teardown
        # (_stop_cron, background_processes.stop, summary print) instead of
        # blocking the interpreter after the farewell line.
        langfuse_thread = None
        try:
            from agentica.utils.langfuse_integration import start_shutdown_thread
            langfuse_thread = start_shutdown_thread()
        except Exception:
            pass
        # A leftover Ctrl+C / EINTR during getcwd, git, or lock I/O used to
        # escape this finally and skip the goodbye line entirely.
        try:
            _stop_cron(state)
            state.background_processes.stop()
            if worktree_binder is not None:
                removed = worktree_binder.release()
                if removed:
                    get_console().print(f"[dim]Removed unused worktree {removed}[/dim]")
            if state.peer_session is not None:
                state.peer_session.unpublish()
            set_active_console(None)
            set_default_ask_user_question_callback(None)
            _restore_sigquit_escape(sigquit_installation)
            _clear_output_pause()
        except (KeyboardInterrupt, InterruptedError, BrokenPipeError):
            pass

    try:
        _print_interactive_exit_summary(state, tui_state)
        get_console().print("\nThank you for using Agentica CLI. Goodbye!", style="bold green")

        if langfuse_thread is not None:
            # Cap the flush well below the consumer-poll sleep (~2s): on a
            # reachable host force_flush ships in ~0.1-0.3s, so 0.8s keeps the
            # real spans; what we cut is langfuse's idle polling joins.
            langfuse_thread.join(timeout=0.8)
    except (KeyboardInterrupt, InterruptedError, BrokenPipeError):
        pass


__all__ = ['_maybe_start_cron', '_stop_cron', 'run_interactive']
