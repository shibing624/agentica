# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Session slash commands: history, resume, rename, compact, trace, export
"""

from __future__ import annotations

import json
import os
import shlex
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from agentica.agent.history_filter import strip_elided_notice
from agentica.cli.commands.context import CommandContext
from agentica.cli.commands.helpers import (
    SESSION_RECENT_REQUESTS,
    _run_async_safe,
    clip_preview_head,
    format_path_for_display,
)
from agentica.compression.context_usage import measure_context
from agentica.cli.display import (
    display_diff,
    format_session_summary,
    print_header,
    render_markdown_response,
    resumable_session_id,
)
from agentica.cli.display.messages import build_file_diff
from agentica.config.prefs import apply_session_cli_prefs, sync_view_prefs_to_tui
from agentica.cli.runtime import (
    configure_tools,
    create_agent,
    get_console,
)
from agentica.cli.session_resume import (
    choose_resume_work_dir,
    enter_work_dir,
    find_sessions_by_id,
)
from agentica.cli.setup import apply_named_profile_to_agent_config
from agentica.compression.manager import apply_idle_compact
from agentica.compression.new_window import notes_path_for
from agentica.config.profiles import set_project_profile
from agentica.agent.goals import GoalManager
from agentica.memory.models import AgentRun
from agentica.session.log import SessionLog, local_turn_stamp
from agentica.model.message import Message
from agentica.run.response import RunResponse
from agentica.utils.log import logger
from agentica.utils.string import format_file_size


@dataclass(frozen=True)
class HistoryRenderStats:
    """Counts shared by resume output and the history command."""

    run_count: int = 0
    message_count: int = 0
    tool_call_count: int = 0
    tool_result_count: int = 0
    tool_result_chars: int = 0
    tool_error_count: int = 0



def _canonical_history_runs(agent) -> list[AgentRun]:
    """Return the run history that the next model request actually consumes."""
    working_memory = agent.working_memory
    if working_memory.runs:
        return list(working_memory.runs)
    if working_memory.messages:
        return [
            AgentRun(
                response=RunResponse(
                    messages=[message.model_copy(deep=True) for message in working_memory.messages]
                )
            )
        ]
    return []



def _messages_for_run(run: AgentRun) -> list[Message]:
    if run.response is not None and run.response.messages:
        return list(run.response.messages)
    if run.messages:
        return list(run.messages)
    if run.message is not None:
        return [run.message]
    return []



def _tool_call_name(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function") or {}
    return function.get("name") or tool_call.get("name") or "tool"



def _history_stats(runs: list[AgentRun]) -> HistoryRenderStats:
    message_count = 0
    tool_call_count = 0
    tool_result_count = 0
    tool_result_chars = 0
    tool_error_count = 0
    visible_runs = 0

    for run in runs:
        messages = _messages_for_run(run)
        if not messages:
            continue
        visible_runs += 1
        message_count += len(messages)
        for message in messages:
            if message.role == "assistant":
                tool_call_count += len(message.tool_calls or [])
            elif message.role == "tool":
                tool_result_count += 1
                tool_result_chars += len(message.get_content_string())
                if message.tool_call_error is True:
                    tool_error_count += 1

    return HistoryRenderStats(
        run_count=visible_runs,
        message_count=message_count,
        tool_call_count=tool_call_count,
        tool_result_count=tool_result_count,
        tool_result_chars=tool_result_chars,
        tool_error_count=tool_error_count,
    )



def _visible_text(message: Message) -> str:
    if message.role == "user":
        durable = message.durable_content()
        text = durable if isinstance(durable, str) else message.get_content_string()
    else:
        text = message.get_content_string()
    return strip_elided_notice(text).strip()


def _qa_blocks_for_display(messages: list[Message]) -> list[tuple[str, str]]:
    """User turns and one merged assistant answer per stretch of tool rounds.

    Mid-turn narration plus the final reply stay visible; they share one
    block so a long tool loop does not reprint ``Agent - run N`` each hop.
    """
    blocks: list[tuple[str, str]] = []
    pending: list[str] = []

    def flush_assistant() -> None:
        if pending:
            blocks.append(("assistant", "\n\n".join(pending)))
            pending.clear()

    for message in messages:
        if message.role == "user":
            # Not a person's request (another agent, a job report): leave it
            # out, and let what the agent said next join the previous answer.
            if message.automated:
                continue
            flush_assistant()
            text = _visible_text(message)
            if text:
                blocks.append(("user", text))
            continue
        if message.role == "assistant":
            text = _visible_text(message)
            if text:
                pending.append(text)

    flush_assistant()
    return blocks


def display_conversation_history(runs: list[AgentRun], title: str) -> HistoryRenderStats:
    """Render user questions and assistant answers only — no tool calls."""
    stats = _history_stats(runs)
    if stats.message_count == 0:
        return stats

    con = get_console()
    con.print(f"\n[bold cyan]{title}[/bold cyan]")

    for run_number, run in enumerate(runs, start=1):
        messages = _messages_for_run(run)
        if not messages:
            continue

        for role, content_text in _qa_blocks_for_display(messages):
            if role == "user":
                con.print(f"\n[bold cyan]You - run {run_number}[/bold cyan]")
                con.print(content_text, markup=False, highlight=False)
                continue

            con.print(f"\n[bold green]Agent - run {run_number}[/bold green]")
            render_markdown_response(con, content_text)

    con.print()
    return stats



def _format_tool_arguments(arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
    return json.dumps(arguments, ensure_ascii=False, indent=2)



def format_tool_history(runs: list[AgentRun], run_number: int | None = None) -> str:
    """Build full persisted tool-call and tool-result text for pager display."""
    if run_number is not None:
        selected = [(run_number, runs[run_number - 1])]
    else:
        selected = list(enumerate(runs, start=1))

    sections: list[str] = []
    for current_run, run in selected:
        lines = [f"=== Run {current_run} ==="]
        tool_entries = 0
        for message in _messages_for_run(run):
            if message.role == "assistant":
                for tool_call in message.tool_calls or []:
                    tool_entries += 1
                    function = tool_call.get("function") or {}
                    arguments = function.get("arguments", tool_call.get("arguments", {}))
                    call_id = tool_call.get("id") or tool_call.get("tool_call_id") or ""
                    lines.append(f"\nTool call: {_tool_call_name(tool_call)}")
                    if call_id:
                        lines.append(f"Call ID: {call_id}")
                    if arguments not in (None, "", {}):
                        lines.append("Arguments:")
                        lines.append(_format_tool_arguments(arguments))
            elif message.role == "tool":
                tool_entries += 1
                status = "error" if message.tool_call_error is True else "ok"
                lines.append(f"\nTool result: {message.tool_name or 'tool'} [{status}]")
                if message.tool_call_id:
                    lines.append(f"Call ID: {message.tool_call_id}")
                lines.append(message.get_content_string())
        if tool_entries:
            sections.append("\n".join(lines))

    return "\n\n".join(sections)



def _cmd_history(ctx: CommandContext, cmd_args: str = ""):
    """Display conversation history or open full tool history in a pager."""
    con = get_console()
    agent = ctx.current_agent
    if not agent:
        con.print("[yellow]No conversation history yet.[/yellow]")
        return
    runs = _canonical_history_runs(agent)
    if not runs:
        con.print("[yellow]No conversation history yet.[/yellow]")
        return

    args = shlex.split(cmd_args)
    if not args:
        display_conversation_history(runs, "Conversation History")
        return
    if args[0].lower() != "tools" or len(args) > 2:
        con.print("[red]Usage: /history [tools [run-number]][/red]")
        return

    run_number = None
    if len(args) == 2:
        try:
            run_number = int(args[1])
        except ValueError:
            con.print("[red]Run number must be an integer.[/red]")
            return
        if run_number < 1 or run_number > len(runs):
            con.print(f"[red]Run number must be between 1 and {len(runs)}.[/red]")
            return

    content = format_tool_history(runs, run_number)
    if not content:
        target = f"run {run_number}" if run_number is not None else "this session"
        con.print(f"[yellow]No tool activity in {target}.[/yellow]")
        return
    if ctx.open_pager_callback is None:
        con.print("[yellow]Tool history pager is only available in interactive mode.[/yellow]")
        return
    title = (
        f"Tool history - run {run_number}"
        if run_number is not None
        else "Tool history"
    )
    ctx.open_pager_callback(title, content)



def _cmd_new(ctx: CommandContext, cmd_args: str = ""):
    con = get_console()
    old_agent = ctx.current_agent
    tui_state = ctx.tui_state or {}
    started_at = tui_state.get("session_started_at", time.monotonic())
    con.print(
        format_session_summary(
            elapsed_seconds=time.monotonic() - started_at,
            usage=old_agent.model.usage,
            session_id=resumable_session_id(old_agent),
        )
    )
    return _start_fresh_session(ctx, source="new")


def _start_fresh_session(ctx: CommandContext, *, source: str) -> dict:
    """Build the agent for a session that must not inherit the current one.

    Shared by `/new` and `/clear` so the two cannot drift apart again: they are
    the same operation (clear screen aside), which is how Codex documents them
    — `/clear` is `/new` plus the terminal wipe.

    The two ``pop``s are what make that true. Only ``agentica resume <id>`` /
    ``/resume`` ever pins ``session_id`` into ``agent_config``; when one did,
    rebuilding without popping it reused the same ``SessionLog``, so the "new"
    session kept appending to the old transcript and the runner replayed its
    history into the fresh context. Popping unconditionally means the outcome
    no longer depends on how the session happened to be started.
    """
    ctx.agent_config.pop("session_id", None)
    ctx.agent_config.pop("session_base_dir", None)
    ctx.agent_config.pop("reasoning_effort_override", None)
    ctx.agent_config.pop("_skip_session_profile_persist", None)
    current_agent = create_agent(
        ctx.agent_config,
        ctx.extra_tools,
        ctx.workspace,
        ctx.skills_registry,
        # A fresh session keeps this terminal and its person.
        include_ask_user_question=True,
        ask_user_question_callback=ctx.ask_user_question_callback,
        background_process_registry=ctx.background_processes,
        peer_session=ctx.peer_session,
        worktree_binder=ctx.worktree_binder,
        approve=ctx.approve,
    )
    print_header(
        ctx.agent_config.get("model_provider", ""),
        ctx.agent_config.get("model_name", ""),
        work_dir=ctx.agent_config.get("work_dir"),
        extra_tools=ctx.extra_tool_names,
        session_id=current_agent.session_id,
    )
    # Drop any goal manager — the new session has a new SessionLog.
    return {
        "current_agent": current_agent,
        "goal_manager": None,
        "session_started_at": time.monotonic(),
        "session_transition": {"source": source, "reason": source},
    }



def _resume_base_dir(ctx: CommandContext) -> Optional[str]:
    """Resolve the sessions directory the CLI operates on.

    Prefer the active agent's live ``SessionLog.base_dir`` so the list is scoped
    by the same project (work_dir) + user the agent writes to. Falling back to
    ``None`` lets ``SessionLog`` derive the default from the process cwd, which
    for the CLI equals the current project.
    """
    agent = ctx.current_agent
    log = agent._session_log if agent is not None else None
    return str(log.base_dir) if log is not None else None


def _resume_user_id(ctx: CommandContext) -> Optional[str]:
    """User whose sessions ``/resume`` may search across projects."""
    agent = ctx.current_agent
    return agent.user_id if agent is not None else ctx.agent_config.get("user_id")



def hydrate_resumed_session(agent, resume_at: str | None = None) -> tuple[list[dict[str, Any]], int]:
    """Load a session log into the prompt history used by subsequent runs."""
    session_log = agent._session_log
    if session_log is None or not session_log.exists():
        return [], 0
    _model = getattr(agent, "model", None)
    model_id = getattr(_model, "id", None) if _model is not None else None
    # A session killed mid-turn (SIGKILL/OOM) has in-turn writes on disk but no
    # assistant reply for that turn; close it before replaying. Forking at an
    # explicit uuid replays a chosen prefix, so leave that alone.
    if resume_at is None:
        session_log.seal_incomplete_turn()
    resumed = session_log.load(
        resume_at=resume_at,
        model=model_id,
    )
    # Reasonix CacheState: tell the user whether the resumed prefix is likely
    # still warm in the provider cache before the first request proves it.
    logger.info(
        "resume %s: cache state estimate = %s",
        session_log.session_id,
        session_log.cache_warmth_hint(model_id),
    )
    agent.working_memory.clear()
    # The last reply was produced on another session's window.
    agent._answered_model = None
    runs_built = agent.working_memory.hydrate_runs_from_history(resumed) if resumed else 0
    return resumed, runs_built



def display_resumed_transcript(runs: list[AgentRun], session_label: str) -> HistoryRenderStats:
    """Display resumed user questions and assistant answers only."""
    return display_conversation_history(runs, f"Resumed transcript: {session_label}")


def print_interrupted_resume_notice(con, session_log: Optional[SessionLog]) -> bool:
    """Print a concise notice when a resumed log's tail was sealed as interrupted."""
    if session_log is None or not session_log.is_tail_interrupted():
        return False
    con.print(
        "  [yellow]! Previous run was interrupted before replying.[/yellow] "
        "[dim]Type `/continue` or send a message to resume.[/dim]"
    )
    return True



def _split_resume_at(args_str: str) -> tuple[str, Optional[str]]:
    """Split ``<session> at <uuid>`` into its two halves."""
    session_target, separator, at_candidate = args_str.rpartition(" at ")
    if not (separator and session_target.strip() and at_candidate.strip()):
        return args_str, None
    try:
        UUID(at_candidate.strip())
    except ValueError:
        return args_str, None
    return session_target.strip(), at_candidate.strip()


def _print_session_list(
    ctx: CommandContext,
    con,
    sessions: list[dict[str, Any]],
    *,
    title: str,
    usage_hint: str,
) -> None:
    """Render the resume picker and remember what each number pointed at.

    The numbering has to survive until the follow-up ``/resume <n>``, otherwise
    a list that spans projects would renumber under the user's feet.
    """
    shown = sessions[:10]
    con.print(f"\n[bold]{title}[/bold]\n")
    for i, s in enumerate(shown, 1):
        ts_str = s.get("last_timestamp", "") or ""
        ts_str = local_turn_stamp(ts_str)
        size_label = format_file_size(s["size_bytes"])
        sid = s["session_id"]
        # Show a clean, copy-pasteable 8-char prefix that /resume accepts
        # directly. Avoid the old "abc...wxyz" form which users would copy
        # verbatim (ellipsis included) and which then failed to match.
        short_id = sid if len(sid) <= 12 else sid[:8]
        # Prefer the user-set `/rename` label; otherwise show the first
        # user message that started the session.
        preview = SessionLog.session_preview(s["path"])
        turns = preview["user_count"]
        recent_users = preview.get("recent_users") or []
        user_name = preview.get("display_title") or s.get("name")
        is_current = ctx.current_agent is not None and sid == ctx.current_agent.session_id
        current_marker = "  [green](current)[/green]" if is_current else ""
        con.print(
            f"  {i}. [cyan]{short_id}[/cyan]  {ts_str}  "
            f"({size_label}, {turns} turns){current_marker}"
        )
        if user_name:
            con.print(f"     [bold]{user_name}[/bold]")
        if recent_users:
            for request in recent_users[-SESSION_RECENT_REQUESTS:]:
                con.print(f"     [dim]> {clip_preview_head(request)}[/dim]")
        elif not user_name:
            con.print("     [dim](empty session)[/dim]")
        work_dir = s.get("work_dir")
        if work_dir:
            project = Path(work_dir).name or work_dir
            con.print(
                f"     [dim]Project:[/dim] [bold]{project}[/bold]"
                f"  [dim]· Work dir: {format_path_for_display(work_dir)}[/dim]"
            )
        else:
            con.print("     [dim]Project: unknown · Work dir: unavailable[/dim]")
        if s.get("profile_name"):
            con.print(f"     [dim]Profile: {s['profile_name']}[/dim]")
    con.print(f"\n[dim]{usage_hint}[/dim]")
    if ctx.tui_state is not None:
        ctx.tui_state["resume_picker"] = shown


def _select_session(
    ctx: CommandContext,
    con,
    args_str: str,
    sessions: list[dict[str, Any]],
    visible_sessions: list[dict[str, Any]],
    user_id: Optional[str],
) -> Optional[dict[str, Any]]:
    """Resolve ``/resume <arg>`` to one session, or report why it could not."""
    named_matches = [
        session
        for session in visible_sessions
        if isinstance(session.get("name"), str)
        and session["name"].casefold() == args_str.casefold()
    ]
    if args_str.isdecimal():
        # Numbers refer to the listing the user last saw, which may have spanned
        # every project (`/resume all`), not just this one.
        picker = (ctx.tui_state or {}).get("resume_picker") or visible_sessions
        index = int(args_str) - 1
        if 0 <= index < len(picker):
            return picker[index]
        if len(named_matches) == 1:
            return named_matches[0]
        con.print("[red]Invalid number.[/red]")
        return None
    if len(named_matches) == 1:
        return named_matches[0]
    if len(named_matches) > 1:
        con.print(
            f"[red]Ambiguous: multiple sessions are named '{args_str}'. Use the number or id prefix.[/red]"
        )
        return None

    # Accept the exact id, any unique prefix, or the truncated
    # "7154826e...0358" form printed by the picker. Archived sessions stay
    # reachable by id even though the picker hides them, and a miss here falls
    # through to every other project of the same user.
    matching = find_sessions_by_id(args_str, sessions, user_id=user_id)
    if not matching:
        con.print(f"[red]No session matching '{args_str}'[/red]")
        return None
    if len(matching) > 1:
        con.print(
            f"[red]Ambiguous: '{args_str}' matches {len(matching)} sessions. Use a longer prefix or the number.[/red]"
        )
        return None
    return matching[0]


def _cmd_resume(ctx: CommandContext, cmd_args: str = ""):
    """Resume a previous session from JSONL log."""
    con = get_console()

    # Scope the session list by project (work_dir) + user, exactly like the Web
    # sidebar, so both entrypoints show a consistent set for the same project.
    # The running agent already carries the correctly-scoped work_dir/user_id;
    # fall back to the process cwd (which for the CLI equals the project).
    base_dir = _resume_base_dir(ctx)
    user_id = _resume_user_id(ctx)

    args_str, resume_at_uuid = _split_resume_at((cmd_args or "").strip())

    if args_str.casefold() == "all":
        every = [
            s
            for project in SessionLog.list_projects(user_id=user_id)
            for s in SessionLog.list_sessions(
                base_dir=project["base_dir"], work_dir=project["work_dir"]
            )
            if not s.get("archived")
        ]
        every.sort(key=lambda s: s["mtime"], reverse=True)
        if not every:
            con.print("[yellow]No sessions found to resume.[/yellow]")
            return
        _print_session_list(
            ctx,
            con,
            every,
            title="Sessions across all projects:",
            usage_hint="Usage: /resume <number|id-prefix> — resuming a session from "
            "another directory asks which directory to work in.",
        )
        return

    sessions = SessionLog.list_sessions(base_dir=base_dir)
    # Archived sessions are hidden from the picker (same "I don't want to see
    # this anymore" semantic as the Web UI sidebar), but an explicit id/prefix
    # match still searches the full unfiltered `sessions` list so an archived
    # session remains directly resumable by id.
    visible_sessions = [s for s in sessions if not s.get("archived")]

    if args_str:
        chosen = _select_session(ctx, con, args_str, sessions, visible_sessions, user_id)
        if chosen is None:
            return

        current_work_dir = ctx.agent_config.get("work_dir") or os.getcwd()
        choice = choose_resume_work_dir(
            chosen.get("work_dir"),
            current_work_dir,
            asker=ctx.ask_user_question_callback,
            printer=con.print,
        )
        if choice.cancelled:
            con.print("[yellow]Resume cancelled.[/yellow]")
            return

        agent_config = dict(ctx.agent_config)
        agent_config.pop("reasoning_effort_override", None)
        agent_config.pop("_skip_session_profile_persist", None)
        agent_config["session_id"] = chosen["session_id"]
        agent_config["_resume_at_uuid"] = resume_at_uuid
        # Pin storage to where the transcript already lives. Without this a
        # session resumed from elsewhere would be looked up in the current
        # project, come up empty, and silently start over.
        agent_config["session_base_dir"] = chosen["base_dir"]
        if choice.work_dir:
            if not enter_work_dir(choice.work_dir):
                con.print(f"[red]Cannot enter {choice.work_dir}; resume aborted.[/red]")
                return
            agent_config["work_dir"] = choice.work_dir
            con.print(f"[dim]Working directory: {choice.work_dir}[/dim]")
        if chosen.get("profile_name"):
            profile_name = chosen["profile_name"]
            try:
                apply_named_profile_to_agent_config(
                    agent_config, profile_name, source="session", effort_override=chosen.get("reasoning_effort_override"),
                )
            except ValueError as exc:
                agent_config["_skip_session_profile_persist"] = True
                con.print(
                    f"[yellow]Session profile '{profile_name}' is unavailable: {exc}. "
                    "Using the current profile instead.[/yellow]"
                )
            else:
                set_project_profile(agent_config.get("work_dir") or os.getcwd(), profile_name)

        # The resumed session's own CLI toggles (`/reasoning`, `/statusbar`,
        # `/debug`, `/peername`, `/permissions`) beat this work_dir's, the same way its
        # profile beats the project's active profile: one directory holds
        # sessions that were read differently, and resuming is a request for
        # the session as it was.
        apply_session_cli_prefs(agent_config, chosen.get("cli") or {})
        # `tui_state` is built once, at startup, so a resume has to push the
        # view preferences itself or the status bar keeps showing the previous
        # session's choice for the rest of the process.
        sync_view_prefs_to_tui(ctx.tui_state, agent_config)
        # `/tools add` history travels with the session too. Only the names
        # this process does not already have are instantiated.
        resumed_tools = (agent_config.get("_cli_prefs") or {}).get("extra_tools") or []
        new_tool_names = [name for name in resumed_tools if name not in (ctx.extra_tool_names or [])]
        if new_tool_names:
            ctx.extra_tool_names = list(ctx.extra_tool_names or []) + new_tool_names
            ctx.extra_tools = list(ctx.extra_tools or []) + configure_tools(new_tool_names)
            con.print(f"[dim]Extra tools from this session: {', '.join(new_tool_names)}[/dim]")
        current_agent = create_agent(
            agent_config,
            ctx.extra_tools,
            ctx.workspace,
            ctx.skills_registry,
            # /resume rebuilds the interactive session: a person is still here.
            include_ask_user_question=True,
            ask_user_question_callback=ctx.ask_user_question_callback,
            background_process_registry=ctx.background_processes,
            peer_session=ctx.peer_session,
            worktree_binder=ctx.worktree_binder,
            approve=ctx.approve,
        )
        # Eagerly load history into working_memory so /status, /context etc.
        # reflect the resumed state immediately (do not wait for the next _run
        # to lazily replay). Applies to both plain resume and `resume ... at <uuid>`.
        resumed, runs_built = hydrate_resumed_session(current_agent, resume_at_uuid)
        # Keep the model-visible context complete, but render a conversation
        # view so persisted tool payloads do not flood terminal scrollback.
        session_name = chosen.get("name")
        session_label = f"{session_name} ({chosen['session_id']})" if session_name else chosen["session_id"]
        display_resumed_transcript(current_agent.working_memory.runs, session_label)
        if resume_at_uuid is None and resumed:
            con.print(
                "[dim]Tip: `/fork` branches this conversation into a new session; "
                "`/fork list` shows the message ids to branch at.[/dim]"
            )

        if resume_at_uuid:
            # create_agent turned `at <uuid>` into a real fork, so the work
            # continues in a new session and the original branch stays intact.
            con.print(
                f"[green]Forked {session_label} at {resume_at_uuid[:8]} → new session "
                f"{current_agent.session_id} — restored {runs_built} runs into context[/green]"
            )
        else:
            con.print(
                f"[green]Resumed session: {session_label}"
                f" — restored {runs_built} runs into context[/green]"
            )
            print_interrupted_resume_notice(con, current_agent._session_log)

        # If the resumed session had an active goal, demote to paused for
        # safety — automatic continuation on resume is too surprising
        # without token-budget guards (P0).
        resumed_goal_manager = None
        if current_agent._session_log is not None:
            judge_model = current_agent.auxiliary_model or current_agent.model
            resumed_goal_manager = GoalManager(current_agent._session_log, judge_model=judge_model)
            state = resumed_goal_manager.load()
            if state is not None:
                if state.status == "active":
                    resumed_goal_manager.force_pause_on_resume()
                    con.print(f"  [yellow]⊙ Standing goal detected and paused for safety:[/yellow] {state.objective}")
                    con.print("  [dim]Use /goal resume to continue working on it.[/dim]")
                elif state.status in ("paused", "complete"):
                    con.print(f"  [dim]⊙ Previous goal ({state.status}): {state.objective}[/dim]")

        result = {
            "current_agent": current_agent,
            "goal_manager": resumed_goal_manager,
            "session_transition": {"source": "resume", "reason": "switch"},
        }
        if choice.work_dir:
            result["work_dir"] = choice.work_dir
        return result
    else:
        if not visible_sessions:
            con.print(
                "[yellow]No sessions in this directory.[/yellow] "
                "[dim]Use `/resume all` to list sessions from every project.[/dim]"
            )
            return
        _print_session_list(
            ctx,
            con,
            visible_sessions,
            title="Available sessions:",
            usage_hint=(
                f"Usage: /resume <number|name|id-prefix> "
                f"(e.g. /resume {visible_sessions[0]['session_id'][:8]})  ·  "
                f"/resume all lists every project"
            ),
        )
        return



def _cmd_rename(ctx: CommandContext, cmd_args: str = ""):
    """Rename the active session so it is easy to identify in `/resume`."""
    con = get_console()
    agent = ctx.current_agent
    if agent is None or not agent.session_id or agent._session_log is None:
        con.print("[yellow]No active session to rename.[/yellow]")
        return

    new_name = (cmd_args or "").strip()
    if not new_name:
        current_name = agent._session_log.get_name()
        session_label = f"{current_name} ({agent.session_id})" if current_name else agent.session_id
        con.print(f"  Current session: [cyan]{session_label}[/cyan]")
        con.print("  [dim]Usage: /rename <name>[/dim]")
        return

    try:
        agent._session_log.set_name(new_name)
    except OSError as error:
        con.print(f"  [red]Failed to rename session: {error}[/red]")
        return
    con.print(
        f"  [green]Renamed session[/green] [dim]{agent.session_id}[/dim] "
        f"[green]to[/green] [cyan]{new_name}[/cyan]"
    )



def _cmd_clear(ctx: CommandContext, cmd_args: str = ""):
    """Wipe the screen and start a new session — `/new` plus the terminal clear.

    Documented the same way by Codex (``/clear`` = clear the terminal and start
    a fresh chat, with ``Ctrl+L`` as the "just the screen" alternative), and by
    Claude Code / opencode, which go as far as making ``/clear`` an alias. The
    previous transcript is not deleted: it stays on disk and ``/resume``
    reaches it, which is what makes this safe to type.
    """
    con = get_console()
    os.system("clear" if os.name != "nt" else "cls")
    result = _start_fresh_session(ctx, source="clear")
    con.print("[info]Screen cleared; started a new session.[/info]")
    return result



def _cmd_compact(ctx: CommandContext, cmd_args: str = ""):
    con = get_console()
    agent = ctx.current_agent
    if not agent or not agent.working_memory:
        con.print("[yellow]No conversation history to compact.[/yellow]")
        return

    messages = agent.working_memory.messages
    msg_count = len(messages)
    if msg_count == 0:
        con.print("[yellow]No messages to compact.[/yellow]")
        return

    extra = cmd_args.strip() if cmd_args else ""
    if extra:
        con.print(
            "[dim]/compact takes no instructions — "
            "write them to the session notes file instead.[/dim]"
        )

    # Idle: _run_hooks is cleared after every run, so the agent's own
    # memory/experience hooks are only reachable through the defaults.
    hooks = agent._default_run_hooks
    if hooks is not None:
        _run_async_safe(hooks.on_pre_compact(agent=agent, messages=messages))

    cm = agent.tool_config.compression_manager if agent.tool_config else None
    if cm is None:
        con.print("[red]No compression manager on this agent; nothing to compact with.[/red]")
        return
    con.print(
        f"[dim]Compacting {msg_count} messages: writing session notes...[/dim]"
    )
    notes_path = notes_path_for(agent._session_log)
    notes_before = _read_notes(notes_path)
    compacted = _run_async_safe(apply_idle_compact(agent))
    if not compacted:
        con.print("[red]Compact failed; conversation left unchanged.[/red]")
        return
    con.print(f"[green]Compacted {msg_count} messages.[/green]")
    if notes_path is not None:
        shown_path = format_path_for_display(notes_path)
        notes_after = _read_notes(notes_path)
        if cm.last_notes_authored and notes_after != notes_before:
            hunk_lines = build_file_diff(notes_before, notes_after, shown_path).splitlines()[1:]
            added = sum(1 for line in hunk_lines if line.startswith("+"))
            removed = sum(1 for line in hunk_lines if line.startswith("-"))
            con.print(f"[dim]Session notes updated (+{added} -{removed}):[/dim]")
            display_diff(con, shown_path, notes_before, notes_after)
        else:
            con.print(f"[dim]Session notes unchanged:[/dim] [cyan]{shown_path}[/cyan]")

    if hooks is not None:
        _run_async_safe(hooks.on_post_compact(agent=agent, messages=messages))

    if ctx.tui_state is not None:
        breakdown = _run_async_safe(measure_context(agent))
        ctx.tui_state["context_tokens"] = breakdown.total
        ctx.tui_state["context_window"] = breakdown.window


def _read_notes(notes_path: Optional[str]) -> str:
    """Notes file text, ``""`` before the first cut wrote it."""
    if notes_path is None or not os.path.exists(notes_path):
        return ""
    return Path(notes_path).read_text(encoding="utf-8")



def _cmd_export(ctx: CommandContext, cmd_args: str = ""):
    """Save the session trace.

    /export                  copy JSONL to ./<session_id>.jsonl
    /export <path>           copy JSONL to that path
    /export jsonl [path]     same
    /export analysis [path]  Web-identical analysis JSON
    /export messages [path]  conversation-only JSON (no events / tool bodies)
    """
    con = get_console()
    agent = ctx.current_agent
    slog = agent._session_log if agent is not None else None
    args = shlex.split(cmd_args or "")
    kind = "jsonl"
    dest: Optional[str] = None
    if args and args[0] in {"jsonl", "analysis", "messages"}:
        kind = args[0]
        dest = args[1] if len(args) > 1 else None
    elif args:
        dest = args[0]

    if kind == "messages":
        _export_messages(ctx, dest)
        return

    if slog is None or not slog.exists():
        con.print("[yellow]No session log on disk to export.[/yellow]")
        return
    suffix = ".jsonl" if kind == "jsonl" else ".trace.json"
    target = Path(dest) if dest else Path(f"{agent.session_id}{suffix}")
    out = slog.export(target, kind=kind)
    con.print(f"  [green]Saved {kind} to {out}[/green]")


def _export_messages(ctx: CommandContext, dest: Optional[str]) -> None:
    """Save conversation history to a JSON file (excludes system prompts)."""
    con = get_console()
    agent = ctx.current_agent
    if not agent:
        con.print("[yellow]No conversation to save.[/yellow]")
        return

    messages = agent.working_memory.messages
    export_msgs = []
    for msg in messages:
        if msg.role == "system":
            continue
        content = msg.content or ""
        if isinstance(content, list):
            content = str(content)
        if isinstance(content, str):
            content = content.strip()
        entry = {"role": msg.role, "content": content}
        if msg.tool_calls:
            entry["tool_calls"] = len(msg.tool_calls)
        export_msgs.append(entry)

    if not export_msgs:
        con.print("[yellow]No messages to save.[/yellow]")
        return

    filename = dest if dest else f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    if not filename.endswith(".json"):
        filename += ".json"

    model_name = f"{ctx.agent_config.get('model_provider', '')}/{ctx.agent_config.get('model_name', '')}"

    data = {
        "model": model_name,
        "session_id": agent.session_id,
        "exported_at": datetime.now().isoformat(),
        "messages": export_msgs,
    }
    Path(filename).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    con.print(f"  [green]Saved {len(export_msgs)} messages to {filename}[/green]")


def _cmd_trace(ctx: CommandContext, cmd_args: str = ""):
    """Show the session Trace (same analysis as Web ``/traces``).

    /trace           overview (totals + rounds)
    /trace <n>       round n detail (1-based)
    /trace export [path]  copy JSONL (alias of /export jsonl)
    """
    con = get_console()
    agent = ctx.current_agent
    slog = agent._session_log if agent is not None else None
    if slog is None or not slog.exists():
        con.print("[yellow]No session log on disk. CLI always writes one; SDK needs session_id.[/yellow]")
        return

    args = shlex.split(cmd_args or "")
    if args and args[0].lower() == "export":
        rest = " ".join(args[1:])
        return _cmd_export(ctx, f"jsonl {rest}".strip())

    try:
        if not args:
            text = slog.format_trace()
        else:
            round_n = int(args[0])
            text = slog.format_trace(round_n=round_n)
    except ValueError:
        con.print("[red]Usage: /trace [n] | /trace export [path][/red]")
        return
    except IndexError as exc:
        con.print(f"[red]{exc}[/red]")
        return

    if args and ctx.open_pager_callback is not None and text.count("\n") > 24:
        ctx.open_pager_callback(f"Trace round {args[0]}", text)
        return
    con.print(text)



def _cmd_retry(ctx: CommandContext, cmd_args: str = ""):
    con = get_console()
    agent = ctx.current_agent
    if not agent:
        con.print("[yellow]No conversation to retry.[/yellow]")
        return
    wm = agent.working_memory
    last_user_msg = None
    for msg in reversed(wm.messages):
        if msg.role == "user":
            last_user_msg = msg
            break
    if last_user_msg is None or not last_user_msg.content:
        con.print("[yellow]No user message found to retry.[/yellow]")
        return
    durable = last_user_msg.durable_content()
    user_text = durable if isinstance(durable, str) else str(durable)
    if wm.runs:
        wm.runs.pop()
    while wm.messages and wm.messages[-1].role in ("assistant", "tool"):
        wm.messages.pop()
    if wm.messages and wm.messages[-1].role == "user":
        wm.messages.pop()
    if ctx.pending_queue is not None:
        ctx.pending_queue.put(user_text)
        preview = user_text[:60] + ("..." if len(user_text) > 60 else "")
        con.print(f"  [green]Retrying: {preview}[/green]")


def _cmd_continue(ctx: CommandContext, cmd_args: str = ""):
    """Queue a continuation prompt after resuming an interrupted session."""
    con = get_console()
    agent = ctx.current_agent
    if not agent:
        con.print("[yellow]No active conversation to continue.[/yellow]")
        return
    if ctx.pending_queue is None:
        con.print("[yellow]Interactive queue unavailable; type your continuation directly.[/yellow]")
        return
    slog = getattr(agent, "_session_log", None)
    if not (cmd_args or "").strip() and slog is not None and not slog.is_tail_interrupted():
        con.print("[dim]Last turn was not interrupted; pass `/continue <prompt>` to queue a follow-up.[/dim]")
        return
    prompt = (cmd_args or "").strip() or "Continue from where you were interrupted."
    ctx.pending_queue.put(prompt)
    con.print(f"  [green]Continuing interrupted session:[/green] [dim]{prompt}[/dim]")



def _cmd_undo(ctx: CommandContext, cmd_args: str = ""):
    """Deprecated: /undo only removed conversation messages, never the files the
    agent edited. Redirect users to /rewind, which rolls back code + conversation."""
    con = get_console()
    con.print(
        "  [yellow]/undo is deprecated — it removed the last exchange but never the "
        "files the agent edited. Use /rewind to roll back code + conversation.[/yellow]"
    )
    from agentica.cli.rewind import get_turn_checkpointer, print_turn_list

    agent = ctx.current_agent
    session_id = (agent.session_id if agent is not None else None) or "default"
    tc = get_turn_checkpointer(ctx.tui_state or {}, session_id)
    print_turn_list(con, tc.list_turns())
