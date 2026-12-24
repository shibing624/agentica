# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Runtime slash commands: queue, steer, bg, fork, peers, rewind
"""

from __future__ import annotations

import os
import shlex
import threading
from datetime import datetime
from pathlib import Path

from rich.markup import escape

from agentica.cli.commands.context import (
    IMAGE_EXTENSIONS,
    CommandContext,
    queue_ahead_of_goal_continuation,
)
from agentica.cli.commands.session import display_resumed_transcript, hydrate_resumed_session
from agentica.cli.display import (
    show_help,
)
from agentica.cli.runtime import (
    _generate_session_id,
    create_agent,
    get_console,
)
from agentica.agent.goals import GoalManager
from agentica.memory.models import AgentRun
from agentica.session.log import local_turn_stamp
from agentica.model.message import Message
from agentica.run.config import RunConfig
from agentica.run.response import RunResponse
from agentica.subagents import SubagentRegistry
from agentica.ticket import current_ticket_id

# ==================== Command Handlers ====================


def _cmd_help(ctx: CommandContext, cmd_args: str = ""):
    show_help(skills_registry=ctx.skills_registry)



def _cmd_exit(ctx: CommandContext, cmd_args: str = ""):
    return "EXIT"



def _cmd_paste(ctx: CommandContext, cmd_args: str = ""):
    con = get_console()
    if ctx.attached_images is None or ctx.image_counter is None:
        con.print("[dim]Image paste not available.[/dim]")
        return
    from agentica.cli.clipboard import has_clipboard_image
    from agentica.cli.interactive.attachments import _try_attach_clipboard_image

    if has_clipboard_image():
        if not _try_attach_clipboard_image(ctx.attached_images, ctx.image_counter):
            con.print("  [dim]Clipboard has an image but extraction failed.[/dim]")
    else:
        con.print("  [dim]No image found in clipboard.[/dim]")



def _cmd_image(ctx: CommandContext, cmd_args: str = ""):
    con = get_console()
    if ctx.attached_images is None or ctx.image_counter is None:
        con.print("[dim]Image attachment not available.[/dim]")
        return
    raw_args = cmd_args.strip()
    if not raw_args:
        con.print("  [dim]Usage: /image <path>  e.g. /image /path/to/image.png[/dim]")
        return

    from agentica.cli.interactive.attachments import _resolve_attachment_path, _split_path_input

    path_token, _ = _split_path_input(raw_args)
    image_path = _resolve_attachment_path(path_token)
    if image_path is None:
        con.print(f"  [dim]File not found: {path_token}[/dim]")
        return
    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        con.print(f"  [dim]Not a supported image file: {image_path.name}[/dim]")
        return

    ctx.attached_images.append(image_path)
    ctx.image_counter[0] += 1



def _extract_queue_text(item) -> str:
    """Extract display text from a queue payload (str, tuple, etc.)."""
    if isinstance(item, tuple):
        if item[0] == "__BTW__":
            return str(item[1])
        return str(item[0])  # (text, images)
    return str(item)



def _cmd_queue(ctx: CommandContext, cmd_args: str = ""):
    con = get_console()
    pq = ctx.pending_queue
    args = cmd_args.strip()

    if not args:
        items = pq.peek_all() if pq else []
        if items:
            con.print(f"  [cyan]Queued messages ({len(items)}):[/cyan]")
            for i, item in enumerate(items):
                preview = _extract_queue_text(item)[:80]
                con.print(f"    {i + 1}. [dim]{preview}[/dim]")
            con.print()
        con.print(
            "  [dim]Usage: /queue <prompt>  |  /queue list  |  /queue edit <n> <text>  |  /queue insert <n> <text>  |  /queue remove <n>  |  /queue clear[/dim]"
        )
        con.print("  [dim]See also: /steer (nudge current run) · /background (run in parallel)[/dim]")
        return

    sub = args.split(maxsplit=1)
    subcommand = sub[0].lower()

    if subcommand == "list":
        if pq is None or pq.empty():
            con.print("  [dim]Queue is empty.[/dim]")
            return
        items = pq.peek_all()
        con.print(f"  [cyan]Queued messages ({len(items)}):[/cyan]")
        for i, item in enumerate(items):
            con.print(f"    {i + 1}. [dim]{_extract_queue_text(item)[:80]}[/dim]")
        return

    if subcommand == "clear":
        if pq is None:
            return
        n = pq.qsize()
        pq.clear()
        con.print(f"  [green]Cleared {n} queued message(s).[/green]")
        return

    if subcommand == "remove":
        if pq is None:
            return
        idx_str = sub[1].strip() if len(sub) > 1 else ""
        if not idx_str.isdigit():
            con.print("  [dim]Usage: /queue remove <number>[/dim]")
            return
        idx = int(idx_str) - 1
        if pq.remove_index(idx):
            con.print(f"  [green]Removed queued message #{idx + 1}.[/green]")
        else:
            con.print(f"  [red]Invalid index: {idx + 1}[/red]")
        return

    if subcommand == "edit":
        if pq is None:
            return
        rest = sub[1].strip() if len(sub) > 1 else ""
        parts = rest.split(maxsplit=1)
        if len(parts) < 2 or not parts[0].isdigit() or not parts[1].strip():
            con.print("  [dim]Usage: /queue edit <number> <new text>[/dim]")
            return
        idx = int(parts[0]) - 1
        new_text = parts[1]
        if pq.replace_index(idx, new_text):
            preview = new_text[:80] + ("..." if len(new_text) > 80 else "")
            con.print(f"  [green]Edited queued message #{idx + 1}:[/green] [dim]{preview}[/dim]")
        else:
            con.print(f"  [red]Invalid index: {idx + 1}[/red]")
        return

    if subcommand == "insert":
        if pq is None:
            return
        rest = sub[1].strip() if len(sub) > 1 else ""
        parts = rest.split(maxsplit=1)
        if len(parts) < 2 or not parts[0].isdigit() or not parts[1].strip():
            con.print("  [dim]Usage: /queue insert <number> <text>  (1 = front, qsize+1 = back)[/dim]")
            return
        idx = int(parts[0]) - 1
        new_text = parts[1]
        if pq.insert_index(idx, new_text):
            preview = new_text[:80] + ("..." if len(new_text) > 80 else "")
            con.print(f"  [green]Inserted at position #{idx + 1}:[/green] [dim]{preview}[/dim]")
        else:
            con.print(f"  [red]Invalid index: {idx + 1} (valid range: 1..{pq.qsize() + 1})[/red]")
        return

    # Default: queue a prompt
    pq.put(args)
    preview = args[:80] + ("..." if len(args) > 80 else "")
    if not ctx.agent_running:
        con.print(f"  Queued: {preview}")



def _cmd_steer(ctx: CommandContext, cmd_args: str = ""):
    """Inject guidance into the running agent's tool loop (mid-task).

    Unlike /queue (runs as a fresh turn after the current run finishes), /steer
    is consumed between tool batches of the CURRENT run, so the agent can course-
    correct without being interrupted.

    Guidance is never dropped. When there is no live run to inject into it falls
    back to a queued turn, placed ahead of any goal continuation prompt. Two
    windows make that fallback matter under a standing goal: the seconds the
    loop spends judging a finished turn (the agent is idle but the loop is very
    much alive), and the TOCTOU gap where the run ends between the UI's
    ``agent_running`` check and ``steer()`` — the case ``Agent.steer`` documents
    as "the caller MUST fall back to queuing".
    """
    con = get_console()
    guidance = cmd_args.strip()
    if not guidance:
        con.print("  [dim]Usage: /steer <guidance>  (e.g. /steer don't change the API, keep it compatible)[/dim]")
        return
    if ctx.agent_running and ctx.current_agent.steer(guidance):
        con.print("  [green]Steering queued — the agent will see it on its next step.[/green]")
        return
    if ctx.pending_queue is None:
        con.print("  [yellow]Agent isn't running — use /queue to send this as the next message instead.[/yellow]")
        return
    queue_ahead_of_goal_continuation(ctx.pending_queue, guidance)
    con.print("  [green]Agent isn't mid-run — queued as the next turn.[/green]")



def _print_fork_points(con, session_log, session_id: str) -> None:
    """List the current session's user messages as branchable points."""
    messages = session_log.list_user_messages(limit=20)
    if not messages:
        con.print("  [dim]This session has no messages yet — nothing to fork.[/dim]")
        return
    con.print(f"  [bold]Fork points in {session_id}[/bold] [dim](newest first)[/dim]\n")
    for i, message in enumerate(messages, 1):
        stamp = local_turn_stamp(message.get("timestamp"))
        preview = " ".join((message.get("content") or "").split())[:76]
        con.print(f"    [cyan]{i:>2}[/cyan]  [dim]{message['uuid'][:8]}[/dim]  {stamp}")
        con.print(f"        {preview}")
    con.print(
        "\n  [dim]/fork <n>       branch off just BEFORE that message, so you can ask it "
        "differently[/dim]"
    )
    con.print("  [dim]/fork <uuid>    same, addressed by the id shown above[/dim]")
    con.print(
        f"  [dim]/resume {session_id[:8]} at <uuid>   re-enter this session from a point "
        "(the uuid is KEPT)[/dim]"
    )



def _cmd_fork(ctx: CommandContext, cmd_args: str = ""):
    """Branch the current conversation into a new session.

    ``/fork`` branches here and now: the whole conversation carries over and you
    keep talking, only in a new session, so whatever you do next does not land in
    the transcript you branched from. ``/fork list`` shows this session's messages
    with the ids to branch at, and ``/fork <n|uuid>`` branches just before one of
    them, putting the model back where it was when you asked — free to answer
    differently. The original session is untouched and stays resumable either way.
    """
    con = get_console()
    agent = ctx.current_agent
    session_log = agent._session_log if agent is not None else None
    if session_log is None or not session_log.exists():
        con.print("  [yellow]This session has nothing on disk yet — nothing to fork.[/yellow]")
        return

    target = (cmd_args or "").strip()
    if target == "list":
        _print_fork_points(con, session_log, agent.session_id)
        return

    chosen = None
    fork_at = None
    if target:
        messages = session_log.list_user_messages(limit=20)
        # A uuid prefix can be all digits, so "is it a number" is not enough to
        # tell the two forms apart — only a number that indexes the list is one.
        if target.isdecimal() and 1 <= int(target) <= len(messages):
            chosen = messages[int(target) - 1]
        else:
            matching = [m for m in messages if m["uuid"].startswith(target)]
            if len(matching) != 1:
                con.print(
                    f"  [red]'{target}' matches {len(matching)} fork points. "
                    "Run /fork list to see them.[/red]"
                )
                return
            chosen = matching[0]

        # `at <uuid>` truncates inclusively, so branching off *before* the chosen
        # question means forking at the entry in front of it — otherwise the
        # branch would end on an unanswered user turn.
        fork_at = session_log.uuid_before(chosen["uuid"])
        if fork_at is None:
            con.print(
                "  [yellow]That is the first message in the session — a branch before it would "
                "be empty. Use /new for a fresh session.[/yellow]"
            )
            return

    source_session_id = agent.session_id
    agent_config = dict(ctx.agent_config)
    agent_config["session_id"] = source_session_id
    # No fork point means "branch at the tip": copy the whole log, which is what
    # `SessionLog.fork(at_uuid=None)` does.
    if fork_at is None:
        agent_config["_fork_session"] = True
    else:
        agent_config["_resume_at_uuid"] = fork_at
    current_agent = create_agent(
        agent_config,
        ctx.extra_tools,
        ctx.workspace,
        ctx.skills_registry,
        # /fork branches this interactive session: a person is still here.
        include_ask_user_question=True,
        ask_user_question_callback=ctx.ask_user_question_callback,
        background_process_registry=ctx.background_processes,
        peer_session=ctx.peer_session,
        worktree_binder=ctx.worktree_binder,
        approve=ctx.approve,
    )
    if current_agent.session_id == source_session_id:
        con.print("  [red]Fork failed — the session log could not be branched.[/red]")
        return

    _, runs_built = hydrate_resumed_session(current_agent)
    display_resumed_transcript(
        current_agent.working_memory.runs, current_agent.session_id or ""
    )
    if chosen is None:
        con.print(
            f"[green]Forked into {current_agent.session_id} — carried over the whole "
            f"conversation ({runs_built} runs). Keep going; nothing you say now "
            f"touches the original.[/green]"
        )
    else:
        dropped = " ".join((chosen.get("content") or "").split())[:60]
        con.print(
            f"[green]Forked into {current_agent.session_id} — dropped '{dropped}' and "
            f"everything after it; restored {runs_built} runs into context[/green]"
        )
    con.print(
        f"  [dim]Forked from {source_session_id} — resume it any time with "
        f"`/resume {source_session_id}` here, or `agentica resume {source_session_id}` "
        f"from a shell[/dim]"
    )

    goal_manager = None
    if current_agent._session_log is not None:
        judge_model = current_agent.auxiliary_model or current_agent.model
        goal_manager = GoalManager(current_agent._session_log, judge_model=judge_model)
        state = goal_manager.load()
        if state is not None and state.status == "active":
            # Same reasoning as /resume: continuing a standing goal by itself on
            # a branch the user just created is too surprising.
            goal_manager.force_pause_on_resume()
            con.print(f"  [yellow]⊙ Standing goal paused on the branch:[/yellow] {state.objective}")
    return {
        "current_agent": current_agent,
        "goal_manager": goal_manager,
        "session_transition": {"source": "fork", "reason": "fork"},
    }



def _print_peer_details(con, info, *, indent: str) -> None:
    """Print one session's fields, aligned, from ``PeerInfo.detail_rows()``.

    The rows come from ``PeerInfo.detail_rows()``.
    """
    rows = info.detail_rows()
    width = max((len(label) for label, _ in rows), default=0)
    for label, value in rows:
        con.print(f"{indent}{label + ':':<{width + 1}} [dim]{value}[/dim]")


def _cmd_list_agents(ctx: CommandContext, cmd_args: str = ""):
    """Show the user's other live CLI sessions."""
    con = get_console()
    peers = ctx.peer_session
    if peers is None:
        con.print("  [yellow]Cross-session messaging is not active in this session.[/yellow]")
        return

    con.print(f"  This session: [cyan]{peers.name}[/cyan] [dim]peer={peers.peer_id}[/dim]")
    _print_peer_details(con, peers.info, indent="  ")
    pending = peers.unread_count()
    if pending:
        con.print(f"  [yellow]{pending} message(s) waiting to be read[/yellow]")

    live = peers.list_peers()
    if not live:
        con.print("  [dim]No other live sessions.[/dim]")
        return
    con.print(f"\n  [cyan]Other live sessions ({len(live)}):[/cyan]")
    for info in live:
        con.print(f"    [bold]{info.name}[/bold] [dim]peer={info.peer_id}[/dim]  pid={info.pid}")
        _print_peer_details(con, info, indent="      ")



def _work_dir_root(ctx: CommandContext) -> Path:
    return Path(ctx.current_agent.work_dir or os.getcwd()).expanduser().resolve()



def _is_inside_work_dir(path: str, root: Path) -> bool:
    try:
        Path(path).expanduser().resolve().relative_to(root)
        return True
    except ValueError:
        return False



def _cmd_rewind(ctx: CommandContext, cmd_args: str = ""):
    """Rewind code and conversation to the start of a previous turn.

    /rewind [list]                -> list rewindable turns (newest first)
    /rewind <n>                   -> preview what rewinding turn <n> restores
    /rewind <n> --yes             -> rewind code + conversation to turn <n> start
    """
    con = get_console()
    from agentica.agent.checkpoint import RewindScope
    from agentica.cli.rewind import get_turn_checkpointer, print_turn_list, truncate_conversation

    agent = ctx.current_agent
    session_id = agent.session_id or "default"
    tc = get_turn_checkpointer(ctx.tui_state or {}, session_id)
    args = cmd_args.strip()
    try:
        parts = shlex.split(args)
    except ValueError as exc:
        con.print(f"  [red]Invalid rewind command: {exc}[/red]")
        return
    sub = parts[0].lower() if parts else "list"

    turns = tc.list_turns()

    if sub == "list":
        print_turn_list(con, turns)
        return

    if sub == "rewind":
        if len(parts) < 2:
            con.print("  [dim]Usage: /rewind <n> \\[--yes][/dim]")
            return
        turn_str = parts[1]
    elif sub.isdigit():
        turn_str = sub
    else:
        con.print("  [dim]Usage: /rewind \\[list] | <n> \\[--yes][/dim]")
        return
    try:
        turn = int(turn_str)
    except ValueError:
        con.print(f"  [red]Invalid turn number '{turn_str}'.[/red]")
        return
    target = next((c for c in turns if c.turn == turn), None)
    if target is None:
        con.print(f"  [red]No checkpoint for turn {turn}.[/red]")
        return

    root = _work_dir_root(ctx)
    outside = [f.path for f in target.files if not _is_inside_work_dir(f.path, root)]
    if outside:
        con.print(f"  [red]Refusing to rewind files outside work_dir: {root}[/red]")
        for path in outside[:5]:
            con.print(f"    [dim]{path}[/dim]")
        return

    if "--yes" not in parts:
        con.print(f"  [yellow]Rewind to turn {turn} start:[/yellow]")
        if target.prompt:
            con.print(f"    prompt: {target.prompt.strip()[:80]}")
        con.print(f"    files:  {len(target.files)}")
        if target.msg_index is not None:
            con.print(f"    conversation: truncates to before message {target.msg_index}")
        con.print("  [yellow]Re-run with --yes to rewind code + conversation.[/yellow]")
        return

    result = tc.rewind(turn, RewindScope.BOTH)
    removed = truncate_conversation(agent, result.msg_index)
    con.print(
        f"  [green]Rewound to turn {turn} start: "
        f"{len(result.restored_paths)} file(s) restored, "
        f"{removed} message(s) removed.[/green]"
    )
    return



def _cmd_btw(ctx: CommandContext, cmd_args: str = ""):
    """Ephemeral side question — dispatched as concurrent task, no tools, not persisted."""
    con = get_console()
    question = cmd_args.strip()
    if not question:
        con.print("  [dim]Usage: /btw <question>   (quick aside; for a persisted parallel task use /background)[/dim]")
        return
    if ctx.current_agent is None:
        con.print("[yellow]No active agent.[/yellow]")
        return
    if ctx.pending_queue is not None:
        ctx.pending_queue.put(("__BTW__", question))
        con.print(f"  [dim]Side question: {question[:60]}{'...' if len(question) > 60 else ''}[/dim]")



def _stop_session_jobs(ctx: CommandContext, target: str) -> tuple[int, list[dict]]:
    """Stop one (or every) background job for this session, across processes.

    Returns ``(confirmed_stopped_count, stop_unknown_views)``. Counts only jobs
    that were actually running and confirmed dead, so ``/stop`` never claims an
    already-finished or still-alive (``stop_unknown``) job was stopped.
    """
    from agentica.tools.background_processes import (
        load_session_job_views,
        stop_all_session_jobs,
        stop_session_job,
    )

    registry = ctx.background_processes
    records_dir = getattr(registry, "records_dir", None)
    user_id = getattr(registry, "user_id", None)
    if registry is None and records_dir is None:
        return 0, []
    session_id = _current_session_id(ctx) or getattr(registry, "session_id", None)
    if target.strip().lower() in {"all", "*"}:
        views = stop_all_session_jobs(records_dir, registry, user_id=user_id, session_id=session_id)
        unknown = [v for v in views if v.get("status") == "stop_unknown"]
        confirmed = len(views) - len(unknown)
        return confirmed, unknown
    running_before = {
        str(v.get("id"))
        for v in load_session_job_views(records_dir, registry, session_id=session_id)
        if v.get("status") in ("running", "stop_unknown")
    }
    if not running_before:
        return 0, []
    view = stop_session_job(records_dir, target, registry, user_id=user_id, session_id=session_id)
    if view is None:
        return 0, []
    if view.get("status") == "stop_unknown":
        return 0, [view]
    if view.get("status") != "stopped":
        return 0, []
    return (1 if str(view.get("id")) in running_before else 0), []


def _session_job_views(ctx: CommandContext, *, include_finished: bool = True):
    """This session's background jobs, read the way every other surface reads them.

    ``/ps`` used to answer from the registry's in-memory list alone. That list
    only contains jobs *this process* started, so a job started by the gateway,
    by the IM bridge or by a second CLI on the same session was invisible here
    while Desktop/Web/IM listed it — one question with two answers, and the CLI's
    was the strictly smaller one. ``load_session_job_views`` merges memory with
    the per-session records on disk; it is the single read model.
    """
    from agentica.tools.background_processes import load_session_job_views

    registry = ctx.background_processes
    records_dir = getattr(registry, "records_dir", None)
    if registry is None and records_dir is None:
        return []
    session_id = _current_session_id(ctx) or getattr(registry, "session_id", None)
    views = load_session_job_views(records_dir, registry, session_id=session_id)
    if include_finished:
        return views
    return [v for v in views if v.get("status") == "running"]


def _active_subagents(ctx: CommandContext) -> list[dict]:
    if ctx.current_agent is None:
        return []
    return SubagentRegistry().list_active(ctx.current_agent)


_LIVE_JOB_STATUSES = {"running", "unwatched", "stop_unknown"}
_PS_MAX_SETTLED = 8


def _current_session_id(ctx: CommandContext) -> str:
    agent = ctx.current_agent
    return str(getattr(agent, "session_id", "") or "") if agent is not None else ""


def _session_tag(session_id: str, current_session_id: str) -> str:
    """Tag for an item that belongs to another session (empty when current)."""
    if session_id and current_session_id and session_id != current_session_id:
        return f"[other session: {session_id}] "
    if session_id and not current_session_id:
        return f"[session: {session_id}] "
    return ""


def _all_session_job_views(ctx: CommandContext, *, include_finished: bool = True) -> list[dict]:
    """Every session's background terminals, for the explicit ``/ps all`` view."""
    from agentica.tools.background_processes import list_all_job_views

    registry = ctx.background_processes
    agent = ctx.current_agent
    user_id = getattr(agent, "user_id", None) or getattr(registry, "user_id", None)
    try:
        views = list_all_job_views(user_id=user_id, registry=registry)
    except Exception:
        views = []
    if not include_finished:
        views = [v for v in views if v.get("status") in _LIVE_JOB_STATUSES]
    return views


def _supervision_tasks(ctx: CommandContext, *, all_sessions: bool = False) -> list:
    """This session's active supervision tasks (empty without an agent scope)."""
    if ctx.current_agent is None:
        return []
    try:
        from agentica.cli.commands.supervise_cmd import active_supervision_tasks

        return active_supervision_tasks(ctx, all_sessions=all_sessions)
    except Exception:
        return []


def _other_session_work(ctx: CommandContext) -> tuple[int, int, int]:
    """Counts of live work owned by *other* sessions: (terminals, agents, supervision)."""
    current = _current_session_id(ctx)
    if not current:
        return 0, 0, 0
    other_terms = sum(
        1 for v in _all_session_job_views(ctx, include_finished=False)
        if str(v.get("session_id") or "") and str(v.get("session_id")) != current
    )
    other_agents = sum(
        1 for _tid, info in ctx.bg_tasks.items()
        if str(info.get("session_id") or "") and str(info.get("session_id")) != current
    )
    other_sv = 0
    try:
        from agentica.supervision.store import list_tasks

        agent = ctx.current_agent
        user_id = getattr(agent, "user_id", None)
        other_sv = sum(
            1 for task in list_tasks(user_id=user_id, include_done=False, limit=200)
            if str(getattr(task, "session_id", "") or "") and task.session_id != current
        )
    except Exception:
        pass
    return other_terms, other_agents, other_sv


def _job_progress_bits(view: dict) -> str:
    """Watch telemetry (completed/total, ETA, health) or the last log line."""
    from agentica.tools.supervise_tool import _fmt_eta

    bits: list[str] = []
    telem = view.get("telemetry") or {}
    if "completed" in telem:
        total = telem.get("total")
        bits.append(f"{telem['completed']}/{total}" if total else str(telem["completed"]))
    if telem.get("eta_seconds"):
        eta = _fmt_eta(telem["eta_seconds"])
        if eta:
            bits.append(f"eta {eta}")
    if telem.get("health") and telem["health"] != "running":
        bits.append(f"health {telem['health']}")
    if not bits and view.get("progress"):
        bits.append(" ".join(str(view["progress"]).split())[:120])
    return " | ".join(bits)


def _cmd_ps(ctx: CommandContext, cmd_args: str = ""):
    """List subagents, background terminals (live + recently finished), supervision tasks.

    Defaults to the current session. ``/ps all`` adds every other session's
    work; those rows are prefixed with their origin session so they can never
    be mistaken for this session's context.
    """
    con = get_console()
    current_sid = _current_session_id(ctx)
    want_all = any(tok.lower() in {"all", "--all"} for tok in (cmd_args or "").split())
    active_agents = [
        (tid, info) for tid, info in ctx.bg_tasks.items()
        if want_all or not current_sid or not info.get("session_id") or info.get("session_id") == current_sid
    ]
    all_terminals = (
        _all_session_job_views(ctx, include_finished=True) if want_all
        else _session_job_views(ctx, include_finished=True)
    )
    terminals = [v for v in all_terminals if v.get("status") in _LIVE_JOB_STATUSES]
    settled = [v for v in all_terminals if v.get("status") not in _LIVE_JOB_STATUSES]
    subagents = _active_subagents(ctx)
    supervision = _supervision_tasks(ctx, all_sessions=want_all)
    has_foreign = want_all and (
        any(_session_tag(str(v.get("session_id") or ""), current_sid) for v in all_terminals)
        or any(_session_tag(str(getattr(t, "session_id", "") or ""), current_sid) for t in supervision)
        or any(_session_tag(str(info.get("session_id") or ""), current_sid) for _, info in active_agents)
    )

    if not active_agents and not all_terminals and not subagents and not supervision:
        scope = "across all sessions" if want_all else "in this session"
        con.print(f"  [dim]No active background tasks {scope}.[/dim]")
        con.print("  [dim]Use /background <prompt>, task(background=True) or execute(background=True).[/dim]")
        return

    if has_foreign:
        con.print("  [dim]All sessions — rows from other sessions are tagged [other session: <id>].[/dim]")

    if subagents:
        con.print(f"  [cyan]Subagents ({len(subagents)}):[/cyan]")
        for view in subagents:
            tool = f" · {view['current_tool']}" if view["current_tool"] else ""
            model = f" · {view['model']}" if view.get("model") else ""
            tools = f" · {view['tool_count']} tools" if view.get("tool_count") else ""
            con.print(
                f"    {view['agent_id']} ({view['run_id']}) · {view['subagent_type']} · "
                f"{view['status']} · {view['elapsed_seconds']:.1f}s{tool}{tools}{model}\n      {view['task']}",
                markup=False, highlight=False,
            )

    if terminals:
        con.print(f"  [cyan]Background terminals ({len(terminals)}):[/cyan]")
        for view in terminals:
            kind = view.get("kind") or "command"
            tag = _session_tag(str(view.get("session_id") or ""), current_sid) if want_all else ""
            con.print(
                f"    {tag}#{view.get('num')} {view.get('id')} [{kind}/{view.get('status')}] "
                f"pid={view.get('pid')} elapsed={view.get('elapsed')}",
                markup=False, highlight=False,
            )
            # Full command on its own lines — /ps is the inspection surface,
            # so never truncate here (preview is only for one-line status UI).
            label = view.get("label") or ""
            command = view.get("command") or ""
            if label and label != command:
                con.print(f"      [bold]{escape(label)}[/bold]")
            for line in command.splitlines() or [""]:
                con.print(f"      {line}", markup=False, highlight=False)
            progress = _job_progress_bits(view)
            if progress:
                con.print(f"      [dim]progress: {escape(progress)}[/dim]")
            con.print(f"      [dim]log: {escape(str(view.get('log_path') or ''))}[/dim]")

    if settled:
        settled.sort(key=lambda v: v.get("finished_at_ms") or 0, reverse=True)
        con.print(f"  [dim]Recently finished terminals ({len(settled)}):[/dim]")
        for view in settled[:_PS_MAX_SETTLED]:
            kind = view.get("kind") or "command"
            tag = _session_tag(str(view.get("session_id") or ""), current_sid) if want_all else ""
            con.print(
                f"    {tag}#{view.get('num')} {view.get('id')} [{kind}/{view.get('status')}] "
                f"exit={view.get('exit_code')} elapsed={view.get('elapsed')}",
                markup=False, highlight=False,
            )
        if len(settled) > _PS_MAX_SETTLED:
            con.print(f"    [dim]... and {len(settled) - _PS_MAX_SETTLED} older finished job(s)[/dim]")

    if supervision:
        con.print(f"  [cyan]Supervision ({len(supervision)}):[/cyan]")
        for task in supervision:
            tag = _session_tag(str(getattr(task, "session_id", "") or ""), current_sid) if want_all else ""
            con.print(
                f"    {tag}{task.id} [{task.status}] {task.name} — monitors: {len(task.monitors)}",
                markup=False, highlight=False,
            )
        con.print("  [dim]Inspect with /supervise <task_id> (or /supervise all).[/dim]")

    if active_agents:
        con.print(f"  [cyan]Background agents ({len(active_agents)}):[/cyan]")
        for tid, info in active_agents:
            prompt = info["prompt"] or ""
            tag = _session_tag(str(info.get("session_id") or ""), current_sid) if want_all else ""
            con.print(f"    {tag}#{info['num']} [dim]{escape(str(tid))}[/dim]")
            for line in prompt.splitlines() or [""]:
                con.print(f"      {line}", markup=False, highlight=False)

    con.print("  [dim]Stop one with /stop <sa_…|id|pid|#n>, or every one with /stop all.[/dim]")

    if not want_all:
        other_terms, other_agents, other_sv = _other_session_work(ctx)
        bits = []
        if other_terms:
            bits.append(f"{other_terms} terminal(s)")
        if other_agents:
            bits.append(f"{other_agents} background agent(s)")
        if other_sv:
            bits.append(f"{other_sv} supervision task(s)")
        if bits:
            con.print(
                f"  [dim]Other sessions: {', '.join(bits)} — /ps all to view "
                "(rows are tagged with their session).[/dim]"
            )



def _cmd_background(ctx: CommandContext, cmd_args: str = ""):
    """Run a prompt in the background (independent agent with context snapshot)."""
    con = get_console()
    prompt = cmd_args.strip()
    if not prompt:
        _cmd_ps(ctx, "")
        con.print("  [dim]Usage: /background <prompt>[/dim]")
        con.print("  [dim]See also: /queue (next turn, same session) · /btw (quick aside, not persisted)[/dim]")
        return

    ctx.bg_task_counter += 1
    task_num = ctx.bg_task_counter
    task_id = f"bg_{datetime.now().strftime('%H%M%S')}_{task_num}"

    ctx.bg_tasks[task_id] = {
        "thread": None, "agent": None, "prompt": prompt, "num": task_num,
        "session_id": _current_session_id(ctx),
    }

    # Capture references needed by the background thread
    agent_config = ctx.agent_config
    extra_tools = ctx.extra_tools
    workspace = ctx.workspace
    skills_registry = ctx.skills_registry
    bg_tasks = ctx.bg_tasks

    # Snapshot current conversation context for the background agent.
    # History is loaded via working_memory.runs (not .messages) by the runner,
    # so we must inject a synthetic AgentRun with the snapshot messages.
    context_snapshot = []
    main_agent = ctx.current_agent
    if main_agent and main_agent.working_memory and main_agent.working_memory.messages:
        for msg in main_agent.working_memory.messages:
            if msg.role in ("user", "assistant") and msg.content:
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
                if len(content) > 500:
                    content = content[:500] + "..."
                context_snapshot.append(Message(role=msg.role, content=content))
        # Keep only last 10 messages to avoid blowing up context
        context_snapshot = context_snapshot[-10:]

    # This thread does not inherit the turn's contextvars, so the dispatch it
    # belongs to has to be handed over explicitly — otherwise the background
    # session would start a new ticket and its records would not line up with
    # the conversation that asked for it.
    dispatch_ticket = current_ticket_id()

    def _run_bg():
        bg_config = dict(agent_config)
        bg_config["session_id"] = _generate_session_id()
        bg_config["debug"] = False
        bg_agent = create_agent(
            bg_config,
            extra_tools,
            workspace,
            skills_registry,
            # /bg hands the prompt to a thread and returns to the TUI, and this
            # call deliberately passes no ``approve=`` — so the bg agent already
            # gets the non-interactive approver (deny-on-park) rather than the
            # TUI closer the live agent uses. This is the same judgment for the
            # sibling gate: the user is not sitting in front of *this* task, and
            # the question tool has no timeout by design, so a question here
            # would park the thread with no owner to answer it.
            include_ask_user_question=False,
            background_process_registry=ctx.background_processes,
            # Keep the shared registry bound to the main interactive session;
            # rebinding it to this ephemeral /bg session_id would mis-stamp all
            # subsequent main-session background terminals.
            bind_background_session=False,
        )
        bg_tasks[task_id]["agent"] = bg_agent

        # Inject context snapshot as a synthetic AgentRun so the runner
        # picks it up via get_messages_from_last_n_runs().
        if context_snapshot:
            synthetic_run = AgentRun(
                response=RunResponse(messages=context_snapshot),
            )
            bg_agent.working_memory.runs.append(synthetic_run)

        result_text = ""
        try:
            response = bg_agent.run_sync(
                prompt,
                config=RunConfig(ticket_id=dispatch_ticket),
            )
            result_text = response.content if response else ""
        except Exception as e:
            if bg_agent._cancelled:
                result_text = "(cancelled)"
            else:
                result_text = f"Error: {e}"
        finally:
            bg_tasks.pop(task_id, None)

        from agentica.cli.interactive.console_io import _print_boxed_result

        _print_boxed_result(
            f"Background #{task_num}",
            prompt,
            result_text or "",
            color="bright_magenta",
        )

    thread = threading.Thread(target=_run_bg, daemon=True, name=task_id)
    bg_tasks[task_id]["thread"] = thread
    thread.start()
    preview = prompt[:60] + ("..." if len(prompt) > 60 else "")
    con.print(f"  [green]Background #{task_num} started:[/green] {preview}")



def _cmd_stop(ctx: CommandContext, cmd_args: str = ""):
    """Stop BACKGROUND work only — an explicit target is required.

    Two deliberate boundaries:

    - ``/stop`` never touches the run you are waiting on. Ctrl+C owns that,
      and it does strictly more than ``Agent.cancel()``: it wakes a thread
      parked in ``ask_user_question``, pauses a standing goal so the post-turn
      hook doesn't immediately re-queue a continuation, and escalates to a
      force exit on a second press. A second, weaker way to cancel the current
      run would only differ from Ctrl+C in the cases that matter — and while
      the agent is blocked on ``ask_user_question`` a typed line is consumed
      as the *answer*, so ``/stop`` cannot even reach this handler there.
    - A bare ``/stop`` prints usage instead of stopping everything. It is one
      keystroke away from ``/stop <id>``, it arrives while other work is
      running, and killing every background task is not a plausible default
      for a missing argument. ``/stop all`` says it on purpose.
    """
    con = get_console()
    target = cmd_args.strip()
    stopped_agents = 0
    stopped_terms = 0

    if not target:
        # "Is anything running" must agree with what /ps shows, so a task whose
        # agent object hasn't been constructed yet (the thread is still starting)
        # still counts — otherwise /ps lists one and /stop says there are none.
        current_sid = _current_session_id(ctx)
        running_agents = [
            tid for tid, info in ctx.bg_tasks.items()
            if not current_sid or not info.get("session_id") or info.get("session_id") == current_sid
        ]
        running_terms = _session_job_views(ctx, include_finished=False)
        if not running_agents and not running_terms and not _active_subagents(ctx):
            con.print("  [dim]No active background tasks.[/dim]")
            con.print("  [dim]Ctrl+C interrupts the current run; /stop is only for background tasks.[/dim]")
            return
        con.print("  [yellow]/stop needs a target — nothing was stopped.[/yellow]")
        _cmd_ps(ctx, "")
        con.print("  [dim]Ctrl+C interrupts the current run; /stop is only for background tasks.[/dim]")
        return

    def _stop_subagent(agent_id: str, run_id: str | None = None) -> None:
        result = SubagentRegistry().stop_task(ctx.current_agent, agent_id, run_id=run_id)
        # A running child is only stopping until its cleanup has completed.
        detail = result.get("error") or result.get("status") or "not found"
        con.print(f"  Subagent {agent_id}: {detail}", markup=False, highlight=False)

    if target.startswith("sa_"):
        if ctx.current_agent is None:
            con.print("  [dim]No active agent.[/dim]")
            return
        _stop_subagent(target)
        return

    # Pin each execution: a session may already have moved to its next run
    # between taking the snapshot and asking it to stop.
    subagents = _active_subagents(ctx) if target.lower() in {"all", "*"} else []
    for view in subagents:
        _stop_subagent(view["agent_id"], view["run_id"])

    current_sid = _current_session_id(ctx)

    def _matches_agent(tid: str, info: dict) -> bool:
        if current_sid and info.get("session_id") and info.get("session_id") != current_sid:
            return False
        if target.lower() in {"all", "*"}:
            return True
        return target in {tid, str(info.get("num")), f"#{info.get('num')}"}

    for tid, info in list(ctx.bg_tasks.items()):
        if not _matches_agent(tid, info):
            continue
        agent = info.get("agent")
        if agent is not None:
            agent.cancel()
            stopped_agents += 1

    # Same read model as /ps, and the same stop path the gateway and IM use:
    # stopping a job this process did not start is the whole point of a durable
    # record, so a cross-process job must be stoppable from here too.
    stopped_terms, unknown_terms = _stop_session_jobs(ctx, target)

    if stopped_agents == 0 and stopped_terms == 0 and not unknown_terms and not subagents:
        con.print(f"  [dim]No running background task matched '{target}'.[/dim]")
        return
    parts = []
    if stopped_terms:
        parts.append(f"{stopped_terms} terminal(s)")
    if stopped_agents:
        parts.append(f"{stopped_agents} agent task(s)")
    if parts:
        con.print(f"  [green]Stopped {', '.join(parts)}.[/green]")
    for v in unknown_terms:
        con.print(
            f"  [yellow]Stop unconfirmed (stop_unknown) for #{v.get('num')} "
            f"[{v.get('id')}] (PID {v.get('pid')}): process still alive after SIGKILL.[/yellow]"
        )
