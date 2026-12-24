"""
@author:XuMing(xuming624@qq.com)
@description: /supervise — read-only CLI panel for durable long-running task supervision.

Web renders supervision through ``SupervisionCard`` + the BackgroundJobs
supervision pane; the CLI had no equivalent surface at all, so the ``supervise``
tool result fell into the generic 4-line tool-result truncation. This module is
the CLI's read model: it reuses the tool's own row/count/event formatters so the
two surfaces cannot drift.
"""

from __future__ import annotations

import shlex
from typing import Any, Dict, List, Optional, Tuple

from rich.markup import escape

from agentica.cli.commands.context import CommandContext
from agentica.cli.runtime import get_console

_MAX_ACTIVE_ROWS = 25
_MAX_SETTLED_ROWS = 6
_MAX_EVENT_ROWS = 8
_MAX_LIST_EVENTS = 1

_USAGE = (
    "  [dim]Usage: /supervise [all] · /supervise <task_id> · "
    "/supervise events <task_id> [--kind K] [--search S][/dim]"
)


def _agent_scope(ctx: CommandContext) -> Tuple[Any, str, Optional[str]]:
    """``(agent, session_id, user_id)`` for this CLI session, agent-free safe."""
    agent = ctx.current_agent
    if agent is None:
        return None, "", None
    session_id = str(agent.session_id or "")
    user_id = agent.user_id
    return agent, session_id, (str(user_id) if user_id else None)


def _job_views(session_id: str, user_id: Optional[str], *, ingest: bool) -> Dict[str, Dict[str, Any]]:
    if not session_id:
        return {}
    try:
        from agentica.tools.background_processes import load_supervision_job_views

        return load_supervision_job_views(session_id=session_id, user_id=user_id, ingest=ingest)
    except Exception:
        return {}


def _rows_and_counts(task, views: Dict[str, Dict[str, Any]], agent: Any):
    from agentica.tools.supervise_tool import _monitor_counts, _resolve_monitor_rows

    rows = _resolve_monitor_rows(task, views, agent)
    return rows, _monitor_counts(rows)


def _row_line(row: Dict[str, Any], *, bullet: str) -> str:
    bits: List[str] = []
    if row["label"]:
        bits.append(row["label"])
    if row["progress"]:
        bits.append(row["progress"])
    if row["log_path"]:
        bits.append(f"log: {row['log_path']}")
    head = f"{bullet} {row['id']} [{row['kind']} · {row['status']}]"
    return f"{head}  {' | '.join(bits)}" if bits else head


def _status_badge(status: str) -> str:
    """``[running]`` for a markup-enabled console (Rich would eat the brackets)."""
    return escape(f"[{status}]")


def active_supervision_tasks(
    ctx: CommandContext,
    *,
    include_done: bool = False,
    all_sessions: bool = False,
) -> List[Any]:
    """The user's supervision tasks.

    Defaults to the current session. A task is durable by design (it must
    survive a session or gateway restart), so tasks from other sessions stay
    reachable — but only through an explicit cross-session view, tagged with
    the session they came from.
    """
    from agentica.supervision.store import list_tasks

    _agent, session_id, user_id = _agent_scope(ctx)
    if all_sessions or not session_id:
        return list_tasks(
            user_id=user_id,
            include_done=include_done,
            limit=50,
        )
    return list_tasks(
        user_id=user_id,
        include_done=include_done,
        limit=50,
        session_id=session_id,
    )


def session_origin_tag(session_id: Any, current_session_id: Any) -> str:
    """Tag for a task created in another session (empty when it is this session's)."""
    sid = str(session_id or "")
    cur = str(current_session_id or "")
    if sid and cur and sid != cur:
        return f"[other session: {sid}] "
    return ""


def render_task_detail(
    con,
    task,
    views: Dict[str, Dict[str, Any]],
    agent: Any,
    *,
    user_id: Optional[str],
    current_session_id: Optional[str] = None,
    events_limit: int = _MAX_EVENT_ROWS,
) -> None:
    """Print one supervision task: header, monitors (active/settled), recent events."""
    from agentica.supervision.store import query_events, task_events_path, task_state_path
    from agentica.tools.supervise_tool import _fmt_counts, _fmt_event_line, _fmt_ts

    rows, counts = _rows_and_counts(task, views, agent)
    con.print(f"  🛰 [bold]{escape(task.id)}[/bold] — {escape(task.name)}  {_status_badge(task.status)}")
    origin = session_origin_tag(getattr(task, "session_id", ""), current_session_id)
    if origin:
        con.print(
            f"    {origin.strip()} (created in another session)",
            markup=False, highlight=False,
        )
    goal = " ".join((task.goal or "").split())
    if goal:
        con.print(f"    goal: {goal[:300]}", markup=False, highlight=False)
    con.print(
        f"    [dim]notify={task.notify} · next review: {_fmt_ts(task.next_review_at_ms)}"
        f" · updated: {_fmt_ts(task.updated_at_ms)}[/dim]"
    )
    con.print(f"    monitors: {_fmt_counts(counts)}")

    active = [r for r in rows if not r["is_settled"]]
    settled = [r for r in rows if r["is_settled"]]
    if active:
        con.print(f"    [cyan]Active ({len(active)}):[/cyan]")
        for row in active[:_MAX_ACTIVE_ROWS]:
            con.print("      " + _row_line(row, bullet="●"), markup=False, highlight=False)
        if len(active) > _MAX_ACTIVE_ROWS:
            con.print(f"      [dim]... and {len(active) - _MAX_ACTIVE_ROWS} more active monitor(s)[/dim]")
    if settled:
        con.print(f"    [dim]Settled ({len(settled)}):[/dim]")
        for row in settled[:_MAX_SETTLED_ROWS]:
            bullet = "✗" if row["is_alert"] else "○"
            con.print("      " + _row_line(row, bullet=bullet), markup=False, highlight=False)
        if len(settled) > _MAX_SETTLED_ROWS:
            con.print(f"      [dim]... and {len(settled) - _MAX_SETTLED_ROWS} older settled monitor(s)[/dim]")
    if counts["unlinked"]:
        con.print(f"    [yellow]{counts['unlinked']} monitor(s) have no live/disk record (unlinked).[/yellow]")

    events, total = query_events(task.id, user_id, limit=events_limit)
    con.print(f"    [dim]Recent events (newest first, {len(events)} of {total}):[/dim]")
    for ev in events:
        con.print("      " + _fmt_event_line(ev, max_summary=160), markup=False, highlight=False)
    if not events:
        con.print("      [dim]No events recorded yet.[/dim]")
    con.print(
        f"    [dim]files: state={escape(str(task_state_path(task.id, user_id)))}"
        f" | events={escape(str(task_events_path(task.id, user_id)))}[/dim]"
    )


def _render_task_summary(
    con, task, views: Dict[str, Dict[str, Any]], agent: Any, *,
    user_id: Optional[str], current_session_id: Optional[str] = None,
) -> None:
    from agentica.supervision.store import query_events
    from agentica.tools.supervise_tool import _fmt_counts, _fmt_event_line, _fmt_ts

    rows, counts = _rows_and_counts(task, views, agent)
    origin = session_origin_tag(getattr(task, "session_id", ""), current_session_id)
    con.print(
        f"    {escape(origin)}{escape(task.id)} {_status_badge(task.status)} "
        f"{escape(task.name)} — {escape(_fmt_counts(counts))}"
    )
    goal = " ".join((task.goal or "").split())
    if goal:
        con.print(f"      goal: {goal[:180]}", markup=False, highlight=False)
    latest, _ = query_events(task.id, user_id, limit=_MAX_LIST_EVENTS)
    if latest:
        con.print("      latest: " + _fmt_event_line(latest[0], max_summary=180)[2:],
                  markup=False, highlight=False)
    con.print(f"      [dim]updated: {_fmt_ts(task.updated_at_ms)} · /supervise {task.id} for details[/dim]")


def _cmd_supervise(ctx: CommandContext, cmd_args: str = ""):
    """Read-only supervision panel: list tasks, inspect one, or query its events."""
    from agentica.supervision.store import get_task, list_tasks, query_events
    from agentica.tools.supervise_tool import _fmt_event_line

    con = get_console()
    agent, session_id, user_id = _agent_scope(ctx)

    raw = (cmd_args or "").strip()
    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        con.print(f"  [red]Invalid arguments: {escape(str(exc))}[/red]")
        con.print(_USAGE)
        return
    include_done = False
    cross_session = False
    events_mode = False
    kind_filter = ""
    search = ""
    target = ""
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        low = tok.lower()
        if low in {"all", "--all"}:
            include_done = True
            cross_session = True
        elif low == "events":
            events_mode = True
        elif low.startswith("--kind=") or low.startswith("kind="):
            kind_filter = tok.split("=", 1)[1]
            if not kind_filter:
                con.print(f"  [red]{escape(tok)} needs a value.[/red]")
                con.print(_USAGE)
                return
        elif low in {"--kind", "kind"}:
            if idx + 1 >= len(tokens) or tokens[idx + 1].lower() in {"--search", "--kind", "--all"}:
                con.print(f"  [red]{escape(tok)} needs a value.[/red]")
                con.print(_USAGE)
                return
            kind_filter = tokens[idx + 1]
            idx += 1
        elif low.startswith("--search=") or low.startswith("search="):
            search = tok.split("=", 1)[1]
            if not search:
                con.print(f"  [red]{escape(tok)} needs a value.[/red]")
                con.print(_USAGE)
                return
        elif low in {"--search", "search"}:
            if idx + 1 >= len(tokens) or tokens[idx + 1].lower() in {"--search", "--kind", "--all"}:
                con.print(f"  [red]{escape(tok)} needs a value.[/red]")
                con.print(_USAGE)
                return
            search = tokens[idx + 1]
            idx += 1
        elif not target:
            target = tok
        idx += 1

    if events_mode and not target:
        con.print("  [red]events needs a <task_id>.[/red]")
        con.print(_USAGE)
        return

    try:
        if target or cross_session or not session_id:
            tasks = list_tasks(
                user_id=user_id,
                include_done=include_done or bool(target),
                limit=200,
            )
        else:
            tasks = list_tasks(
                user_id=user_id,
                include_done=include_done,
                limit=200,
                session_id=session_id,
            )
    except Exception as exc:  # noqa: BLE001 - a broken store must not kill the CLI
        con.print(f"  [red]Supervision store unavailable: {exc}[/red]")
        return

    if not tasks:
        if target:
            con.print(f"  [red]No supervision task matches '{escape(target)}'.[/red]")
            return
        scope = "all" if include_done else "active"
        where = " in any session" if cross_session else " in this session"
        con.print(f"  [dim]No {scope} supervision tasks{where}.[/dim]")
        if not cross_session:
            _print_other_session_hint(con, ctx, session_id, user_id)
        con.print("  [dim]The agent creates one with supervise(action=\"create\", name=..., goal=...).[/dim]")
        con.print(_USAGE)
        return

    if target:
        exact = [t for t in tasks if t.id == target]
        matches = exact or [t for t in tasks if t.id.startswith(target)]
        if not matches:
            con.print(f"  [red]No supervision task matches '{escape(target)}'.[/red]")
            con.print("  [dim]Known: " + ", ".join(t.id for t in tasks[:10]) + "[/dim]")
            return
        if len(matches) > 1:
            con.print(f"  [red]'{escape(target)}' is ambiguous: " + ", ".join(t.id for t in matches[:10]) + "[/red]")
            return
        task = matches[0]
        if events_mode:
            events, total = query_events(
                task.id, user_id,
                kind=kind_filter or None,
                search=search or None,
                limit=20,
            )
            con.print(
                f"  🛰 [bold]{escape(task.id)}[/bold] — {escape(task.name)}"
                f"  events ({len(events)} of {total}):"
            )
            origin = session_origin_tag(getattr(task, "session_id", ""), session_id)
            if origin:
                con.print(
                    f"    {origin.strip()} (created in another session)",
                    markup=False, highlight=False,
                )
            for ev in events:
                con.print("    " + _fmt_event_line(ev, max_summary=200), markup=False, highlight=False)
            if not events:
                con.print("    [dim]No matching events.[/dim]")
            return
        # Ingest writes a settled monitor's terminal event to disk, so the task
        # read above is already stale by the time the rows are built; re-read it
        # the way the supervise tool does.
        views = _job_views(task.session_id or session_id, user_id, ingest=True)
        task = get_task(task.id, user_id) or task
        render_task_detail(
            con, task, views, agent, user_id=user_id, current_session_id=session_id,
        )
        con.print(_USAGE)
        return

    con.print(f"  [cyan]Supervision tasks ({len(tasks)}):[/cyan]")
    if cross_session:
        con.print("  [dim]All sessions — tasks from other sessions are tagged [other session: <id>].[/dim]")
    views_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for task in tasks:
        sid = task.session_id or session_id
        if sid and sid not in views_cache:
            views_cache[sid] = _job_views(sid, user_id, ingest=False)
        _render_task_summary(
            con, task, views_cache.get(sid, {}), agent,
            user_id=user_id, current_session_id=session_id,
        )
    if not cross_session:
        _print_other_session_hint(con, ctx, session_id, user_id)
    con.print(_USAGE)


def _print_other_session_hint(con, ctx: CommandContext, session_id: str, user_id: Optional[str]) -> None:
    """Point at other sessions' active supervision tasks without mixing them into this view."""
    if not session_id:
        return
    try:
        from agentica.supervision.store import list_tasks

        others = [
            t for t in list_tasks(user_id=user_id, include_done=False, limit=200)
            if str(getattr(t, "session_id", "") or "") and t.session_id != session_id
        ]
    except Exception:
        return
    if others:
        con.print(
            f"  [dim]Other sessions: {len(others)} active supervision task(s) — "
            "/supervise all to view (each tagged with its session).[/dim]"
        )
