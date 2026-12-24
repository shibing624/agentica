# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: BTW side questions and background-completion notices
"""

from __future__ import annotations

from typing import List, Optional

from rich.markup import escape as rich_escape

from agentica.cli.commands.context import queue_ahead_of_goal_continuation
from agentica.cli.display.tool_format import _wrap_command_lines
from agentica.cli.runtime import _generate_session_id, get_console
from agentica.memory.models import AgentRun
from agentica.model.message import Message
from agentica.run.response import RunResponse
from agentica.tools.background_processes import (
    BackgroundProcessCompleted,
    _watch_outcome,
    background_result_for_agent as _background_result_for_agent,
    exit_detail as _exit_detail,
    exit_status as _exit_status,
    read_log_tail,
)

from .console_io import _print_boxed_result
from .session_state import SessionState

# Only host-issued terminal reports can wake an idle parent. Intermediate
# messages remain available through get_task_result if steering was too late.
SUBAGENT_COMPLETION_PREFIX = "cli_completion:"

def hand_to_agent(
    state: SessionState,
    pending_queue,
    text: str,
    *,
    automated: bool = False,
    ticket_id: Optional[str] = None,
    parent_session_id: Optional[str] = None,
) -> str:
    """Give the agent text nobody typed, without interrupting its work.

    A running agent takes it through ``steer()``, which lands at the next
    tool-batch boundary. An idle one gets it as a queued turn. ``steer()``
    returning False means the run ended between the check and the call — the
    TOCTOU window ``Agent.steer`` documents — so the text falls through to the
    queue instead of being dropped.

    The queued form is tagged ``__RELAYED__`` because a queued turn is echoed as
    if the user had typed it, and nobody typed this. Both callers already print
    their own arrival block (a styled peer message, a finished-command report),
    so the raw model-facing text — headers, log tails and all — would be a
    second, uglier copy of what the user just read.

    ``automated=True`` says no person wrote it (a peer agent, a job report), as
    opposed to the user typing somewhere else. It rides into the run so the
    turn is recorded as automated and left out of human-facing transcripts.

    ``ticket_id`` carries the dispatch that caused the text (a scheduled job's
    ticket, from the attach bridge) onto the queued turn, so the records that
    turn starts name the same dispatch. It cannot be applied to a *steered*
    turn: that run already resolved its own ticket before the text arrived.

    ``relayed=True`` threads the same provenance through the steer buffer: if
    the text is accepted during the run's final inference and never drained,
    ``promote_late_steer`` re-queues it with the tag instead of as plain input.

    Returns ``"steered"`` or ``"queued"`` — where the text actually went. A
    caller that waits for a reply needs it: after ``"queued"`` the turn that will
    carry this text has not started, so waiting for the *current* run to end
    would report a completion that never included it. Existing callers ignore the
    value, which is why this is a plain return rather than a new function.
    """
    if parent_session_id is not None:
        # The subagent route already tried steering before charging a wake.
        # /resume or /fork can be ahead of us in the queue.
        payload = ("__RELAYED__", text, automated, ticket_id, parent_session_id)
        queue_ahead_of_goal_continuation(pending_queue, payload)
        return "queued"
    agent = state.current_agent
    if state.agent_running and agent is not None and agent.steer(text, relayed=True, automated=automated):
        return "steered"
    payload = ("__RELAYED__", text, automated)
    if ticket_id:
        payload = ("__RELAYED__", text, automated, ticket_id)
    pending_queue.put(payload)
    return "queued"


def promote_late_steer(state: SessionState, pending_queue) -> List[str]:
    """Re-queue steering that outlived its run; return what was promoted.

    Text accepted by ``steer()`` during a run's final inference was buffered
    after the last drain, so the model never saw it. ``_end_steer_window``
    parks it on the agent rather than dropping it; called right after a run
    finishes, this turns it into ordinary queued input — ahead of any
    goal-continuation prompt, so the correction runs before the next automated
    lap. Provenance rides along: typed lines queue as plain ``str`` (the usual
    queued-turn echo), relayed lines go back tagged ``__RELAYED__`` — without
    the tag a parked peer/bg line could regain slash-command dispatch.
    """
    agent = state.current_agent
    if agent is None:
        return []
    late = agent.pop_undelivered_steer()
    promoted = []
    for item in late:
        if item.source == "subagent":
            if item.message_id.startswith(SUBAGENT_COMPLETION_PREFIX) and agent._subagent_report_callback:
                # The parent is now idle. Apply quiet mode and the wake budget
                # again instead of turning a late steer into an unmetered wake.
                agent._subagent_report_callback(item.text)
            continue
        if item.relayed:
            payload = ("__RELAYED__", item.text, item.automated)
        elif item.images:
            payload = (item.text, list(item.images))
        else:
            payload = item.text
        queue_ahead_of_goal_continuation(pending_queue, payload)
        promoted.append(item.text)
    return promoted




def _print_background_completion(
    event: BackgroundProcessCompleted,
    *,
    current_session_id: Optional[str] = None,
) -> None:
    """Print a background-terminal completion notice.

    The command and log body are shown in full (wrapped to the terminal width).
    Folding behind Ctrl+O hid the identity of long overnight jobs.
    An event belonging to another session is prefixed with that session id so
    a CLI process that outlived a /resume never presents a foreign result as
    this session's work.
    """
    con = get_console()
    origin = ""
    if (
        event.session_id
        and current_session_id
        and event.session_id != current_session_id
    ):
        origin = f"[other session: {event.session_id}] "
    status = _exit_status(event.returncode)
    outcome = _watch_outcome(event.kind, event.returncode, event.watch_outcome)
    if outcome is not None:
        outcome_key, display_status, _ = outcome
        marker = "[yellow]![/yellow]" if outcome_key in ("stalled", "unknown") else "[yellow]■[/yellow]"
    else:
        display_status = status
        marker = {
            "finished": "[green]✓[/green]",
            "stopped": "[yellow]■[/yellow]",
            "killed": "[yellow]■[/yellow]",
            "failed": "[red]✗[/red]",
        }[status]
    detail = _exit_detail(event.returncode)
    con.print()
    con.print(
        f"{marker} {rich_escape(origin)}Background terminal #{event.num} {display_status} in {event.elapsed} "
        f"({detail})"
    )
    raw_command = event.command or ""
    if raw_command:
        try:
            width = int(getattr(con, "width", 80) or 80)
        except (TypeError, ValueError):
            width = 80
        width = max(20, width - 2)
        for line in _wrap_command_lines(raw_command, width):
            con.print(f"  {rich_escape(line)}")
    # Generous body: background jobs are the ones users stare at when they
    # finish, and a 5-line tail was throwing away the run. Still capped so a
    # multi-GB log cannot dump the terminal.
    body = read_log_tail(event.log_path, max_lines=500, max_chars=100_000)
    if body:
        for line in body.splitlines():
            con.print(f"  {rich_escape(line)}")
    con.print(f"  [dim]log: {rich_escape(event.log_path)}[/dim]")


def _run_btw_concurrent(agent, question: str, tui_state: dict):
    """Run a BTW side question in a background thread.

    Uses a fresh agent with NO tools but WITH a snapshot of the main agent's
    conversation history, so it can answer side questions in context.
    """
    try:
        from agentica import Agent

        # Snapshot conversation context from the main agent (same as /bg)
        context_snapshot = []
        if agent and agent.working_memory and agent.working_memory.messages:
            for msg in agent.working_memory.messages:
                if msg.role in ("user", "assistant") and msg.content:
                    content = msg.content if isinstance(msg.content, str) else str(msg.content)
                    if len(content) > 500:
                        content = content[:500] + "..."
                    context_snapshot.append(
                        Message.model_validate({"role": msg.role, "content": content})
                    )
            context_snapshot = context_snapshot[-10:]

        # Clone the parent model so the BTW agent owns isolated runtime state
        # (HTTP client, usage, metrics, error counters). Sharing the main
        # agent's model instance while it is streaming corrupts that
        # instance's state and breaks the main agent's subsequent turns — the
        # classic "/btw causes follow-up bugs" symptom. Same strategy as
        # Agent.clone() / SubagentRegistry.spawn().
        btw_model = None
        if agent and agent.model:
            from agentica.subagents import SubagentRegistry

            btw_model = SubagentRegistry._clone_parent_model(agent.model)

        btw_agent = Agent(
            model=btw_model,
            tools=[],
            instructions="You are a helpful assistant answering a quick side question. "
            "You have NO tools, NO skills, NO file access. "
            "Answer concisely based on your knowledge and conversation context.",
            session_id=_generate_session_id(),
            debug=False,
            add_history_to_context=True,
        )

        # Inject context snapshot so the BTW agent can see prior conversation
        if context_snapshot:
            synthetic_run = AgentRun(
                response=RunResponse(messages=context_snapshot),
            )
            btw_agent.working_memory.runs.append(synthetic_run)

        response = btw_agent.run_sync(question)
        result_text = str(response.content) if response and response.content is not None else "(no answer)"
    except Exception as e:
        result_text = f"Error: {e}"

    _print_boxed_result("BTW", question, result_text, color="cyan")


__all__ = ['hand_to_agent', 'promote_late_steer', '_background_result_for_agent', '_print_background_completion', '_run_btw_concurrent']
