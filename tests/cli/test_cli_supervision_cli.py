# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: CLI parity for long-running supervision — /supervise panel, supervise
tool-result rendering, /ps coverage, status-bar counts, transition notices, and
Web→CLI session resume linkage.
"""

import os
import sys
from io import StringIO
from types import SimpleNamespace

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console


def _agent(session_id: str = "s_sv", user_id: str = "u"):
    return type("A", (), {"session_id": session_id, "user_id": user_id})()


def _console(out: StringIO) -> Console:
    return Console(file=out, width=160, color_system=None)


def _seed_task(tmp_path, monkeypatch):
    """One supervision task: term_1 settled (completed), term_2 still active."""
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.supervision.store import attach_monitor, create_task, record_event

    task = create_task(name="GPU eval", goal="finish 3 runs", session_id="s_sv", user_id="u")
    attach_monitor(task.id, monitor_id="term_1", kind="watch", session_id="s_sv",
                   label="eval run 1", user_id="u")
    attach_monitor(task.id, monitor_id="term_2", kind="command", session_id="s_sv",
                   label="eval run 2", user_id="u")
    record_event(task.id, kind="completed", monitor_id="term_1",
                 summary="monitor term_1 exit 0", user_id="u")
    record_event(task.id, kind="milestone", monitor_id="term_2",
                 summary="epoch 3/10", user_id="u")
    return task


# ── /supervise ────────────────────────────────────────────────────────────────


def test_supervise_command_is_registered():
    from agentica.cli.commands.registry import COMMAND_HANDLERS, COMMAND_REGISTRY
    from agentica.cli.commands.supervise_cmd import _cmd_supervise

    assert COMMAND_REGISTRY["/supervise"][0] is _cmd_supervise
    assert COMMAND_HANDLERS["/sv"] is _cmd_supervise


def test_supervise_list_and_detail(tmp_path, monkeypatch):
    task = _seed_task(tmp_path, monkeypatch)
    from agentica.cli.commands import supervise_cmd
    from agentica.cli.commands.context import CommandContext

    ctx = CommandContext(agent_config={}, current_agent=_agent())

    listed = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(listed))
    supervise_cmd._cmd_supervise(ctx, "")
    text = listed.getvalue()
    assert task.id in text
    assert "GPU eval" in text

    detail = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(detail))
    supervise_cmd._cmd_supervise(ctx, task.id)
    text = detail.getvalue()
    assert "Active (1)" in text
    assert "Settled (1)" in text
    assert "term_1" in text and "term_2" in text
    assert "epoch 3/10" in text
    assert "state=" in text and "events=" in text


def test_supervise_events_mode_filters_by_kind(tmp_path, monkeypatch):
    task = _seed_task(tmp_path, monkeypatch)
    from agentica.cli.commands import supervise_cmd
    from agentica.cli.commands.context import CommandContext

    out = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(out))
    supervise_cmd._cmd_supervise(
        CommandContext(agent_config={}, current_agent=_agent()),
        f"events {task.id} --kind milestone",
    )
    text = out.getvalue()
    assert "epoch 3/10" in text
    assert "exit 0" not in text


def test_supervise_reports_unknown_id_and_empty_store(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.cli.commands import supervise_cmd
    from agentica.cli.commands.context import CommandContext

    ctx = CommandContext(agent_config={}, current_agent=_agent())

    empty = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(empty))
    supervise_cmd._cmd_supervise(ctx, "")
    assert "No active supervision tasks" in empty.getvalue()

    task = _seed_task(tmp_path, monkeypatch)
    missing = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(missing))
    supervise_cmd._cmd_supervise(ctx, "sv_nope")
    text = missing.getvalue()
    assert "No supervision task matches" in text
    assert task.id in text


def test_supervise_shows_the_status_and_survives_a_session_switch(tmp_path, monkeypatch):
    """The panel shows the status; a task from another session stays reachable
    through the explicit ``all`` view and by id, tagged with its origin session."""
    task = _seed_task(tmp_path, monkeypatch)
    from agentica.cli.commands import supervise_cmd
    from agentica.cli.commands.context import CommandContext

    ctx = CommandContext(agent_config={}, current_agent=_agent(session_id="s_another_session"))

    scoped = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(scoped))
    supervise_cmd._cmd_supervise(ctx, "")
    scoped_text = scoped.getvalue()
    assert task.id not in scoped_text, "other sessions' tasks stay out of the default view"
    assert "/supervise all" in scoped_text

    listed = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(listed))
    supervise_cmd._cmd_supervise(ctx, "all")
    text = listed.getvalue()
    assert task.id in text
    assert "[other session: s_sv]" in text
    assert "[running]" in text, "Rich eats [running] as a style tag unless it is escaped"

    detail = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(detail))
    supervise_cmd._cmd_supervise(ctx, task.id)
    detail_text = detail.getvalue()
    assert "[running]" in detail_text
    assert "other session: s_sv" in detail_text


def test_supervise_detail_rereads_the_task_after_ingest(tmp_path, monkeypatch):
    task = _seed_task(tmp_path, monkeypatch)
    from agentica.cli.commands import supervise_cmd
    from agentica.cli.commands.context import CommandContext
    from agentica.supervision.store import record_event

    def fake_views(session_id, user_id, *, ingest):
        # term_2 settles between the last sweep and this panel call
        record_event(task.id, kind="completed", monitor_id="term_2",
                     summary="monitor term_2 exit 0", user_id="u")
        return {}

    monkeypatch.setattr(supervise_cmd, "_job_views", fake_views)
    out = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(out))
    supervise_cmd._cmd_supervise(CommandContext(agent_config={}, current_agent=_agent()), task.id)

    text = out.getvalue()
    assert "[completed]" in text, "the header must reflect the freshly settled task"
    assert "Settled (2)" in text


def test_supervise_flag_without_a_value_is_reported(tmp_path, monkeypatch):
    _seed_task(tmp_path, monkeypatch)
    from agentica.cli.commands import supervise_cmd
    from agentica.cli.commands.context import CommandContext

    out = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(out))
    supervise_cmd._cmd_supervise(CommandContext(agent_config={}, current_agent=_agent()), "events --kind")
    assert "needs a value" in out.getvalue()


def test_supervise_events_accepts_quoted_search_phrase(tmp_path, monkeypatch):
    task = _seed_task(tmp_path, monkeypatch)
    from agentica.cli.commands import supervise_cmd
    from agentica.cli.commands.context import CommandContext
    from agentica.supervision.store import record_event

    record_event(task.id, kind="progress", summary="epoch twelve done", user_id="u")
    out = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(out))
    supervise_cmd._cmd_supervise(
        CommandContext(agent_config={}, current_agent=_agent()),
        f'events {task.id} --search "epoch twelve"',
    )
    assert "epoch twelve done" in out.getvalue()

    bad = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(bad))
    supervise_cmd._cmd_supervise(
        CommandContext(agent_config={}, current_agent=_agent()),
        f'events {task.id} --search "unterminated',
    )
    assert "Invalid arguments" in bad.getvalue()

    eq_out = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(eq_out))
    supervise_cmd._cmd_supervise(
        CommandContext(agent_config={}, current_agent=_agent()),
        f'events {task.id} --kind=progress --search="epoch twelve"',
    )
    assert "epoch twelve done" in eq_out.getvalue()

    no_target = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(no_target))
    supervise_cmd._cmd_supervise(
        CommandContext(agent_config={}, current_agent=_agent()),
        "events",
    )
    assert "events needs a <task_id>" in no_target.getvalue()

    flag_val = StringIO()
    monkeypatch.setattr(supervise_cmd, "get_console", lambda: _console(flag_val))
    supervise_cmd._cmd_supervise(
        CommandContext(agent_config={}, current_agent=_agent()),
        f"events {task.id} --kind --search foo",
    )
    assert "needs a value" in flag_val.getvalue()


# ── supervise tool rendering ─────────────────────────────────────────────────


def test_supervise_call_line_is_compact():
    from agentica.cli.display.tool_format import format_tool_display

    line = format_tool_display(
        "supervise",
        {"action": "create", "name": "GPU eval", "goal": "x" * 500, "notify": "exception"},
    )
    assert line.startswith("create")
    assert "name=GPU eval" in line
    assert "x" * 100 not in line, "the goal paragraph must not land on the call line"


def test_supervise_result_renders_panel_not_four_lines():
    from agentica.cli.display import StreamDisplayManager

    buf = StringIO()
    mgr = StreamDisplayManager(Console(file=buf, width=160, force_terminal=False, no_color=True))
    rows = "\n".join(f"- monitor row {i}" for i in range(20))
    mgr.display_tool_result(
        "supervise",
        f"## Supervision `sv_1` — demo\n- Status: running\n### Active Monitors (20)\n{rows}",
    )
    text = buf.getvalue()
    assert "monitor row 19" in text, "the generic 4-line fold must not apply to supervise"
    assert "more lines" not in text
    assert "Supervision" in text


# ── /ps + status bar ────────────────────────────────────────────────────────


def test_ps_shows_settled_terminals_progress_and_supervision(tmp_path, monkeypatch):
    task = _seed_task(tmp_path, monkeypatch)
    from agentica.cli.commands import runtime as cli_runtime
    from agentica.cli.commands.context import CommandContext

    views = [
        {
            "id": "term_1", "num": 1, "pid": 123, "kind": "watch", "status": "running",
            "elapsed": "2m", "label": "eval", "command": "python eval.py",
            "log_path": "/tmp/x.log", "progress": "epoch 3/10",
            "telemetry": {"completed": 3, "total": 10, "eta_seconds": 600, "health": "running"},
        },
        {
            "id": "term_2", "num": 2, "pid": 0, "kind": "command", "status": "completed",
            "elapsed": "9m", "label": "", "command": "echo done",
            "log_path": "/tmp/y.log", "exit_code": 0, "finished_at_ms": 2,
        },
    ]
    monkeypatch.setattr(cli_runtime, "_session_job_views", lambda ctx, include_finished=True: views)
    monkeypatch.setattr(cli_runtime, "_active_subagents", lambda ctx: [])

    out = StringIO()
    monkeypatch.setattr(cli_runtime, "get_console", lambda: _console(out))
    cli_runtime._cmd_ps(CommandContext(agent_config={}, current_agent=_agent()), "")

    text = out.getvalue()
    assert "Background terminals (1)" in text
    assert "[watch/running]" in text
    assert "3/10" in text and "eta" in text
    assert "Recently finished terminals (1)" in text
    assert "term_2" in text
    assert "Supervision (1)" in text and task.id in text


def test_ps_defaults_to_current_session_and_tags_cross_session_in_all_view(tmp_path, monkeypatch):
    task = _seed_task(tmp_path, monkeypatch)
    from agentica.cli.commands import runtime as cli_runtime
    from agentica.cli.commands.context import CommandContext

    views = [
        {
            "id": "term_1", "num": 1, "pid": 123, "kind": "command", "status": "running",
            "elapsed": "1m", "label": "mine", "command": "mine", "log_path": "/tmp/m.log",
            "session_id": "s_other",
        },
        {
            "id": "term_9", "num": 9, "pid": 456, "kind": "command", "status": "running",
            "elapsed": "2m", "label": "foreign", "command": "foreign", "log_path": "/tmp/f.log",
            "session_id": "s_sv",
        },
    ]
    monkeypatch.setattr(cli_runtime, "_session_job_views", lambda ctx, include_finished=True: [views[0]])
    monkeypatch.setattr(cli_runtime, "_all_session_job_views", lambda ctx, include_finished=True: views)
    monkeypatch.setattr(cli_runtime, "_active_subagents", lambda ctx: [])

    ctx = CommandContext(agent_config={}, current_agent=_agent(session_id="s_other"))

    scoped = StringIO()
    monkeypatch.setattr(cli_runtime, "get_console", lambda: _console(scoped))
    cli_runtime._cmd_ps(ctx, "")
    scoped_text = scoped.getvalue()
    assert "term_1" in scoped_text and "term_9" not in scoped_text
    assert "Other sessions:" in scoped_text and "/ps all" in scoped_text

    every = StringIO()
    monkeypatch.setattr(cli_runtime, "get_console", lambda: _console(every))
    cli_runtime._cmd_ps(ctx, "all")
    every_text = every.getvalue()
    assert "term_1" in every_text and "term_9" in every_text
    assert "[other session: s_sv]" in every_text
    assert "[other session: s_other]" not in every_text
    assert task.id in every_text


def test_status_bar_reports_subagents_and_supervision():
    from agentica.cli.display import build_status_bar_fragments

    def render(**kwargs):
        frags = build_status_bar_fragments(
            model_name="gpt-4o",
            context_tokens=1000,
            context_window=128000,
            terminal_width=220,
            **kwargs,
        )
        return "".join(value for _cls, value in frags)

    with_all = render(background_terminal_count=1, subagent_count=2, supervision_task_count=1)
    assert "1 background terminal running" in with_all
    assert "2 subagents running" in with_all
    assert "1 supervision task active" in with_all
    assert "/supervise for details" in with_all

    terminals_only = render(background_terminal_count=1)
    assert "/ps to view" in terminals_only
    assert "/stop <id> to close" in terminals_only
    assert "supervision" not in terminals_only


def test_subagent_count_cache_pins_the_agent_it_keyed_on():
    """A freed agent's address can be reused by a new one; the cache must hold a
    reference so the new agent cannot inherit the old count."""
    from agentica.cli.display import live_counts

    live_counts.reset_cache()
    agent = object()
    assert live_counts.active_subagent_count(agent) == 0
    assert live_counts._cache[("sub", str(id(agent)))][2] is agent
    live_counts.reset_cache()


# ── transition notices ──────────────────────────────────────────────────────


def test_supervision_status_transition_prints_once(tmp_path, monkeypatch):
    task = _seed_task(tmp_path, monkeypatch)
    import agentica.cli.runtime as cli_runtime
    from agentica.cli.interactive import app as cli_app
    from agentica.supervision.store import record_event

    out = StringIO()
    monkeypatch.setattr(cli_runtime, "get_console", lambda: _console(out))
    state = SimpleNamespace(current_agent=_agent())
    seen: dict = {}

    cli_app._print_supervision_changes(state, seen)
    assert out.getvalue() == "", "the first pass only records the baseline"

    record_event(task.id, kind="failed", summary="monitor term_2 exit 1", user_id="u")
    cli_app._print_supervision_changes(state, seen)
    text = out.getvalue()
    assert task.id in text
    assert "running → failed" in text

    out.truncate(0)
    out.seek(0)
    cli_app._print_supervision_changes(state, seen)
    assert out.getvalue() == "", "an unchanged status must stay silent"

    # A transition on a task owned by another session must not interrupt this CLI.
    from agentica.supervision.store import create_task

    foreign = create_task(name="Foreign eval", goal="other work", session_id="s_foreign", user_id="u")
    cli_app._print_supervision_changes(state, seen)
    record_event(foreign.id, kind="completed", summary="done elsewhere", user_id="u")
    cli_app._print_supervision_changes(state, seen)
    assert out.getvalue() == "", "other sessions' supervision transitions must stay out of this terminal"


# ── Web → CLI resume linkage ────────────────────────────────────────────────


def test_web_style_session_id_is_resumable_from_cli(tmp_path, monkeypatch):
    """Web mints ``s_<rand><ts>``; the CLI must resolve it without any index entry."""
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.cli.session_resume import prepare_startup_resume
    from agentica.session.log import SessionLog

    work_dir = tmp_path / "proj"
    work_dir.mkdir()
    web_id = "s_61jwjdqxmw7kf538"
    log = SessionLog(web_id, work_dir=str(work_dir), user_id="default")
    log.append("user", "hello from web")

    matches = SessionLog.find_sessions(web_id, user_id="default")
    assert [m["session_id"] for m in matches] == [web_id]

    agent_config = {"session_id": web_id, "work_dir": str(work_dir)}
    assert prepare_startup_resume(agent_config, user_id="default", printer=lambda _m: None) is True
    assert agent_config["session_id"] == web_id
    assert str(agent_config["session_base_dir"]) == str(log.base_dir)
