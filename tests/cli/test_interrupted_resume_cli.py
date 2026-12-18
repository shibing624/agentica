# -*- coding: utf-8 -*-
"""Tests for B-8 CLI interrupted resume notice and /continue command."""
from __future__ import annotations

from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from rich.console import Console

from agentica.cli.commands.context import CommandContext, PendingQueue
from agentica.cli.commands.registry import COMMAND_HANDLERS, COMMAND_REGISTRY
from agentica.cli.commands.session import _cmd_continue, print_interrupted_resume_notice
from agentica.session.log import SessionLog


def test_print_interrupted_resume_notice_only_fires_for_sealed_logs(tmp_path):
    log = SessionLog(session_id="cli-int", base_dir=str(tmp_path))
    log.append("user", "run task")
    log.append("tool", "partial", tool_call_id="c1", tool_name="execute")
    log.seal_incomplete_turn()

    buf = StringIO()
    con = Console(file=buf, width=120, highlight=False)
    assert print_interrupted_resume_notice(con, log) is True
    out = buf.getvalue()
    assert "interrupted" in out.lower()
    assert "/continue" in out

    # Complete the session -> notice no longer prints.
    log.append("user", "continue")
    log.append("assistant", "done", finish_reason="stop")
    buf2 = StringIO()
    con2 = Console(file=buf2, width=120, highlight=False)
    assert print_interrupted_resume_notice(con2, log) is False
    assert buf2.getvalue() == ""


def test_continue_command_registered_and_queues_continuation():
    assert "/continue" in COMMAND_REGISTRY
    assert COMMAND_HANDLERS["/continue"] is _cmd_continue

    pq = PendingQueue()
    ctx = CommandContext(
        current_agent=SimpleNamespace(session_id="s1"),
        agent_config={},
        pending_queue=pq,
    )
    buf = StringIO()
    con = Console(file=buf, width=120, highlight=False)
    with patch("agentica.cli.commands.session.get_console", return_value=con):
        _cmd_continue(ctx, "")
    assert pq.peek_all() == ["Continue from where you were interrupted."]
