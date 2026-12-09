# -*- coding: utf-8 -*-
"""Tests for 'Needs you' aggregation, sidebar git_branch exposure, and IM /ps."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agentica.session.catalog import LiveState, list_catalog
from agentica.session.log import SessionLog


def test_catalog_exposes_git_branch_and_needs_attention(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AGENTICA_CACHE_DIR", str(tmp_path / "cache"))
    work_dir = tmp_path / "proj"
    work_dir.mkdir()

    log = SessionLog(session_id="sess_branch_1", work_dir=str(work_dir), user_id="default")
    log._git_branch = "feat/needs-you"
    log.set_source("gateway")
    log.append("user", "Fix failing test")

    live = LiveState(
        running={"sess_branch_1"},
        pending_approvals={"sess_branch_1": "execute"},
        pending_questions={},
    )
    catalog = list_catalog(
        user_id="default",
        work_dir=str(work_dir),
        live=live,
    )
    assert len(catalog.rows) == 1
    row = catalog.rows[0]
    assert row["git_branch"] == "feat/needs-you"
    assert row["pending_approval"] == "execute"
    assert row["pending_question"] == ""
    assert row["needs_attention"] is True

    # Cached second read must preserve git_branch via read_cache.
    catalog2 = list_catalog(
        user_id="default",
        work_dir=str(work_dir),
        live=LiveState(pending_questions={"sess_branch_1": "Which env?"}),
    )
    row2 = catalog2.rows[0]
    assert row2["git_branch"] == "feat/needs-you"
    assert row2["pending_approval"] == ""
    assert row2["pending_question"] == "Which env?"
    assert row2["needs_attention"] is True


def test_live_turn_question_and_im_ps_needs_attention(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")
    from agentica.agent.approvals import PendingApproval
    from agentica_gateway.services import live_turn
    from agentica_gateway.services.im_bot.commands import ImChatState
    from agentica_gateway.services.im_bot.controller import ImBotController

    live_turn.reset()
    try:
        async def _run():
            turn_a = live_turn.start("sess_a", owner="default", kind="chat", user_message="run deploy")
            turn_a.approvals.wait(
                PendingApproval(
                    tool_call_id="tc_1",
                    name="execute",
                    arguments={"command": "rm -rf /tmp/foo"},
                    question="Allow execute?",
                    preview="rm -rf /tmp/foo",
                )
            )
            turn_b = live_turn.start("sess_b", owner="default", kind="chat", user_message="ask user")
            turn_b.open_question(prompt="Deploy to staging or prod?", options=["staging", "prod"])

            prog_a = turn_a.progress_summary()
            assert prog_a["pending_approval"] == "execute"
            assert prog_a["pending_question"] == ""

            prog_b = turn_b.progress_summary()
            assert prog_b["pending_approval"] == ""
            assert "Deploy to staging" in prog_b["pending_question"]

            svc = MagicMock()
            svc.get_session_work_dir.return_value = str(tmp_path)
            svc.list_background_jobs.return_value = [
                {
                    "id": "term_1",
                    "num": 1,
                    "pid": 12345,
                    "label": "stubborn worker",
                    "status": "stop_unknown",
                    "started_at_ms": 1000,
                }
            ]
            ctrl = ImBotController(agent_service=svc, channel_manager=MagicMock())
            state = ImChatState(
                chat_key="feishu:c1",
                channel="feishu",
                channel_id="c1",
                work_dir=str(tmp_path),
                session_id="sess_a",
            )
            ps_text = ctrl._render_bg_jobs(state)
            assert "待你处理（2）" in ps_text
            assert "待审批: execute" in ps_text
            assert "待确认: Deploy to staging" in ps_text
            assert "停止未确认" in ps_text

            turn_b.release_questions()
            turn_a.approvals.deny_all()

        asyncio.run(_run())
    finally:
        live_turn.reset()
