# -*- coding: utf-8 -*-
"""Tests for B-8 interrupted session detection in SessionLog, catalog, and trace."""
from __future__ import annotations

from agentica.session.catalog import list_catalog
from agentica.session.log import SessionLog
from agentica.session.trace import chat_turn_page


def _write_sealed_log(tmp_path, session_id: str, *, pad_turns: int = 0) -> SessionLog:
    work = tmp_path / session_id
    work.mkdir(parents=True, exist_ok=True)
    log = SessionLog(session_id=session_id, base_dir=str(tmp_path / "logs"), work_dir=str(work), user_id="default")
    for i in range(pad_turns):
        log.append("user", f"turn {i} " + ("x" * 2000))
        log.append("assistant", f"reply {i} " + ("y" * 2000), finish_reason="stop")
    log.append("user", "do something important")
    log.append("assistant", "", finish_reason="tool_calls", tool_calls=[{
        "id": "tc_1", "type": "function",
        "function": {"name": "execute", "arguments": '{"command": "sleep 1"}'},
    }])
    log.append("tool", "ok", tool_call_id="tc_1", tool_name="execute", is_error=False)
    log.seal_incomplete_turn()
    return log


def test_tail_interrupted_detects_sealed_and_non_interrupted_tails(tmp_path):
    sealed = _write_sealed_log(tmp_path, "sealed-1")
    assert sealed.is_tail_interrupted() is True

    # Continuing and completing the turn clears interrupted status.
    sealed.append("user", "Continue from where you were interrupted.")
    sealed.append("assistant", "All done now.", finish_reason="stop")
    assert sealed.is_tail_interrupted() is False

    # Large log (> 64KB) still detects sealed tail via expanding tail slice.
    large = _write_sealed_log(tmp_path, "sealed-large", pad_turns=25)
    assert large.path.stat().st_size > 64 * 1024
    assert large.is_tail_interrupted() is True


def test_catalog_and_chat_turn_page_expose_interrupted_flag(tmp_path):
    log = _write_sealed_log(tmp_path, "cat-1")
    log.set_source("gateway")
    catalog = list_catalog(
        user_id="default",
        fallback_base_dir=str(log.base_dir),
    )
    row = next(r for r in catalog.rows if r["session_id"] == "cat-1")
    assert row["interrupted"] is True

    page = chat_turn_page(log.iter_raw_entries(), turns=6, projected=True)
    assert page["interrupted"] is True

    # Live running session suppresses interrupted in catalog.
    from agentica.session.catalog import LiveState
    live_catalog = list_catalog(
        user_id="default",
        fallback_base_dir=str(log.base_dir),
        live=LiveState(running={"cat-1"}),
    )
    live_row = next(r for r in live_catalog.rows if r["session_id"] == "cat-1")
    assert live_row["interrupted"] is False
