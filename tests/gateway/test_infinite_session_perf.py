# -*- coding: utf-8 -*-
"""Tests for A-5: incremental trace analysis, turn-offset index, and recent_rounds pagination."""
import json
from unittest.mock import patch

import pytest

from agentica.model.message import Message
from agentica.session.log import SessionLog, _analysis_cache, _raw_entries_cache
from agentica.session.trace import analyze_entries, analyze_entries_incremental, chat_turn_page


def _append_round(log: SessionLog, turn: int, payload: str = "x" * 200) -> None:
    log.begin_turn()
    log.append("user", f"Turn {turn} question: {payload}")
    log.append_event("request_begin", model="gpt-4o", provider="openai")
    log.append_event("thinking", text=f"thinking {turn}")
    log.append_event("text", text=f"Turn {turn} answer")
    log.append_event("token_usage", request={"input": 1000, "cache_read": 1000, "cache_write": 0, "output": 50, "total": 2050})
    log.append_event("request_end")
    log.append(
        "assistant",
        f"Turn {turn} answer: {payload}",
        model="gpt-4o",
        metrics={"prompt_tokens": 2000 + turn * 100, "output_tokens": 50},
    )
    log.append_event("run_completed")


def test_incremental_analysis_matches_full_scan_exactly(tmp_path):
    _analysis_cache.clear()
    _raw_entries_cache.clear()
    log = SessionLog("s-inc-trace", base_dir=str(tmp_path))
    for t in range(1, 6):
        _append_round(log, t)

    first = log._full_analysis()
    assert len(first["rounds"]) == 5

    # Append 2 more rounds -> incremental path must match full analyze_entries exactly
    _append_round(log, 6)
    _append_round(log, 7)

    with patch("agentica.session.trace.analyze_entries_incremental", wraps=analyze_entries_incremental) as spy:
        second = log._full_analysis()
        assert spy.called

    full = analyze_entries(list(log.iter_raw_entries()))
    assert second["totals"] == full["totals"]
    assert len(second["rounds"]) == len(full["rounds"]) == 7
    assert [r["replyUuid"] for r in second["rounds"]] == [r["replyUuid"] for r in full["rounds"]]
    assert [r["tokens"] for r in second["rounds"]] == [r["tokens"] for r in full["rounds"]]


def test_cold_tail_turn_index_matches_full_chat_turn_page(tmp_path):
    _analysis_cache.clear()
    _raw_entries_cache.clear()
    log = SessionLog("s-idx-tail", base_dir=str(tmp_path))
    for t in range(1, 16):
        _append_round(log, t, payload="z" * 2048)

    with patch("agentica.session.log._TURN_INDEX_MIN_BYTES", 1024):
        # First call builds the sidecar .idx.json
        warm_page = log.chat_turn_page(4, projected=True)
        assert log._turn_index_path().is_file()

        # Clear in-memory raw cache to force cold-start byte-offset tail read
        _raw_entries_cache.clear()
        cold_page = log.chat_turn_page(4, projected=True)

    full_page = chat_turn_page(list(log.iter_raw_entries()), 4, projected=True)
    assert cold_page["total"] == full_page["total"]
    assert cold_page["offset"] == full_page["offset"]
    assert cold_page["next_before"] == full_page["next_before"]
    assert cold_page["older_turns"] == full_page["older_turns"]
    assert cold_page["has_more"] == full_page["has_more"]
    assert [e.get("uuid") for e in cold_page["events"]] == [e.get("uuid") for e in full_page["events"]]
    assert warm_page["total"] == full_page["total"]


def test_analyze_recent_rounds_slices_rounds_while_keeping_totals(tmp_path):
    _analysis_cache.clear()
    _raw_entries_cache.clear()
    log = SessionLog("s-recent-rounds", base_dir=str(tmp_path))
    for t in range(1, 11):
        _append_round(log, t)

    sliced = log.analyze(lite=True, calls=False, recent_rounds=3)
    assert sliced["totalRounds"] == 10
    assert sliced["truncatedRounds"] == 7
    assert len(sliced["rounds"]) == 3
    assert sliced["totals"]["rounds"] == 10
