# -*- coding: utf-8 -*-
"""Tests for A-5: incremental trace analysis, turn-offset index, and recent_rounds pagination."""
import json
from unittest.mock import patch

import pytest

from agentica.model.message import Message
from agentica.session import read_cache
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
    assert second == full


def test_cold_tail_turn_index_matches_full_chat_turn_page(tmp_path):
    _analysis_cache.clear()
    _raw_entries_cache.clear()
    log = SessionLog("s-idx-tail", base_dir=str(tmp_path))
    for t in range(1, 16):
        _append_round(log, t, payload="z" * 2048)

    # First call populates SQLite session_turns (no temporary .idx.json/.outline.json sidecars)
    warm_page = log.chat_turn_page(4, projected=True)
    assert [p.name for p in tmp_path.iterdir()] == [log.path.name]
    assert read_cache.get_turn_count(str(log.path)) == 15

    # Clear in-memory raw cache to force cold-start SQLite byte-slice reads
    _raw_entries_cache.clear()
    with patch.object(log, "_load_raw_entries_incremental", side_effect=AssertionError("should use SQLite byte slice")):
        cold_page = log.chat_turn_page(4, projected=True)
        cold_win1 = log.chat_turn_page(4, around_turn=1, projected=True)
        cold_win8 = log.chat_turn_page(4, around_turn=8, projected=True)
        cold_after = log.chat_turn_page(4, after=cold_win1["next_after"], projected=True)
        cold_before = log.chat_turn_page(4, before=cold_page["next_before"], projected=True)

    full_page = chat_turn_page(list(log.iter_raw_entries()), 4, projected=True)
    full_win1 = chat_turn_page(list(log.iter_raw_entries()), 4, around_turn=1, projected=True)
    full_win8 = chat_turn_page(list(log.iter_raw_entries()), 4, around_turn=8, projected=True)
    full_after = chat_turn_page(list(log.iter_raw_entries()), 4, after=full_win1["next_after"], projected=True)
    full_before = chat_turn_page(list(log.iter_raw_entries()), 4, before=full_page["next_before"], projected=True)
    assert cold_page == full_page
    assert cold_win1 == full_win1
    assert cold_win8 == full_win8
    assert cold_after == full_after
    assert cold_before == full_before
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


def test_cold_tail_turn_index_with_compact_boundary_matches_full_page(tmp_path):
    _analysis_cache.clear()
    _raw_entries_cache.clear()
    log = SessionLog("s-idx-boundary", base_dir=str(tmp_path))
    for t in range(1, 10):
        _append_round(log, t, payload="b" * 1024)
    log.append_compact_boundary("", model="gpt-4o", window_id=1, window_topic="mid")
    for t in range(10, 14):
        _append_round(log, t, payload="b" * 1024)

    log.chat_turn_page(4, projected=True)
    _raw_entries_cache.clear()
    cold_page = log.chat_turn_page(4, projected=True)
    cold_win_mid = log.chat_turn_page(4, around_turn=10, projected=True)

    full_page = chat_turn_page(list(log.iter_raw_entries()), 4, projected=True)
    full_win_mid = chat_turn_page(list(log.iter_raw_entries()), 4, around_turn=10, projected=True)
    assert cold_page == full_page
    assert cold_win_mid == full_win_mid


def test_raw_entries_cache_respects_cap_and_detects_in_place_rewrite(tmp_path):
    _raw_entries_cache.clear()
    log = SessionLog("s-cap-rewrite", base_dir=str(tmp_path))
    for t in range(1, 4):
        log.append("user", f"turn-{t}-aa")

    assert len(log._load_raw_entries_incremental()) == 3
    # Same-size in-place rewrite must not return stale cached content (M3)
    raw_bytes = log.path.read_bytes().replace(b"turn-1-aa", b"turn-1-ZZ")
    log.path.write_bytes(raw_bytes)
    reloaded = log._load_raw_entries_incremental()
    assert reloaded[0]["content"] == "turn-1-ZZ"

    # Append past _RAW_ENTRIES_MAX_BYTES must evict instead of growing unbounded (H3)
    with patch("agentica.session.log._RAW_ENTRIES_MAX_BYTES", 256):
        log.append("user", "x" * 400)
        rows = log._load_raw_entries_incremental()
        assert len(rows) == 4
        assert str(log.path) not in _raw_entries_cache


def test_cold_turn_outline_uses_index_cache_and_invalidates_on_append(tmp_path):
    _analysis_cache.clear()
    _raw_entries_cache.clear()
    log = SessionLog("s-idx-outline", base_dir=str(tmp_path))
    for t in range(1, 12):
        _append_round(log, t, payload="k" * 1024)

    warm_outline = log.chat_turn_outline()
    assert len(warm_outline) == 11
    assert [item["turn"] for item in warm_outline] == list(range(1, 12))
    # No .idx.json / .outline.json sidecar files on disk; cached purely in session_read_cache.db.
    assert [p.name for p in tmp_path.iterdir()] == [log.path.name]

    # Cold start must hit SQLite directly without scanning the JSONL.
    _raw_entries_cache.clear()
    with patch.object(log, "_scan_slim_entries_with_offsets", side_effect=AssertionError("should hit sqlite cache")):
        cold_outline = log.chat_turn_outline()
    assert cold_outline == warm_outline

    # Appending a new round updates SQLite incrementally (no full rescan).
    _append_round(log, 12, payload="k" * 1024)
    with patch.object(log, "_scan_slim_entries_with_offsets", side_effect=AssertionError("should use incremental delta")):
        updated = log.chat_turn_outline()
    assert len(updated) == 12
    assert updated[-1]["turn"] == 12
    assert updated[-1]["query"].startswith("Turn 12 question:")

    # Same-size in-place rewrite invalidates the SQLite cache and rebuilds accurately.
    raw_bytes = log.path.read_bytes().replace(b"Turn 1 question:", b"Turn 1 QUESTION:")
    log.path.write_bytes(raw_bytes)
    rewritten = log.chat_turn_outline()
    assert rewritten[0]["query"].startswith("Turn 1 QUESTION:")
