# -*- coding: utf-8 -*-
"""Shadow-compare and edge-case tests for agentica.session.read_cache."""

from pathlib import Path

from agentica.session import catalog, log as log_mod, read_cache


def test_session_entry_and_preview_incremental_shadow_compare(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTICA_CACHE_DIR", raising=False)
    base_dir = tmp_path / "proj"
    base_dir.mkdir()

    slog = log_mod.SessionLog("sess-1", base_dir=str(base_dir))
    slog.append("user", "First question about caching")
    slog.append("assistant", "First reply")

    # 1. Cold scan populates read_cache
    entries1 = log_mod.SessionLog.list_sessions(base_dir=str(base_dir), work_dir="/repo")
    assert len(entries1) == 1
    p1 = log_mod.SessionLog.session_preview(str(slog.path))
    assert p1["first_user"] == "First question about caching"
    assert p1["user_count"] == 1
    assert p1["recent_users"] == ["First question about caching"]

    # 2. Warm cache hit must match cold scan
    entries2 = log_mod.SessionLog.list_sessions(base_dir=str(base_dir), work_dir="/repo")
    p2 = log_mod.SessionLog.session_preview(str(slog.path))
    assert entries2[0]["first_timestamp"] == entries1[0]["first_timestamp"]
    assert entries2[0]["last_timestamp"] == entries1[0]["last_timestamp"]
    assert p2 == p1

    # 3. Append new turns -> incremental seek(preview_offset) must match fresh scan
    slog.append("user", "Second question after warm")
    slog.append("assistant", "Second reply")

    p_inc = log_mod.SessionLog.session_preview(str(slog.path))
    e_inc = log_mod.SessionLog.list_sessions(base_dir=str(base_dir), work_dir="/repo")

    read_cache.forget(str(slog.path))
    p_fresh = log_mod.SessionLog.session_preview(str(slog.path))
    e_fresh = log_mod.SessionLog.list_sessions(base_dir=str(base_dir), work_dir="/repo")

    assert p_inc == p_fresh
    assert p_inc["user_count"] == 2
    assert p_inc["recent_users"] == ["First question about caching", "Second question after warm"]
    assert e_inc[0]["last_timestamp"] == e_fresh[0]["last_timestamp"]

    # 4. Meta rename updates display_title without modifying .jsonl
    slog.set_name("Custom Title")
    p_renamed = log_mod.SessionLog.session_preview(str(slog.path))
    assert p_renamed["display_title"] == "Custom Title"

    # 5. Rewriting/shrinking the file invalidates incremental offset cleanly
    slog.path.write_text('{"type":"user","content":"Replaced short"}\n', encoding="utf-8")
    p_rewritten = log_mod.SessionLog.session_preview(str(slog.path))
    assert p_rewritten["first_user"] == "Replaced short"
    assert p_rewritten["user_count"] == 1

    # 6. forget_preview clears both memory and SQLite cache
    catalog.forget_preview(str(slog.path))
    assert read_cache.get_preview_state(str(slog.path)) is None


def test_large_file_boundary_incremental_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTICA_CACHE_DIR", raising=False)
    monkeypatch.setattr(log_mod, "_LARGE_FILE_THRESHOLD", 100)

    base_dir = tmp_path / "proj"
    base_dir.mkdir()
    slog = log_mod.SessionLog("big-1", base_dir=str(base_dir))
    slog.append("user", "Turn one " + ("x" * 60))
    slog.append("assistant", "Reply one " + ("y" * 60))
    slog.append_compact_boundary(summary="Summary A")
    slog.append("user", "Turn two after A")
    slog.append("assistant", "Reply two after A")

    # Cold load caches boundary offset
    msgs1 = slog.load()
    assert any("Summary A" in str(m.get("content", "")) for m in msgs1)
    assert any("Turn two after A" in str(m.get("content", "")) for m in msgs1)
    assert not any("Turn one" in str(m.get("content", "")) for m in msgs1)

    # Append another compact boundary + turn -> incremental scan detects new boundary
    slog.append_compact_boundary(summary="Summary B")
    slog.append("user", "Turn three after B")
    slog.append("assistant", "Reply three after B")

    msgs2 = slog.load()
    assert any("Summary B" in str(m.get("content", "")) for m in msgs2)
    assert any("Turn three after B" in str(m.get("content", "")) for m in msgs2)
    assert not any("Turn two after A" in str(m.get("content", "")) for m in msgs2)


def test_read_cache_graceful_fallback_on_unwritable_cache_dir(tmp_path, monkeypatch):
    # Point AGENTICA_CACHE_DIR to an existing regular file so mkdir/sqlite fails
    bad_cache = tmp_path / "not_a_dir"
    bad_cache.write_text("occupied", encoding="utf-8")
    monkeypatch.setenv("AGENTICA_CACHE_DIR", str(bad_cache))

    base_dir = tmp_path / "proj"
    base_dir.mkdir()
    slog = log_mod.SessionLog("fallback-1", base_dir=str(base_dir))
    slog.append("user", "Still works")
    slog.append("assistant", "Even without sqlite")

    preview = log_mod.SessionLog.session_preview(str(slog.path))
    assert preview["first_user"] == "Still works"
    assert preview["user_count"] == 1
    entries = log_mod.SessionLog.list_sessions(base_dir=str(base_dir))
    assert len(entries) == 1
    assert slog.chat_turn_outline() == [{"turn": 1, "query": "Still works", "answer": "Even without sqlite"}]
    page = slog.chat_turn_page(4, around_turn=1, projected=True)
    assert page["has_more"] is False and page["has_newer"] is False
