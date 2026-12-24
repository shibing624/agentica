# -*- coding: utf-8 -*-
"""Tests for A-6: two-section notes, pre-overwrite snapshots, Window TOC, and search_session recency."""
import asyncio
import json
from types import SimpleNamespace

from agentica.compression.manager import CompressionManager
from agentica.compression.new_window import notes_path_for
from agentica.compression.notes_author import (
    notes_history_path_for,
    notes_instruction,
    write_notes_atomically,
)
from agentica.model.message import Message
from agentica.session.log import SessionLog
from agentica.tools.builtin.context_tool import BuiltinContextTool


def test_two_section_notes_and_pre_overwrite_history_snapshots(tmp_path):
    notes_file = tmp_path / "sess.notes.md"
    instr = notes_instruction(str(notes_file))
    assert "## Standing Facts & Constraints" in instr
    assert "## Active Working State" in instr

    write_notes_atomically(str(notes_file), "## Standing Facts & Constraints\n- Always reply in Chinese\n")
    # First write has no prior file -> no history yet
    hist_path = notes_history_path_for(str(notes_file))
    assert not hist_path.exists()

    write_notes_atomically(str(notes_file), "## Standing Facts & Constraints\n- Rule 1\n## Active Working State\n- Step 2\n", snapshot=True)
    write_notes_atomically(str(notes_file), "## Standing Facts & Constraints\n- Rule 1\n## Active Working State\n- Step 3\n", snapshot=True)

    lines = [json.loads(ln) for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert "Always reply in Chinese" in lines[0]["content"]
    assert "Step 2" in lines[1]["content"]

    # Notes history sidecar must never be listed as a resumable session (H1)
    (tmp_path / "sess.jsonl").write_text('{"type":"user","content":"hi"}\n', encoding="utf-8")
    listed = SessionLog.list_sessions(base_dir=str(tmp_path))
    assert [s["session_id"] for s in listed] == ["sess"]


def test_window_toc_appears_in_context_window_and_boundary(tmp_path):
    log = SessionLog("s-toc", base_dir=str(tmp_path))
    notes_path = notes_path_for(log)
    write_notes_atomically(
        notes_path,
        "## Standing Facts & Constraints\n- Repo path /tmp/repo\n\n## Active Working State\n- Implementing A-6 Window TOC\n",
    )

    model = SimpleNamespace(context_window=128_000, id="gpt-4o")
    import weakref
    agent = type("FakeAgent", (), {"_session_log": log, "_event_callback": None})()
    model._agent_ref = weakref.ref(agent)

    cm = CompressionManager()
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="first turn"),
        Message(role="assistant", content="first answer"),
        Message(role="user", content="pending question"),
    ]
    asyncio.run(cm.auto_compact(msgs, model=model, force=True))

    joined = "\n".join(str(m.content) for m in msgs)
    assert "Window index (oldest -> newest):" in joined
    assert "W1:" in joined

    toc = log.window_toc()
    assert len(toc) == 1
    assert toc[0][0] == 1
    assert "Repo path /tmp/repo" in toc[0][1] or "Implementing A-6" in toc[0][1]


def test_search_session_tags_window_turn_and_weights_recency(tmp_path):
    log = SessionLog("s-recency", base_dir=str(tmp_path))

    # Window 1: older decision about deploy_port
    log.append("user", "set deploy_port to 8080")
    log.append("assistant", "ack deploy_port 8080")
    log.append_compact_boundary("", model="gpt-4o", window_id=1, window_topic="Initial deploy_port 8080")

    # Window 2: newer decision about deploy_port
    log.append("user", "change deploy_port to 9090")
    log.append("assistant", "ack deploy_port 9090")

    hits = log.search_entries("deploy_port", limit=5)
    assert len(hits) >= 2
    # Newer window (W2) must rank ahead of older window (W1) when keyword relevance matches equally
    assert hits[0]["window_id"] == 2
    assert "9090" in hits[0]["snippet"]
    assert hits[0]["turn"] == 2

    recent_only = log.search_entries("deploy_port", limit=5, recent_windows=1)
    assert all(h["window_id"] == 2 for h in recent_only)

    # Verify BuiltinContextTool formats [W2 T2] cleanly
    import weakref
    agent = type("FakeAgent", (), {"_session_log": log, "user_id": "default"})()
    tool = BuiltinContextTool()
    tool._agent_ref = weakref.ref(agent)
    formatted = asyncio.run(tool.search_session(query="deploy_port", recent_windows=1))
    hits_section = formatted.split("Recent user questions")[0]
    assert "[W2 T2]" in hits_section
    assert "8080" not in hits_section


def test_format_window_toc_keeps_newest_when_truncated():
    from agentica.compression.token_budget import _format_window_toc

    toc = [(i, f"topic-{i}-" + ("x" * 90)) for i in range(1, 21)]
    lines = _format_window_toc(toc, max_chars=400)
    assert lines[0] == "Window index (oldest -> newest):"
    body = lines[1:]
    assert len(body) >= 2
    assert body[-1].startswith("- W20:")
    assert not any(line.startswith("- W1:") for line in body)
    # Order stays oldest -> newest among the retained entries
    ids = [int(line.split(":")[0].split("W")[1]) for line in body]
    assert ids == sorted(ids)


def test_resumed_compression_manager_advances_window_id_past_log(tmp_path):
    log = SessionLog("s-resume-wid", base_dir=str(tmp_path))
    log.append("user", "first")
    log.append_compact_boundary("", model="gpt-4o", window_id=1, window_topic="First topic")
    log.append("user", "second")
    log.append_compact_boundary("", model="gpt-4o", window_id=2, window_topic="Second topic")

    model = SimpleNamespace(context_window=128_000, id="gpt-4o")
    import weakref
    agent = type("FakeAgent", (), {"_session_log": log, "_event_callback": None})()
    model._agent_ref = weakref.ref(agent)

    cm = CompressionManager()  # Fresh manager, starts at window_id=0 (simulating /resume)
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="third turn"),
        Message(role="assistant", content="third answer"),
        Message(role="user", content="pending"),
    ]
    asyncio.run(cm.auto_compact(msgs, model=model, force=True))
    assert cm.window_id == 3

    toc = log.window_toc()
    assert [wid for wid, _ in toc] == [1, 2, 3]

    # A second cut in the same resumed session must keep advancing (3 -> 4).
    msgs2 = [
        Message(role="system", content="sys"),
        Message(role="user", content="fourth turn"),
        Message(role="assistant", content="fourth answer"),
        Message(role="user", content="pending 2"),
    ]
    asyncio.run(cm.auto_compact(msgs2, model=model, force=True))
    assert cm.window_id == 4
    assert [wid for wid, _ in log.window_toc()] == [1, 2, 3, 4]


def test_resumed_compression_manager_advances_past_untitled_boundaries(tmp_path):
    """Prior compact_boundary rows without window_topic still advance window_id."""
    log = SessionLog("s-untitled-wid", base_dir=str(tmp_path))
    log.append("user", "first")
    log.append_compact_boundary("", model="gpt-4o", window_id=1)  # no window_topic
    log.append("user", "second")
    log.append_compact_boundary("", model="gpt-4o", window_id=2)  # no window_topic

    assert log.window_toc() == []
    assert log.last_window_id() == 2

    model = SimpleNamespace(context_window=128_000, id="gpt-4o")
    import weakref
    agent = type("FakeAgent", (), {"_session_log": log, "_event_callback": None})()
    model._agent_ref = weakref.ref(agent)

    cm = CompressionManager()
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="third turn"),
        Message(role="assistant", content="third answer"),
        Message(role="user", content="pending"),
    ]
    asyncio.run(cm.auto_compact(msgs, model=model, force=True))
    assert cm.window_id == 3
    assert log.last_window_id() == 3
