# -*- coding: utf-8 -*-
"""Tests for background job stop liveness verification (stop_unknown)."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from agentica.tools import background_processes as bp


def test_registry_stop_marks_stop_unknown_when_process_survives_sigkill(tmp_path: Path) -> None:
    records_dir = tmp_path / "bg"
    records_dir.mkdir(parents=True)
    reg = bp.BackgroundProcessRegistry(
        user_id="default",
        session_id="sess_stop_unknown",
        records_dir=records_dir,
    )

    fake_proc = MagicMock()
    fake_proc.pid = 424242
    fake_proc.poll.return_value = None
    fake_proc.wait.side_effect = subprocess.TimeoutExpired(cmd="sleep", timeout=2)

    log_path = tmp_path / "job.log"
    log_path.write_text("$ sleep 999\n", encoding="utf-8")
    rec_path = records_dir / "term_1.json"

    item = bp.BackgroundProcess(
        id="term_1",
        num=1,
        process=fake_proc,
        command="sleep 999",
        cwd=str(tmp_path),
        log_path=str(log_path),
        started_at=time.time() - 5,
        record_path=str(rec_path),
    )
    reg._items["term_1"] = item
    rec_path.write_text(
        json.dumps(reg._record_payload(item, "sess_stop_unknown", "default")),
        encoding="utf-8",
    )

    with (
        patch.object(bp, "_terminate_process_tree", return_value=False),
        patch.object(bp, "is_job_pid_alive", return_value=True),
    ):
        stopped = reg.stop("term_1")

    assert len(stopped) == 1
    assert item.stop_requested is True
    assert item.stop_unknown is True

    view = bp.background_job_view_from_process(item)
    assert view["status"] == "stop_unknown"
    assert bp.count_running_session_jobs(records_dir, reg) == 1

    persisted = json.loads(rec_path.read_text(encoding="utf-8"))
    assert persisted["stop_requested"] is True
    assert persisted["stop_unknown"] is True
    assert persisted["finished_at"] is None

    # Once the process is eventually reaped, status transitions cleanly to stopped.
    item.stop_unknown = False
    item.finished_at = time.time()
    item.finished.set()
    assert bp.background_job_view_from_process(item)["status"] == "stopped"


def test_job_views_scope_in_memory_items_to_their_session(tmp_path: Path) -> None:
    """The CLI registry outlives a /resume; a job from an earlier session must
    not appear in the new session's view (nor be stopped by its /stop all)."""
    rec_a = tmp_path / "s_a" / "background"
    rec_b = tmp_path / "s_b" / "background"
    rec_a.mkdir(parents=True)
    rec_b.mkdir(parents=True)
    reg = bp.BackgroundProcessRegistry(user_id="default")
    fake_proc = MagicMock()
    fake_proc.pid = 424242
    fake_proc.poll.return_value = None
    item = bp.BackgroundProcess(
        id="term_1", num=1, process=fake_proc, command="sleep 9", cwd=None,
        log_path=str(tmp_path / "a.log"), started_at=time.time() - 1,
        session_id="s_a",
    )
    reg._items["term_1"] = item

    # Explicit session scoping.
    assert [v["id"] for v in bp.load_session_job_views(rec_b, reg, session_id="s_b")] == []
    assert [v["id"] for v in bp.load_session_job_views(rec_a, reg, session_id="s_a")] == ["term_1"]
    # Derived from the per-session records dir layout.
    assert bp.load_session_job_views(rec_b, reg) == []
    # Unstamped legacy items remain visible.
    legacy = bp.BackgroundProcess(
        id="term_2", num=2, process=fake_proc, command="sleep 8", cwd=None,
        log_path=str(tmp_path / "b.log"), started_at=time.time() - 1,
    )
    reg._items["term_2"] = legacy
    assert {v["id"] for v in bp.load_session_job_views(rec_b, reg, session_id="s_b")} == {"term_2"}

    # /stop all for session B must not touch session A's in-memory job.
    stopped: list[str] = []
    with patch.object(reg, "stop", side_effect=lambda tid: stopped.append(tid) or []):
        bp.stop_all_session_jobs(None, reg, session_id="s_b")
    assert stopped == ["term_2"]
    stopped.clear()
    with patch.object(reg, "stop", side_effect=lambda tid: stopped.append(tid) or []):
        bp.stop_all_session_jobs(None, reg, session_id="s_a")
    assert stopped == ["term_1", "term_2"], "legacy unstamped items stay stoppable from either session"


def test_stop_session_job_detached_records_stop_unknown_when_pid_stays_alive(tmp_path: Path) -> None:
    rec_path = tmp_path / "term_1.json"
    rec_path.write_text(
        json.dumps({
            "id": "term_1",
            "num": 1,
            "session_id": "sess_detached",
            "pid": 999991,
            "kind": "command",
            "label": "stubborn job",
            "command": "sleep 999",
            "cwd": str(tmp_path),
            "log_path": str(tmp_path / "term_1.log"),
            "started_at": time.time() - 10,
            "finished_at": None,
            "returncode": None,
            "stop_requested": False,
        }),
        encoding="utf-8",
    )

    with (
        patch.object(bp, "_kill_detached_pid", return_value=False),
        patch.object(bp, "is_job_pid_alive", return_value=True),
    ):
        view = bp.stop_session_job(tmp_path, "term_1", None, user_id="default")

    assert view is not None
    assert view["status"] == "stop_unknown"
    assert view["finished_at_ms"] is None

    persisted = json.loads(rec_path.read_text(encoding="utf-8"))
    assert persisted["stop_requested"] is True
    assert persisted["stop_unknown"] is True
    assert persisted["finished_at"] is None

    with patch.object(bp, "is_job_pid_alive", return_value=True):
        assert bp.count_running_session_jobs(tmp_path, None) == 1


def test_stop_all_session_jobs_detached_marks_confirmed_stopped_when_dead(tmp_path: Path) -> None:
    rec_path = tmp_path / "term_2.json"
    rec_path.write_text(
        json.dumps({
            "id": "term_2",
            "num": 2,
            "session_id": "sess_detached",
            "pid": 999992,
            "kind": "command",
            "label": "normal job",
            "command": "sleep 60",
            "cwd": str(tmp_path),
            "log_path": str(tmp_path / "term_2.log"),
            "started_at": time.time() - 10,
            "finished_at": None,
            "returncode": None,
            "stop_requested": False,
        }),
        encoding="utf-8",
    )

    alive_states = iter([True, False, False])

    with (
        patch.object(bp, "_kill_detached_pid", return_value=True),
        patch.object(bp, "is_job_pid_alive", side_effect=lambda _pid: next(alive_states, False)),
    ):
        views = bp.stop_all_session_jobs(tmp_path, None, user_id="default")

    assert len(views) == 1
    assert views[0]["status"] == "stopped"
    persisted = json.loads(rec_path.read_text(encoding="utf-8"))
    assert persisted["stop_unknown"] is False
    assert persisted["finished_at"] is not None
