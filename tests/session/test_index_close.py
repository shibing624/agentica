import json
import threading
import sqlite3

from agentica.session.index import SessionIndex


def test_close_waits_for_backfill_before_returning(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    started = threading.Event()
    release = threading.Event()
    index = SessionIndex(str(tmp_path / "session_index.db"), projects_dir=str(tmp_path))
    original_backfill_file = index._backfill_file

    def slow_backfill_file(conn, path, default_cwd):
        started.set()
        assert release.wait(5)
        return original_backfill_file(conn, path, default_cwd)

    index._backfill_file = slow_backfill_file
    (project / "s1.jsonl").write_text(
        json.dumps({"type": "user", "uuid": "u1", "timestamp": "2026-01-01T00:00:00Z",
                    "content": "hello"}) + "\n",
        encoding="utf-8",
    )

    index.start_backfill()
    assert started.wait(5)
    close_done = threading.Event()
    thread = threading.Thread(target=lambda: (index.close(), close_done.set()), daemon=True)
    thread.start()
    try:
        assert not close_done.wait(0.1)
    finally:
        release.set()
    assert close_done.wait(5)
    with sqlite3.connect(str(index.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 1
