# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Read-through incremental SQLite WAL cache for SessionLog metadata,
previews, and compact-boundary offsets.

The JSONL transcript stays the single source of truth; writes never touch this
cache. Each cached aspect (timestamps, preview, compact boundary) tracks its own
``(size_bytes, mtime_ns)`` version independently, silently falling back to a
direct file scan on any mismatch or SQLite/OS error.
"""
from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agentica.utils import fast_json

_SCHEMA = """
CREATE TABLE IF NOT EXISTS session_read_cache (
    path TEXT PRIMARY KEY,
    ts_size_bytes INTEGER NOT NULL DEFAULT -1,
    ts_mtime_ns INTEGER NOT NULL DEFAULT -1,
    first_timestamp TEXT,
    last_timestamp TEXT,
    preview_size_bytes INTEGER NOT NULL DEFAULT -1,
    preview_mtime_ns INTEGER NOT NULL DEFAULT -1,
    preview_offset INTEGER NOT NULL DEFAULT 0,
    first_user TEXT NOT NULL DEFAULT '',
    cron_job_name TEXT NOT NULL DEFAULT '',
    user_count INTEGER NOT NULL DEFAULT 0,
    recent_users_json TEXT NOT NULL DEFAULT '[]',
    git_branch TEXT NOT NULL DEFAULT '',
    boundary_size_bytes INTEGER NOT NULL DEFAULT -1,
    boundary_mtime_ns INTEGER NOT NULL DEFAULT -1,
    boundary_checked_offset INTEGER NOT NULL DEFAULT 0,
    last_boundary_offset INTEGER NOT NULL DEFAULT -1,
    turns_size_bytes INTEGER NOT NULL DEFAULT -1,
    turns_mtime_ns INTEGER NOT NULL DEFAULT -1,
    turns_scanned_offset INTEGER NOT NULL DEFAULT 0,
    turns_total_chat INTEGER NOT NULL DEFAULT 0,
    turns_last_boundary_offset INTEGER NOT NULL DEFAULT -1,
    turns_state_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS session_turns (
    path TEXT NOT NULL,
    turn INTEGER NOT NULL,
    chat_index INTEGER NOT NULL,
    byte_offset INTEGER NOT NULL,
    boundary_offset INTEGER NOT NULL,
    in_outline INTEGER NOT NULL DEFAULT 1,
    query_preview TEXT NOT NULL DEFAULT '',
    answer_preview TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (path, turn)
);
CREATE INDEX IF NOT EXISTS idx_session_turns_chat ON session_turns(path, chat_index);
"""

_MIGRATIONS = (
    "ALTER TABLE session_read_cache ADD COLUMN git_branch TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE session_read_cache ADD COLUMN turns_size_bytes INTEGER NOT NULL DEFAULT -1",
    "ALTER TABLE session_read_cache ADD COLUMN turns_mtime_ns INTEGER NOT NULL DEFAULT -1",
    "ALTER TABLE session_read_cache ADD COLUMN turns_scanned_offset INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE session_read_cache ADD COLUMN turns_total_chat INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE session_read_cache ADD COLUMN turns_last_boundary_offset INTEGER NOT NULL DEFAULT -1",
    "ALTER TABLE session_read_cache ADD COLUMN turns_state_json TEXT NOT NULL DEFAULT '{}'",
)

_TLS = threading.local()


def _cache_db_path() -> Path:
    cache_dir = os.getenv("AGENTICA_CACHE_DIR")
    if not cache_dir:
        home = os.path.expanduser(os.getenv("AGENTICA_HOME", "~/.agentica"))
        cache_dir = os.path.join(home, "cache")
    return Path(os.path.expanduser(cache_dir)) / "session_read_cache.db"


def _connect() -> Optional[sqlite3.Connection]:
    db_path = _cache_db_path()
    key = str(db_path)
    conns: Dict[str, sqlite3.Connection] = getattr(_TLS, "conns", None)
    if conns is None:
        conns = {}
        _TLS.conns = conns
    conn = conns.get(key)
    if conn is not None:
        return conn
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(key, timeout=1.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=1000")
        conn.executescript(_SCHEMA)
        for ddl in _MIGRATIONS:
            try:
                conn.execute(ddl)
            except sqlite3.OperationalError:
                pass
        conns[key] = conn
        return conn
    except (sqlite3.Error, OSError):
        return None


def _norm_path(path: str) -> str:
    try:
        return os.path.realpath(path)
    except OSError:
        return str(path)


def get_timestamps(
    path: str, size_bytes: int, mtime_ns: int
) -> Optional[Tuple[Optional[str], Optional[str]]]:
    """Return cached ``(first_timestamp, last_timestamp)`` when stat matches."""
    conn = _connect()
    if conn is None:
        return None
    norm = _norm_path(path)
    try:
        row = conn.execute(
            "SELECT ts_size_bytes, ts_mtime_ns, first_timestamp, last_timestamp "
            "FROM session_read_cache WHERE path = ?",
            (norm,),
        ).fetchone()
    except sqlite3.Error:
        return None
    if row is None or row[0] != size_bytes or row[1] != mtime_ns:
        return None
    return row[2], row[3]


def get_dir_timestamps(dir_path: str) -> Dict[str, Tuple[int, int, Optional[str], Optional[str]]]:
    """Batch-load cached timestamps for all files under ``dir_path`` in one query."""
    conn = _connect()
    if conn is None:
        return {}
    prefix = _norm_path(dir_path).rstrip(os.sep) + os.sep
    upper = prefix[:-1] + chr(ord(prefix[-1]) + 1)
    try:
        rows = conn.execute(
            "SELECT path, ts_size_bytes, ts_mtime_ns, first_timestamp, last_timestamp "
            "FROM session_read_cache WHERE ts_size_bytes >= 0 AND path >= ? AND path < ?",
            (prefix, upper),
        ).fetchall()
    except sqlite3.Error:
        return {}
    return {r[0]: (r[1], r[2], r[3], r[4]) for r in rows}


def put_timestamps(
    path: str,
    size_bytes: int,
    mtime_ns: int,
    first_timestamp: Optional[str],
    last_timestamp: Optional[str],
) -> None:
    conn = _connect()
    if conn is None:
        return
    norm = _norm_path(path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO session_read_cache
                    (path, ts_size_bytes, ts_mtime_ns, first_timestamp, last_timestamp)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    ts_size_bytes = excluded.ts_size_bytes,
                    ts_mtime_ns = excluded.ts_mtime_ns,
                    first_timestamp = excluded.first_timestamp,
                    last_timestamp = excluded.last_timestamp
                """,
                (norm, size_bytes, mtime_ns, first_timestamp, last_timestamp),
            )
    except sqlite3.Error:
        pass


def get_preview_state(path: str) -> Optional[Dict[str, Any]]:
    """Return cached preview state (exact hit OR incremental resume state)."""
    conn = _connect()
    if conn is None:
        return None
    norm = _norm_path(path)
    try:
        row = conn.execute(
            "SELECT preview_size_bytes, preview_mtime_ns, preview_offset, "
            "first_user, cron_job_name, user_count, recent_users_json, git_branch "
            "FROM session_read_cache WHERE path = ?",
            (norm,),
        ).fetchone()
    except sqlite3.Error:
        return None
    if row is None or row[0] < 0:
        return None
    try:
        recent = fast_json.loads(row[6])
        if not isinstance(recent, list):
            recent = []
    except Exception:
        recent = []
    return {
        "size_bytes": int(row[0]),
        "mtime_ns": int(row[1]),
        "preview_offset": int(row[2]),
        "first_user": row[3] or "",
        "cron_job_name": row[4] or "",
        "user_count": int(row[5]),
        "recent_users": recent,
        "git_branch": row[7] or "",
    }


def put_preview_state(
    path: str,
    *,
    size_bytes: int,
    mtime_ns: int,
    preview_offset: int,
    first_user: str,
    cron_job_name: str,
    user_count: int,
    recent_users: List[str],
    git_branch: str = "",
) -> None:
    conn = _connect()
    if conn is None:
        return
    norm = _norm_path(path)
    recent_json = fast_json.dumps(recent_users)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO session_read_cache
                    (path, preview_size_bytes, preview_mtime_ns, preview_offset,
                     first_user, cron_job_name, user_count, recent_users_json, git_branch)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    preview_size_bytes = excluded.preview_size_bytes,
                    preview_mtime_ns = excluded.preview_mtime_ns,
                    preview_offset = excluded.preview_offset,
                    first_user = excluded.first_user,
                    cron_job_name = excluded.cron_job_name,
                    user_count = excluded.user_count,
                    recent_users_json = excluded.recent_users_json,
                    git_branch = excluded.git_branch
                """,
                (
                    norm,
                    size_bytes,
                    mtime_ns,
                    preview_offset,
                    first_user,
                    cron_job_name,
                    user_count,
                    recent_json,
                    git_branch,
                ),
            )
    except sqlite3.Error:
        pass


def get_boundary_state(path: str) -> Optional[Tuple[int, int, int, int]]:
    """Return ``(size_bytes, mtime_ns, last_boundary_offset, boundary_checked_offset)``."""
    conn = _connect()
    if conn is None:
        return None
    norm = _norm_path(path)
    try:
        row = conn.execute(
            "SELECT boundary_size_bytes, boundary_mtime_ns, "
            "last_boundary_offset, boundary_checked_offset "
            "FROM session_read_cache WHERE path = ?",
            (norm,),
        ).fetchone()
    except sqlite3.Error:
        return None
    if row is None or row[0] < 0:
        return None
    return int(row[0]), int(row[1]), int(row[2]), int(row[3])


def put_boundary_state(
    path: str,
    *,
    size_bytes: int,
    mtime_ns: int,
    last_boundary_offset: int,
    boundary_checked_offset: int,
) -> None:
    conn = _connect()
    if conn is None:
        return
    norm = _norm_path(path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO session_read_cache
                    (path, boundary_size_bytes, boundary_mtime_ns,
                     last_boundary_offset, boundary_checked_offset)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    boundary_size_bytes = excluded.boundary_size_bytes,
                    boundary_mtime_ns = excluded.boundary_mtime_ns,
                    last_boundary_offset = excluded.last_boundary_offset,
                    boundary_checked_offset = excluded.boundary_checked_offset
                """,
                (norm, size_bytes, mtime_ns, last_boundary_offset, boundary_checked_offset),
            )
    except sqlite3.Error:
        pass


def get_turns_meta(path: str) -> Optional[Dict[str, Any]]:
    """Return cached turn-index metadata (exact hit OR incremental resume point)."""
    conn = _connect()
    if conn is None:
        return None
    norm = _norm_path(path)
    try:
        row = conn.execute(
            "SELECT turns_size_bytes, turns_mtime_ns, turns_scanned_offset, "
            "turns_total_chat, turns_last_boundary_offset, turns_state_json "
            "FROM session_read_cache WHERE path = ?",
            (norm,),
        ).fetchone()
    except sqlite3.Error:
        return None
    if row is None or row[0] < 0:
        return None
    try:
        state = fast_json.loads(row[5]) if row[5] else {}
        if not isinstance(state, dict):
            state = {}
    except Exception:
        state = {}
    return {
        "size_bytes": int(row[0]),
        "mtime_ns": int(row[1]),
        "scanned_offset": int(row[2]),
        "total_chat": int(row[3]),
        "last_boundary_offset": int(row[4]),
        "state": state,
    }


def get_turn_outline(path: str) -> Optional[List[Dict[str, Any]]]:
    """Return global turn outline rows ordered by 1-based turn."""
    conn = _connect()
    if conn is None:
        return None
    norm = _norm_path(path)
    try:
        rows = conn.execute(
            "SELECT turn, query_preview, answer_preview "
            "FROM session_turns WHERE path = ? AND in_outline = 1 ORDER BY turn ASC",
            (norm,),
        ).fetchall()
    except sqlite3.Error:
        return None
    return [
        {"turn": int(r[0]), "query": r[1] or "", "answer": r[2] or ""}
        for r in rows
    ]


def get_turn_count(path: str) -> Optional[int]:
    conn = _connect()
    if conn is None:
        return None
    norm = _norm_path(path)
    try:
        row = conn.execute(
            "SELECT MAX(turn) FROM session_turns WHERE path = ?",
            (norm,),
        ).fetchone()
    except sqlite3.Error:
        return None
    return int(row[0]) if row and row[0] is not None else 0


def get_turn_at_or_after_chat_index(path: str, chat_index: int) -> Optional[int]:
    """Smallest 1-based turn whose ``chat_index >= chat_index`` (O(log N) via idx_session_turns_chat)."""
    conn = _connect()
    if conn is None:
        return None
    norm = _norm_path(path)
    try:
        row = conn.execute(
            "SELECT turn FROM session_turns WHERE path = ? AND chat_index >= ? ORDER BY chat_index ASC LIMIT 1",
            (norm, chat_index),
        ).fetchone()
    except sqlite3.Error:
        return None
    return int(row[0]) if row else None


def get_turn_before_chat_index(path: str, chat_index: int) -> Optional[int]:
    """Largest 1-based turn whose ``chat_index < chat_index`` (O(log N) via idx_session_turns_chat)."""
    conn = _connect()
    if conn is None:
        return None
    norm = _norm_path(path)
    try:
        row = conn.execute(
            "SELECT turn FROM session_turns WHERE path = ? AND chat_index < ? ORDER BY chat_index DESC LIMIT 1",
            (norm, chat_index),
        ).fetchone()
    except sqlite3.Error:
        return None
    return int(row[0]) if row else None


def get_turn_range(path: str, min_turn: int, max_turn: Optional[int] = None) -> Optional[List[Dict[str, Any]]]:
    """Fetch indexed turn rows in ``[min_turn, max_turn]`` (inclusive) ordered ascending."""
    conn = _connect()
    if conn is None:
        return None
    norm = _norm_path(path)
    try:
        if max_turn is None:
            rows = conn.execute(
                "SELECT turn, chat_index, byte_offset, boundary_offset, in_outline "
                "FROM session_turns WHERE path = ? AND turn >= ? ORDER BY turn ASC",
                (norm, min_turn),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT turn, chat_index, byte_offset, boundary_offset, in_outline "
                "FROM session_turns WHERE path = ? AND turn >= ? AND turn <= ? ORDER BY turn ASC",
                (norm, min_turn, max_turn),
            ).fetchall()
    except sqlite3.Error:
        return None
    return [
        {
            "turn": int(r[0]),
            "chat_index": int(r[1]),
            "byte_offset": int(r[2]),
            "boundary_offset": int(r[3]),
            "in_outline": bool(r[4]),
        }
        for r in rows
    ]


def get_tail_turns(path: str, count: int) -> Optional[List[Dict[str, Any]]]:
    """Fetch the last ``count`` indexed turn rows ordered ascending."""
    conn = _connect()
    if conn is None:
        return None
    norm = _norm_path(path)
    try:
        rows = conn.execute(
            "SELECT turn, chat_index, byte_offset, boundary_offset, in_outline "
            "FROM session_turns WHERE path = ? ORDER BY turn DESC LIMIT ?",
            (norm, max(1, count)),
        ).fetchall()
    except sqlite3.Error:
        return None
    rows.reverse()
    return [
        {
            "turn": int(r[0]),
            "chat_index": int(r[1]),
            "byte_offset": int(r[2]),
            "boundary_offset": int(r[3]),
            "in_outline": bool(r[4]),
        }
        for r in rows
    ]


def replace_turns(
    path: str,
    *,
    size_bytes: int,
    mtime_ns: int,
    scanned_offset: int,
    total_chat: int,
    last_boundary_offset: int,
    state: Dict[str, Any],
    rows: List[Tuple[int, int, int, int, int, str, str]],
) -> bool:
    """Atomically replace all indexed turns and metadata for ``path``."""
    conn = _connect()
    if conn is None:
        return False
    norm = _norm_path(path)
    state_json = fast_json.dumps(state)
    try:
        with conn:
            conn.execute("DELETE FROM session_turns WHERE path = ?", (norm,))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO session_turns
                        (path, turn, chat_index, byte_offset, boundary_offset,
                         in_outline, query_preview, answer_preview)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [(norm, *r) for r in rows],
                )
            conn.execute(
                """
                INSERT INTO session_read_cache
                    (path, turns_size_bytes, turns_mtime_ns, turns_scanned_offset,
                     turns_total_chat, turns_last_boundary_offset, turns_state_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    turns_size_bytes = excluded.turns_size_bytes,
                    turns_mtime_ns = excluded.turns_mtime_ns,
                    turns_scanned_offset = excluded.turns_scanned_offset,
                    turns_total_chat = excluded.turns_total_chat,
                    turns_last_boundary_offset = excluded.turns_last_boundary_offset,
                    turns_state_json = excluded.turns_state_json
                """,
                (norm, size_bytes, mtime_ns, scanned_offset, total_chat, last_boundary_offset, state_json),
            )
        return True
    except sqlite3.Error:
        return False


def apply_turns_delta(
    path: str,
    *,
    size_bytes: int,
    mtime_ns: int,
    scanned_offset: int,
    total_chat: int,
    last_boundary_offset: int,
    state: Dict[str, Any],
    upserts: List[Tuple[int, int, int, int, int, str, str]],
    answer_updates: List[Tuple[str, int]],
) -> bool:
    """Incrementally upsert appended turns and answer preview updates in one transaction."""
    conn = _connect()
    if conn is None:
        return False
    norm = _norm_path(path)
    state_json = fast_json.dumps(state)
    try:
        with conn:
            if upserts:
                conn.executemany(
                    """
                    INSERT INTO session_turns
                        (path, turn, chat_index, byte_offset, boundary_offset,
                         in_outline, query_preview, answer_preview)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(path, turn) DO UPDATE SET
                        chat_index = excluded.chat_index,
                        byte_offset = excluded.byte_offset,
                        boundary_offset = excluded.boundary_offset,
                        in_outline = excluded.in_outline,
                        query_preview = excluded.query_preview,
                        answer_preview = excluded.answer_preview
                    """,
                    [(norm, *r) for r in upserts],
                )
            if answer_updates:
                conn.executemany(
                    "UPDATE session_turns SET answer_preview = ? WHERE path = ? AND turn = ?",
                    [(ans, norm, turn) for ans, turn in answer_updates],
                )
            conn.execute(
                """
                INSERT INTO session_read_cache
                    (path, turns_size_bytes, turns_mtime_ns, turns_scanned_offset,
                     turns_total_chat, turns_last_boundary_offset, turns_state_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    turns_size_bytes = excluded.turns_size_bytes,
                    turns_mtime_ns = excluded.turns_mtime_ns,
                    turns_scanned_offset = excluded.turns_scanned_offset,
                    turns_total_chat = excluded.turns_total_chat,
                    turns_last_boundary_offset = excluded.turns_last_boundary_offset,
                    turns_state_json = excluded.turns_state_json
                """,
                (norm, size_bytes, mtime_ns, scanned_offset, total_chat, last_boundary_offset, state_json),
            )
        return True
    except sqlite3.Error:
        return False


def forget(path: str) -> None:
    conn = _connect()
    if conn is None:
        return
    norm = _norm_path(path)
    try:
        with conn:
            conn.execute("DELETE FROM session_turns WHERE path = ?", (norm,))
            conn.execute("DELETE FROM session_read_cache WHERE path = ?", (norm,))
    except sqlite3.Error:
        pass


def line_boundary_intact(fh: Any, offset: int) -> bool:
    """True when ``offset == 0`` or the byte immediately preceding it is ``\\n``."""
    if offset == 0:
        return True
    if offset < 0:
        return False
    fh.seek(offset - 1)
    return fh.read(1) == b"\n"
