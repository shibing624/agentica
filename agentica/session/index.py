# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Cross-session index of user questions and tracked intents.

The session JSONL stays the source of truth; this SQLite file is a derived
read model, one per user at ``<projects>/<user>/session_index.db``:

- ``turns``: every human-written user turn of every session (automated turns
  and our own window preambles excluded), with ``session_id``, ``work_dir``
  and ``uuid`` so a hit leads back to the raw transcript.
- ``intents``: what the user asked for across sessions and where it ended up
  (``open`` / ``done`` / ``dropped``). Written by the intent tracker, read by
  per-turn session recall.
- ``intent_pending``: turns waiting for the intent tracker. Durable, so a
  session that exits before its batch is processed is picked up later.
- ``files``: byte offset already indexed per transcript, so backfill is
  incremental (transcripts are append-only).
- ``message_feedback``: thumbs up/down on an assistant reply (rating, dislike
  tags, comment). The session sidecar is what the UI reads back; this table
  is the cross-session copy for counts.

Full-text search uses FTS5 over a pre-tokenized ``terms`` column: ASCII
tokens plus overlapping CJK bigrams (the same split ``search_session`` uses),
so 工单号 finds 「工单 ZX-41827」 without a CJK tokenizer.
"""
import json
import os
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from agentica.config.project import projects_root, read_project_file
from agentica.session.rows import classify_user, is_window_replay, strip_image_markers
from agentica.session.search import score_content, search_terms
from agentica.utils.log import logger

INDEX_FILENAME = "session_index.db"
# Stored text per user turn. Pasted logs can be huge; the ask sits at the end,
# so keep both ends.
TURN_MAX_CHARS = 4_000
SEARCH_DOC_MAX_CHARS = 4_000
# FTS candidates re-scored in Python per query.
FTS_CANDIDATES = 200
FULLTEXT_FTS_CANDIDATES = 400
INTENT_STATUSES = ("open", "done", "dropped")

_USER_LINE_PREFIX = '{"type": "user"'

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    work_dir TEXT NOT NULL,
    ts REAL NOT NULL,
    content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, ts);
CREATE INDEX IF NOT EXISTS idx_turns_work_dir ON turns(work_dir, ts);
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(terms, tokenize = 'unicode61');

CREATE TABLE IF NOT EXISTS intents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created REAL NOT NULL,
    updated REAL NOT NULL,
    work_dir TEXT NOT NULL,
    session_id TEXT NOT NULL,
    uuids TEXT NOT NULL,
    ask TEXT NOT NULL,
    outcome TEXT NOT NULL,
    status TEXT NOT NULL,
    artifacts TEXT NOT NULL,
    next_step TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_intents_work_dir ON intents(work_dir, status, updated);
CREATE VIRTUAL TABLE IF NOT EXISTS intents_fts USING fts5(terms, tokenize = 'unicode61');

CREATE TABLE IF NOT EXISTS intent_pending (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    work_dir TEXT NOT NULL,
    ts REAL NOT NULL,
    user_text TEXT NOT NULL,
    assistant_text TEXT NOT NULL,
    claim TEXT
);
CREATE INDEX IF NOT EXISTS idx_pending_session ON intent_pending(session_id, claim);

CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    offset INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS message_feedback (
    session_id TEXT NOT NULL,
    entry_uuid TEXT NOT NULL,
    work_dir TEXT NOT NULL,
    rating TEXT,
    tags TEXT NOT NULL,
    comment TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (session_id, entry_uuid)
);
CREATE INDEX IF NOT EXISTS idx_message_feedback_rating ON message_feedback(rating);

CREATE TABLE IF NOT EXISTS search_docs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_key TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    work_dir TEXT NOT NULL,
    turn INTEGER NOT NULL,
    role TEXT NOT NULL,
    kind TEXT NOT NULL,
    ts REAL NOT NULL,
    content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_search_docs_session ON search_docs(session_id, turn, id);
CREATE VIRTUAL TABLE IF NOT EXISTS search_docs_fts USING fts5(terms, tokenize = 'unicode61');

CREATE TABLE IF NOT EXISTS search_files (
    path TEXT PRIMARY KEY,
    offset INTEGER NOT NULL,
    turn INTEGER NOT NULL,
    title TEXT NOT NULL DEFAULT ''
);
"""


def index_terms(text: str) -> str:
    """Space-joined FTS terms: the tokens ``search_terms`` yields, minus the whole-text phrase."""
    return " ".join(sorted(t for t in search_terms(text) if not any(ch.isspace() for ch in t)))


def fts_query(terms: Iterable[str]) -> str:
    """OR of quoted terms. Quoting makes punctuation inside a term literal."""
    quoted: List[str] = []
    for t in terms:
        cleaned = t.replace("\x00", "").strip()
        if cleaned:
            quoted.append('"' + cleaned.replace('"', '""') + '"')
    return " OR ".join(quoted)


def clip_both_ends(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return text[:head].rstrip() + " … " + text[-(limit - head):].lstrip()


def _iso_to_epoch(value: Any) -> float:
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return time.time()


def human_user_text(entry: Dict[str, Any]) -> str:
    """Prose a person typed in a ``user`` row, or "" if it is not one."""
    if entry.get("type") != "user":
        return ""
    view = classify_user(entry)
    return "" if view.automated else view.text.strip()


class SessionIndex:
    """Per-user SQLite read model. Thread-safe through one lock per instance.

    Get the shared instance with :meth:`for_user`; tests may construct one
    directly on a temp path.
    """

    _instances: Dict[str, "SessionIndex"] = {}
    _instances_lock = threading.Lock()

    def __init__(self, db_path: str, projects_dir: Optional[str] = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Root whose transcripts ``backfill`` scans; defaults to the db's dir.
        self.projects_dir = Path(projects_dir) if projects_dir else self.db_path.parent
        self._lock = threading.Lock()
        self._conn = self._connect()
        self._backfill_thread: Optional[threading.Thread] = None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(_SCHEMA)
        conn.commit()
        return conn

    @classmethod
    def for_user(cls, user_id: Optional[str] = None) -> "SessionIndex":
        """Process-wide instance for ``user_id``'s projects root."""
        root = projects_root(user_id)
        return cls.shared(os.path.join(root, INDEX_FILENAME), projects_dir=root)

    @classmethod
    def shared(cls, db_path: str, projects_dir: Optional[str] = None) -> "SessionIndex":
        """Process-wide instance for one database file."""
        with cls._instances_lock:
            inst = cls._instances.get(db_path)
            if inst is None:
                inst = cls(db_path, projects_dir=projects_dir)
                cls._instances[db_path] = inst
            return inst

    def set_message_feedback(
        self,
        session_id: str,
        entry_uuid: str,
        rating: Optional[str],
        tags: List[str],
        comment: str,
        updated_at: str,
        work_dir: str = "",
    ) -> None:
        """Upsert one like/dislike. ``tags`` is the dislike categories, empty for a like."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO message_feedback
                    (session_id, entry_uuid, work_dir, rating, tags, comment, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, entry_uuid) DO UPDATE SET
                    work_dir = excluded.work_dir,
                    rating = excluded.rating,
                    tags = excluded.tags,
                    comment = excluded.comment,
                    updated_at = excluded.updated_at
                """,
                (session_id, entry_uuid, work_dir, rating, json.dumps(tags, ensure_ascii=False), comment, updated_at),
            )
            self._conn.commit()

    def clear_message_feedback(self, session_id: str, entry_uuid: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM message_feedback WHERE session_id = ? AND entry_uuid = ?",
                (session_id, entry_uuid),
            )
            self._conn.commit()

    def get_message_feedback(self, session_id: str, entry_uuid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT rating, tags, comment, updated_at, work_dir
                FROM message_feedback WHERE session_id = ? AND entry_uuid = ?
                """,
                (session_id, entry_uuid),
            ).fetchone()
        if row is None:
            return None
        return {
            "rating": row[0],
            "tags": json.loads(row[1]),
            "comment": row[2],
            "updated_at": row[3],
            "work_dir": row[4],
        }

    def close(self) -> None:
        # Wait for the daemon backfill before closing the connection: it uses
        # its own connection to walk projects_dir and can outlive temp dirs.
        self.wait_backfill()
        with self._lock:
            self._conn.close()
        with self._instances_lock:
            for key, inst in list(self._instances.items()):
                if inst is self:
                    del self._instances[key]

    # ------------------------------------------------------------------
    # User turns
    # ------------------------------------------------------------------

    @staticmethod
    def _insert_turn(conn: sqlite3.Connection, uuid: str, session_id: str, work_dir: str, ts: float,
                     content: str) -> None:
        content = clip_both_ends(content, TURN_MAX_CHARS)
        cur = conn.execute(
            "INSERT OR IGNORE INTO turns (uuid, session_id, work_dir, ts, content) VALUES (?, ?, ?, ?, ?)",
            (uuid, session_id, work_dir, ts, content),
        )
        if cur.rowcount:
            conn.execute("INSERT INTO turns_fts (rowid, terms) VALUES (?, ?)", (cur.lastrowid, index_terms(content)))

    def index_user_turn(self, entry: Dict[str, Any]) -> None:
        """Index one session-log ``user`` row (no-op for automated / chrome rows)."""
        text = human_user_text(entry)
        if not text:
            return
        with self._lock:
            self._insert_turn(
                self._conn, entry["uuid"], entry["session_id"], entry.get("cwd") or "",
                _iso_to_epoch(entry.get("timestamp")), text,
            )
            self._conn.commit()

    @staticmethod
    def _turn_row(r: Sequence[Any]) -> Dict[str, Any]:
        return {"uuid": r[0], "session_id": r[1], "work_dir": r[2], "ts": r[3], "content": r[4]}

    def recent_sessions_questions(
        self,
        work_dir: str,
        exclude_session: Optional[str],
        sessions: int,
        per_session: int,
    ) -> List[Dict[str, Any]]:
        """Last ``per_session`` asks of the newest ``sessions`` other sessions in ``work_dir``.

        Grouped by session, newest session first; asks oldest-first inside a
        session so the group reads in order.
        """
        with self._lock:
            sids = [r[0] for r in self._conn.execute(
                "SELECT session_id, MAX(ts) AS last FROM turns WHERE work_dir = ? AND session_id != ? "
                "GROUP BY session_id ORDER BY last DESC LIMIT ?",
                (work_dir, exclude_session or "", sessions),
            )]
            out: List[Dict[str, Any]] = []
            for sid in sids:
                rows = self._conn.execute(
                    "SELECT uuid, session_id, work_dir, ts, content FROM turns WHERE session_id = ? "
                    "ORDER BY ts DESC LIMIT ?",
                    (sid, per_session),
                ).fetchall()
                out.extend(self._turn_row(r) for r in reversed(rows))
        return out

    def search_turns(
        self,
        query: str,
        *,
        work_dir: Optional[str] = None,
        exclude_session: Optional[str] = None,
        limit: int = 8,
    ) -> List[Dict[str, Any]]:
        """User turns ranked by ``score_content`` (same scoring as ``search_session``)."""
        q = (query or "").strip()
        terms = search_terms(q)
        match = fts_query(terms)
        if not match:
            return []
        sql = (
            "SELECT t.uuid, t.session_id, t.work_dir, t.ts, t.content FROM turns_fts f "
            "JOIN turns t ON t.id = f.rowid WHERE turns_fts MATCH ?"
        )
        params: List[Any] = [match]
        if work_dir:
            sql += " AND t.work_dir = ?"
            params.append(work_dir)
        if exclude_session:
            sql += " AND t.session_id != ?"
            params.append(exclude_session)
        sql += " ORDER BY bm25(turns_fts) LIMIT ?"
        params.append(FTS_CANDIDATES)
        with self._lock:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []
        scored = []
        for r in rows:
            row = self._turn_row(r)
            row["score"] = score_content(row["content"], q, terms)
            if row["score"] > 0:
                scored.append(row)
        scored.sort(key=lambda x: (-x["score"], -x["ts"]))
        return scored[:limit]

    def find_turn(self, uuid_prefix: str) -> List[Dict[str, Any]]:
        if not uuid_prefix:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT uuid, session_id, work_dir, ts, content FROM turns WHERE uuid LIKE ? LIMIT 5",
                (uuid_prefix.replace("%", "") + "%",),
            ).fetchall()
        return [self._turn_row(r) for r in rows]

    def turn_uuid(self, session_id: str, text: str) -> Optional[str]:
        """Newest uuid of ``session_id``'s user turn whose stored text is ``text``."""
        stored = clip_both_ends(text.strip(), TURN_MAX_CHARS)
        with self._lock:
            row = self._conn.execute(
                "SELECT uuid FROM turns WHERE session_id = ? AND content = ? ORDER BY ts DESC LIMIT 1",
                (session_id, stored),
            ).fetchone()
        return row[0] if row else None

    def count_turns(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]

    # ------------------------------------------------------------------
    # Backfill from transcripts
    # ------------------------------------------------------------------

    def backfill(self) -> int:
        """Index user turns of every transcript under ``projects_dir``. Incremental.

        Uses its own connection so it can run on a worker thread while the
        shared connection keeps serving queries. Returns rows inserted.
        """
        if not self.projects_dir.is_dir():
            return 0
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        inserted = 0
        try:
            for project in self.projects_dir.iterdir():
                if not project.is_dir():
                    continue
                default_cwd = read_project_file(project).get("work_dir") or ""
                for path in project.glob("*.jsonl"):
                    inserted += self._backfill_file(conn, path, default_cwd)
        finally:
            conn.close()
        return inserted

    def _backfill_file(self, conn: sqlite3.Connection, path: Path, default_cwd: str) -> int:
        key = str(path)
        row = conn.execute("SELECT offset FROM files WHERE path = ?", (key,)).fetchone()
        offset = row[0] if row else 0
        size = path.stat().st_size
        if size < offset:
            offset = 0  # truncated / rewritten transcript
        if size == offset:
            return 0
        with open(path, "rb") as fh:
            fh.seek(offset)
            chunk = fh.read(size - offset)
        end = chunk.rfind(b"\n")
        if end < 0:
            return 0
        inserted = 0
        for raw in chunk[:end].split(b"\n"):
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith(_USER_LINE_PREFIX):
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = human_user_text(entry)
            if not text or not entry.get("uuid"):
                continue
            before = conn.total_changes
            self._insert_turn(
                conn, entry["uuid"], entry.get("session_id") or path.stem,
                entry.get("cwd") or default_cwd, _iso_to_epoch(entry.get("timestamp")), text,
            )
            inserted += 1 if conn.total_changes > before else 0
        conn.execute(
            "INSERT INTO files (path, offset) VALUES (?, ?) ON CONFLICT(path) DO UPDATE SET offset = excluded.offset",
            (key, offset + end + 1),
        )
        conn.commit()
        return inserted

    def start_backfill(self) -> None:
        """Run :meth:`backfill` once per instance on a daemon thread."""
        with self._lock:
            if self._backfill_thread is not None:
                return
            self._backfill_thread = threading.Thread(
                target=self._backfill_worker, name="agentica-session-index-backfill", daemon=True,
            )
            self._backfill_thread.start()

    def _backfill_worker(self) -> None:
        started = time.time()
        try:
            n = self.backfill()
        except (OSError, sqlite3.Error) as e:
            # Background I/O boundary: a missing / locked file must not kill
            # the process; per-turn dual-write keeps the index growing.
            logger.warning(f"Session index backfill stopped: {e}")
            return
        logger.debug(f"Session index backfill: {n} user turn(s) in {time.time() - started:.1f}s")

    def wait_backfill(self, timeout: Optional[float] = None) -> None:
        thread = self._backfill_thread
        if thread is not None:
            thread.join(timeout)

    # ------------------------------------------------------------------
    # Intents
    # ------------------------------------------------------------------

    @staticmethod
    def _intent_terms(ask: str, outcome: str, next_step: str, artifacts: List[str]) -> str:
        return index_terms(" ".join([ask, outcome, next_step, " ".join(artifacts)]))

    @staticmethod
    def _intent_row(r: Sequence[Any]) -> Dict[str, Any]:
        return {
            "id": r[0], "created": r[1], "updated": r[2], "work_dir": r[3], "session_id": r[4],
            "uuids": json.loads(r[5]), "ask": r[6], "outcome": r[7], "status": r[8],
            "artifacts": json.loads(r[9]), "next_step": r[10],
        }

    _INTENT_COLS = "id, created, updated, work_dir, session_id, uuids, ask, outcome, status, artifacts, next_step"

    def add_intent(
        self,
        *,
        work_dir: str,
        session_id: str,
        ask: str,
        outcome: str = "",
        status: str = "open",
        artifacts: Optional[List[str]] = None,
        next_step: str = "",
        uuids: Optional[List[str]] = None,
        now: Optional[float] = None,
    ) -> int:
        if status not in INTENT_STATUSES:
            raise ValueError(f"status must be one of {INTENT_STATUSES}")
        ts = now if now is not None else time.time()
        arts = list(artifacts or [])
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO intents (created, updated, work_dir, session_id, uuids, ask, outcome, status, "
                "artifacts, next_step) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ts, ts, work_dir, session_id, json.dumps(uuids or []), ask, outcome, status,
                 json.dumps(arts, ensure_ascii=False), next_step),
            )
            intent_id = cur.lastrowid
            self._conn.execute(
                "INSERT INTO intents_fts (rowid, terms) VALUES (?, ?)",
                (intent_id, self._intent_terms(ask, outcome, next_step, arts)),
            )
            self._conn.commit()
        return intent_id

    def get_intent(self, intent_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            r = self._conn.execute(
                f"SELECT {self._INTENT_COLS} FROM intents WHERE id = ?", (intent_id,)
            ).fetchone()
        return self._intent_row(r) if r else None

    def update_intent(
        self,
        intent_id: int,
        *,
        outcome: Optional[str] = None,
        status: Optional[str] = None,
        next_step: Optional[str] = None,
        artifacts: Optional[List[str]] = None,
        add_uuids: Optional[List[str]] = None,
        now: Optional[float] = None,
    ) -> bool:
        current = self.get_intent(intent_id)
        if current is None:
            return False
        if status is not None and status not in INTENT_STATUSES:
            raise ValueError(f"status must be one of {INTENT_STATUSES}")
        merged = {
            "outcome": current["outcome"] if outcome is None else outcome,
            "status": current["status"] if status is None else status,
            "next_step": current["next_step"] if next_step is None else next_step,
            "artifacts": current["artifacts"] if artifacts is None else
            list(dict.fromkeys(current["artifacts"] + list(artifacts))),
            "uuids": list(dict.fromkeys(current["uuids"] + list(add_uuids or []))),
        }
        with self._lock:
            self._conn.execute(
                "UPDATE intents SET updated = ?, outcome = ?, status = ?, next_step = ?, artifacts = ?, uuids = ? "
                "WHERE id = ?",
                (now if now is not None else time.time(), merged["outcome"], merged["status"],
                 merged["next_step"], json.dumps(merged["artifacts"], ensure_ascii=False),
                 json.dumps(merged["uuids"]), intent_id),
            )
            self._conn.execute("DELETE FROM intents_fts WHERE rowid = ?", (intent_id,))
            self._conn.execute(
                "INSERT INTO intents_fts (rowid, terms) VALUES (?, ?)",
                (intent_id, self._intent_terms(current["ask"], merged["outcome"], merged["next_step"],
                                               merged["artifacts"])),
            )
            self._conn.commit()
        return True

    def open_intents(self, work_dir: str, since: float, limit: int) -> List[Dict[str, Any]]:
        """``open`` intents of ``work_dir`` updated after ``since``, newest first."""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {self._INTENT_COLS} FROM intents WHERE work_dir = ? AND status = 'open' "
                "AND updated >= ? ORDER BY updated DESC LIMIT ?",
                (work_dir, since, limit),
            ).fetchall()
        return [self._intent_row(r) for r in rows]

    def recent_intents(self, exclude_session: Optional[str], limit: int) -> List[Dict[str, Any]]:
        """Intents of every project, newest first, except ``exclude_session``'s own."""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {self._INTENT_COLS} FROM intents WHERE session_id != ? ORDER BY updated DESC LIMIT ?",
                (exclude_session or "", limit),
            ).fetchall()
        return [self._intent_row(r) for r in rows]

    def search_intents(
        self,
        query: str,
        *,
        exclude_session: Optional[str] = None,
        limit: int = 8,
    ) -> List[Dict[str, Any]]:
        """Intents across all projects ranked by ``score_content`` over ask/outcome/next step."""
        q = (query or "").strip()
        terms = search_terms(q)
        match = fts_query(terms)
        if not match:
            return []
        sql = (
            f"SELECT {', '.join('i.' + c.strip() for c in self._INTENT_COLS.split(','))} FROM intents_fts f "
            "JOIN intents i ON i.id = f.rowid WHERE intents_fts MATCH ?"
        )
        params: List[Any] = [match]
        if exclude_session:
            sql += " AND i.session_id != ?"
            params.append(exclude_session)
        sql += " ORDER BY bm25(intents_fts) LIMIT ?"
        params.append(FTS_CANDIDATES)
        with self._lock:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []
        scored = []
        for r in rows:
            row = self._intent_row(r)
            blob = " ".join([row["ask"], row["outcome"], row["next_step"], " ".join(row["artifacts"])])
            row["score"] = score_content(blob, q, terms)
            if row["score"] > 0:
                scored.append(row)
        scored.sort(key=lambda x: (-x["score"], -x["updated"]))
        return scored[:limit]

    # ------------------------------------------------------------------
    # Durable buffer for the intent tracker
    # ------------------------------------------------------------------

    def add_pending(self, session_id: str, work_dir: str, user_text: str, assistant_text: str) -> int:
        """Queue one finished turn; returns this session's unclaimed queue length."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO intent_pending (session_id, work_dir, ts, user_text, assistant_text) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, work_dir, time.time(), user_text, assistant_text),
            )
            self._conn.commit()
            return self._conn.execute(
                "SELECT COUNT(*) FROM intent_pending WHERE session_id = ? AND claim IS NULL", (session_id,)
            ).fetchone()[0]

    def stale_pending_sessions(self, work_dir: str, exclude_session: Optional[str]) -> List[str]:
        """Other sessions of ``work_dir`` that left turns unprocessed."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT session_id FROM intent_pending WHERE work_dir = ? AND session_id != ? "
                "AND claim IS NULL",
                (work_dir, exclude_session or ""),
            ).fetchall()
        return [r[0] for r in rows]

    def claim_pending(self, session_id: str, token: str) -> List[Dict[str, Any]]:
        """Atomically take this session's unclaimed turns (oldest first)."""
        with self._lock:
            self._conn.execute(
                "UPDATE intent_pending SET claim = ? WHERE session_id = ? AND claim IS NULL",
                (token, session_id),
            )
            self._conn.commit()
            rows = self._conn.execute(
                "SELECT work_dir, ts, user_text, assistant_text FROM intent_pending WHERE claim = ? ORDER BY id",
                (token,),
            ).fetchall()
        return [{"work_dir": r[0], "ts": r[1], "user": r[2], "assistant": r[3]} for r in rows]

    def finish_claim(self, token: str, succeeded: bool) -> None:
        """Drop processed turns, or release them for a later retry."""
        with self._lock:
            if succeeded:
                self._conn.execute("DELETE FROM intent_pending WHERE claim = ?", (token,))
            else:
                self._conn.execute("UPDATE intent_pending SET claim = NULL WHERE claim = ?", (token,))
            self._conn.commit()

    # ------------------------------------------------------------------
    # Unified FTS5 full-text session search (title / user / assistant / thinking / tool)
    # ------------------------------------------------------------------

    @staticmethod
    def _upsert_search_doc(
        conn: sqlite3.Connection,
        doc_key: str,
        session_id: str,
        work_dir: str,
        turn: int,
        role: str,
        kind: str,
        ts: float,
        content: str,
    ) -> int:
        clipped = clip_both_ends(content.strip(), SEARCH_DOC_MAX_CHARS)
        if not clipped:
            return 0
        existing = conn.execute(
            "SELECT id, content FROM search_docs WHERE doc_key = ?",
            (doc_key,),
        ).fetchone()
        if existing is not None:
            doc_id, old_content = existing
            if old_content == clipped:
                return 0
            conn.execute(
                "UPDATE search_docs SET work_dir = ?, turn = ?, role = ?, kind = ?, ts = ?, content = ? WHERE id = ?",
                (work_dir, turn, role, kind, ts, clipped, doc_id),
            )
            conn.execute("DELETE FROM search_docs_fts WHERE rowid = ?", (doc_id,))
            conn.execute(
                "INSERT INTO search_docs_fts (rowid, terms) VALUES (?, ?)",
                (doc_id, index_terms(clipped)),
            )
            return 1
        cur = conn.execute(
            "INSERT INTO search_docs (doc_key, session_id, work_dir, turn, role, kind, ts, content) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (doc_key, session_id, work_dir, turn, role, kind, ts, clipped),
        )
        conn.execute(
            "INSERT INTO search_docs_fts (rowid, terms) VALUES (?, ?)",
            (cur.lastrowid, index_terms(clipped)),
        )
        return 1

    @staticmethod
    def _delete_search_doc(conn: sqlite3.Connection, doc_key: str) -> int:
        row = conn.execute(
            "SELECT id FROM search_docs WHERE doc_key = ?", (doc_key,),
        ).fetchone()
        if row is None:
            return 0
        doc_id = row[0]
        conn.execute("DELETE FROM search_docs_fts WHERE rowid = ?", (doc_id,))
        conn.execute("DELETE FROM search_docs WHERE id = ?", (doc_id,))
        return 1

    @staticmethod
    def _delete_session_search_docs(conn: sqlite3.Connection, session_id: str) -> None:
        ids = [
            r[0]
            for r in conn.execute(
                "SELECT id FROM search_docs WHERE session_id = ?", (session_id,),
            ).fetchall()
        ]
        if not ids:
            return
        conn.executemany("DELETE FROM search_docs_fts WHERE rowid = ?", [(i,) for i in ids])
        conn.execute("DELETE FROM search_docs WHERE session_id = ?", (session_id,))

    @staticmethod
    def _extract_entry_search_docs(entry: Dict[str, Any], turn: int) -> tuple[int, List[tuple[str, str, str, str]]]:
        """Extract ``(doc_suffix, role, kind, text)`` items from one raw JSONL row."""
        etype = entry.get("type")
        items: List[tuple[str, str, str, str]] = []
        if etype == "user":
            view = classify_user(entry)
            if view.automated:
                return turn, items
            clean = strip_image_markers(view.text).strip()
            if view.starts_turn:
                turn += 1
            if clean:
                items.append(("user", "user", "user", clean))
        elif is_window_replay(entry):
            return turn, items
        elif etype == "assistant":
            text = str(entry.get("content") or "").strip()
            if text:
                items.append(("assistant", "assistant", "assistant", text))
            reasoning = str(entry.get("reasoning_content") or entry.get("thinking") or "").strip()
            if reasoning:
                items.append(("thinking", "assistant", "thinking", reasoning))
            tool_calls = entry.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                parts: List[str] = []
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    name = str(fn.get("name") or "").strip()
                    args = fn.get("arguments")
                    arg_str = (
                        args
                        if isinstance(args, str)
                        else (json.dumps(args, ensure_ascii=False) if args is not None else "")
                    )
                    if name or arg_str:
                        parts.append(f"{name}({arg_str})" if name else arg_str)
                if parts:
                    items.append(("tool_calls", "assistant", "tool", " ".join(parts)))
        elif etype in ("tool", "tool_audit"):
            tname = str(entry.get("tool_name") or "").strip()
            body = str(entry.get("content") or "").strip()
            blob = f"{tname}: {body}" if (tname and body) else (tname or body)
            if blob:
                items.append(("tool", "assistant", "tool", blob))
        return turn, items

    def sync_fulltext(
        self,
        session_files: Sequence[tuple[str, Path, str, str]],
    ) -> int:
        """Incrementally index ``(session_id, jsonl_path, work_dir, title)`` into FTS5.

        Reads only bytes appended after the last recorded offset per file, and
        updates the session's ``title`` document whenever its title changes.
        Disk reads and JSON parsing happen outside ``self._lock`` so cold
        backfills do not stall concurrent index reads or writes.
        """
        if not session_files:
            return 0

        # Snapshot recorded file offsets under a brief lock.
        keys = [str(path) for _, path, _, _ in session_files]
        recorded: Dict[str, tuple[int, int, str]] = {}
        with self._lock:
            for start in range(0, len(keys), 400):
                batch = keys[start:start + 400]
                placeholders = ",".join("?" for _ in batch)
                for p, off, trn, ttl in self._conn.execute(
                    f"SELECT path, offset, turn, title FROM search_files WHERE path IN ({placeholders})",
                    batch,
                ).fetchall():
                    recorded[p] = (int(off), int(trn), str(ttl or ""))

        # Read and parse newly appended JSONL bytes without holding the SQLite lock.
        staged: List[tuple[
            str, str, str, bool, bool, str, int, int,
            List[tuple[str, str, str, int, str, str, float, str]],
        ]] = []
        now = time.time()
        for session_id, path, work_dir, title in session_files:
            if not path.is_file():
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            key = str(path)
            prev = recorded.get(key)
            offset = prev[0] if prev is not None else 0
            turn = prev[1] if prev is not None else 0
            old_title = prev[2] if prev is not None else ""
            clean_title = " ".join((title or "").split())

            truncated = size < offset
            if truncated:
                offset = 0
                turn = 0

            docs: List[tuple[str, str, str, int, str, str, float, str]] = []
            new_offset = offset
            if size > offset:
                try:
                    with open(path, "rb") as fh:
                        fh.seek(offset)
                        chunk = fh.read(size - offset)
                except OSError:
                    continue
                end = chunk.rfind(b"\n")
                if end >= 0:
                    line_pos = offset
                    for raw in chunk[:end].split(b"\n"):
                        raw_len = len(raw) + 1
                        line_offset = line_pos
                        line_pos += raw_len
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(entry, dict):
                            continue
                        turn, items = self._extract_entry_search_docs(entry, turn)
                        if not items:
                            continue
                        row_id = str(entry.get("uuid") or f"off-{line_offset}")
                        ts = _iso_to_epoch(entry.get("timestamp"))
                        eff_cwd = str(entry.get("cwd") or work_dir)
                        eff_turn = max(1, turn)
                        for suffix, role, kind, text in items:
                            docs.append((
                                f"{session_id}:{row_id}:{suffix}",
                                session_id,
                                eff_cwd,
                                eff_turn,
                                role,
                                kind,
                                ts,
                                text,
                            ))
                    new_offset = offset + end + 1

            title_changed = clean_title != old_title
            if prev is None or truncated or new_offset != offset or title_changed:
                staged.append((
                    session_id, key, work_dir, truncated, title_changed,
                    clean_title, new_offset, turn, docs,
                ))

        if not staged:
            return 0

        updated = 0
        with self._lock:
            for (
                session_id, key, work_dir, truncated, title_changed,
                clean_title, new_offset, turn, docs,
            ) in staged:
                if truncated:
                    self._delete_session_search_docs(self._conn, session_id)
                if clean_title and (truncated or title_changed):
                    updated += self._upsert_search_doc(
                        self._conn,
                        f"{session_id}:title",
                        session_id,
                        work_dir,
                        1,
                        "user",
                        "title",
                        now,
                        clean_title,
                    )
                elif not clean_title and title_changed and not truncated:
                    updated += self._delete_search_doc(self._conn, f"{session_id}:title")

                for doc_key, sid, eff_cwd, eff_turn, role, kind, ts, text in docs:
                    updated += self._upsert_search_doc(
                        self._conn, doc_key, sid, eff_cwd, eff_turn, role, kind, ts, text,
                    )

                self._conn.execute(
                    "INSERT INTO search_files (path, offset, turn, title) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(path) DO UPDATE SET offset = excluded.offset, "
                    "turn = excluded.turn, title = excluded.title",
                    (key, new_offset, turn, clean_title),
                )
            self._conn.commit()
        return updated

    @staticmethod
    def _fulltext_snippet(text: str, needle: str, terms: Sequence[str], radius_before: int = 24, radius_after: int = 56) -> str:
        flat = " ".join(text.split())
        low = flat.lower()
        idx = low.find(needle)
        match_len = len(needle)
        if idx < 0:
            for t in terms:
                pos = low.find(t)
                if pos >= 0:
                    idx = pos
                    match_len = len(t)
                    break
        if idx < 0:
            return flat[:80] + ("…" if len(flat) > 80 else "")
        start = max(0, idx - radius_before)
        end = min(len(flat), idx + match_len + radius_after)
        prefix = "…" if start > 0 else ""
        suffix = "…" if end < len(flat) else ""
        return f"{prefix}{flat[start:end]}{suffix}"

    def search_fulltext(
        self,
        query: str,
        *,
        session_ids: Optional[Sequence[str]] = None,
        per_session: int = 8,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Full-text FTS5 search over ``title``/``user``/``assistant``/``thinking``/``tool``."""
        needle = " ".join((query or "").strip().lower().split())
        if not needle:
            return {}
        terms = search_terms(needle)
        match = fts_query(terms)
        if not match:
            return {}
        allowed_list = list(dict.fromkeys(session_ids)) if session_ids is not None else None
        if allowed_list is not None and not allowed_list:
            return {}

        rows: List[tuple[Any, ...]] = []
        with self._lock:
            try:
                if allowed_list is None:
                    rows = self._conn.execute(
                        "SELECT d.session_id, d.turn, d.role, d.kind, d.ts, d.content "
                        "FROM search_docs_fts f JOIN search_docs d ON d.id = f.rowid "
                        "WHERE search_docs_fts MATCH ? ORDER BY bm25(search_docs_fts) LIMIT ?",
                        (match, FULLTEXT_FTS_CANDIDATES),
                    ).fetchall()
                else:
                    for start in range(0, len(allowed_list), 400):
                        batch = allowed_list[start:start + 400]
                        placeholders = ",".join("?" for _ in batch)
                        rows.extend(
                            self._conn.execute(
                                "SELECT d.session_id, d.turn, d.role, d.kind, d.ts, d.content "
                                "FROM search_docs_fts f JOIN search_docs d ON d.id = f.rowid "
                                f"WHERE search_docs_fts MATCH ? AND d.session_id IN ({placeholders}) "
                                "ORDER BY bm25(search_docs_fts) LIMIT ?",
                                (match, *batch, FULLTEXT_FTS_CANDIDATES),
                            ).fetchall()
                        )
            except sqlite3.OperationalError:
                return {}

        per_sess_scored: Dict[str, List[tuple[int, float, int, str, str, str]]] = {}
        terms_list = sorted(terms, key=len, reverse=True)
        for sid, turn, role, kind, ts, content in rows:
            sc = score_content(content, needle, terms)
            if sc <= 0:
                continue
            # Prefer exact normalized phrase match when query has whitespace/punctuation.
            if needle in " ".join(content.lower().split()):
                sc += 10
            per_sess_scored.setdefault(sid, []).append((sc, ts, turn, role, kind, content))

        out: Dict[str, List[Dict[str, Any]]] = {}
        for sid, candidates in per_sess_scored.items():
            candidates.sort(key=lambda x: (-x[0], x[2], -x[1]))
            seen_turn_kind: set[tuple[int, str]] = set()
            hits: List[Dict[str, Any]] = []
            for _sc, _ts, turn, role, kind, content in candidates:
                tk = (turn, kind)
                if tk in seen_turn_kind:
                    continue
                seen_turn_kind.add(tk)
                hits.append({
                    "turn": max(1, int(turn)),
                    "role": role,
                    "kind": kind,
                    "snippet": self._fulltext_snippet(content, needle, terms_list),
                })
                if len(hits) >= per_session:
                    break
            if hits:
                out[sid] = hits
        return out
