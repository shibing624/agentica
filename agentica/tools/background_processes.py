# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Background OS process registry for long-running execute commands.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

from agentica.ticket import current_ticket_id
from agentica.tools.job_watch import (
    AGENTICA_BG_RECORD_ENV,
    AGENTICA_BG_WATCH_SPEC_ENV,
    LOST_CONTACT_EXIT,
    RESULT_UNKNOWN_EXIT,
    STALL_ALERT_EXIT,
    _SPEC_KEYS as _WATCH_SPEC_KEYS,
    _VALID_WATCH_OUTCOMES,
)
from agentica.utils.log import logger

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_SAFE_JS_STAMP_MOD = 4_000_000_000_000_000
# The command reaches the shell through its environment, not its argv. As
# ``bash -c <command>`` the command text is the shell's own cmdline, so a
# ``pkill -f <pattern>`` inside it matches the shell running it and SIGTERMs
# it: whatever follows the pkill never runs and the call reports exit -15.
_INTERNAL_COMMAND_ENV = "AGENTICA_COMMAND"
_RUN_COMMAND_FROM_ENV = f'eval "unset {_INTERNAL_COMMAND_ENV}; ${_INTERNAL_COMMAND_ENV}"'

_ACTIVE_WATCHERS_LOCK = threading.Lock()
_ACTIVE_WATCHERS: set[str] = set()
_BACKGROUND_ID_RE = re.compile(r"^term_[0-9]+$")


def _active_watch_key(record_path: Optional[str | Path]) -> Optional[str]:
    if not record_path:
        return None
    try:
        return os.path.realpath(str(record_path))
    except OSError:
        return str(record_path)


def _projects_root() -> Path:
    home = os.path.expanduser(os.getenv("AGENTICA_HOME", "~/.agentica"))
    projects_dir = os.path.expanduser(os.getenv("AGENTICA_PROJECTS_DIR", os.path.join(home, "projects")))
    return Path(projects_dir)


def _activity_stamp_file(user_id: Optional[str]) -> Path:
    from agentica.compression.tool_result_storage import safe_user_segment

    return _projects_root() / safe_user_segment(user_id) / ".pulse"


def touch_activity_stamp(user_id: Optional[str] = None) -> None:
    """Bump the per-account cross-process activity stamp (1 stat on read)."""
    path = _activity_stamp_file(user_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)
    except OSError:
        pass


def read_activity_stamp_us(user_id: Optional[str] = None) -> int:
    """Microsecond mtime of the per-account activity stamp (JS safe integer)."""
    try:
        ns = _activity_stamp_file(user_id).stat().st_mtime_ns
    except OSError:
        return 0
    return (ns // 1000) % _SAFE_JS_STAMP_MOD


def _pid_exists(pid: int) -> bool:
    """True when OS process ``pid`` still exists (does not require pgid == pid)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            process_query_limited = 0x1000
            still_active = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(process_query_limited, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == still_active
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_job_pid_alive(pid: int) -> bool:
    """True when detached background job ``pid`` is still running."""
    if not _pid_exists(pid):
        return False
    if os.name != "nt":
        try:
            # Every background job is spawned with start_new_session=True
            # (setsid), so its process group id equals its own pid.
            return os.getpgid(pid) == pid
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    return True


def _is_watch_command(command: str) -> bool:
    """True when ``command`` explicitly invokes ``agentica watch`` or ``job_watch``."""
    try:
        tokens = shlex.split(command or "")
    except ValueError:
        return False
    if not tokens:
        return False
    head = Path(tokens[0]).name
    if head == "agentica" and len(tokens) >= 2 and tokens[1] == "watch":
        return True
    for i in range(len(tokens) - 1):
        if tokens[i] == "-m":
            mod = tokens[i + 1]
            if mod == "agentica.tools.job_watch":
                return True
            if mod == "agentica.cli.main" and i + 2 < len(tokens) and tokens[i + 2] == "watch":
                return True
    return False


def _background_root(cwd: Optional[str], user_id: Optional[str]) -> Path:
    """Return the project-scoped directory for background command logs."""
    from agentica.compression.tool_result_storage import safe_user_segment, sanitize_path

    home = os.path.expanduser(os.getenv("AGENTICA_HOME", "~/.agentica"))
    projects_dir = os.path.expanduser(os.getenv("AGENTICA_PROJECTS_DIR", os.path.join(home, "projects")))
    real_cwd = os.path.realpath(os.path.expanduser(cwd or os.getcwd()))
    return Path(projects_dir) / safe_user_segment(user_id) / sanitize_path(real_cwd) / "background"


def read_log_tail(log_path: str, max_lines: int = 5, max_chars: int = 2000) -> str:
    """Return the tail of a background command log, without the ``$ cmd`` header."""
    path = Path(log_path)
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > max_chars * 4:
                f.seek(max(0, size - max_chars * 4))
            data = f.read()
    except OSError:
        return ""

    text = data.decode("utf-8", errors="replace")
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if lines and lines[0].startswith("$ "):
        lines = lines[1:]
    tail = "\n".join(lines[-max_lines:])
    if len(tail) > max_chars:
        tail = tail[-max_chars:]
    return tail


def read_last_log_line(log_path: str, max_chars: int = 200) -> str:
    """Latest non-empty output line (ANSI stripped) for one-line live progress."""
    raw = read_log_tail(log_path, max_lines=3, max_chars=max(max_chars * 3, 600))
    if not raw:
        return ""
    clean = _ANSI_ESCAPE_RE.sub("", raw)
    lines = [" ".join(ln.split()) for ln in clean.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("$ ")]
    if not lines:
        return ""
    last = lines[-1]
    return (last[: max_chars - 1] + "…") if len(last) > max_chars else last


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> bool:
    tmp: Optional[Path] = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except OSError:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def _read_json_record(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("id") else None


@contextlib.contextmanager
def _record_lock(record_path: Path):
    """Cross-process exclusive advisory lock for reconciling/updating one record."""
    lock_path = record_path.with_suffix(".reconcile.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name != "nt":
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        else:
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        yield
    finally:
        try:
            if os.name != "nt":
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _format_elapsed(seconds: float) -> str:
    """Duration, not a clock: ``5m13s``, ``5m3s``, ``3m18s``. No leading zeros."""
    from agentica.utils.timer import format_long_duration

    total = max(0, int(seconds))
    if total >= 86_400:
        return format_long_duration(total)
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        text = f"{hours}h"
        if minutes:
            text += f"{minutes}m"
        if secs:
            text += f"{secs}s"
        return text
    if minutes:
        return f"{minutes}m{secs}s" if secs else f"{minutes}m"
    return f"{secs}s"


@dataclass
class BackgroundProcess:
    """One shell command running outside the agent turn.

    ``kind`` says what started it; ``"command"`` is execute(background=True).
    """

    id: str
    num: int
    process: subprocess.Popen
    command: str
    cwd: Optional[str]
    log_path: str
    started_at: float
    kind: str = "command"
    label: str = ""
    stop_requested: bool = False
    stop_unknown: bool = False
    suspend_on_shutdown: bool = False
    finished_at: Optional[float] = None
    record_path: Optional[str] = None
    watch_spec_path: Optional[str] = None
    sandbox_policy: Optional[Dict[str, Any]] = None
    env: Optional[Dict[str, str]] = None
    watch_outcome: str = ""
    # Dispatch this job belongs to (``agentica.ticket``), stamped at ``start()``
    # because the watcher thread that writes the completion record does not
    # inherit the turn's context. Empty means unmanaged — a job started outside
    # any turn, or before tickets existed.
    ticket_id: str = ""
    # Session that started the job, captured at ``start()`` from the registry's
    # current binding. The registry outlives a single session in the CLI, so
    # without this stamp a job from a previous session leaks into the new
    # session's /ps view. Empty means "unknown/legacy"; such items are shown in
    # every view for backwards compatibility.
    session_id: str = ""
    # Set by the watcher thread once the process is reaped. Callers that need to
    # block until the command is done wait on this instead of racing the watcher
    # for the same waitpid.
    finished: threading.Event = field(default_factory=threading.Event)

    @property
    def pid(self) -> int:
        return int(self.process.pid)

    @property
    def returncode(self) -> Optional[int]:
        return self.process.poll()

    @property
    def running(self) -> bool:
        return self.returncode is None

    @property
    def elapsed(self) -> str:
        return _format_elapsed((self.finished_at or time.time()) - self.started_at)


@dataclass(frozen=True)
class BackgroundProcessCompleted:
    """Completion event emitted exactly once for a detached shell command."""

    id: str
    num: int
    pid: int
    command: str
    cwd: Optional[str]
    log_path: str
    started_at: float
    completed_at: float
    returncode: int
    kind: str = "command"
    label: str = ""
    stop_requested: bool = False
    # The durable record this event is about, when the job had one. Carried on
    # the event so a consumer can look up *that* record instead of guessing the
    # path from whatever session it happens to be attached to now — a session
    # switch would otherwise make the event path and the disk sweep disagree
    # and deliver the same report twice.
    record_path: str = ""
    watch_outcome: str = ""
    supervision_task_id: str = ""
    user_id: str = ""
    session_id: str = ""

    @property
    def elapsed(self) -> str:
        return _format_elapsed(self.completed_at - self.started_at)


class BackgroundProcessRegistry:
    """Thread-safe registry shared by execute(), /ps, /stop and the status bar."""

    def __init__(
        self,
        user_id: Optional[str] = None,
        delivers_results: bool = False,
        *,
        session_id: Optional[str] = None,
        records_dir: Optional[Path] = None,
        on_change: Optional[Callable[[], None]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._counter = 0
        self._items: dict[str, BackgroundProcess] = {}
        self._completed: queue.Queue[BackgroundProcessCompleted] = queue.Queue()
        self._user_id = user_id
        self._session_id: Optional[str] = None
        self._records_dir: Optional[Path] = None
        self._on_change = on_change
        # Whether the owner drains completions back to the agent as a new
        # message (the interactive CLI does, per `deliver_background_results`).
        # Off by default: a registry nobody drains delivers nothing. The execute
        # tool reads it to tell the model where a finished command's result
        # goes, so it must be set before that tool is built.
        self.delivers_results = delivers_results
        if session_id and records_dir is not None:
            self.bind_session(session_id, records_dir)

    def bind_session(self, session_id: str, records_dir: Path | str) -> None:
        """Bind durable per-session job records so Desktop/Web/IM/CLI share state."""
        rdir = Path(records_dir)
        max_existing = 0
        if rdir.is_dir():
            for p in rdir.glob("term_*.json"):
                stem = p.stem
                suffix = stem.removeprefix("term_")
                if suffix.isdigit():
                    max_existing = max(max_existing, int(suffix))
        with self._lock:
            self._session_id = session_id
            self._records_dir = rdir
            if max_existing > self._counter:
                self._counter = max_existing

    @property
    def session_id(self) -> Optional[str]:
        with self._lock:
            return self._session_id

    def set_on_change(self, on_change: Optional[Callable[[], None]]) -> None:
        with self._lock:
            self._on_change = on_change

    def _notify_change(self) -> None:
        with self._lock:
            cb = self._on_change
            uid = self._user_id
            has_records = self._records_dir is not None
        if has_records:
            touch_activity_stamp(uid)
        if cb is not None:
            cb()

    @staticmethod
    def _record_payload(
        item: BackgroundProcess,
        session_id: Optional[str],
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        rc = item.returncode if item.finished.is_set() else None
        payload: Dict[str, Any] = {
            "id": item.id,
            "num": item.num,
            "pid": item.pid,
            "owner_pid": os.getpid(),
            "user_id": user_id or "",
            "session_id": session_id or "",
            # Which dispatch this job belongs to. Empty = unmanaged; readers must
            # treat a missing value as "not tracked", never mint a replacement.
            "ticket_id": item.ticket_id,
            # Delivery is a fact about the *record*, not about this process: the
            # job's report has to be delivered exactly once even when the process
            # that started it is gone by the time it finishes. ``None`` here means
            # "not delivered yet" — see ``deliver_undelivered_jobs``.
            "delivered_at": None,
            "delivery_owner": None,
            "delivery_attempts": 0,
            "kind": item.kind,
            "label": item.label,
            "command": item.command,
            "cwd": item.cwd or "",
            "log_path": item.log_path,
            "started_at": item.started_at,
            "finished_at": item.finished_at,
            "returncode": rc,
            "stop_requested": item.stop_requested,
            "stop_unknown": item.stop_unknown,
        }
        if item.watch_spec_path:
            payload["watch_spec_path"] = item.watch_spec_path
        # Always record ``sandbox_policy`` explicitly (``None`` for known
        # unsandboxed runs) so ``reconcile_watches`` distinguishes explicit
        # unsandboxed records from legacy records whose permissions are unknown.
        payload["sandbox_policy"] = item.sandbox_policy
        if item.watch_outcome:
            payload["watch_outcome"] = item.watch_outcome
        if item.env:
            payload["env"] = item.env
        return payload

    def set_user_id(self, user_id: Optional[str]) -> None:
        """Set the user segment used for future background command logs."""
        with self._lock:
            self._user_id = user_id

    @property
    def user_id(self) -> Optional[str]:
        with self._lock:
            return self._user_id

    @property
    def records_dir(self) -> Optional[Path]:
        """Where this registry's durable job records live, if it has any.

        Public because reading a session's jobs is not the registry's private
        business: the CLI, the gateway and the IM bridge must all ask the *same*
        question (memory ∪ disk) or one of them shows a subset. Callers pass
        this to ``load_session_job_views`` / ``stop_session_job`` instead of
        reaching into ``_records_dir``.
        """
        with self._lock:
            return self._records_dir

    def start(
        self,
        command: str,
        *,
        cwd: Optional[str] = None,
        env: Optional[dict] = None,
        kind: str = "command",
        label: str = "",
        argv: Optional[List[str]] = None,
        sandbox_policy: Optional[Dict[str, Any]] = None,
    ) -> BackgroundProcess:
        """Spawn ``command`` detached from the turn.

        ``env`` is merged over the current environment (it does not replace it),
        so a caller only names what it wants to change.

        ``argv``, when given, is what actually runs (no shell) while ``command``
        stays what the log header and ``/ps`` show — the OS sandbox wrapper is
        an implementation detail of how the command ran, not the command.
        """
        effective_kind = kind
        if effective_kind == "command" and _is_watch_command(command):
            effective_kind = "watch"
        with self._lock:
            if self._records_dir is not None and self._records_dir.is_dir():
                for p in self._records_dir.glob("term_*.json"):
                    suffix = p.stem.removeprefix("term_")
                    if suffix.isdigit():
                        self._counter = max(self._counter, int(suffix))
            self._counter += 1
            num = self._counter
            proc_id = f"term_{num}"
            user_id = self._user_id
            session_id = self._session_id
            record_path = str(self._records_dir / f"{proc_id}.json") if self._records_dir is not None else None

        watch_spec_path = (
            str(Path(tempfile.gettempdir()) / f"agentica-watch-{os.getpid()}-{proc_id}-{uuid4().hex[:8]}.json")
            if record_path is not None
            else None
        )
        extra_env = {
            k: str(v)
            for k, v in (env or {}).items()
            if k not in (_INTERNAL_COMMAND_ENV, AGENTICA_BG_RECORD_ENV, AGENTICA_BG_WATCH_SPEC_ENV)
            and v is not None
        }

        root = _background_root(cwd, user_id)
        root.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        log_path = root / f"{stamp}-{proc_id}.log"
        log_fh = open(log_path, "ab", buffering=0)
        try:
            # One physical line, always: readers strip the header by dropping a
            # leading `$ ` line, and a command that spans lines would otherwise leak into the output.
            header = f"$ {command}".replace("\n", "\\n") + "\n\n"
            header = header.encode("utf-8", errors="replace")
            log_fh.write(header)
            child_env = dict(os.environ)
            child_env.pop("BASH_ENV", None)
            if env:
                child_env.update(env)
            if self._user_id and "AGENTICA_USER_ID" not in child_env:
                child_env["AGENTICA_USER_ID"] = self._user_id
            if watch_spec_path is not None:
                child_env[AGENTICA_BG_WATCH_SPEC_ENV] = watch_spec_path
            shell_exec = None
            if argv is None and os.name != "nt":
                from agentica.tools.os_sandbox import resolve_shell_executable

                shell_exec = resolve_shell_executable()
            process = subprocess.Popen(
                argv if argv is not None else command,
                shell=argv is None,
                executable=shell_exec,
                cwd=cwd,
                env=child_env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=os.name != "nt",
            )
        except Exception:
            log_fh.close()
            log_path.unlink(missing_ok=True)
            raise
        finally:
            if not log_fh.closed:
                log_fh.close()

        item = BackgroundProcess(
            id=proc_id,
            num=num,
            process=process,
            command=command,
            cwd=cwd,
            log_path=str(log_path),
            started_at=time.time(),
            kind=effective_kind,
            label=label,
            record_path=record_path,
            watch_spec_path=watch_spec_path,
            sandbox_policy=sandbox_policy,
            env=extra_env or None,
            # Stamped here, not in the watcher: this call happens inside the
            # turn, so the ambient ticket is readable; the watcher thread that
            # writes the completion record has no context of its own.
            ticket_id=current_ticket_id() or "",
            session_id=session_id or "",
        )
        with self._lock:
            self._items[proc_id] = item
        if record_path is not None:
            _write_json_atomic(Path(record_path), self._record_payload(item, session_id, user_id))
        self._notify_change()
        self._spawn_watcher(item, session_id)
        return item

    def _spawn_watcher(self, item: BackgroundProcess, session_id: Optional[str]) -> None:
        rec_key = _active_watch_key(item.record_path)
        if rec_key is not None:
            with _ACTIVE_WATCHERS_LOCK:
                _ACTIVE_WATCHERS.add(rec_key)
        try:
            threading.Thread(
                target=self._watch_process,
                args=(item, session_id),
                daemon=True,
                name=f"{item.id}_watcher",
            ).start()
        except Exception:
            if rec_key is not None:
                with _ACTIVE_WATCHERS_LOCK:
                    _ACTIVE_WATCHERS.discard(rec_key)
            raise

    def _watch_process(self, item: BackgroundProcess, session_id: Optional[str] = None) -> None:
        rec_key = _active_watch_key(item.record_path)
        try:
            returncode = item.process.wait()
            completed_at = time.time()
            rec_path = Path(item.record_path) if item.record_path else None
            lock_ctx = _record_lock(rec_path) if rec_path is not None else contextlib.nullcontext()
            with lock_ctx:
                prior = _read_json_record(rec_path) or {} if rec_path is not None else {}
                if item.watch_spec_path:
                    if not prior.get("watch_spec_path"):
                        prior["watch_spec_path"] = item.watch_spec_path
                    _sync_watch_spec_from_handoff(prior, None, mutate=False)
                raw_outcome = prior.get("watch_outcome")
                watch_outcome = raw_outcome if isinstance(raw_outcome, str) and raw_outcome in _VALID_WATCH_OUTCOMES else ""
                with self._lock:
                    suspended = item.suspend_on_shutdown
                killed_by_shutdown = (
                    returncode < 0 and -returncode in (signal.SIGTERM, signal.SIGKILL)
                    if os.name != "nt"
                    else (not watch_outcome and returncode != 0)
                )
                if suspended and killed_by_shutdown:
                    # Gateway is shutting down and killed this watch cleanly: leave
                    # ``finished_at`` unset on disk so the next startup re-attaches it.
                    if rec_path is not None and prior.get("id") and not prior.get("stop_requested"):
                        prior["owner_pid"] = 0
                        _write_json_atomic(rec_path, prior)
                    item.finished.set()
                    return
                with self._lock:
                    if prior.get("stop_requested"):
                        item.stop_requested = True
                    item.stop_unknown = False
                    if prior.get("kind") == "watch":
                        item.kind = "watch"
                    item.watch_outcome = watch_outcome
                    item.finished_at = completed_at
                    event = BackgroundProcessCompleted(
                        id=item.id,
                        num=item.num,
                        pid=item.pid,
                        command=item.command,
                        cwd=item.cwd,
                        log_path=item.log_path,
                        started_at=item.started_at,
                        completed_at=completed_at,
                        returncode=int(returncode),
                        kind=item.kind,
                        label=item.label,
                        stop_requested=item.stop_requested,
                        record_path=item.record_path or "",
                        watch_outcome=watch_outcome,
                        supervision_task_id=str(prior.get("supervision_task_id") or ""),
                        user_id=str(prior.get("user_id") or self._user_id or ""),
                        session_id=str(prior.get("session_id") or item.session_id or session_id or ""),
                    )
                    payload = self._record_payload(item, session_id, self._user_id) if rec_path is not None else None
                wrote_settled = True
                if rec_path is not None and payload is not None:
                    payload["returncode"] = int(returncode)
                    payload["finished_at"] = completed_at
                    _preserve_record_fields(payload, prior)
                    wrote_settled = bool(_write_json_atomic(rec_path, payload))
                if item.watch_spec_path and wrote_settled:
                    Path(item.watch_spec_path).unlink(missing_ok=True)
            # Only after the completion record is on disk: ``wait`` marks that
            # record delivered as soon as it sees ``finished``, and a mark written
            # between the read of ``prior`` above and this write would be lost.
            item.finished.set()
            self._completed.put(event)
            self._notify_change()
        finally:
            if rec_key is not None:
                with _ACTIVE_WATCHERS_LOCK:
                    _ACTIVE_WATCHERS.discard(rec_key)

    def wait_completed(self, timeout: Optional[float] = None) -> BackgroundProcessCompleted:
        """Wait for the next completed command emitted by a watcher."""
        return self._completed.get(timeout=timeout)

    def list(self, *, include_finished: bool = False, kind: Optional[str] = None) -> List[BackgroundProcess]:
        with self._lock:
            items = list(self._items.values())
        if kind is not None:
            items = [item for item in items if item.kind == kind]
        if include_finished:
            return items
        return [item for item in items if item.running]

    def running_count(self, *, kind: Optional[str] = None) -> int:
        return len(self.list(include_finished=False, kind=kind))

    def _matches(self, item: BackgroundProcess, target: str) -> bool:
        target = target.strip()
        if not target:
            return False
        return target in {item.id, str(item.num), f"#{item.num}", str(item.pid)}

    def get(self, target: str) -> Optional[BackgroundProcess]:
        """Look up one command by id, number or pid. Finished ones stay findable."""
        with self._lock:
            items = list(self._items.values())
        for item in items:
            if self._matches(item, target):
                return item
        return None

    def stop(self, target: Optional[str] = None) -> List[BackgroundProcess]:
        with self._lock:
            items = list(self._items.values())
        if target and target.lower() not in {"all", "*"}:
            items = [item for item in items if self._matches(item, target)]
        stopped: List[BackgroundProcess] = []
        for item in items:
            if item.record_path:
                rec_path = Path(item.record_path)
                with _record_lock(rec_path):
                    with self._lock:
                        if not item.running:
                            continue
                        item.stop_requested = True
                        payload = self._record_payload(item, self._session_id, self._user_id)
                    prior = _read_json_record(rec_path) or {}
                    _preserve_record_fields(payload, prior)
                    _write_json_atomic(rec_path, payload)
            else:
                with self._lock:
                    if not item.running:
                        continue
                    item.stop_requested = True
            terminated = _terminate_process_tree(item)
            item.finished.wait(timeout=1.0)
            confirmed_dead = item.finished.is_set() or (
                terminated and item.process.poll() is not None and not is_job_pid_alive(item.pid)
            )
            with self._lock:
                item.stop_unknown = not confirmed_dead
            if item.stop_unknown and item.record_path:
                rec_path = Path(item.record_path)
                with _record_lock(rec_path):
                    with self._lock:
                        payload = self._record_payload(item, self._session_id, self._user_id)
                    prior = _read_json_record(rec_path) or {}
                    _preserve_record_fields(payload, prior)
                    _write_json_atomic(rec_path, payload)
            stopped.append(item)
        return stopped

    def stop_on_shutdown(self) -> List[BackgroundProcess]:
        """Terminate local child processes for host shutdown.

        External ``watch`` processes are suspended without marking the job
        stopped or finished, so the next Gateway startup re-attaches them.
        """
        with self._lock:
            items = list(self._items.values())
        stopped: List[BackgroundProcess] = []
        for item in items:
            if item.record_path:
                rec_path = Path(item.record_path)
                with _record_lock(rec_path):
                    prior = _read_json_record(rec_path) or {}
                    if prior:
                        _sync_watch_spec_from_handoff(prior, rec_path, mutate=True)
                    elif item.watch_spec_path:
                        _sync_watch_spec_from_handoff({"watch_spec_path": item.watch_spec_path}, rec_path, mutate=False)
                    with self._lock:
                        if not item.running:
                            continue
                        is_watch = (
                            item.kind == "watch"
                            or _is_watch_record(prior)
                            or (bool(item.watch_spec_path) and Path(item.watch_spec_path).is_file())
                        )
                        if is_watch:
                            item.suspend_on_shutdown = True
                        else:
                            item.stop_requested = True
                        session_id = self._session_id
                        payload = self._record_payload(item, session_id, self._user_id) if not is_watch else None
                    if payload is not None:
                        _preserve_record_fields(payload, prior)
                        _write_json_atomic(rec_path, payload)
            else:
                with self._lock:
                    if not item.running:
                        continue
                    is_watch = item.kind == "watch" or (bool(item.watch_spec_path) and Path(item.watch_spec_path).is_file())
                    if is_watch:
                        item.suspend_on_shutdown = True
                    else:
                        item.stop_requested = True
            _terminate_process_tree(item)
            if is_watch and item.record_path:
                item.finished.wait(timeout=1.0)
                rec_path = Path(item.record_path)
                with _record_lock(rec_path):
                    fresh = _read_json_record(rec_path)
                    if fresh is not None and fresh.get("finished_at") is None and not fresh.get("stop_requested"):
                        if fresh.get("owner_pid") != 0:
                            fresh["owner_pid"] = 0
                            _write_json_atomic(rec_path, fresh)
            stopped.append(item)
        return stopped

    def reconcile_watches(self) -> int:
        """Re-attach live ``agentica watch`` processes for unfinished watch records."""
        with self._lock:
            rdir = self._records_dir
            session_id = self._session_id
        if rdir is None or not rdir.is_dir():
            return 0
        reattached = 0
        settled_any = False
        for path in sorted(rdir.glob("*.json")):
            with _record_lock(path):
                rec = _read_json_record(path)
                if rec is None or rec.get("finished_at") is not None or rec.get("stop_requested"):
                    continue
                spec = _sync_watch_spec_from_handoff(rec, path, mutate=True)
                if rec.get("finished_at") is not None:
                    settled_any = True
                    continue
                if not isinstance(spec, dict) or not spec.get("done"):
                    continue
                # Refuse to auto-reattach legacy records without an explicit
                # ``sandbox_policy`` key: their original sandbox boundaries are
                # unknown, so spawning them unsandboxed would drop restrictions.
                if "sandbox_policy" not in rec:
                    logger.warning(
                        f"Skipping watch reconcile for {path.name}: missing sandbox_policy (legacy record, permissions unknown)"
                    )
                    continue
                sandbox_raw = rec.get("sandbox_policy")
                if sandbox_raw is not None and not isinstance(sandbox_raw, dict):
                    logger.warning(f"Skipping watch reconcile for {path.name}: invalid sandbox_policy")
                    continue
                jid = str(rec.get("id") or path.stem)
                with self._lock:
                    existing = self._items.get(jid)
                    if existing is not None and (existing.running or not existing.finished.is_set()):
                        continue
                rec_key = _active_watch_key(path)
                if rec_key is not None:
                    with _ACTIVE_WATCHERS_LOCK:
                        if rec_key in _ACTIVE_WATCHERS:
                            continue
                pid = int(rec.get("pid") or 0)
                owner_pid = int(rec.get("owner_pid") or 0)
                if owner_pid > 0 and owner_pid != os.getpid() and _pid_exists(owner_pid):
                    # Another live host still owns this job (either its watcher is
                    # still running, or it just exited and is about to write finished_at).
                    continue
                if is_job_pid_alive(pid):
                    if owner_pid > 0 and owner_pid != os.getpid() and not _pid_exists(owner_pid):
                        _kill_detached_pid(pid)
                        rec = _read_json_record(path)
                        if rec is None or rec.get("finished_at") is not None or rec.get("stop_requested"):
                            continue
                    else:
                        continue
                argv = build_watch_argv(spec)
                if not argv:
                    continue
                log_path = str(rec.get("log_path") or "")
                if not log_path:
                    continue
                watch_spec_path = str(
                    rec.get("watch_spec_path")
                    or (Path(tempfile.gettempdir()) / f"agentica-watch-{os.getpid()}-{jid}-{uuid4().hex[:8]}.json")
                )
                Path(watch_spec_path).unlink(missing_ok=True)
                child_env = dict(os.environ)
                child_env.pop("BASH_ENV", None)
                saved_env = rec.get("env")
                if isinstance(saved_env, dict):
                    for k, v in saved_env.items():
                        if isinstance(k, str) and v is not None:
                            child_env[k] = str(v)
                child_env[AGENTICA_BG_WATCH_SPEC_ENV] = watch_spec_path
                spawn_argv = argv
                if isinstance(sandbox_raw, dict):
                    from agentica.tools.os_sandbox import SandboxPolicy, wrap_command

                    policy = SandboxPolicy(
                        writable_roots=tuple(sandbox_raw.get("writable_roots") or ()),
                        read_only_paths=tuple(sandbox_raw.get("read_only_paths") or ()),
                        blocked_components=tuple(sandbox_raw.get("blocked_components") or ()),
                        network_access=bool(sandbox_raw.get("network_access", False)),
                        protected_repo_roots=tuple(sandbox_raw.get("protected_repo_roots") or ()),
                    )
                    cmd_str = shlex.join(argv)
                    child_env[_INTERNAL_COMMAND_ENV] = cmd_str
                    spawn_argv = wrap_command(_RUN_COMMAND_FROM_ENV, policy)

                Path(log_path).parent.mkdir(parents=True, exist_ok=True)
                log_fh = open(log_path, "ab", buffering=0)
                try:
                    log_fh.write(b"\n[watch reattached after host restart]\n")
                    process = subprocess.Popen(
                        spawn_argv,
                        cwd=rec.get("cwd") or None,
                        env=child_env,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        start_new_session=os.name != "nt",
                    )
                except Exception as exc:
                    logger.warning(f"Failed to re-attach watch {jid}: {exc}")
                    continue
                finally:
                    if not log_fh.closed:
                        log_fh.close()

                item = BackgroundProcess(
                    id=jid,
                    num=int(rec.get("num") or 0),
                    process=process,
                    command=str(rec.get("command") or ""),
                    cwd=str(rec.get("cwd") or "") or None,
                    log_path=log_path,
                    started_at=float(rec.get("started_at") or time.time()),
                    kind="watch",
                    label=str(rec.get("label") or ""),
                    record_path=str(path),
                    watch_spec_path=watch_spec_path,
                    sandbox_policy=sandbox_raw if isinstance(sandbox_raw, dict) else None,
                    env=saved_env if isinstance(saved_env, dict) else None,
                    ticket_id=str(rec.get("ticket_id") or ""),
                )
                with self._lock:
                    self._items[jid] = item
                rec["pid"] = item.pid
                rec["owner_pid"] = os.getpid()
                rec["kind"] = "watch"
                rec["watch_spec_path"] = watch_spec_path
                rec.pop("watch_outcome", None)
                _write_json_atomic(path, rec)
                reattached += 1
                self._spawn_watcher(item, session_id)
        if reattached or settled_any:
            self._notify_change()
        return reattached


def build_watch_argv(spec: Dict[str, Any]) -> Optional[List[str]]:
    """Build the argv for ``python -m agentica.tools.job_watch`` from a saved spec."""
    done = str(spec.get("done") or "").strip()
    if not done:
        return None
    argv = [sys.executable, "-m", "agentica.tools.job_watch", "--done", done]
    if spec.get("progress"):
        argv.extend(["--progress", str(spec["progress"])])
    if spec.get("result"):
        argv.extend(["--result", str(spec["result"])])
    if spec.get("interval") is not None:
        argv.extend(["--interval", str(spec["interval"])])
    if spec.get("max_failures") is not None:
        argv.extend(["--max-failures", str(spec["max_failures"])])
    if spec.get("probe_timeout") is not None:
        argv.extend(["--probe-timeout", str(spec["probe_timeout"])])
    if spec.get("stall_seconds"):
        argv.extend(["--stall-seconds", str(spec["stall_seconds"])])
    if spec.get("structured"):
        argv.append("--structured")
    return argv


def _is_watch_record(rec: Dict[str, Any]) -> bool:
    if rec.get("kind") == "watch" or isinstance(rec.get("watch_spec"), dict):
        return True
    handoff = str(rec.get("watch_spec_path") or "")
    return bool(handoff and Path(handoff).is_file())


def _sync_watch_spec_from_handoff(
    rec: Dict[str, Any],
    record_path: Optional[Path] = None,
    *,
    mutate: bool = True,
) -> Optional[Dict[str, Any]]:
    handoff = str(rec.get("watch_spec_path") or "")
    loaded = _read_json_record_dict(Path(handoff)) if handoff else None
    changed = False
    if loaded:
        if loaded.get('telemetry') and loaded['telemetry'] != rec.get('telemetry'):
            rec['telemetry'] = loaded['telemetry']
            changed = True
        outcome = loaded.get("watch_outcome")
        if isinstance(outcome, str) and outcome in _VALID_WATCH_OUTCOMES and rec.get("watch_outcome") != outcome:
            rec["watch_outcome"] = outcome
            changed = True
        if rec.get("finished_at") is None and loaded.get("finished_at") is not None:
            try:
                rec["finished_at"] = float(loaded["finished_at"])
                changed = True
            except (TypeError, ValueError):
                pass
        if rec.get("returncode") is None and loaded.get("returncode") is not None:
            try:
                rec["returncode"] = int(loaded["returncode"])
                changed = True
            except (TypeError, ValueError):
                pass
    spec = rec.get("watch_spec")
    if isinstance(spec, dict) and spec.get("done"):
        if changed and mutate and record_path is not None:
            if _write_json_atomic(record_path, rec) and rec.get("finished_at") is not None and handoff:
                Path(handoff).unlink(missing_ok=True)
        return spec
    if loaded and loaded.get("done"):
        clean_spec = {k: loaded[k] for k in _WATCH_SPEC_KEYS if k in loaded}
        rec["kind"] = "watch"
        rec["watch_spec"] = clean_spec
        if mutate and record_path is not None:
            if _write_json_atomic(record_path, rec) and rec.get("finished_at") is not None and handoff:
                Path(handoff).unlink(missing_ok=True)
        return clean_spec
    return None


def _preserve_record_fields(payload: Dict[str, Any], prior: Dict[str, Any]) -> None:
    """Preserve delivery markers, watch/sandbox metadata, and user_id across rewrites."""
    for key in (
        "delivered_at", "delivery_owner", "delivery_attempts", "watch_spec", "env", "telemetry", "supervision_task_id",
    ):
        if prior.get(key):
            payload[key] = prior[key]
    if prior.get("sandbox_policy") is not None:
        payload["sandbox_policy"] = prior["sandbox_policy"]
    if prior.get("kind") == "watch":
        payload["kind"] = "watch"
    if prior.get("user_id") and not payload.get("user_id"):
        payload["user_id"] = prior["user_id"]


def _read_json_record_dict(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


_WATCH_OUTCOME_DETAILS: Dict[str, Tuple[str, str, str]] = {
    "lost": (
        "lost",
        "lost contact",
        "The checks lost contact (exit 75). The job's state is unknown and it "
        "may still be running; do not report the job as failed. Fix the checks "
        "and watch it again.",
    ),
    "stalled": (
        "stalled",
        "stalled",
        "The watched job produced no new progress within the stall window "
        "(exit 76). The job itself was not stopped. Check the log or remote "
        "host, and re-run `agentica watch` if it is still healthy.",
    ),
    "unknown": (
        "unknown",
        "result unknown",
        "The watched job ended, but the result check timed out, so its exit "
        "code is unknown. Read the output before deciding whether it succeeded.",
    ),
}


def _watch_outcome(
    kind: str,
    returncode: Optional[int],
    watch_outcome: str = "",
) -> Optional[Tuple[str, str, str]]:
    """Structured status mapping for ``agentica watch`` (never confuses remote exit codes)."""
    if kind != "watch" or returncode is None:
        return None
    if watch_outcome == "finished":
        # ``--done`` succeeded and ``--result`` returned a real exit code (even
        # 75, 76, or 124). Report it as the job's own exit code, not a watch alert.
        return None
    if watch_outcome in _WATCH_OUTCOME_DETAILS:
        return _WATCH_OUTCOME_DETAILS[watch_outcome]
    rc = int(returncode)
    if rc == LOST_CONTACT_EXIT:
        return _WATCH_OUTCOME_DETAILS["lost"]
    if rc == STALL_ALERT_EXIT:
        return _WATCH_OUTCOME_DETAILS["stalled"]
    if rc == RESULT_UNKNOWN_EXIT:
        return _WATCH_OUTCOME_DETAILS["unknown"]
    return None


# Popen reports -N; shells and remote result probes conventionally use 128+N.
# Only interpret these specific shell codes. SIGKILL may also mean OOM.
_TERMINATION_SIGNALS = {2: "SIGINT", 9: "SIGKILL", 15: "SIGTERM"}


def _termination_signal(returncode: int) -> Optional[str]:
    return _TERMINATION_SIGNALS.get(-returncode if returncode < 0 else returncode - 128)


def exit_status(returncode: int) -> str:
    """Separate requested termination signals and force kills from program errors."""
    if returncode == 0:
        return "finished"
    sig = _termination_signal(returncode)
    if sig:
        return "killed" if sig == "SIGKILL" else "stopped"
    return "failed"


def exit_detail(returncode: int) -> str:
    """``exit 1`` for a normal exit, ``SIGTERM`` for death by signal."""
    sig = _termination_signal(returncode)
    if sig:
        return sig if returncode < 0 else f"exit {returncode} ({sig})"
    if returncode < 0:
        try:
            return signal.Signals(-returncode).name
        except ValueError:
            pass
    return f"exit {returncode}"


def _settled_status(kind: str, code: Optional[int], outcome: str, stop_requested: bool) -> str:
    if stop_requested or code is None:
        return "stopped"
    alert = _watch_outcome(kind, code, outcome)
    if alert is not None:
        return alert[0]
    return "completed" if code == 0 else exit_status(code)


#: How much of a finished job's log a report carries.
_REPORT_TAIL_LINES = 20
_BATCH_TAIL_LINES = 15
#: The model-facing notice is tagged so a client can drop it: it is guidance
#: for the model ("no reply is needed"), which reads as noise to a person. The
#: tag is agentica's own convention, like ``<external_content>``.
_AUTOMATIC_REPORT_OPEN = "<automatic_report>"
_AUTOMATIC_REPORT_CLOSE = "</automatic_report>"


def _clean_report_description(label: str, command: str) -> str:
    """Return a single-line human description when it adds information beyond the command."""
    desc = " ".join((label or "").split())
    if not desc or desc == " ".join((command or "").split()):
        return ""
    return desc


def _supervision_report_line(task_id: str, user_id: Optional[str] = None) -> str:
    """Compact supervision context line appended to finished job reports."""
    tid = (task_id or "").strip()
    if not tid:
        return ""
    try:
        from agentica.supervision.store import find_task

        task = find_task(tid, user_id)
        if task is not None:
            total = len(task.monitors)
            active = sum(1 for m in task.monitors if m.id not in task.monitor_status)
            return f"{task.id} ({task.name}) — status={task.status}, active={active}/{total}"
    except Exception:
        pass
    return tid


def background_result_for_agent(event: BackgroundProcessCompleted) -> str:
    """Render a finished background command as a report for the agent."""
    status = exit_status(event.returncode)
    tail = read_log_tail(event.log_path, max_lines=_REPORT_TAIL_LINES, max_chars=4000)
    outcome = _watch_outcome(event.kind, event.returncode, event.watch_outcome)
    watch_note = ""
    header_status = status
    if outcome is not None:
        _, header_status, watch_note = outcome
    desc = _clean_report_description(event.label, event.command)
    lines = [
        f"[Background terminal #{event.num} ({event.id}) {header_status}: "
        f"{exit_detail(event.returncode)} after {event.elapsed}]",
    ]
    if desc:
        lines.append(f"Description: {desc}")
    lines.extend([f"Command: {event.command}", f"Log: {event.log_path}"])
    sv_line = _supervision_report_line(event.supervision_task_id, user_id=event.user_id or None)
    if sv_line:
        lines.append(f"Supervision: {sv_line}")
    if watch_note:
        lines.extend(["", watch_note])
    if tail:
        lines.extend(["", f"Output tail (last {_REPORT_TAIL_LINES} lines):", tail])
    lines.extend(
        [
            "",
            # States what the record is and what the model may do with it, without
            # asking for a reply. The old wording ended in "report the outcome to
            # the user", which read as an instruction to answer: every finished
            # job bought a model turn and the user got a summary of a report they
            # had already been shown. A finished job is information; the model
            # acts on it when it has a reason to, and `wait` collected results
            # arrive as tool output rather than here.
            _AUTOMATIC_REPORT_OPEN,
            "Automatic report: a command you started in the background has finished. "
            "No reply is needed unless the work depends on this. Continue what you "
            "were doing; if nothing was in flight, stop here.",
            _AUTOMATIC_REPORT_CLOSE,
        ]
    )
    return "\n".join(lines)


def render_batch_report(events: Sequence[BackgroundProcessCompleted]) -> str:
    """One agent-facing report for several commands that just finished.

    The sweep can owe reports for a whole batch at once — a fan-out of parallel
    commands, or a session reopened after downtime. Delivering them one at a
    time cost one model turn each, so the user got N summaries of N reports they
    had already been shown. One combined report costs one turn and still names
    every job, so nothing is hidden by the merge.

    Success is one line each; only failures carry their output tail, because a
    failing job's tail is the part someone will act on. The full log paths are
    always present, so the tail is never the only way back to the output.
    """
    if len(events) == 1:
        return background_result_for_agent(events[0])
    lines = [f"[{len(events)} background terminals finished]"]
    statuses = []
    for event in events:
        outcome = _watch_outcome(event.kind, event.returncode, event.watch_outcome)
        status = outcome[1] if outcome is not None else exit_status(event.returncode)
        statuses.append(status)
        lines.append(
            f"- #{event.num} ({event.id}) {status}: "
            f"{exit_detail(event.returncode)} after {event.elapsed} — {event.command}"
        )
        if status != "finished":
            tail = read_log_tail(event.log_path, max_lines=_BATCH_TAIL_LINES, max_chars=2000)
            if tail:
                lines.extend(["", f"  Output tail (#{event.num}, last {_BATCH_TAIL_LINES} lines):", tail])
        lines.append(f"  Log: {event.log_path}")
        desc = _clean_report_description(event.label, event.command)
        if desc:
            lines.append(f"  Description: {desc}")
        sv_line = _supervision_report_line(event.supervision_task_id, user_id=event.user_id or None)
        if sv_line:
            lines.append(f"  Supervision: {sv_line}")
    failures = [s for s in statuses if s != "finished"]
    lines.extend(
        [
            "",
            # Same contract as the single report: names the records, asks for
            # nothing.
            _AUTOMATIC_REPORT_OPEN,
            f"Automatic report: {len(events)} command(s) you started in the background "
            f"have finished ({len(events) - len(failures)} clean, {len(failures)} not). "
            "No reply is needed unless the work depends on these. Continue what you "
            "were doing; if nothing was in flight, stop here.",
            _AUTOMATIC_REPORT_CLOSE,
        ]
    )
    return "\n".join(lines)


def max_report_wakes() -> Optional[int]:
    """How many turns finished-job reports may open in a row on an idle session.

    ``background_report_max_wakes`` in config.yaml's ``settings`` block. Unset
    (the default) means no limit, which is what an agent that keeps starting
    background work needs: each report is a legitimate reason to continue.
    A set value bounds the streak — once it is spent, reports stop waking an
    idle session and wait for the next turn a person starts, exactly as
    ``background_report_mode: quiet`` would, and any person starting a turn
    ends the streak. The bound is what keeps a loop of jobs that finish and
    wake each other from running on its own for as long as the jobs do.

    A value that is not a whole number >= 1 raises here, where the CLI and the
    gateway read it at startup, rather than quietly meaning "no limit".
    """
    from agentica.config.profiles import get_setting

    raw = get_setting("background_report_max_wakes", None)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(
            f"background_report_max_wakes must be a whole number >= 1, got {raw!r}"
        )
    return raw


def report_wake_allowed(wakes_spent: int, max_wakes: Optional[int]) -> bool:
    """Whether a finished-job report may still open a turn on an idle session."""
    return max_wakes is None or wakes_spent < max_wakes


def background_job_view_from_process(item: BackgroundProcess) -> Dict[str, Any]:
    """Client-facing projection of an in-process ``BackgroundProcess``."""
    if item.stop_unknown and not item.finished.is_set():
        status = "stop_unknown"
    elif item.stop_requested and (item.finished.is_set() or not item.running):
        status = "stopped"
    elif not item.finished.is_set():
        status = "running"
    else:
        status = _settled_status(item.kind, item.returncode, item.watch_outcome, item.stop_requested)
    display_label = item.label.strip() if item.label else ""
    if not display_label:
        display_label = item.command
    return {
        "id": item.id,
        "num": item.num,
        "session_id": item.session_id or "",
        "pid": item.pid,
        "kind": item.kind,
        "label": display_label,
        "command": item.command,
        "cwd": item.cwd or "",
        "log_path": item.log_path,
        "status": status,
        "exit_code": item.returncode if item.finished.is_set() else None,
        "progress": read_last_log_line(item.log_path) if status in ("running", "stop_unknown") else "",
        "started_at_ms": int(item.started_at * 1000),
        "finished_at_ms": int(item.finished_at * 1000) if item.finished_at else None,
        "elapsed": item.elapsed,
        "ticket_id": item.ticket_id or "",
    }


def _infer_settled_ts(log_path: str, record_path: Path, started_at: float) -> float:
    for candidate in (Path(log_path) if log_path else None, record_path):
        if candidate is None:
            continue
        try:
            mt = candidate.stat().st_mtime
            if mt >= started_at:
                return mt
        except OSError:
            continue
    return max(started_at, time.time())


def _watch_progress(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Expose only display fields, never the probe commands or the event journal."""
    sample = rec.get("telemetry")
    if not isinstance(sample, dict):
        return {}
    fields = {}
    for key in ("completed", "total", "eta_seconds", "heartbeat"):
        value = sample.get(key)
        if type(value) in (int, float) and 0 <= value <= 2**53 - 1 and math.isfinite(value):
            fields[key] = value
    if sample.get("health") in ("running", "stalled", "unreachable"):
        fields["health"] = sample["health"]
    return {"telemetry": fields} if fields else {}


def _view_from_disk_record(record_path: Path, rec: Dict[str, Any], *, mutate: bool = True) -> Dict[str, Any]:
    # Task views must never mutate or settle watch records on disk (nor unlink
    # child handoff files) without holding ``_record_lock``; read handoff into the
    # local ``rec`` dict only and leave disk settlement to locked reconcile/stop.
    rec = dict(rec)
    _sync_watch_spec_from_handoff(rec, None, mutate=False)
    started_at = float(rec.get("started_at") or 0.0)
    finished_at = rec.get("finished_at")
    pid = int(rec.get("pid") or 0)
    owner_pid = int(rec.get("owner_pid") or 0)
    log_path = str(rec.get("log_path") or "")
    stop_requested = bool(rec.get("stop_requested"))
    returncode = rec.get("returncode")
    is_watch = _is_watch_record(rec)
    watch_outcome = str(rec.get("watch_outcome") or "")

    if finished_at is None:
        if is_job_pid_alive(pid):
            if bool(rec.get("stop_unknown")):
                status = "stop_unknown"
            elif is_watch and owner_pid > 0 and not _pid_exists(owner_pid):
                status = "unwatched"
            else:
                status = "running"
        elif is_watch or not mutate:
            status = "unwatched" if is_watch else "stopped"
        else:
            fresh = _read_json_record(record_path)
            if fresh is not None and fresh.get("finished_at") is not None:
                rec = fresh
                finished_at = float(rec["finished_at"])
                stop_requested = bool(rec.get("stop_requested"))
                returncode = rec.get("returncode")
            else:
                finished_at = _infer_settled_ts(log_path, record_path, started_at)
                rec = dict(rec, finished_at=finished_at, stop_unknown=False)
                _write_json_atomic(record_path, rec)

    if finished_at is not None:
        finished_at = float(finished_at)
        kind_for_status = "watch" if is_watch else str(rec.get("kind") or "command")
        if returncode is not None:
            returncode = int(returncode)
        status = _settled_status(kind_for_status, returncode, watch_outcome, stop_requested)

    kind = str(rec.get("kind") or "command")
    raw_cmd = str(rec.get("command") or "")
    raw_label = str(rec.get("label") or "").strip()
    display_label = raw_label or raw_cmd
    return {
        "id": str(rec.get("id") or record_path.stem),
        "num": int(rec.get("num") or 0),
        "session_id": str(rec.get("session_id") or ""),
        "pid": pid,
        "kind": kind,
        "label": display_label,
        "command": raw_cmd,
        "cwd": str(rec.get("cwd") or ""),
        "log_path": log_path,
        "status": status,
        "exit_code": int(returncode) if (finished_at is not None and returncode is not None) else None,
        "progress": read_last_log_line(log_path) if status in ("running", "unwatched", "stop_unknown") else "",
        "started_at_ms": int(started_at * 1000),
        "finished_at_ms": int(finished_at * 1000) if finished_at is not None else None,
        "elapsed": _format_elapsed((finished_at if finished_at is not None else time.time()) - started_at),
        "ticket_id": str(rec.get("ticket_id") or ""),
        "has_watch_spec": isinstance(rec.get("watch_spec"), dict),
        **({"supervision_task_id": str(rec["supervision_task_id"])} if rec.get("supervision_task_id") else {}),
        **_watch_progress(rec),
    }


def load_session_job_views(
    records_dir: Optional[Path],
    registry: Optional[BackgroundProcessRegistry] = None,
    session_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Merge live in-memory jobs with durable per-session job records on disk.

    ``session_id`` scopes the in-memory registry: the CLI keeps one registry
    for the whole process, so after /resume it still holds jobs started by the
    previous session. Items stamped with a different session are excluded;
    unstamped legacy items stay visible.
    """
    target = (session_id or "").strip()
    if not target and records_dir is not None:
        rdir = Path(records_dir)
        if rdir.name == "background":
            target = rdir.parent.name
    by_id: Dict[str, Dict[str, Any]] = {}
    if registry is not None:
        for item in registry.list(include_finished=True):
            item_sid = item.session_id or ""
            if target and item_sid and item_sid != target:
                continue
            by_id[item.id] = background_job_view_from_process(item)
    if records_dir is not None and records_dir.is_dir():
        for path in sorted(records_dir.glob("*.json")):
            rec = _read_json_record(path)
            if rec is None:
                continue
            jid = str(rec.get("id") or path.stem)
            if jid in by_id:
                if rec.get("session_id") and not by_id[jid].get("session_id"):
                    by_id[jid]["session_id"] = str(rec["session_id"])
                if rec.get("supervision_task_id"):
                    by_id[jid]["supervision_task_id"] = str(rec["supervision_task_id"])
                if rec.get("kind") == "watch" or rec.get("supervision_task_id"):
                    _sync_watch_spec_from_handoff(rec, mutate=False)
                    by_id[jid].update(_watch_progress(rec))
                continue
            by_id[jid] = _view_from_disk_record(path, rec)
    views = list(by_id.values())
    views.sort(key=lambda v: (int(v.get("started_at_ms") or 0), int(v.get("num") or 0)))
    return views


def count_running_session_jobs(
    records_dir: Optional[Path],
    registry: Optional[BackgroundProcessRegistry] = None,
    session_id: Optional[str] = None,
) -> int:
    """Count active background jobs for a session (0-cost when no records exist)."""
    has_dir = records_dir is not None and records_dir.is_dir()
    if registry is None and not has_dir:
        return 0
    return sum(
        1 for v in load_session_job_views(records_dir, registry, session_id=session_id)
        if v["status"] in ("running", "stop_unknown")
    )


def _matches_record_target(rec: Dict[str, Any], target: str) -> bool:
    t = target.strip()
    if not t:
        return False
    num_s = str(rec.get("num") or "")
    pid_s = str(rec.get("pid") or "")
    return t in {str(rec.get("id") or ""), num_s, f"#{num_s}", pid_s}


def _terminate_process_tree(item: BackgroundProcess) -> bool:
    """Send SIGTERM then SIGKILL to the job's process group and verify exit.

    Returns ``True`` only when the process has been confirmed dead; returns
    ``False`` when the process or its group still appears alive after the kill
    grace period so callers can surface ``stop_unknown`` honestly.
    """
    if os.name != "nt":
        try:
            os.killpg(item.pid, signal.SIGTERM)
        except ProcessLookupError:
            return item.process.poll() is not None or not is_job_pid_alive(item.pid)
        try:
            item.process.wait(timeout=2)
            return not is_job_pid_alive(item.pid)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(item.pid, signal.SIGKILL)
            except ProcessLookupError:
                return item.process.poll() is not None or not is_job_pid_alive(item.pid)
            try:
                item.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                return False
            return item.process.poll() is not None and not is_job_pid_alive(item.pid)
    else:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(item.pid)], capture_output=True)
        if item.process.poll() is None:
            item.process.terminate()
            try:
                item.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                item.process.kill()
                try:
                    item.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    return False
        return item.process.poll() is not None


def _kill_detached_pid(pid: int) -> bool:
    """Terminate a detached background job process group and confirm exit.

    Returns ``True`` when the PID is confirmed gone, ``False`` if it remains
    alive past the SIGTERM/SIGKILL deadlines.
    """
    if pid <= 0 or not is_job_pid_alive(pid):
        return True
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        return not is_job_pid_alive(pid)
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return not is_job_pid_alive(pid)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if not is_job_pid_alive(pid):
            return True
        time.sleep(0.05)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return not is_job_pid_alive(pid)
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        if not is_job_pid_alive(pid):
            return True
        time.sleep(0.05)
    return not is_job_pid_alive(pid)


def stop_session_job(
    records_dir: Optional[Path],
    target: str,
    registry: Optional[BackgroundProcessRegistry] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Stop one background job by id / #num / pid across processes."""
    clean = target.strip()
    if not clean or clean.lower() in {"all", "*"}:
        return None
    if registry is not None:
        item = registry.get(clean)
        if item is not None and not (
            session_id and item.session_id and item.session_id != session_id
        ):
            registry.stop(item.id)
            touch_activity_stamp(user_id)
            return background_job_view_from_process(item)
    if records_dir is None or not records_dir.is_dir():
        return None
    for path in sorted(records_dir.glob("*.json")):
        rec = _read_json_record(path)
        if rec is None or not _matches_record_target(rec, clean):
            continue
        live_jid: Optional[str] = None
        with _record_lock(path):
            rec = _read_json_record(path)
            if rec is None or not _matches_record_target(rec, clean):
                continue
            _sync_watch_spec_from_handoff(rec, path, mutate=True)
            jid = str(rec.get("id") or path.stem)
            live_item = registry.get(jid) if registry is not None else None
            if live_item is not None and live_item.running:
                live_jid = jid
            else:
                pid = int(rec.get("pid") or 0)
                if rec.get("finished_at") is None:
                    rec["stop_requested"] = True
                    _write_json_atomic(path, rec)
                    confirmed_dead = _kill_detached_pid(pid)
                    fresh = _read_json_record(path) or rec
                    if fresh.get("finished_at") is None:
                        fresh["stop_requested"] = True
                        if confirmed_dead and not is_job_pid_alive(pid):
                            fresh["stop_unknown"] = False
                            fresh["finished_at"] = time.time()
                        else:
                            fresh["stop_unknown"] = True
                        _write_json_atomic(path, fresh)
                    rec = fresh
                touch_activity_stamp(user_id)
                return _view_from_disk_record(path, rec)
        if live_jid is not None and registry is not None:
            registry.stop(live_jid)
            item = registry.get(live_jid)
            if item is not None:
                touch_activity_stamp(user_id)
                return background_job_view_from_process(item)
    return None


def stop_all_session_jobs(
    records_dir: Optional[Path],
    registry: Optional[BackgroundProcessRegistry] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Stop every running background job belonging to this session."""
    stopped_views: List[Dict[str, Any]] = []
    seen: set[str] = set()
    if registry is not None:
        targets = [
            item for item in registry.list(include_finished=False)
            if not (session_id and item.session_id and item.session_id != session_id)
        ]
        for item in targets:
            stopped_list = registry.stop(item.id)
            if not stopped_list:
                continue
            stopped = stopped_list[0]
            stopped_views.append(background_job_view_from_process(stopped))
            seen.add(stopped.id)
    if records_dir is not None and records_dir.is_dir():
        for path in sorted(records_dir.glob("*.json")):
            live_jid: Optional[str] = None
            with _record_lock(path):
                rec = _read_json_record(path)
                if rec is None:
                    continue
                _sync_watch_spec_from_handoff(rec, path, mutate=True)
                jid = str(rec.get("id") or path.stem)
                if jid in seen or rec.get("finished_at") is not None:
                    continue
                live_item = registry.get(jid) if registry is not None else None
                if live_item is not None and live_item.running:
                    live_jid = jid
                else:
                    pid = int(rec.get("pid") or 0)
                    if not is_job_pid_alive(pid) and not _is_watch_record(rec):
                        continue
                    rec["stop_requested"] = True
                    _write_json_atomic(path, rec)
                    confirmed_dead = _kill_detached_pid(pid)
                    fresh = _read_json_record(path) or rec
                    if fresh.get("finished_at") is None:
                        fresh["stop_requested"] = True
                        if confirmed_dead and not is_job_pid_alive(pid):
                            fresh["stop_unknown"] = False
                            fresh["finished_at"] = time.time()
                        else:
                            fresh["stop_unknown"] = True
                        _write_json_atomic(path, fresh)
                    stopped_views.append(_view_from_disk_record(path, fresh))
                    seen.add(jid)
            if live_jid is not None and registry is not None:
                for stopped_item in registry.stop(live_jid):
                    stopped_views.append(background_job_view_from_process(stopped_item))
                seen.add(live_jid)
    if stopped_views:
        touch_activity_stamp(user_id)
    return stopped_views


# ============================================================================
# Durable delivery
# ============================================================================
#
# A finished background job's report used to be an event in the memory of the
# process that started it (``_completed`` queue -> the owner's poll loop). That
# is fine while the owner is alive and loses the report outright when it is not:
# a job that outlives the CLI that started it simply ends, silently. The record
# on disk always knew the job had finished — nothing ever asked it.
#
# The four ownership rules this section enforces, in the order they bite:
#
# 1. **One writer per fact.** ``delivered_at`` / ``delivery_owner`` are written
#    only by the delivery helpers below; everything else (start, completion,
#    stop, view-synthesis) reads the record and puts the fields back untouched.
#    A fact with two writers is the bug; a fact with one writer and three
#    readers is a cache.
# 2. **"Not yet" is not "no".** ``delivered_at`` is ``None`` until delivery.
#    A surface that renders "no report" from a ``None`` is inventing a terminal
#    value out of a pending one — the same mistake as a session titled "Chat"
#    because its title job hasn't finished.
# 3. **Delivery is idempotent and recorded.** Any process bound to the same
#    ``records_dir`` may adopt an undelivered record, so two of them can race;
#    the ``.claim`` file makes one win, and the marker makes a second delivery
#    visible instead of silent. Exactly-once across a crash inside the delivery
#    window is not achievable with files; at-least-once plus a marker is, and
#    the marker is what lets a reader notice the duplicate.
# 4. **Nothing retries forever.** ``delivery_attempts`` caps a report that
#    raises, so one poisoned record cannot become a 5-second loop in every
#    process that opens the session.
#
# A job the user stopped, or that ended without a return code, has no report to
# deliver. Those records are marked delivered (with no text) rather than left
# permanently "pending" — pending means "someone still owes this", and nobody
# does.

DELIVERY_CLAIM_TTL_SECONDS = 300.0
DELIVERY_MAX_ATTEMPTS = 3
DELIVERY_MAX_AGE_SECONDS = 24 * 60 * 60.0


def delivery_owner(prefix: str = "") -> str:
    """Identify this process in a record's ``delivery_owner`` field."""
    label = f"{prefix}:" if prefix else ""
    return f"{label}pid:{os.getpid()}"


def _claim_path(record_path: Path) -> Path:
    # ``.claim``, not ``.json``: ``load_session_job_views`` globs ``*.json`` and
    # a claim file must never be mistaken for a job record.
    return record_path.with_suffix(".claim")


def _read_claim(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _pid_is_alive(pid: int) -> bool:
    """Plain "does this pid exist", for claim liveness.

    Deliberately NOT ``is_job_pid_alive``: that one also asserts the pid leads
    its own process group, because every *job* is started with
    ``start_new_session=True``. A delivery claimer is an ordinary process (the
    gateway, the CLI), so reusing the job predicate here reports every live
    claim as stale and quietly turns the lock off.
    """
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _claim_is_stale(claim: Dict[str, Any], ttl: float, *, age: float) -> bool:
    """A claim is abandoned when its *owner* is gone, not when it got old.

    Liveness of the owner pid is the primary signal. An age-based TTL alone was
    wrong in the one case that matters: a delivery legitimately waits on a
    terminal that is mid-turn (the attach call's timeout is minutes), so a TTL
    shorter than that turned the claim into a second delivery of the same
    report — the duplicate this module exists to prevent, produced by its own
    expiry. The TTL therefore only bounds a claim whose owner cannot be read at
    all (an empty or half-written file).
    """
    try:
        pid = int(claim.get("pid") or 0)
    except (TypeError, ValueError):
        pid = 0
    if pid > 0:
        return not _pid_is_alive(pid)
    return age > ttl


def claim_job_delivery(
    record_path: Path | str,
    owner: str,
    *,
    ttl: float = DELIVERY_CLAIM_TTL_SECONDS,
) -> bool:
    """Take the exclusive right to deliver one job's report.

    ``O_CREAT | O_EXCL`` on ``<job>.claim`` is the whole lock: it is atomic on
    every filesystem this project supports, needs no daemon, and leaves the
    evidence behind when a process dies mid-delivery (the TTL then lets the next
    process adopt the record instead of losing it).
    """
    path = Path(record_path)
    claim_file = _claim_path(path)
    payload = {"owner": owner, "pid": os.getpid(), "at": time.time()}
    for _ in range(3):
        try:
            fd = os.open(claim_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            existing = _read_claim(claim_file)
            try:
                age = time.time() - claim_file.stat().st_mtime
            except OSError:
                age = 0.0
            if existing is None and age <= ttl:
                # Created but not written yet (the O_CREAT .. os.write window),
                # or written short. Not abandoned — wait for the TTL.
                return False
            if existing is not None and not _claim_is_stale(existing, ttl, age=age):
                return False
            # Steal by rename: ``os.replace`` is atomic, so of N processes that
            # all decided this claim is dead exactly one wins. Unlinking first
            # let two stealers delete each other's fresh claim and both return
            # True, which is a second delivery of the same report.
            stolen = claim_file.with_name(
                f"{claim_file.name}.stale.{os.getpid()}.{uuid4().hex[:6]}"
            )
            try:
                os.replace(claim_file, stolen)
            except OSError:
                continue
            try:
                stolen.unlink()
            except OSError:
                pass
            continue
        except OSError:
            return False
        try:
            os.write(fd, json.dumps(payload).encode("utf-8"))
        finally:
            os.close(fd)
        return True
    return False


def release_job_claim(record_path: Path | str) -> None:
    """Give up a claim without marking the job delivered (a retry will re-claim)."""
    try:
        _claim_path(Path(record_path)).unlink()
    except OSError:
        pass


def mark_job_delivered(record_path: Path | str, owner: str) -> bool:
    """Record that this job's report reached its destination. Idempotent.

    The write is verified by reading it back. ``_write_json_atomic`` swallows
    ``OSError`` by design, and an unverified marker means the very next sweep
    offers the same report again — a duplicate produced by the mechanism that
    exists to prevent duplicates. So when the marker cannot be persisted the
    claim is deliberately kept: the report *was* delivered, and a live owner's
    claim never expires (staleness is pid liveness, not age), which is what
    stops this process from sending it twice. A process that starts after this
    one exits will find the claim stale and deliver once more — at-least-once,
    with ``delivery_owner`` left on the record to show who already sent it.
    """
    path = Path(record_path)
    rec = _read_json_record(path)
    if rec is None:
        return False
    if rec.get("delivered_at"):
        release_job_claim(path)
        return True
    rec["delivered_at"] = time.time()
    rec["delivery_owner"] = owner
    _write_json_atomic(path, rec)
    fresh = _read_json_record(path)
    if not (fresh and fresh.get("delivered_at")):
        logger.warning(
            f"could not record delivery of {path.name}; keeping the claim so this "
            f"process does not deliver it again"
        )
        return False
    release_job_claim(path)
    return True


def note_job_delivery_failure(record_path: Path | str) -> None:
    path = Path(record_path)
    rec = _read_json_record(path)
    if rec is None:
        return
    try:
        attempts = int(rec.get("delivery_attempts") or 0)
    except (TypeError, ValueError):
        attempts = 0
    rec["delivery_attempts"] = attempts + 1
    _write_json_atomic(path, rec)


def completed_from_record(rec: Dict[str, Any]) -> Optional[BackgroundProcessCompleted]:
    """Rebuild the completion event a record describes, or ``None`` if it can't.

    Lets a report be rendered identically by the process that ran the job and by
    one that merely found the record later — one formatter, two callers.
    """
    finished_at = rec.get("finished_at")
    returncode = rec.get("returncode")
    if finished_at is None or returncode is None:
        return None
    try:
        return BackgroundProcessCompleted(
            id=str(rec.get("id") or ""),
            num=int(rec.get("num") or 0),
            pid=int(rec.get("pid") or 0),
            command=str(rec.get("command") or ""),
            cwd=str(rec.get("cwd") or "") or None,
            log_path=str(rec.get("log_path") or ""),
            started_at=float(rec.get("started_at") or 0.0),
            completed_at=float(finished_at),
            returncode=int(returncode),
            kind=str(rec.get("kind") or "command"),
            label=str(rec.get("label") or ""),
            stop_requested=bool(rec.get("stop_requested")),
            watch_outcome=str(rec.get("watch_outcome") or ""),
            supervision_task_id=str(rec.get("supervision_task_id") or ""),
            user_id=str(rec.get("user_id") or ""),
            session_id=str(rec.get("session_id") or ""),
        )
    except (TypeError, ValueError):
        return None


def _orphan_report(rec: Dict[str, Any]) -> str:
    """Report a job that ended while the process that started it was gone.

    Nobody was left to record its exit code. Saying that plainly, with the tail
    of the log, is the report: the alternative is what this module was written
    to stop — a job that ends with nobody told.
    """
    tail = read_log_tail(str(rec.get("log_path") or ""), max_lines=20, max_chars=4000)
    command = str(rec.get("command") or "")
    desc = _clean_report_description(str(rec.get("label") or ""), command)
    lines = [
        f"[Background terminal #{rec.get('num')} ({rec.get('id')}) ended while nobody was watching]",
    ]
    if desc:
        lines.append(f"Description: {desc}")
    lines.extend(
        [
            f"Command: {command}",
            f"Log: {rec.get('log_path') or ''}",
            *([f"Supervision: {_supervision_report_line(str(rec.get('supervision_task_id') or ''), user_id=str(rec.get('user_id') or '') or None)}"] if rec.get("supervision_task_id") else []),
            "",
            "The process that started this job is gone, so its exit code was never "
            "recorded and it is no longer running. Read the output before deciding "
            "whether it succeeded.",
        ]
    )
    if tail:
        lines.extend(["", "Output tail:", tail])
    return "\n".join(lines)


def background_report_from_record(rec: Dict[str, Any]) -> Optional[str]:
    """Render a durable record as the agent-facing report.

    ``None`` means the job genuinely has nothing to say: the user stopped it, or
    it has not settled. A job that settled without an exit code (its owner died
    first) still owes a report, and gets :func:`_orphan_report`.
    """
    if rec.get("stop_requested"):
        return None
    if rec.get("finished_at") is None:
        return None
    event = completed_from_record(rec)
    if event is None:
        return _orphan_report(rec)
    return background_result_for_agent(event)


def record_is_settled(records_dir: Optional[Path], job_id: str) -> bool:
    """True when the durable record for ``job_id`` knows the job finished.

    The completion write is best-effort (``_write_json_atomic`` swallows disk
    errors), so "a record file exists" is not the same as "the record is
    usable": a start-time record whose completion write failed has no
    ``finished_at`` and can never be adopted by the sweep. A caller holding the
    in-memory completion event is the only one that can still deliver it.
    """
    if records_dir is None or not job_id:
        return False
    return record_file_is_settled(records_dir / f"{job_id}.json")


def record_file_is_settled(record_path: Optional[Path | str]) -> bool:
    """Same question as :func:`record_is_settled`, for a known record path.

    A completion event carries the path of *its own* record, which is not
    necessarily under the records dir the consumer is bound to now (the user may
    have switched sessions). Asking about the real file is what keeps the event
    path and the sweep disjoint.
    """
    if not record_path:
        return False
    rec = _read_json_record(Path(record_path))
    return bool(rec and rec.get("finished_at") is not None)


def undelivered_job_records(
    records_dir: Optional[Path],
    *,
    max_age_seconds: float = DELIVERY_MAX_AGE_SECONDS,
) -> List[tuple[Path, Dict[str, Any]]]:
    """Completed records whose report nobody has delivered yet.

    ``max_age_seconds`` is a horizon, not a policy decision: a report from a job
    that finished a week ago is noise, and re-opening a session must not replay
    a backlog of them. Within the horizon an undelivered report is owed.
    """
    if records_dir is None or not records_dir.is_dir():
        return []
    now = time.time()
    pending: List[tuple[Path, Dict[str, Any]]] = []
    for path in sorted(records_dir.glob("*.json")):
        rec = _read_json_record(path)
        if rec is None:
            continue
        # ``delivered_at`` is written by every record this module creates. A
        # record that does not have the key at all was written before delivery
        # state existed: its report was delivered (or lost) by the old in-memory
        # path and there is no way to tell which. Treat it as settled — the same
        # rule as "a missing ticket means unmanaged": a legacy record must not
        # be replayed as newly owed, and must not be given a made-up state.
        if "delivered_at" not in rec or rec.get("delivered_at"):
            continue
        finished_at = rec.get("finished_at")
        if finished_at is None:
            continue
        try:
            settled = float(finished_at)
            attempts = int(rec.get("delivery_attempts") or 0)
        except (TypeError, ValueError):
            continue
        if now - settled > max_age_seconds:
            continue
        if attempts >= DELIVERY_MAX_ATTEMPTS:
            continue
        pending.append((path, rec))
    return pending


def ingest_supervision_record(rec: Dict[str, Any], *, owner: str = "") -> bool:
    """Write one background/watch record's structured events into supervision.

    Returns True when the record only carried non-terminal telemetry and should
    be considered handled without waking an agent turn.
    """
    task_id = str(rec.get("supervision_task_id") or "")
    if not task_id:
        return False
    try:
        from agentica.supervision.store import get_task, ingest_monitor_events, record_event
    except Exception:  # pragma: no cover - reporting must not depend on supervision imports
        return False
    scoped_owner = str(rec.get("user_id") or owner or "")
    task = get_task(task_id, scoped_owner or None)
    if task is None:
        return False
    monitor_id = str(rec.get("id") or "")
    # Do not resurrect ghost events/monitor_status if this monitor was explicitly detached.
    if monitor_id and not any(m.id == monitor_id for m in task.monitors):
        if any(e.kind == "detached" and e.monitor_id == monitor_id for e in task.events):
            return False
    suppress = False
    telemetry = rec.get("telemetry")
    if isinstance(telemetry, dict):
        for event in ingest_monitor_events(task, monitor_id, telemetry):
            record_event(task_id, kind=event.kind, monitor_id=monitor_id, payload=event.payload,
                         event_id=event.id, user_id=scoped_owner or None)
            if event.kind not in {"blocked", "failed", "completed"}:
                suppress = True
    if rec.get("finished_at") is None:
        return suppress
    requested = bool(rec.get("stop_requested"))
    code = int(rec["returncode"]) if rec.get("returncode") is not None else None
    if code is None and not requested:
        return False
    outcome = str(rec.get("watch_outcome") or "")
    kind = "watch" if outcome or _is_watch_record(rec) else rec.get("kind")
    if not kind:
        kind = next((m.kind for m in task.monitors if m.id == monitor_id), "command")
    status = _settled_status(kind, code, outcome, requested)
    event_kind = {"lost": "contact_lost", "unknown": "result_unknown"}.get(status, status)
    # Stopping the observer says nothing about the remote process.
    observer_only = kind == "watch" and outcome != "finished" and status in {"stopped", "killed"}
    payload = {"exit_code": code, "stop_requested": requested, "observer_only": observer_only}
    detail = exit_detail(code) if code is not None else "stop requested"
    # Preserve the existing delivery keys across repeated sweeps and upgrades.
    suffix = "stopped" if requested else f"finished:{code}"
    if status in {"lost", "stalled", "unknown"}:
        suffix = status
    rec_session = str(rec.get("session_id") or "")
    sub_tag = rec_session.rsplit(".subagent.", 1)[1] if ".subagent." in rec_session else ""
    event_id = f"watch:{monitor_id}:{sub_tag}:{suffix}" if sub_tag else f"watch:{monitor_id}:{suffix}"
    record_event(
        task_id, kind=event_kind, monitor_id=monitor_id, payload=payload,
        summary=f"monitor {monitor_id} {detail}", event_id=event_id,
        user_id=scoped_owner or None,
    )
    return False


def ingest_supervision_records(records_dir: Optional[Path], *, owner: str = "") -> None:
    if records_dir is None or not records_dir.is_dir():
        return
    for path in sorted(records_dir.glob("*.json")):
        rec = _read_json_record(path)
        if rec is not None and rec.get("supervision_task_id"):
            try:
                # Running probes write to their handoff until the parent reaps them.
                _sync_watch_spec_from_handoff(rec, mutate=False)
                ingest_supervision_record(rec, owner=owner)
            except Exception as exc:  # noqa: BLE001 - supervision must not kill delivery
                logger.debug(f"supervision ingest failed for {path.name}: {exc}")


def link_supervision_record(
    *, session_id: str, monitor_id: str, task_id: str, user_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Attach a supervision task id to a background/watch record and return its snapshot.

    Searches both the session's own background directory and any subagent child
    directories under the same parent session so subagent-started monitors link
    cleanly as well.
    """
    from agentica.compression.tool_result_storage import safe_user_segment

    if not session_id or not monitor_id or not task_id:
        return None
    if not _BACKGROUND_ID_RE.fullmatch(monitor_id):
        return None
    root = _projects_root()
    if not root.is_dir():
        return None
    user_seg = safe_user_segment(user_id)
    patterns = (
        f"{user_seg}/*/{session_id}/background/{monitor_id}.json",
        f"{user_seg}/*/{session_id}.subagent.*/background/{monitor_id}.json",
    )
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            with _record_lock(path):
                rec = _read_json_record(path)
                if rec is None:
                    continue
                rec["supervision_task_id"] = task_id
                if _write_json_atomic(path, rec):
                    snap = dict(rec)
                    _sync_watch_spec_from_handoff(snap, mutate=False)
                    return snap
    return None


def unlink_supervision_record(
    *, session_id: str, monitor_id: str, task_id: str, user_id: Optional[str] = None,
) -> int:
    """Remove ``supervision_task_id`` from background/watch records matching ``task_id``."""
    from agentica.compression.tool_result_storage import safe_user_segment

    if not session_id or not monitor_id or not task_id:
        return 0
    if not _BACKGROUND_ID_RE.fullmatch(monitor_id):
        return 0
    root = _projects_root()
    if not root.is_dir():
        return 0
    user_seg = safe_user_segment(user_id)
    cleared = 0
    patterns = (
        f"{user_seg}/*/{session_id}/background/{monitor_id}.json",
        f"{user_seg}/*/{session_id}.subagent.*/background/{monitor_id}.json",
    )
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            with _record_lock(path):
                rec = _read_json_record(path)
                if rec is None or rec.get("supervision_task_id") != task_id:
                    continue
                rec.pop("supervision_task_id", None)
                if _write_json_atomic(path, rec):
                    cleared += 1
    return cleared


def tag_supervision_record(
    *, session_id: str, monitor_id: str, task_id: str, user_id: Optional[str] = None,
) -> bool:
    """Attach a supervision task id to an existing background/watch record."""
    return link_supervision_record(
        session_id=session_id, monitor_id=monitor_id, task_id=task_id, user_id=user_id,
    ) is not None


def load_supervision_job_views(
    *, session_id: str, user_id: Optional[str] = None, ingest: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Read-only background job views for a session (including subagent children)."""
    from agentica.compression.tool_result_storage import safe_user_segment

    if not session_id:
        return {}
    root = _projects_root()
    if not root.is_dir():
        return {}
    user_seg = safe_user_segment(user_id)
    views: Dict[str, Dict[str, Any]] = {}
    dirs: List[Path] = []
    for pattern in (
        f"{user_seg}/*/{session_id}/background",
        f"{user_seg}/*/{session_id}.subagent.*/background",
    ):
        dirs.extend(sorted(p for p in root.glob(pattern) if p.is_dir()))
    for bg_dir in dirs:
        if ingest:
            ingest_supervision_records(bg_dir, owner=user_id or "")
        for path in sorted(bg_dir.glob("*.json")):
            rec = _read_json_record(path)
            if rec is None:
                continue
            view = _view_from_disk_record(path, rec, mutate=False)
            jid = str(view.get("id") or path.stem)
            # Prefer parent session record on id collision.
            if jid not in views or bg_dir.parent.name == session_id:
                views[jid] = view
    return views


def deliver_undelivered_jobs(
    records_dir: Optional[Path],
    deliver: Optional[Callable[[Dict[str, Any], str], None]] = None,
    *,
    owner: str = "",
    max_age_seconds: float = DELIVERY_MAX_AGE_SECONDS,
    claim_ttl: float = DELIVERY_CLAIM_TTL_SECONDS,
    max_reports: int = 5,
    deliver_batch: Optional[Callable[[List[Tuple[Dict[str, Any], str]]], None]] = None,
) -> int:
    """Deliver every finished-but-unreported job under ``records_dir`` once.

    Returns how many reports were handed to ``deliver``. Safe to call from any
    process that shares the directory, on bind and on a poll: claiming makes the
    passes disjoint, and the marker makes a second pass a no-op.

    Two delivery shapes, because "tell the user" and "wake the model" want
    different granularity. ``deliver`` runs per record — that is what prints one
    completion line per terminal, which is the whole point of watching several.
    ``deliver_batch`` runs once for everything this pass collected, so several
    jobs settling together cost one agent turn instead of one each; it receives
    the claimed pairs and is only marked delivered if it returns, so a failure
    leaves the whole batch owed rather than half-reported.
    """
    who = owner or delivery_owner()
    collected: List[Tuple[Dict[str, Any], str]] = []
    handed = 0
    for path, rec in undelivered_job_records(records_dir, max_age_seconds=max_age_seconds):
        # A session opened after some downtime can owe several reports at once.
        # One combined agent turn is affordable; N of them are not, so a pass
        # stops at max_reports and the caller's next pass picks up the rest.
        if handed >= max_reports:
            break
        if not claim_job_delivery(path, who, ttl=claim_ttl):
            continue
        try:
            try:
                ingest_supervision_record(rec, owner=owner)
            except Exception as exc:  # noqa: BLE001 - completion delivery must continue
                logger.debug(f"supervision ingest failed for {path.name}: {exc}")
            report = background_report_from_record(rec)
            if report is None:
                # Settled with nothing to say (stopped, or no exit code): mark it
                # so it stops reading as "someone still owes this".
                mark_job_delivered(path, who)
                continue
            if deliver is not None:
                deliver(rec, report)
        except Exception as exc:  # noqa: BLE001 - one poisoned record must not stop the sweep
            logger.debug(f"background report delivery failed for {path.name}: {exc}")
            note_job_delivery_failure(path)
            release_job_claim(path)
            continue
        handed += 1
        if deliver_batch is None:
            mark_job_delivered(path, who)
        else:
            collected.append((rec, report, path))
    if deliver_batch is not None and collected:
        try:
            deliver_batch([(rec, report) for rec, report, _ in collected])
        except Exception as exc:  # noqa: BLE001 - the batch stays owed, not marked
            logger.debug(f"batched background report delivery failed: {exc}")
            for _, _, path in collected:
                note_job_delivery_failure(path)
                release_job_claim(path)
            return 0
        for _, _, path in collected:
            mark_job_delivered(path, who)
    return handed


def scan_orphaned_watch_records(
    root: Optional[Path] = None,
    *,
    user_id: Optional[str] = None,
) -> List[tuple[Path, Dict[str, Any]]]:
    """Find unfinished ``watch`` records across projects whose watcher pid died."""
    from agentica.compression.tool_result_storage import safe_user_segment

    base = root if root is not None else _projects_root()
    if not base.is_dir():
        return []
    pattern = (
        f"{safe_user_segment(user_id)}/*/*/background/*.json"
        if user_id is not None
        else "*/*/*/background/*.json"
    )
    orphans: List[tuple[Path, Dict[str, Any]]] = []
    for path in sorted(base.glob(pattern)):
        rec = _read_json_record(path)
        if rec is None or rec.get("finished_at") is not None or rec.get("stop_requested"):
            continue
        if "sandbox_policy" not in rec:
            continue
        spec = _sync_watch_spec_from_handoff(rec, path, mutate=False)
        if not isinstance(spec, dict) or not spec.get("done"):
            continue
        rec_key = _active_watch_key(path)
        if rec_key is not None:
            with _ACTIVE_WATCHERS_LOCK:
                if rec_key in _ACTIVE_WATCHERS:
                    continue
        pid = int(rec.get("pid") or 0)
        owner_pid = int(rec.get("owner_pid") or 0)
        if owner_pid > 0 and owner_pid != os.getpid() and _pid_exists(owner_pid):
            continue
        if is_job_pid_alive(pid) and not (owner_pid > 0 and owner_pid != os.getpid() and not _pid_exists(owner_pid)):
            continue
        orphans.append((path, rec))
    return orphans


def list_all_job_views(
    *,
    root: Optional[Path] = None,
    user_id: Optional[str] = None,
    session_id: str = "",
    running_only: bool = False,
    registry: Optional[BackgroundProcessRegistry] = None,
) -> List[Dict[str, Any]]:
    """Read-only scan of all persisted background jobs under ``projects_root``."""
    from agentica.compression.tool_result_storage import safe_user_segment

    base = root if root is not None else _projects_root()
    if not base.is_dir():
        return []
    user_part = f"{safe_user_segment(user_id)}/" if user_id is not None else "*"
    views: List[Dict[str, Any]] = []
    sid_filter = session_id.strip()
    for path in sorted(base.glob(f"{user_part}*/*/background/*.json")):
        rec = _read_json_record(path)
        if rec is None:
            continue
        rec_sid = str(rec.get("session_id") or path.parent.parent.name)
        if sid_filter and not rec_sid.startswith(sid_filter):
            continue
        view = _view_from_disk_record(path, rec, mutate=False)
        if not view["session_id"]:
            view["session_id"] = rec_sid
        if running_only and view["status"] not in ("running", "unwatched"):
            continue
        views.append(view)
    if registry is not None:
        known = {str(v.get("id") or "") for v in views}
        for item in registry.list(include_finished=True):
            if item.id in known:
                continue
            item_sid = item.session_id or ""
            if sid_filter and not item_sid.startswith(sid_filter):
                continue
            view = background_job_view_from_process(item)
            if running_only and view["status"] not in ("running", "unwatched", "stop_unknown"):
                continue
            views.append(view)
    views.sort(key=lambda v: int(v.get("started_at_ms") or 0), reverse=True)
    return views


def jobs_main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for ``agentica jobs [--json]``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="agentica jobs",
        description="List persisted background jobs and external watches across sessions.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON array for scripts")
    parser.add_argument("--running", action="store_true", help="Show only running or unwatched jobs")
    parser.add_argument("--session", default="", help="Filter by session ID (or prefix)")
    args = parser.parse_args(argv)

    views = list_all_job_views(session_id=args.session, running_only=args.running)
    if args.json:
        sys.stdout.write(json.dumps(views, ensure_ascii=False, indent=2) + "\n")
        return 0
    if not views:
        sys.stdout.write("No background jobs found.\n")
        return 0
    for v in views:
        sid_short = (v.get("session_id") or "")[:8]
        tag = f"[{v['status'].upper()}]"
        watch_tag = " (watch)" if v.get("has_watch_spec") else ""
        prog = f" | {v['progress']}" if v.get("progress") else ""
        sys.stdout.write(
            f"{tag:12} {sid_short} #{v['num']} ({v['id']}){watch_tag} "
            f"{v['elapsed']:>6}  {v['label']}{prog}\n"
        )
        sys.stdout.write(f"             log: {v['log_path']}\n")
    return 0
