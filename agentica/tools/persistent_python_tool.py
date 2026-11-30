# -*- coding: utf-8 -*-
"""
@description: Persistent Python REPL tool (zero third-party dependencies).

Built into Goal mode by default (``Agent.enable_goal_tool`` / ``run_goal`` /
CLI ``/goal``) and available as an opt-in tool for plain ``Agent`` /
``DeepAgent`` instances.

Uses a dedicated child subprocess running ``agentica.tools._python_repl_worker``
over an NDJSON protocol on a private file descriptor. Because the backing
subprocess uses OS-level pipes (``subprocess.Popen`` + ``select`` in a worker
thread) rather than event-loop-bound asyncio transports:
- Variables, imports, and loaded datasets survive across turns even when the
  host (such as the CLI) runs each turn on a fresh ``asyncio.run()`` loop.
- Timeout, reset, and ``close()`` / ``close_sync()`` cleanly terminate the
  entire process group without leaking closed-loop transport ``__del__`` errors.
- ``clone()`` returns a fresh unstarted tool instance so subagents and cloned
  agents never share mutable REPL state.
"""
import asyncio
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
import uuid
from typing import Optional

from agentica.tools.base import Tool


_DEFAULT_MAX_OUTPUT_CHARS = 20_000
_MIN_TIMEOUT_SECONDS = 1
_MAX_TIMEOUT_SECONDS = 600


def _bound_output(text: str, max_chars: int) -> str:
    """Keep 40% head + 60% tail when output exceeds ``max_chars``."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.4)
    tail = max_chars - head
    omitted = len(text) - head - tail
    return (
        f"{text[:head].rstrip()}\n\n"
        f"... [{omitted} chars omitted] ...\n\n"
        f"{text[-tail:].lstrip()}"
    )


class PersistentPythonTool(Tool):
    """Stateful Python REPL workbench for programmatic data inspection & analysis.

    Attached automatically while a standing goal is active (``GoalMixin``),
    and available opt-in for plain ``Agent(tools=[..., PersistentPythonTool()])``.
    Not mounted on non-goal ``DeepAgent`` sessions by default.
    """

    def __init__(
        self,
        work_dir: Optional[str] = None,
        python_executable: Optional[str] = None,
        default_timeout: int = 60,
        max_output_chars: int = _DEFAULT_MAX_OUTPUT_CHARS,
        *,
        _goal_managed: bool = False,
    ) -> None:
        super().__init__(name="persistent_python_tool")
        self.work_dir: Optional[str] = work_dir
        self.python_executable: str = python_executable or sys.executable
        self.default_timeout: int = max(_MIN_TIMEOUT_SECONDS, int(default_timeout))
        self.max_output_chars: int = max(1000, int(max_output_chars))
        self._goal_managed: bool = _goal_managed

        self._process: Optional[subprocess.Popen] = None
        self._stdout_buf: bytearray = bytearray()
        self._thread_lock = threading.Lock()

        self.register(
            self.run_python,
            is_read_only=False,
            is_destructive=True,
            concurrency_safe=False,
        )
        fn = self.functions["run_python"]
        fn.manages_own_timeout = True
        fn.max_result_size_chars = self.max_output_chars

    def clone(self) -> "PersistentPythonTool":
        """Return a fresh instance with an independent subprocess lifecycle."""
        return PersistentPythonTool(
            work_dir=self.work_dir,
            python_executable=self.python_executable,
            default_timeout=self.default_timeout,
            max_output_chars=self.max_output_chars,
            _goal_managed=self._goal_managed,
        )

    def _ensure_worker_sync(self) -> subprocess.Popen:
        if self._process is not None and self._process.poll() is None:
            return self._process
        if self._process is not None:
            self._teardown_worker_sync()

        cwd = self.work_dir or os.getcwd()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self._stdout_buf.clear()
        self._process = subprocess.Popen(
            [
                self.python_executable,
                "-u",
                "-m",
                "agentica.tools._python_repl_worker",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            start_new_session=True,
        )
        return self._process

    def _teardown_worker_sync(self) -> None:
        proc = self._process
        self._process = None
        self._stdout_buf.clear()
        if proc is None:
            return

        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass

        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass

    def close_sync(self) -> None:
        """Synchronously terminate the backing Python worker subprocess."""
        with self._thread_lock:
            self._teardown_worker_sync()

    async def close(self) -> None:
        """Terminate the backing Python worker subprocess cleanly."""
        if self._process is None:
            return
        await asyncio.to_thread(self.close_sync)

    def _readline_with_timeout_sync(
        self,
        proc: subprocess.Popen,
        timeout: float,
    ) -> Optional[bytes]:
        """Read one newline-delimited frame from ``proc.stdout`` before ``timeout``.

        Returns ``None`` on timeout, ``b""`` on EOF, or the line bytes on success.
        """
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        deadline = time.monotonic() + timeout

        while True:
            nl = self._stdout_buf.find(b"\n")
            if nl != -1:
                line = bytes(self._stdout_buf[: nl + 1])
                del self._stdout_buf[: nl + 1]
                return line

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None

            ready, _, _ = select.select([fd], [], [], min(remaining, 0.25))
            if not ready:
                continue

            chunk = os.read(fd, 65536)
            if not chunk:
                return b""
            self._stdout_buf.extend(chunk)

    def _send_request_sync(self, body: dict, timeout: int) -> Optional[dict]:
        proc = self._ensure_worker_sync()
        assert proc.stdin is not None and proc.stdout is not None

        req_id = uuid.uuid4().hex[:12]
        line = json.dumps({"id": req_id, **body}, ensure_ascii=False) + "\n"

        try:
            proc.stdin.write(line.encode("utf-8"))
            proc.stdin.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self._teardown_worker_sync()
            return {
                "ok": False,
                "stdout": "",
                "stderr": "",
                "result": None,
                "error": "Python REPL worker exited unexpectedly; namespace was cleared.",
            }

        raw_reply = self._readline_with_timeout_sync(proc, float(timeout))
        if raw_reply is None:
            self._teardown_worker_sync()
            return None

        if raw_reply == b"":
            stderr_tail = ""
            if proc.stderr is not None:
                try:
                    raw_err = proc.stderr.read(4096)
                    if raw_err:
                        stderr_tail = raw_err.decode("utf-8", errors="replace").strip()
                except OSError:
                    pass
            self._teardown_worker_sync()
            detail = f" ({stderr_tail})" if stderr_tail else ""
            return {
                "ok": False,
                "stdout": "",
                "stderr": "",
                "result": None,
                "error": f"Python REPL worker terminated unexpectedly{detail}; namespace was cleared.",
            }

        try:
            return json.loads(raw_reply.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            self._teardown_worker_sync()
            return {
                "ok": False,
                "stdout": "",
                "stderr": "",
                "result": None,
                "error": f"Corrupted reply from Python REPL worker ({exc}); worker restarted.",
            }

    def _run_python_sync(self, code: str, eff_timeout: int, reset: bool) -> str:
        with self._thread_lock:
            if reset and not code.strip():
                if self._process is not None and self._process.poll() is None:
                    resp = self._send_request_sync({"op": "reset"}, eff_timeout)
                    if resp is None:
                        return "Error: Python REPL worker timed out during reset and was restarted."
                    if not resp.get("ok"):
                        return f"Error resetting REPL: {resp.get('error', 'unknown error')}"
                return "Python REPL namespace reset."

            if reset and self._process is not None and self._process.poll() is None:
                resp = self._send_request_sync({"op": "reset"}, eff_timeout)
                if resp is None:
                    return "Error: Python REPL worker timed out during reset and was restarted."

            if not code.strip():
                return "(no code executed)"

            resp = self._send_request_sync({"op": "exec", "code": code}, eff_timeout)
            if resp is None:
                return (
                    f"Error: Python execution timed out after {eff_timeout}s. "
                    "The worker process was killed and its namespace was cleared; "
                    "re-initialize needed variables on the next call."
                )

            return self._format_response(resp)

    async def run_python(
        self,
        code: str,
        timeout: Optional[int] = None,
        reset: bool = False,
    ) -> str:
        """Execute Python in a persistent, stateful REPL subprocess.

        Use ``run_python`` ONLY for stateful Python work where variables,
        imports, or loaded data should stay in memory across steps:
        - Parsing, filtering, or aggregating large JSON / CSV / log files in memory
        - Multi-step data exploration, statistics, or numerical verification
        - Iteratively inspecting and transforming intermediate Python objects

        Do NOT use ``run_python`` as a shell wrapper:
        - Use ``execute`` for shell commands (git, pytest, linters, builds,
          package installs, pipelines, and background processes).
        - Use ``read_file`` / ``write_file`` / ``apply_patch`` / ``grep`` / ``glob``
          for reading, searching, and editing files.

        Variables persist across calls until ``reset=True`` or the session ends.
        Supports top-level ``await`` and returns the repr of a trailing expression.

        Args:
            code: Python source code to execute. May be empty when ``reset=True``.
            timeout: Per-call timeout in seconds (default 60, max 600).
            reset: If True, clear the persistent namespace before executing ``code``.

        Returns:
            Formatted stdout, stderr, final expression result, or traceback.
        """
        eff_timeout = self.default_timeout if timeout is None else int(timeout)
        eff_timeout = max(_MIN_TIMEOUT_SECONDS, min(_MAX_TIMEOUT_SECONDS, eff_timeout))
        return await asyncio.to_thread(self._run_python_sync, code, eff_timeout, reset)

    def _format_response(self, resp: dict) -> str:
        parts = []
        stdout = (resp.get("stdout") or "").rstrip("\n")
        stderr = (resp.get("stderr") or "").rstrip("\n")
        result = resp.get("result")
        error = (resp.get("error") or "").rstrip("\n")

        if stdout:
            parts.append(stdout)
        if stderr:
            parts.append(f"[stderr]\n{stderr}")
        if result is not None:
            parts.append(f"[result]\n{result}")
        if not resp.get("ok", True) and error:
            parts.append(f"[error]\n{error}")

        if not parts:
            return "(no output)"

        combined = "\n\n".join(parts)
        return _bound_output(combined, self.max_output_chars)
