# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Deterministic external quality gates for standing goals, with
hardened read-only git worktree snapshot deduplication.

When a user configures ``--gate "<cmd>"`` on ``/goal`` (or passes
``ShellGateVerifier`` / ``gate_commands`` to ``Agent.run_goal``), the harness
runs each command after every turn:
- All commands exit 0 -> goal completes.
- Any command fails -> truncated stdout/stderr is fed into the next turn's
  continuation prompt.
- Before re-running a previously failed command, the harness captures a
  read-only git worktree snapshot (status + HEAD diff + untracked file hashes).
  If the workspace has not changed since the last failure, the gate is NOT
  re-run (avoiding wasted test/build cycles on no-op turns); the retry counter
  still advances and pauses the goal once ``max_retries`` is exceeded.

Git probes run inside the session worktree with explicit CLI overrides so
untrusted repository configs cannot spawn hooks, fsmonitor, textconv drivers,
external diff programs, or promisor lazy fetches, and never touch the index
lock.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from agentica.agent.goals import VerifierContext, VerifierResult
from agentica.git.guard import filter_guard_args
from agentica.utils.async_utils import close_subprocess_transport, terminate_subprocess
from agentica.utils.log import logger

MAX_GATE_OUTPUT_CHARS = 6000
MAX_CHILD_PROCESS_OUTPUT_BYTES = 1024 * 1024
SNAPSHOT_TIMEOUT_SEC = 10.0
DEFAULT_GATE_TIMEOUT_SEC = 300.0
DEFAULT_GATE_MAX_RETRIES = 3

# Pathspecs excluded from worktree snapshots: cache/harness churn that is not
# gate-relevant work.
SNAPSHOT_EXCLUDES: Tuple[str, ...] = (
    ".agentica",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
)

# Command-line git overrides outrank repository/worktree/included configs and
# propagate to git child processes (including submodule probes):
# - core.fsmonitor=false: never invoke repo-configured fsmonitor hooks
# - diff.autoRefreshIndex=false + --no-optional-locks: read-only, never write
#   the index or trigger index-write hooks
SNAPSHOT_GIT_OVERRIDES: Tuple[str, ...] = (
    "-c",
    "core.fsmonitor=false",
    "-c",
    "diff.autoRefreshIndex=false",
    "--no-optional-locks",
)

SNAPSHOT_STATUS_ARGS: Tuple[str, ...] = (
    "status",
    "--porcelain=v1",
    "-z",
    "-uall",
    "--no-renames",
    "--ignore-submodules=none",
)

# Neither textconv drivers nor external diff programs may start;
# --submodule=short reports submodule commit changes without recursing into
# submodule textconv drivers.
SNAPSHOT_DIFF_ARGS: Tuple[str, ...] = (
    "diff",
    "--no-ext-diff",
    "--no-textconv",
    "--submodule=short",
    "--binary",
    "HEAD",
    "--ignore-submodules=none",
)


@dataclass(frozen=True)
class GitWorktreeSnapshot:
    """Fingerprint of a git worktree: porcelain status, HEAD diff, untracked hashes."""

    status: str = ""
    diff: str = ""
    untracked_hash: str = ""


@dataclass
class GateCommandResult:
    """Bounded result of a single gate or probe subprocess."""

    returncode: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None
    timed_out: bool = False
    output_truncated: bool = False


async def _read_stream_capped(
    stream: Optional[asyncio.StreamReader],
    cap: int = MAX_CHILD_PROCESS_OUTPUT_BYTES,
) -> Tuple[str, bool]:
    """Drain an asyncio stream to EOF while keeping at most ``cap`` bytes."""
    if stream is None:
        return "", False
    kept = bytearray()
    truncated = False
    while True:
        chunk = await stream.read(8192)
        if not chunk:
            break
        room = cap - len(kept)
        if len(chunk) > room:
            truncated = True
            if room > 0:
                kept.extend(chunk[:room])
        else:
            kept.extend(chunk)
    return kept.decode("utf-8", errors="replace"), truncated


async def _run_process_capped(
    proc: asyncio.subprocess.Process,
    timeout_sec: float,
) -> GateCommandResult:
    """Await ``proc`` with concurrent capped pipe draining and clean group teardown."""
    stdout_task = asyncio.create_task(_read_stream_capped(proc.stdout))
    stderr_task = asyncio.create_task(_read_stream_capped(proc.stderr))
    timed_out = False
    try:
        try:
            await asyncio.wait_for(proc.wait(), timeout=max(0.05, timeout_sec))
        except asyncio.TimeoutError:
            timed_out = True
            await terminate_subprocess(proc, process_group=True)
        stdout_text, stdout_trunc = await stdout_task
        stderr_text, stderr_trunc = await stderr_task
        return GateCommandResult(
            returncode=None if timed_out else proc.returncode,
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=timed_out,
            output_truncated=stdout_trunc or stderr_trunc,
        )
    except asyncio.CancelledError:
        await terminate_subprocess(proc, process_group=True)
        stdout_task.cancel()
        stderr_task.cancel()
        raise
    finally:
        close_subprocess_transport(proc)


async def run_gate_command(
    command: str,
    cwd: Optional[str],
    timeout_sec: float = DEFAULT_GATE_TIMEOUT_SEC,
) -> GateCommandResult:
    """Execute one shell gate command in its own process group."""
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            start_new_session=os.name != "nt",
        )
    except OSError as exc:
        return GateCommandResult(error=str(exc))
    return await _run_process_capped(proc, timeout_sec)


async def _run_git_probe(
    command_args: Sequence[str],
    pathspec: Sequence[str],
    cwd: str,
    timeout_sec: float = SNAPSHOT_TIMEOUT_SEC,
) -> Optional[str]:
    """Run one hardened read-only git probe. Returns None on any error/truncation."""
    guard = await asyncio.to_thread(filter_guard_args, cwd)
    args = [*SNAPSHOT_GIT_OVERRIDES, *guard, *command_args, *pathspec]
    env = dict(os.environ)
    # Disallow every transport protocol so partial clones cannot trigger lazy
    # fetches via repository-configured uploadpack / remote helpers.
    env["GIT_ALLOW_PROTOCOL"] = ""
    env["GIT_NO_LAZY_FETCH"] = "1"
    try:
        proc = await asyncio.create_subprocess_exec(
            "git",
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
            start_new_session=os.name != "nt",
        )
    except OSError:
        return None

    result = await _run_process_capped(proc, timeout_sec)
    if (
        result.returncode != 0
        or result.error is not None
        or result.timed_out
        or result.output_truncated
    ):
        return None
    return result.stdout


def _untracked_paths_from_status(status: str) -> List[str]:
    paths = [
        entry[3:]
        for entry in status.split("\0")
        if entry.startswith("?? ")
    ]
    paths.sort()
    return paths


def _hash_untracked_path(path: Path) -> str:
    try:
        st = os.lstat(path)
    except OSError:
        return "missing"
    if os.path.islink(path):
        try:
            target = os.readlink(path)
        except OSError as exc:
            target = str(exc)
        return f"symlink:{target}"
    if not path.is_file():
        return f"other:{st.st_size}:{st.st_mtime_ns}"
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return f"file:{digest}"
    except OSError as exc:
        return f"error:{exc}"


def _hash_untracked_files(cwd: str, status: str) -> str:
    root = Path(cwd)
    aggregate = hashlib.sha256()
    for rel in _untracked_paths_from_status(status):
        aggregate.update(rel.encode("utf-8", errors="replace"))
        aggregate.update(b"\x00")
        aggregate.update(_hash_untracked_path(root / rel).encode("utf-8", errors="replace"))
        aggregate.update(b"\x00")
    return aggregate.hexdigest()


async def capture_git_worktree_snapshot(
    cwd: Optional[str],
    *,
    timeout_sec: float = SNAPSHOT_TIMEOUT_SEC,
) -> Optional[GitWorktreeSnapshot]:
    """Capture a read-only snapshot of a git worktree.

    Returns ``None`` if ``cwd`` is not a git worktree or if any probe fails
    (which callers treat as "always re-run the gate").
    """
    if not cwd or not os.path.isdir(cwd):
        return None
    pathspec = ["--", ".", *(f":(exclude){ex}" for ex in SNAPSHOT_EXCLUDES)]
    status = await _run_git_probe(SNAPSHOT_STATUS_ARGS, pathspec, cwd, timeout_sec)
    if status is None:
        return None
    diff = await _run_git_probe(SNAPSHOT_DIFF_ARGS, pathspec, cwd, timeout_sec)
    if diff is None:
        return None
    untracked_hash = await asyncio.to_thread(_hash_untracked_files, cwd, status)
    return GitWorktreeSnapshot(status=status, diff=diff, untracked_hash=untracked_hash)


def _truncate_gate_output(output: str, was_truncated: bool, limit: int) -> str:
    if len(output) <= limit and not was_truncated:
        return output
    head_len = int(limit * 0.4)
    tail_len = limit - head_len
    if len(output) <= limit:
        return f"{output}\n... [truncated]"
    omitted = len(output) - head_len - tail_len
    return f"{output[:head_len]}\n... [{omitted} chars omitted] ...\n{output[-tail_len:]}"


def _format_exit_text(result: GateCommandResult) -> str:
    if result.timed_out:
        return "timed out"
    if result.error is not None:
        return result.error
    if result.returncode is not None:
        return f"exited with code {result.returncode}"
    return "killed by signal"


class ShellGateVerifier:
    """Deterministic shell-command quality gate for ``GoalManager``.

    Implements the ``GoalVerifier`` protocol:
    ``await verifier(ctx: VerifierContext) -> VerifierResult``.

    ``enforces_completion = True`` signals to ``GoalManager`` that this gate
    is authoritative even if the model calls ``update_goal(status="complete")``
    or ``verify_completion`` with a weaker command.
    """

    enforces_completion: bool = True

    def __init__(
        self,
        commands: Sequence[str],
        *,
        work_dir: Optional[str] = None,
        max_retries: int = DEFAULT_GATE_MAX_RETRIES,
        timeout_sec: float = DEFAULT_GATE_TIMEOUT_SEC,
        max_output_chars: int = MAX_GATE_OUTPUT_CHARS,
        snapshot_fn: Optional[Callable[[], Awaitable[Optional[GitWorktreeSnapshot]]]] = None,
        command_runner: Optional[Callable[[str, float], Awaitable[GateCommandResult]]] = None,
    ) -> None:
        cleaned = [c.strip() for c in commands if c and c.strip()]
        if not cleaned:
            raise ValueError("ShellGateVerifier requires at least one non-empty command.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        self.commands: List[str] = cleaned
        self.work_dir: Optional[str] = work_dir
        self.max_retries: int = max_retries
        self.timeout_sec: float = timeout_sec
        self.max_output_chars: int = max_output_chars
        self._snapshot_fn = snapshot_fn
        self._command_runner = command_runner

        self.gate_attempts: Dict[str, int] = {}
        self.last_failure_command: Optional[str] = None
        self.last_failure_snapshot: Optional[GitWorktreeSnapshot] = None

    def reset(self) -> None:
        """Reset failure tracking (called when a paused goal is resumed)."""
        self.gate_attempts.clear()
        self.last_failure_command = None
        self.last_failure_snapshot = None

    async def _capture_snapshot(self) -> Optional[GitWorktreeSnapshot]:
        if self._snapshot_fn is not None:
            return await self._snapshot_fn()
        return await capture_git_worktree_snapshot(self.work_dir)

    async def _run_command(self, command: str) -> GateCommandResult:
        if self._command_runner is not None:
            return await self._command_runner(command, self.timeout_sec)
        return await run_gate_command(command, self.work_dir, self.timeout_sec)

    async def __call__(self, ctx: VerifierContext) -> VerifierResult:
        for command in self.commands:
            current_snapshot = await self._capture_snapshot()
            same_unchanged_failure = (
                self.last_failure_command == command
                and self.last_failure_snapshot is not None
                and current_snapshot is not None
                and current_snapshot == self.last_failure_snapshot
            )
            if same_unchanged_failure:
                attempt = self.gate_attempts.get(command, 0) + 1
                self.gate_attempts[command] = attempt
                exhausted = attempt > self.max_retries
                reason = (
                    f"Gate `{command}` not rerun (attempt {attempt}/{self.max_retries}): "
                    "workspace unchanged since previous failed gate. "
                    "Edit source files, tests, or a blocker artifact before attempting to finish again."
                )
                return VerifierResult(
                    done=False,
                    reason=reason,
                    status="paused" if exhausted else None,
                )

            result = await self._run_command(command)
            if result.returncode == 0 and result.error is None and not result.timed_out:
                self.gate_attempts[command] = 0
                if self.last_failure_command == command:
                    self.last_failure_command = None
                    self.last_failure_snapshot = None
                continue

            attempt = self.gate_attempts.get(command, 0) + 1
            self.gate_attempts[command] = attempt
            self.last_failure_command = command
            self.last_failure_snapshot = await self._capture_snapshot()

            combined = "\n".join(
                part for part in (result.stdout.strip(), result.stderr.strip()) if part
            )
            exit_text = _format_exit_text(result)
            body = _truncate_gate_output(
                combined, result.output_truncated, self.max_output_chars
            )
            reason = (
                f"Gate `{command}` failed ({exit_text}, attempt {attempt}/{self.max_retries})."
            )
            if body:
                reason += f"\n{body}"
            exhausted = attempt > self.max_retries
            logger.debug("ShellGateVerifier failed for %r (%s, attempt %d)", command, exit_text, attempt)
            return VerifierResult(
                done=False,
                reason=reason,
                status="paused" if exhausted else None,
            )

        self.last_failure_command = None
        self.last_failure_snapshot = None
        passed_list = ", ".join(f"`{c}`" for c in self.commands)
        return VerifierResult(done=True, reason=f"all gates passed: {passed_list}")
