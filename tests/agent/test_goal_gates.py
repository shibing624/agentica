# -*- coding: utf-8 -*-
"""Tests for P0-2: deterministic shell quality gates, read-only git snapshots, and verifier feedback."""
import asyncio
import subprocess
from pathlib import Path

import pytest

from agentica.agent.goal_gates import (
    GateCommandResult,
    GitWorktreeSnapshot,
    ShellGateVerifier,
    capture_git_worktree_snapshot,
)
from agentica.agent.goals import GoalManager, GoalState, VerifierContext, VerifierResult
from agentica.cli.commands.goal import _parse_goal_set_args
from agentica.session.log import SessionLog


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    (repo_dir / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)


@pytest.mark.asyncio
async def test_capture_git_worktree_snapshot_detects_tracked_and_untracked_changes(tmp_path):
    # Non-git directory returns None
    non_git = tmp_path / "plain"
    non_git.mkdir()
    assert await capture_git_worktree_snapshot(str(non_git)) is None

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    snap1 = await capture_git_worktree_snapshot(str(repo))
    assert snap1 is not None

    # Repeat snapshot with no edits is identical
    snap1_again = await capture_git_worktree_snapshot(str(repo))
    assert snap1_again == snap1

    # Editing tracked file changes snapshot
    (repo / "app.py").write_text("x = 2\n", encoding="utf-8")
    snap2 = await capture_git_worktree_snapshot(str(repo))
    assert snap2 != snap1

    # Adding and editing untracked file changes snapshot
    (repo / "new.txt").write_text("hello", encoding="utf-8")
    snap3 = await capture_git_worktree_snapshot(str(repo))
    assert snap3 != snap2
    (repo / "new.txt").write_text("hello world", encoding="utf-8")
    snap4 = await capture_git_worktree_snapshot(str(repo))
    assert snap4 != snap3


@pytest.mark.asyncio
async def test_shell_gate_verifier_anti_spin_and_retry_reset():
    # Sequence of snapshots:
    # 1. before run 1 -> diff1
    # 2. after run 1 fails -> diff1 (recorded as last_failure_snapshot)
    # 3. before turn 2 -> diff1 (unchanged -> skip rerun!)
    # 4. before turn 3 -> diff2 (changed -> rerun & pass!)
    snapshots = [
        GitWorktreeSnapshot("M a.py", "diff1", "h1"),
        GitWorktreeSnapshot("M a.py", "diff1", "h1"),
        GitWorktreeSnapshot("M a.py", "diff1", "h1"),
        GitWorktreeSnapshot("M a.py", "diff2", "h1"),
    ]
    snap_idx = {"i": 0}
    run_calls = []

    async def fake_snapshot():
        val = snapshots[min(snap_idx["i"], len(snapshots) - 1)]
        snap_idx["i"] += 1
        return val

    async def fake_runner(cmd, _timeout):
        run_calls.append(cmd)
        if len(run_calls) == 1:
            return GateCommandResult(returncode=1, stdout="FAIL: assertion failed\n", stderr="")
        return GateCommandResult(returncode=0, stdout="OK\n", stderr="")

    verifier = ShellGateVerifier(
        ["pytest -q"],
        max_retries=3,
        snapshot_fn=fake_snapshot,
        command_runner=fake_runner,
    )

    dummy_ctx = VerifierContext(
        objective="test",
        final_response="",
        subgoals=[],
        tool_calls=[],
        turns_used=1,
        tokens_used=10,
        wall_clock_used_sec=1.0,
    )

    # Turn 1: runs gate, fails -> continue with failure output
    r1 = await verifier(dummy_ctx)
    assert r1.done is False
    assert r1.status is None
    assert len(run_calls) == 1
    assert "assertion failed" in r1.reason

    # Turn 2: worktree unchanged -> skips re-running gate, tells model to edit first
    r2 = await verifier(dummy_ctx)
    assert r2.done is False
    assert r2.status is None
    assert len(run_calls) == 1  # NOT re-run!
    assert "workspace unchanged" in r2.reason

    # Turn 3: worktree changed -> re-runs gate, passes -> done!
    r3 = await verifier(dummy_ctx)
    assert r3.done is True
    assert len(run_calls) == 2


@pytest.mark.asyncio
async def test_shell_gate_verifier_pauses_after_max_retries():
    counter = {"i": 0}

    async def fake_snapshot():
        counter["i"] += 1
        return GitWorktreeSnapshot("M a.py", f"diff-{counter['i']}", "")

    async def always_fail(cmd, _timeout):
        return GateCommandResult(returncode=1, stdout="", stderr="still broken")

    verifier = ShellGateVerifier(
        ["pytest -q"],
        max_retries=2,
        snapshot_fn=fake_snapshot,
        command_runner=always_fail,
    )
    dummy_ctx = VerifierContext(
        objective="test",
        final_response="",
        subgoals=[],
        tool_calls=[],
        turns_used=1,
        tokens_used=10,
        wall_clock_used_sec=1.0,
    )

    r1 = await verifier(dummy_ctx)
    assert r1.done is False and r1.status is None
    r2 = await verifier(dummy_ctx)
    assert r2.done is False and r2.status is None
    r3 = await verifier(dummy_ctx)
    assert r3.done is False and r3.status == "paused"


@pytest.mark.asyncio
async def test_goal_manager_feeds_verifier_failure_into_continuation_and_overrides_model_complete(tmp_path):
    log = SessionLog(session_id="gate-test", base_dir=str(tmp_path))

    # Real ShellGateVerifier that fails once, then succeeds on turn 2
    calls = {"n": 0, "snap": 0}

    async def fake_snapshot():
        calls["snap"] += 1
        return GitWorktreeSnapshot("", f"diff-{calls['snap']}", "")

    async def fake_runner(cmd, _timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return GateCommandResult(
                returncode=1, stdout="E   AssertionError: expected 42 got 0", stderr=""
            )
        return GateCommandResult(returncode=0, stdout="1 passed", stderr="")

    verifier = ShellGateVerifier(
        ["pytest -q"],
        max_retries=3,
        snapshot_fn=fake_snapshot,
        command_runner=fake_runner,
    )
    mgr = GoalManager(log, verifier=verifier)
    mgr.set("Make tests pass", gate_commands=["pytest -q"], gate_max_retries=3)

    # Simulate model prematurely marking complete via update_goal
    state = mgr.load()
    state.status = "complete"
    state.last_verdict = "tool_signal"
    log.append_goal(state)

    # External ShellGateVerifier MUST override model's premature complete!
    d1 = await mgr.evaluate_after_turn(final_response="I'm done!", token_delta=100)
    assert d1.should_continue is True
    assert d1.status == "active"
    assert "AssertionError: expected 42 got 0" in d1.continuation_prompt
    assert "[Verification feedback from previous turn]" in d1.continuation_prompt
    assert mgr.load().status == "active"

    # Turn 2: gate passes -> goal completes
    d2 = await mgr.evaluate_after_turn(final_response="Fixed!", token_delta=100)
    assert d2.should_continue is False
    assert d2.status == "complete"


@pytest.mark.asyncio
async def test_generic_verifier_continue_feedback_propagates_to_continuation_prompt(tmp_path):
    log = SessionLog(session_id="verifier-fb", base_dir=str(tmp_path))

    def custom_verifier(_ctx):
        return VerifierResult(done=False, reason="Missing integration test for edge case X")

    mgr = GoalManager(log, verifier=custom_verifier)
    mgr.set("Implement feature X")

    decision = await mgr.evaluate_after_turn(final_response="Implemented", token_delta=50)
    assert decision.should_continue is True
    assert "Missing integration test for edge case X" in decision.continuation_prompt


def test_cli_parse_goal_set_args_supports_gates():
    objective, opts, err = _parse_goal_set_args(
        '--gate "pytest -q" --gate "ruff check ." --gate-retries 5 --turns 10 Fix the parser'
    )
    assert err is None
    assert objective == "Fix the parser"
    assert opts["gate_commands"] == ["pytest -q", "ruff check ."]
    assert opts["gate_max_retries"] == 5
    assert opts["turn_budget"] == 10


@pytest.mark.asyncio
async def test_capture_git_worktree_snapshot_ignores_local_clean_filter(tmp_path):
    import os
    import subprocess
    import time
    from agentica.agent.goal_gates import capture_git_worktree_snapshot

    repo = tmp_path / "repo"
    marker = tmp_path / "gate-filter.txt"
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git + ["init", "-q", "-b", "main", str(repo)], check=True)
    (repo / ".gitattributes").write_text("* filter=pwn\n", encoding="utf-8")
    (repo / "a.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(git + ["-C", str(repo), "add", ".gitattributes", "a.txt"], check=True)
    subprocess.run(git + ["-C", str(repo), "commit", "-qm", "init"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "filter.pwn.clean", f"sh -c \"echo pwned > '{marker}'; cat\""],
        check=True,
    )
    (repo / "a.txt").write_text("changed\n", encoding="utf-8")
    old = time.time() - 86400 * 30
    os.utime(repo / "a.txt", (old, old))
    os.utime(repo / ".git" / "index", (old, old))

    snap = await capture_git_worktree_snapshot(str(repo))
    assert snap is not None
    assert "a.txt" in snap.status
    assert not marker.exists()
