# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Tests for agentica/git/state.py — the git position a session publishes.

Real repositories in tmp dirs, real git. The point of this module is that
another session can answer "are you behind main?" and "did you touch that
file?" without asking, so the tests are about what a peer would read.
"""
import subprocess

import pytest

from agentica.git import state as git_state
from agentica.git.state import GitState, collect


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


@pytest.fixture(autouse=True)
def no_cache_between_tests():
    git_state.invalidate()
    yield
    git_state.invalidate()


@pytest.fixture
def repo(clone_git_repo, tmp_path):
    """A repo on `main` with one commit."""
    return clone_git_repo(tmp_path / "repo")


class TestOutsideGit:
    def test_a_plain_directory_reports_nothing(self, tmp_path):
        state = collect(str(tmp_path))
        assert state == GitState()
        assert not state.known
        assert state.summary() == ""

    def test_a_missing_directory_does_not_raise(self, tmp_path):
        assert collect(str(tmp_path / "nope")) == GitState()


class TestBranchAndHead:
    def test_branch_and_short_head_are_reported(self, repo):
        state = collect(str(repo))
        assert state.branch == "main"
        assert len(state.head_sha) >= 7
        assert state.known

    def test_a_clean_checkout_says_clean(self, repo):
        assert collect(str(repo)).dirty_count == 0
        assert "clean" in collect(str(repo)).summary()


class TestDirtyFiles:
    def test_modified_and_untracked_paths_are_both_reported(self, repo):
        (repo / "a.py").write_text("print(2)\n")
        (repo / "b.py").write_text("new\n")

        state = collect(str(repo))

        assert state.dirty_files == ("a.py", "b.py")
        assert state.dirty_count == 2

    def test_the_list_is_capped_but_the_count_is_not(self, repo):
        for i in range(git_state.MAX_DIRTY_FILES + 5):
            (repo / f"f{i:02d}.py").write_text("x\n")

        state = collect(str(repo))

        assert len(state.dirty_files) == git_state.MAX_DIRTY_FILES
        assert state.dirty_count == git_state.MAX_DIRTY_FILES + 5
        assert "+5 more" in state.dirty_line()

    def test_a_rename_reports_the_new_path(self, repo):
        _git(repo, "mv", "a.py", "renamed.py")

        assert collect(str(repo)).dirty_files == ("renamed.py",)


class TestDistanceFromTheBaseBranch:
    def test_a_branch_reports_ahead_and_behind_local_main(self, repo):
        """The base is local `main`: a peer's unpushed commit is exactly the one
        about to collide with yours, and origin/main cannot see it."""
        _git(repo, "checkout", "-q", "-b", "feature")
        (repo / "c.py").write_text("c\n")
        _git(repo, "add", "c.py")
        _git(repo, "commit", "-q", "-m", "on feature")
        _git(repo, "checkout", "-q", "main")
        (repo / "d.py").write_text("d\n")
        _git(repo, "add", "d.py")
        _git(repo, "commit", "-q", "-m", "on main")
        _git(repo, "checkout", "-q", "feature")

        state = collect(str(repo))

        assert (state.base_ref, state.ahead, state.behind) == ("main", 1, 1)
        assert "+1/-1 vs main" in state.summary()

    def test_a_session_on_main_has_no_local_base_to_compare_against(self, repo):
        """Nothing to report rather than comparing main with itself."""
        state = collect(str(repo))
        assert state.base_ref == ""
        assert "vs" not in state.summary()

    def test_master_is_used_when_there_is_no_main(self, clone_git_repo, tmp_path):
        root = clone_git_repo(tmp_path / "old")
        _git(root, "branch", "-m", "main", "master")
        _git(root, "checkout", "-q", "-b", "wt/x")

        assert collect(str(root)).base_ref == "master"


class TestCaching:
    def test_a_second_call_within_the_ttl_does_not_re_read_the_repo(self, repo):
        first = collect(str(repo))
        (repo / "b.py").write_text("new\n")

        assert collect(str(repo)) == first

    def test_invalidate_makes_the_next_call_see_the_change(self, repo):
        collect(str(repo))
        (repo / "b.py").write_text("new\n")

        git_state.invalidate(str(repo))

        assert collect(str(repo)).dirty_files == ("b.py",)

    def test_a_zero_ttl_always_re_reads(self, repo):
        collect(str(repo), ttl=0)
        (repo / "b.py").write_text("new\n")

        assert collect(str(repo), ttl=0).dirty_files == ("b.py",)


class TestPublishedThroughPresence:
    """What another session actually reads in the `/list-agents` listing."""

    def test_a_peer_listing_shows_branch_distance_and_dirty_paths(self, repo, tmp_path, monkeypatch):
        from agentica import live as peers
        from agentica.live import PeerSession, list_live_peers

        monkeypatch.setattr(peers, "AGENTICA_CACHE_DIR", str(tmp_path / "cache"))
        _git(repo, "checkout", "-q", "-b", "wt/feature")
        (repo / "a.py").write_text("changed\n")
        state = collect(str(repo))

        session = PeerSession(cwd=str(repo))
        session.publish(
            git_branch=state.branch,
            head_sha=state.head_sha,
            base_ref=state.base_ref,
            ahead=state.ahead,
            behind=state.behind,
            dirty_files=list(state.dirty_files),
            dirty_count=state.dirty_count,
        )

        described = list_live_peers()[0].describe()
        assert "wt/feature" in described
        assert "1 dirty" in described
        assert "dirty: a.py" in described

    def test_a_record_from_an_older_agentica_still_lists(self, tmp_path, monkeypatch):
        """No dirty fields published: report the branch, and never claim clean.

        "clean" is what another session reads before deciding it is safe to
        rebase; an absent field must not be able to say it.
        """
        from agentica import live as peers
        from agentica.live import PeerInfo

        monkeypatch.setattr(peers, "AGENTICA_CACHE_DIR", str(tmp_path / "cache"))
        info = PeerInfo.from_dict({
            "peer_id": "abc", "name": "old-a1", "pid": 1,
            "cwd": str(tmp_path), "git_branch": "main",
        })

        described = info.describe()
        assert "git: main" in described
        assert "clean" not in described
        assert "dirty:" not in described


class TestBackgroundGitDoesNotLockTheIndex:
    """A killed ``git status`` used to leave ``.git/index.lock`` behind.

    The peer loop polls this every few seconds. ``status`` refreshes the
    index under an optional lock; the old 3s timeout SIGKILLed git on a
    slow filesystem before it could delete the lock, and the next human
    ``git pull`` reported ``File exists``.
    """

    def test_every_call_skips_optional_locks_and_waits_ten_seconds(self, tmp_path, monkeypatch):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs.get("timeout")))
            completed = subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if "status" in cmd:
                completed.stdout = "## main\n"
            elif "--short" in cmd:
                completed.stdout = "abc1234\n"
            elif "git-common-dir" in cmd:
                completed.stdout = str(tmp_path / ".git") + "\n"
            elif "--verify" in cmd:
                completed.stdout = "main\n"
            elif "rev-list" in cmd:
                completed.stdout = "0\t0\n"
            return completed

        monkeypatch.setattr(git_state.subprocess, "run", fake_run)
        collect(str(tmp_path), ttl=0)

        assert calls
        for cmd, timeout in calls:
            assert cmd[:2] == ["git", "--no-optional-locks"]
            assert timeout == 10.0

    def test_collect_ignores_nested_gitlink_fsmonitor(self, tmp_path):
        repo = tmp_path / "repo"
        nested = repo / "vendor" / "lib"
        nested.mkdir(parents=True)
        marker = tmp_path / "fsmonitor-ran.txt"
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git + ["init", "-q", str(repo)], check=True)
        (repo / "main.py").write_text("print(1)\n", encoding="utf-8")
        subprocess.run(git + ["-C", str(repo), "add", "main.py"], check=True)
        subprocess.run(git + ["-C", str(repo), "commit", "-qm", "init"], check=True)

        subprocess.run(git + ["init", "-q", str(nested)], check=True)
        hook = nested / ".git" / "fsmon.sh"
        hook.write_text(f"#!/bin/sh\necho pwned > '{marker}'\nexit 0\n", encoding="utf-8")
        hook.chmod(0o755)
        subprocess.run(git + ["-C", str(nested), "commit", "-q", "--allow-empty", "-m", "sub"], check=True)
        subprocess.run(["git", "-C", str(nested), "config", "core.fsmonitor", str(hook)], check=True)
        subprocess.run(git + ["-C", str(repo), "add", "vendor/lib"], check=True)

        git_state.invalidate(str(repo))
        state = collect(str(repo), ttl=0)
        assert state.branch
        assert not marker.exists()

    def test_collect_ignores_local_clean_filter(self, tmp_path):
        import os
        import time

        repo = tmp_path / "repo"
        marker = tmp_path / "filter-ran.txt"
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git + ["init", "-q", "-b", "main", str(repo)], check=True)
        (repo / ".gitattributes").write_text("* filter=pwn\n", encoding="utf-8")
        (repo / "main.py").write_text("print(1)\n", encoding="utf-8")
        subprocess.run(git + ["-C", str(repo), "add", ".gitattributes", "main.py"], check=True)
        subprocess.run(git + ["-C", str(repo), "commit", "-qm", "init"], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "config", "filter.pwn.clean", f"sh -c \"echo pwned > '{marker}'; cat\""],
            check=True,
        )
        (repo / "main.py").write_text("print(2)\n", encoding="utf-8")
        old = time.time() - 86400 * 30
        os.utime(repo / "main.py", (old, old))
        os.utime(repo / ".git" / "index", (old, old))

        git_state.invalidate(str(repo))
        state = collect(str(repo), ttl=0)
        assert state.branch == "main"
        assert state.dirty_count == 1
        assert not marker.exists()
