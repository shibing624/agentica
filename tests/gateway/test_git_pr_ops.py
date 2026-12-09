# -*- coding: utf-8 -*-
"""Tests for UI PR creation backend helpers and routes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")
pytest.importorskip("httpx")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agentica_gateway import deps, git_ops
from agentica_gateway.routes import git as git_routes


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    (repo / "README.md").write_text("# demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    return repo


def test_find_pr_template_and_pr_context(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    gh_dir = repo / ".github"
    gh_dir.mkdir()
    (gh_dir / "pull_request_template.md").write_text("## What\n\n## How tested\n", encoding="utf-8")
    subprocess.run(["git", "checkout", "-b", "feat/review-ui"], cwd=repo, check=True, capture_output=True)
    (repo / "app.py").write_text("print('hello')\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "feat: add app.py"], cwd=repo, check=True, capture_output=True)

    assert "How tested" in git_ops.find_pr_template(repo)
    assert git_ops.default_base_branch(repo) == "main"

    ctx = git_ops.pr_context_for_draft(str(repo))
    assert ctx["branch"] == "feat/review-ui"
    assert ctx["base"] == "main"
    assert "feat: add app.py" in ctx["commits"]
    assert "app.py" in ctx["diff"]
    assert "How tested" in ctx["template"]


def test_pr_context_refuses_base_branch(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    with pytest.raises(git_ops.GitError) as exc:
        git_ops.pr_context_for_draft(str(repo))
    assert exc.value.status == 409


def test_parse_pr_draft_handles_json_fences_and_plain_text() -> None:
    raw = '```json\n{"title": "Add diff comments", "body": "## Summary\\n- inline comments"}\n```'
    parsed = git_ops.parse_pr_draft(raw)
    assert parsed == {"title": "Add diff comments", "body": "## Summary\n- inline comments"}

    plain = "# Fix background stop\n\nVerify process exit after SIGKILL."
    parsed_plain = git_ops.parse_pr_draft(plain)
    assert parsed_plain["title"] == "Fix background stop"
    assert "SIGKILL" in parsed_plain["body"]


def test_create_pr_pushes_and_invokes_gh(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    subprocess.run(["git", "checkout", "-b", "feat/pr-test"], cwd=repo, check=True, capture_output=True)
    (repo / "x.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "add x"], cwd=repo, check=True, capture_output=True)

    fake_proc = subprocess.CompletedProcess(
        args=["gh", "pr", "create"],
        returncode=0,
        stdout="https://github.com/org/repo/pull/42\n",
        stderr="",
    )
    with (
        patch.object(git_ops, "_push", return_value={"pushed": True}) as mock_push,
        patch.object(git_ops, "_gh", return_value=fake_proc) as mock_gh,
    ):
        res = git_ops.create_pr(str(repo), "Add x", "## Summary\nAdds x", base="main", draft=True)

    mock_push.assert_called_once()
    args = mock_gh.call_args.args
    assert "pr" in args and "create" in args and "--draft" in args
    assert res == {
        "url": "https://github.com/org/repo/pull/42",
        "branch": "feat/pr-test",
        "base": "main",
        "draft": True,
    }


def test_git_pr_routes_end_to_end(tmp_path: Path, monkeypatch) -> None:
    repo = _init_repo(tmp_path)
    (repo / ".github").mkdir()
    (repo / ".github" / "PULL_REQUEST_TEMPLATE.md").write_text("## Checklist\n- [ ] tests\n", encoding="utf-8")
    subprocess.run(["git", "checkout", "-b", "feat/route-test"], cwd=repo, check=True, capture_output=True)
    (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "feat: add mod"], cwd=repo, check=True, capture_output=True)

    app = FastAPI()
    app.include_router(git_routes.router)
    svc = MagicMock()
    svc.side_task = AsyncMock(
        return_value=json.dumps({"title": "Add mod.py", "body": "## Checklist\n- [x] tests"})
    )
    monkeypatch.setattr(deps, "agent_service", svc)

    client = TestClient(app)

    with patch.object(git_ops.shutil, "which", return_value="/usr/local/bin/gh"), patch.object(
        git_ops,
        "_gh",
        return_value=subprocess.CompletedProcess(["gh"], 1, "", "no pull requests found"),
    ):
        st = client.post("/api/git/pr/status", json={"cwd": str(repo)})
    assert st.status_code == 200
    data = st.json()
    assert data["branch"] == "feat/route-test"
    assert data["base"] == "main"
    assert data["ahead"] == 1
    assert data["hasTemplate"] is True
    assert data["existingPr"] is None

    draft = client.post("/api/git/pr/draft", json={"cwd": str(repo)})
    assert draft.status_code == 200
    assert draft.json()["title"] == "Add mod.py"
    assert draft.json()["hasTemplate"] is True
    assert "Checklist" in svc.side_task.await_args.args[1]

    fake_create = subprocess.CompletedProcess(
        args=["gh"], returncode=0, stdout="https://github.com/org/repo/pull/99\n", stderr=""
    )
    with patch.object(git_ops, "_push", return_value={"pushed": True}), patch.object(
        git_ops, "_gh", return_value=fake_create
    ):
        created = client.post(
            "/api/git/pr/create",
            json={"cwd": str(repo), "title": "Add mod.py", "body": "## Checklist\n- [x] tests"},
        )
    assert created.status_code == 200
    assert created.json()["url"] == "https://github.com/org/repo/pull/99"
