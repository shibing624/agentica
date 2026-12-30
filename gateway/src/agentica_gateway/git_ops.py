# -*- coding: utf-8 -*-
"""Commit (and push) a turn's changes from the review tab.

Only the files the caller names are committed: the turn's edits, not whatever
else is dirty in the tree (another session, the user's own work). Hooks run as
usual; nothing here force-pushes or skips verification.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from agentica.git.guard import filter_guard_args


class GitError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


_TIMEOUT_S = 120
# The diff fed to the message writer: enough to describe a turn, small enough
# for a cheap model.
_DIFF_CAP = 24_000


def _git(cwd: Path, *args: str, timeout: int = _TIMEOUT_S, check: bool = True) -> subprocess.CompletedProcess:
    guard = filter_guard_args(str(cwd)) if args and args[0] in ("status", "diff") else []
    try:
        proc = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", *guard, *args],
            cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
        )
    except FileNotFoundError as e:
        raise GitError(500, "git is not installed") from e
    except subprocess.TimeoutExpired as e:
        raise GitError(504, f"git {args[0]} timed out") from e
    if check and proc.returncode != 0:
        raise GitError(409, (proc.stderr or proc.stdout).strip() or f"git {args[0]} failed")
    return proc


def repo_root(cwd: str) -> Path:
    path = Path(cwd).expanduser()
    if not path.is_dir():
        raise GitError(404, "directory not found")
    proc = _git(path, "rev-parse", "--show-toplevel", check=False)
    if proc.returncode != 0:
        raise GitError(404, "not a git repository")
    return Path(proc.stdout.strip())


def _repo_paths(root: Path, files: List[str]) -> List[str]:
    """Absolute or repo-relative paths -> repo-relative, all inside the repo."""
    out: List[str] = []
    for raw in files:
        p = Path(raw).expanduser()
        p = p if p.is_absolute() else root / p
        try:
            rel = p.resolve().relative_to(root.resolve())
        except ValueError as e:
            raise GitError(400, f"{raw} is outside the repository") from e
        out.append(rel.as_posix())
    return out


def status(cwd: str, files: List[str]) -> Dict:
    """Branch, upstream and which of ``files`` have something to commit."""
    root = repo_root(cwd)
    rels = _repo_paths(root, files) if files else []
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip()
    upstream_proc = _git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False)
    upstream = upstream_proc.stdout.strip() if upstream_proc.returncode == 0 else ""
    ahead = behind = 0
    if upstream:
        counts = _git(root, "rev-list", "--left-right", "--count", f"{upstream}...HEAD", check=False).stdout.split()
        if len(counts) == 2:
            behind, ahead = int(counts[0]), int(counts[1])
    changed: List[str] = []
    ignored: List[str] = []
    changes: List[Dict[str, Any]] = []
    if rels:
        porcelain = _git(
            root, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignore-submodules=all", "--", *rels,
        ).stdout
        for item in porcelain.split("\0"):
            if len(item) > 3:
                changed.append(item[3:])
        # A .gitignore'd file can never be committed from here; say so rather
        # than showing it as merely unchanged.
        ignored = _git(root, "check-ignore", "--", *rels, check=False).stdout.split("\n")
        ignored = [p for p in ignored if p]
    else:
        has_head = _git(root, "rev-parse", "--verify", "--quiet", "HEAD", check=False).returncode == 0
        numstat_args = ("diff", "--numstat", "HEAD") if has_head else ("diff", "--numstat", "--cached")
        numstat: Dict[str, tuple[int, int]] = {}
        for line in _git(root, *numstat_args, check=False).stdout.splitlines():
            parts = line.split("\t", 2)
            if len(parts) == 3:
                added = int(parts[0]) if parts[0].isdigit() else 0
                removed = int(parts[1]) if parts[1].isdigit() else 0
                numstat[parts[2]] = (added, removed)
        porcelain = _git(
            root, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignore-submodules=all",
        ).stdout
        raw_items = [item for item in porcelain.split("\0") if len(item) > 3]
        skip_next = False
        for item in raw_items:
            if skip_next:
                skip_next = False
                continue
            xy = item[:2]
            path = item[3:]
            if xy[0] in ("R", "C") or xy[1] in ("R", "C"):
                skip_next = True
            changed.append(path)
            code = "?" if xy == "??" else (xy[1].strip() or xy[0].strip() or "M")
            added, removed = numstat.get(path, (0, 0))
            if xy == "??" and added == 0:
                try:
                    raw_bytes = (root / path).read_bytes()
                    if b"\x00" not in raw_bytes[:4096]:
                        added = len(raw_bytes.decode("utf-8", errors="replace").splitlines())
                except OSError:
                    pass
            changes.append({"path": path, "status": code, "added": added, "removed": removed})
    return {
        "root": str(root),
        "branch": "" if branch == "HEAD" else branch,
        "upstream": upstream,
        "ahead": ahead,
        "behind": behind,
        "changed": changed,
        "ignored": ignored,
        "changes": changes,
    }


def _format_git_diff_blocks(raw: str) -> List[str]:
    """Convert raw `git diff` output into `diff -- <path>` blocks for DiffView."""
    blocks: List[str] = []
    cur_lines: List[str] = []
    cur_path = ""
    in_hunk = False
    for line in raw.splitlines():
        if line.startswith("diff --git "):
            if cur_path and cur_lines:
                blocks.append("\n".join([f"diff -- {cur_path}", *cur_lines]))
            cur_lines = []
            cur_path = ""
            in_hunk = False
            continue
        if line.startswith("+++ b/"):
            cur_path = line[6:]
            continue
        if line.startswith("+++ ") and not cur_path and line != "+++ /dev/null":
            cur_path = line[4:]
            continue
        if line.startswith("--- ") and not cur_path and line != "--- /dev/null":
            cur_path = line[4:][2:] if line[4:].startswith("a/") else line[4:]
            continue
        if line.startswith("@@ "):
            in_hunk = True
            cur_lines.append(line)
            continue
        if in_hunk and (line.startswith(" ") or line.startswith("+") or line.startswith("-")):
            cur_lines.append(line)
    if cur_path and cur_lines:
        blocks.append("\n".join([f"diff -- {cur_path}", *cur_lines]))
    return blocks


def working_diff(cwd: str, files: List[str]) -> Dict[str, Any]:
    """Working-tree diff formatted as ``diff -- <path>`` blocks for DiffView."""
    root = repo_root(cwd)
    rels = _repo_paths(root, files) if files else []
    has_head = _git(root, "rev-parse", "--verify", "--quiet", "HEAD", check=False).returncode == 0
    diff_args = ["diff", "-U3", "--no-color", "HEAD"] if has_head else ["diff", "-U3", "--no-color", "--cached"]
    if rels:
        diff_args.extend(["--", *rels])
    raw = _git(root, *diff_args, check=False).stdout
    blocks = _format_git_diff_blocks(raw)

    untracked_args = ["ls-files", "--others", "--exclude-standard"]
    if rels:
        untracked_args.extend(["--", *rels])
    for rel in _git(root, *untracked_args, check=False).stdout.splitlines():
        rel = rel.strip()
        if not rel:
            continue
        try:
            raw_bytes = (root / rel).read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes[:4096]:
            continue
        lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
        if not lines:
            continue
        hunk_lines = [f"+{ln}" for ln in lines[:400]]
        blocks.append(
            "\n".join([f"diff -- {rel}", f"@@ -0,0 +1,{len(hunk_lines)} @@", *hunk_lines])
        )
    return {"root": str(root), "diff": "\n".join(blocks)}


def list_branches(cwd: str) -> Dict[str, Any]:
    """Local branches sorted by most recent commit, with current and default branch."""
    root = repo_root(cwd)
    current_raw = _git(root, "rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip()
    current = "" if current_raw == "HEAD" else current_raw
    default_branch = default_base_branch(root)
    proc = _git(
        root,
        "for-each-ref",
        "--sort=-committerdate",
        "--format=%(refname:short)\t%(HEAD)",
        "refs/heads",
        check=False,
    )
    items: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        name = parts[0].strip()
        if not name:
            continue
        is_current = (len(parts) > 1 and parts[1].strip() == "*") or (name == current)
        items.append({"name": name, "current": is_current})
    return {
        "root": str(root),
        "current": current,
        "defaultBranch": default_branch,
        "branches": items,
    }


def checkout_branch(cwd: str, branch: str) -> Dict[str, Any]:
    """Switch the repository checkout to an existing local branch."""
    name = branch.strip()
    if not name or name.startswith("-"):
        raise GitError(400, "invalid branch name")
    root = repo_root(cwd)
    if _git(root, "check-ref-format", "--branch", name, check=False).returncode != 0:
        raise GitError(400, f"invalid branch name: {name}")
    if _git(root, "show-ref", "--verify", "--quiet", f"refs/heads/{name}", check=False).returncode != 0:
        raise GitError(404, f"branch not found: {name}")
    _git(root, "checkout", name)
    return {"root": str(root), "branch": name}


def branch_diff(cwd: str, branch: str = "", base: str = "") -> Dict[str, Any]:
    """Branch diff formatted as ``diff -- <path>`` blocks for DiffView.

    Compares ``branch`` (default: current HEAD) against ``base`` (default: repo
    default branch). When inspecting the default branch itself, falls back to
    the latest commit's patch so users can still inspect code on that branch.
    """
    root = repo_root(cwd)
    current_raw = _git(root, "rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip()
    current = "" if current_raw == "HEAD" else current_raw
    target = branch.strip() or current or "HEAD"
    if target.startswith("-"):
        raise GitError(400, "invalid branch name")
    if target != "HEAD" and _git(root, "rev-parse", "--verify", "--quiet", target, check=False).returncode != 0:
        raise GitError(404, f"branch not found: {target}")
    effective_base = base.strip() or default_base_branch(root)
    raw = ""
    if effective_base and target != effective_base:
        compare_ref = _compare_ref(root, effective_base)
        raw = _git(root, "diff", "-U3", "--no-color", f"{compare_ref}...{target}", check=False).stdout
    if not raw.strip():
        raw = _git(root, "show", "--format=", "-U3", "--no-color", target, check=False).stdout
    blocks = _format_git_diff_blocks(raw)
    return {
        "root": str(root),
        "branch": target,
        "base": effective_base,
        "diff": "\n".join(blocks),
    }


def diff_for_message(cwd: str, files: List[str]) -> str:
    """The diff a commit message is written from: tracked changes plus new files."""
    root = repo_root(cwd)
    rels = _repo_paths(root, files)
    diff = _git(root, "diff", "HEAD", "--", *rels, check=False).stdout
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "--", *rels).stdout.split()
    for rel in untracked:
        try:
            body = (root / rel).read_text(encoding="utf-8", errors="replace")[:4000]
        except OSError:
            continue
        diff += f"\nnew file {rel}\n{body}\n"
    return diff[:_DIFF_CAP]


def commit(cwd: str, files: List[str], message: str, push: bool = False) -> Dict:
    message = message.strip()
    if not message:
        raise GitError(400, "commit message is empty")
    if not files:
        raise GitError(400, "no files selected")
    root = repo_root(cwd)
    rels = _repo_paths(root, files)
    # -A stages deletions too; the pathspec keeps it to the chosen files.
    _git(root, "add", "-A", "--", *rels)
    staged = _git(root, "diff", "--cached", "--name-only", "--", *rels).stdout.split()
    if not staged:
        raise GitError(409, "nothing to commit in the selected files")
    # Commit only these paths, even if something else was already staged.
    _git(root, "commit", "-m", message, "--", *rels)
    sha = _git(root, "rev-parse", "--short", "HEAD").stdout.strip()
    result: Dict = {"sha": sha, "files": staged, "pushed": False}
    if push:
        result.update(_push(root))
    return result


def _push(root: Path) -> Dict:
    upstream = _git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False)
    if upstream.returncode == 0:
        proc = _git(root, "push", check=False, timeout=300)
    else:
        branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        if branch == "HEAD":
            raise GitError(409, "detached HEAD: nothing to push")
        proc = _git(root, "push", "-u", "origin", branch, check=False, timeout=300)
    if proc.returncode != 0:
        # The commit stands; only the push failed. Report it as such.
        return {"pushed": False, "pushError": (proc.stderr or proc.stdout).strip()}
    return {"pushed": True}


COMMIT_MESSAGE_PROMPT = """Write a git commit message for the diff below.
- One subject line under 72 characters, imperative mood, no trailing period.
- If the change has more than one part, add a blank line and a few short bullet lines.
- Match the language of the existing history samples when given; otherwise English.
Reply with ONLY the message: no quotes, no code fences, no preamble."""


def recent_subjects(cwd: str, n: int = 8) -> List[str]:
    try:
        root = repo_root(cwd)
    except GitError:
        return []
    out = _git(root, "log", f"-{n}", "--pretty=%s", check=False).stdout
    return [line for line in out.splitlines() if line.strip()]


_PR_TEMPLATE_PATHS = (
    ".github/pull_request_template.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
    "pull_request_template.md",
    "PULL_REQUEST_TEMPLATE.md",
    "docs/pull_request_template.md",
)
_PR_TEMPLATE_CAP = 6_000
_PR_COMMITS_CAP = 6_000

PR_DRAFT_PROMPT = """Draft a GitHub Pull Request title and description for the branch changes below.
Return ONLY valid JSON with two string keys: {"title": "...", "body": "..."}.
- Keep `title` concise (under 72 characters), imperative, and clear.
- If a repository PR template is provided, fill in its sections faithfully in `body`; otherwise write a brief `## Summary` and `## Test Plan`.
- Match the language of the commit messages when clear; otherwise English.
- Do not wrap the JSON in code fences or add extra commentary."""


def _gh(cwd: Path, *args: str, timeout: int = _TIMEOUT_S, check: bool = True) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(
            ["gh", *args], cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
        )
    except FileNotFoundError as e:
        raise GitError(500, "gh CLI is not installed (install GitHub CLI to create PRs)") from e
    except subprocess.TimeoutExpired as e:
        raise GitError(504, f"gh {args[0]} timed out") from e
    if check and proc.returncode != 0:
        raise GitError(409, (proc.stderr or proc.stdout).strip() or f"gh {args[0]} failed")
    return proc


def find_pr_template(root: Path) -> str:
    """Return the repository's PR template content if present, else empty string."""
    for rel in _PR_TEMPLATE_PATHS:
        candidate = root / rel
        if candidate.is_file():
            try:
                return candidate.read_text(encoding="utf-8", errors="replace")[:_PR_TEMPLATE_CAP]
            except OSError:
                continue
    return ""


def default_base_branch(root: Path) -> str:
    """Resolve the repository's default base branch (origin/HEAD, else main/master)."""
    sym = _git(root, "symbolic-ref", "--short", "refs/remotes/origin/HEAD", check=False)
    if sym.returncode == 0:
        ref = sym.stdout.strip()
        if ref.startswith("origin/"):
            return ref[len("origin/"):]
        if ref:
            return ref
    for name in ("main", "master"):
        if _git(root, "show-ref", "--verify", "--quiet", f"refs/heads/{name}", check=False).returncode == 0:
            return name
        if _git(root, "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{name}", check=False).returncode == 0:
            return name
    return ""


def _compare_ref(root: Path, base: str) -> str:
    """Prefer origin/<base> when present so comparisons reflect remote state."""
    remote = f"origin/{base}"
    if _git(root, "rev-parse", "--verify", "--quiet", remote, check=False).returncode == 0:
        return remote
    return base


def pr_status(cwd: str) -> Dict[str, Any]:
    """Branch, default base, ahead commit count, template presence, and existing PR."""
    root = repo_root(cwd)
    branch_raw = _git(root, "rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip()
    branch = "" if branch_raw == "HEAD" else branch_raw
    base = default_base_branch(root)
    upstream_proc = _git(root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False)
    upstream = upstream_proc.stdout.strip() if upstream_proc.returncode == 0 else ""

    ahead = 0
    if branch and base and branch != base:
        ref = _compare_ref(root, base)
        cnt = _git(root, "rev-list", "--count", f"{ref}..HEAD", check=False)
        if cnt.returncode == 0 and cnt.stdout.strip().isdigit():
            ahead = int(cnt.stdout.strip())

    gh_installed = shutil.which("gh") is not None
    existing_pr: Optional[Dict[str, Any]] = None
    if gh_installed and branch and branch != base:
        view = _gh(root, "pr", "view", "--json", "url,number,title,state", timeout=15, check=False)
        if view.returncode == 0 and view.stdout.strip():
            try:
                parsed = json.loads(view.stdout)
                if isinstance(parsed, dict) and parsed.get("url"):
                    existing_pr = {
                        "url": str(parsed.get("url") or ""),
                        "number": parsed.get("number"),
                        "title": str(parsed.get("title") or ""),
                        "state": str(parsed.get("state") or ""),
                    }
            except ValueError:
                pass

    return {
        "root": str(root),
        "branch": branch,
        "base": base,
        "upstream": upstream,
        "ahead": ahead,
        "ghInstalled": gh_installed,
        "hasTemplate": bool(find_pr_template(root)),
        "existingPr": existing_pr,
    }


def pr_context_for_draft(cwd: str, base: str = "") -> Dict[str, Any]:
    """Gather commits, diff, and repository PR template for AI PR drafting."""
    root = repo_root(cwd)
    branch_raw = _git(root, "rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip()
    if not branch_raw or branch_raw == "HEAD":
        raise GitError(409, "detached HEAD: switch to a branch before creating a PR")
    effective_base = base.strip() or default_base_branch(root)
    if not effective_base:
        raise GitError(409, "could not determine base branch; specify one explicitly")
    if branch_raw == effective_base:
        raise GitError(409, f"already on base branch {effective_base}; create a feature branch first")

    ref = _compare_ref(root, effective_base)
    commits = _git(root, "log", f"{ref}..HEAD", "--pretty=format:- %s%n%b", check=False).stdout.strip()
    stat = _git(root, "diff", "--stat", f"{ref}...HEAD", check=False).stdout.strip()
    diff = _git(root, "diff", f"{ref}...HEAD", check=False).stdout.strip()
    if not commits and not diff:
        raise GitError(409, f"no commits or diff ahead of {effective_base}")

    template = find_pr_template(root)
    return {
        "branch": branch_raw,
        "base": effective_base,
        "commits": commits[:_PR_COMMITS_CAP],
        "stat": stat[:4000],
        "diff": diff[:_DIFF_CAP],
        "template": template,
    }


def parse_pr_draft(raw: str, fallback_title: str = "") -> Dict[str, str]:
    """Parse LLM JSON PR draft output, falling back cleanly to title + body lines."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            title = str(parsed.get("title") or "").strip()
            body = str(parsed.get("body") or "").strip()
            if title:
                return {"title": title, "body": body}
    except ValueError:
        pass
    lines = [ln for ln in text.splitlines()]
    title = ""
    body_start = 0
    for idx, ln in enumerate(lines):
        stripped = ln.strip().lstrip("#").strip()
        if stripped:
            title = stripped[:120]
            body_start = idx + 1
            break
    body = "\n".join(lines[body_start:]).strip()
    return {"title": title or fallback_title, "body": body}


def create_pr(
    cwd: str,
    title: str,
    body: str,
    base: str = "",
    draft: bool = False,
) -> Dict[str, Any]:
    """Push current branch if needed and create a GitHub Pull Request via `gh`."""
    title = title.strip()
    if not title:
        raise GitError(400, "PR title is empty")
    root = repo_root(cwd)
    branch_raw = _git(root, "rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip()
    if not branch_raw or branch_raw == "HEAD":
        raise GitError(409, "detached HEAD: switch to a branch before creating a PR")
    effective_base = base.strip() or default_base_branch(root)
    if effective_base and branch_raw == effective_base:
        raise GitError(409, f"cannot open a PR from {branch_raw} into itself")

    push_res = _push(root)
    if not push_res.get("pushed"):
        raise GitError(409, f"git push failed: {push_res.get('pushError') or 'unknown error'}")

    args = ["pr", "create", "--title", title, "--body", body or ""]
    if effective_base:
        args.extend(["--base", effective_base])
    if draft:
        args.append("--draft")
    proc = _gh(root, *args, timeout=180, check=True)
    url = ""
    for line in reversed(proc.stdout.splitlines()):
        cleaned = line.strip()
        if cleaned.startswith("http://") or cleaned.startswith("https://"):
            url = cleaned
            break
    if not url:
        url = proc.stdout.strip()
    return {
        "url": url,
        "branch": branch_raw,
        "base": effective_base,
        "draft": draft,
    }

