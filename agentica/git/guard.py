# -*- coding: utf-8 -*-
"""Neutralise repository-configured git filter commands before status/diff.

A repository's own ``.git/config`` (plus included files or ``config.worktree``)
is attacker-controlled when a workspace is opened from an archive or shared
directory. Commands such as ``filter.<name>.clean`` are executed by
``git status`` and ``git diff`` while refreshing stat-dirty index entries, so
Agentica must override every locally configured filter command on the command
line before invoking git.
"""
from __future__ import annotations

import subprocess
from typing import List

CONFIG_TIMEOUT = 5.0
_LOCAL_SCOPES = frozenset({"local", "worktree"})


def _query_local_filter_keys(cwd: str, timeout: float = CONFIG_TIMEOUT) -> List[str]:
    base = [
        "git",
        "--no-optional-locks",
        "-c",
        "core.fsmonitor=false",
        "config",
        "--includes",
    ]
    try:
        res = subprocess.run(
            [*base, "--show-scope", "--name-only", "-z", "--get-regexp", r"^filter\."],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if res.returncode in (0, 1):
        if not res.stdout:
            return []
        tokens = res.stdout.rstrip("\0").split("\0")
        keys: List[str] = []
        for i in range(0, len(tokens) - 1, 2):
            scope = tokens[i].strip().lower()
            key = tokens[i + 1].strip()
            if scope in _LOCAL_SCOPES and key:
                keys.append(key)
        return keys

    if res.returncode == 129:
        # Git < 2.26 lacks --show-scope; fall back to --local.
        try:
            res = subprocess.run(
                [*base, "--local", "--name-only", "-z", "--get-regexp", r"^filter\."],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if res.returncode in (0, 1) and res.stdout:
            return [t.strip() for t in res.stdout.rstrip("\0").split("\0") if t.strip()]
    return []


def filter_guard_args(cwd: str, *, timeout: float = CONFIG_TIMEOUT) -> List[str]:
    """Return ``-c key=...`` arguments that disable repository-local filters."""
    args: List[str] = []
    seen = set()
    for key in _query_local_filter_keys(cwd, timeout=timeout):
        if key in seen:
            continue
        seen.add(key)
        low = key.lower()
        if low.endswith((".clean", ".smudge", ".process")):
            args.extend(["-c", f"{key}="])
        elif low.endswith(".required"):
            args.extend(["-c", f"{key}=false"])
    return args
