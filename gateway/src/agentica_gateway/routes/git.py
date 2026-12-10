# -*- coding: utf-8 -*-
"""Commit / commit+push a turn's changes from the review tab.

Runs git on the host for the signed-in owner.
"""
from __future__ import annotations

import asyncio
from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import deps
from ..git_ops import (
    COMMIT_MESSAGE_PROMPT,
    PR_DRAFT_PROMPT,
    GitError,
    branch_diff,
    checkout_branch,
    commit,
    create_pr,
    diff_for_message,
    list_branches,
    parse_pr_draft,
    pr_context_for_draft,
    pr_status,
    recent_subjects,
    status,
    working_diff,
)

router = APIRouter()


class GitFiles(BaseModel):
    cwd: str
    files: List[str] = Field(default_factory=list)


class GitCommit(GitFiles):
    message: str
    push: bool = False


class GitPrStatusRequest(BaseModel):
    cwd: str


class GitCheckoutRequest(BaseModel):
    cwd: str
    branch: str


class GitBranchDiffRequest(BaseModel):
    cwd: str
    branch: str = ""
    base: str = ""


class GitPrDraftRequest(BaseModel):
    cwd: str
    base: str = ""


class GitPrCreateRequest(BaseModel):
    cwd: str
    title: str
    body: str = ""
    base: str = ""
    draft: bool = False


def _raise(err: GitError) -> None:
    raise HTTPException(status_code=err.status, detail=err.detail) from err


@router.post("/api/git/status")
async def git_status(body: GitFiles):
    try:
        return await asyncio.to_thread(status, body.cwd, body.files)
    except GitError as e:
        _raise(e)


@router.post("/api/git/diff")
async def git_diff(body: GitFiles):
    try:
        return await asyncio.to_thread(working_diff, body.cwd, body.files)
    except GitError as e:
        _raise(e)


@router.post("/api/git/branches")
async def git_branches(body: GitPrStatusRequest):
    try:
        return await asyncio.to_thread(list_branches, body.cwd)
    except GitError as e:
        _raise(e)


@router.post("/api/git/checkout")
async def git_checkout(body: GitCheckoutRequest):
    try:
        return await asyncio.to_thread(checkout_branch, body.cwd, body.branch)
    except GitError as e:
        _raise(e)


@router.post("/api/git/branch_diff")
async def git_branch_diff(body: GitBranchDiffRequest):
    try:
        return await asyncio.to_thread(branch_diff, body.cwd, body.branch, body.base)
    except GitError as e:
        _raise(e)


@router.post("/api/git/message")
async def git_message(body: GitFiles):
    """Draft a commit message for ``files`` on the side-task model
    (auxiliary when configured, else the main model)."""
    try:
        diff = await asyncio.to_thread(diff_for_message, body.cwd, body.files)
        history = await asyncio.to_thread(recent_subjects, body.cwd)
    except GitError as e:
        _raise(e)
        return
    if not diff.strip():
        raise HTTPException(status_code=409, detail="nothing to commit in the selected files")
    prompt = diff
    if history:
        prompt = "Recent commit subjects in this repository:\n" + "\n".join(history) + "\n\nDiff:\n" + diff
    try:
        text = await deps.get_agent_service().side_task(COMMIT_MESSAGE_PROMPT, prompt)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")
    message = text.strip()
    if message.startswith("```"):
        message = message.split("\n", 1)[1] if "\n" in message else ""
        message = message.rsplit("```", 1)[0].strip()
    if not message:
        raise HTTPException(status_code=502, detail="LLM returned an empty message")
    return {"message": message}


@router.post("/api/git/commit")
async def git_commit(body: GitCommit):
    try:
        return await asyncio.to_thread(commit, body.cwd, body.files, body.message, body.push)
    except GitError as e:
        _raise(e)


@router.post("/api/git/pr/status")
async def git_pr_status(body: GitPrStatusRequest):
    try:
        return await asyncio.to_thread(pr_status, body.cwd)
    except GitError as e:
        _raise(e)


@router.post("/api/git/pr/draft")
async def git_pr_draft(body: GitPrDraftRequest):
    """Draft a PR title and description using the side-task model and repo template."""
    try:
        ctx = await asyncio.to_thread(pr_context_for_draft, body.cwd, body.base)
    except GitError as e:
        _raise(e)
        return
    parts = [f"Branch: {ctx['branch']} -> {ctx['base']}"]
    if ctx["template"]:
        parts.append("Repository PR template:\n" + ctx["template"])
    if ctx["commits"]:
        parts.append("Commits:\n" + ctx["commits"])
    if ctx["stat"]:
        parts.append("Diff stat:\n" + ctx["stat"])
    if ctx["diff"]:
        parts.append("Diff:\n" + ctx["diff"])
    prompt = "\n\n".join(parts)
    try:
        text = await deps.get_agent_service().side_task(PR_DRAFT_PROMPT, prompt)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")
    drafted = parse_pr_draft(text, fallback_title=ctx["branch"])
    if not drafted["title"]:
        raise HTTPException(status_code=502, detail="LLM returned an empty PR draft")
    return {
        "title": drafted["title"],
        "body": drafted["body"],
        "base": ctx["base"],
        "branch": ctx["branch"],
        "hasTemplate": bool(ctx["template"]),
    }


@router.post("/api/git/pr/create")
async def git_pr_create(body: GitPrCreateRequest):
    try:
        return await asyncio.to_thread(
            create_pr, body.cwd, body.title, body.body, body.base, body.draft,
        )
    except GitError as e:
        _raise(e)
