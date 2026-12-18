---
name: worktree
description: >-
  Isolate multi-task, cross-module, large/risky, or parallel coding work in a
  git worktree off main on every Agentica surface (worktree tool: status / new
  / merge / remove). Load BEFORE editing when implementing a multi-item plan
  (3+ tasks or cross-module features), doing a risky refactor on main, fanning
  out parallel editing worker subagents, or when another live session is dirty
  in the same directory.
metadata:
  version: "2.4"
---

# Isolate work in a worktree

A git worktree gives a task its own directory and branch while sharing the
repository. It keeps `main` clean during large implementations and stops
parallel sessions or subagents from overwriting each other or fighting over
`index.lock`. CLI, Web, Desktop, IM and headless runs all load this skill and
all have the `worktree` tool; the surface is only the outlet, not a different
capability set.

## When to use vs skip

Decide **before your first file edit** (run `worktree(action="status")` if you
are unsure whether you are on `main` or already inside a worktree):

| Situation | Action |
|---|---|
| Multi-task plan / roadmap / batch (3+ tasks or cross-module changes across backend, gateway, web, tests) on `main` | **Use a worktree first.** Create one worktree for the feature batch, or one per independent wave/track, before editing any file. |
| Large or risky refactor / experimental change that should not leave `main` half-broken | **Use a worktree first.** Keep `main` clean so verification passes on the branch and rollback is a single `remove`. |
| Parallel coding `worker` subagents editing the same repository | **Parent creates one worktree per parallel track** via `worktree(action="new", name="<track>")`, passes the returned path in each worker's prompt, and tells the worker to pass `work_dir=<path>` on `read_file`/`write_file`/`apply_patch`/`execute` (`path=<path>` on `glob`/`grep`). |
| Another live session is dirty in this directory on the same branch | **Use a worktree first.** Never edit alongside another session's uncommitted changes. |
| Web / Desktop / IM development that needs a branch-isolated session | **Use a worktree** (or let the user bind via `/worktree`). |
| Small, single-concern edit (1–2 files, quick bugfix, docs) or read-only exploration/review | **Skip worktree.** Work directly in the current checkout. |
| Already inside a task worktree (`wt/*` or a dedicated feature branch) | **Stay in it** unless splitting off an independent parallel track. |

## How the path works (do not `cd`)

Use `worktree(action="new")` to create or reuse a checkout. It returns a path.
Pass that path as `work_dir` on `read_file` / `write_file` / `apply_patch` /
`execute`; on `glob` / `grep`, pass it as `path`. Omit those arguments and the
call stays in this session's directory. The agent's own cwd does not move.

Read-only specialists (`explore`, `code`, `research`, `review`) need no
worktree. A `worker` subagent cannot call `worktree` itself and shares its
parent's default cwd: calling `worktree` does not switch a running worker's
directory. Always create the worktree **before** spawning the worker, include
the exact worktree path in the worker's brief, and require it to pass
`work_dir=<path>` (`path=<path>` for `glob`/`grep`) on every tool call.

## End-to-end workflow for large or parallel tasks

1. Call `worktree(action="status")` to see the current branch and existing trees.
2. Call `worktree(action="new", name="<task>")` (short task slug, e.g.
   `infinite-turns` or `wave1-cache`). `new(name="main")` is refused: `main` is
   the repository root, not a task.
3. Do all edits, builds, and tests inside that path using `work_dir=<path>`
   (`path=<path>` on `glob` / `grep`). For parallel workers, assign one
   worktree per independent track and keep integration in the parent.
4. When tests pass and changes are committed in the worktree, either land it
   with `worktree(action="merge", name="<task>")` (only when merging to base
   was requested or part of the workflow) or report the branch and worktree
   path for review.

## Actions and surface outlets

Name the *task*, not yourself. Reused while the checkout is healthy; gone
after merge. A registration that is no longer a checkout is refused — remove
it first, or pick another name. The tool does not delete leftover files to
make room.

- `worktree(action="new", name="<task>")` — create or reuse; returns the path
- `worktree(action="status")` — every worktree of this repo
- `worktree(action="merge", name="<task>")` — land on local main (conflicts
  stay in that worktree, then fast-forward on main), delete the checkout
- `worktree(action="remove", name="<task>")` — drop a `wt/*` checkout git
  will allow (dirty is refused; an unmerged branch is left in place)

If a directory goes missing, `status` labels it `(directory gone)` or
`(not a checkout)`. Say so; do not rebuild it by destroying what sits there.
`remove` the name, then `new` if you still want it.

In Web / Desktop / IM, `/worktree` opens the worktree picker. It calls the
same backend operation as the model tool; selecting **Bind** also switches the
session's working directory and rebuilds that session's agent. In the CLI,
`/worktree status|new|merge|remove` is the human-facing command; a new CLI
process that should start inside a tree is `agentica --worktree <task>`.

## Forbidden shortcuts

Do not `cd` and expect later tool calls to follow — each call is independent.
Do not call `git worktree add` through `execute`.
Do not write Python inside a product session to import
`agentica.git.worktree.ensure`: that only makes a
directory, bypasses session binding and leaves later calls in the wrong place.
Use `worktree` or the matching `/worktree` outlet.

Python SDK callers may use `agentica.git.worktree.ensure` directly when their
host process owns the working directory, or mount `WorktreeTool` explicitly on
`Agent` / `DeepAgent`. Bundled product skills are not loaded by SDK callers;
this paragraph is a documented escape hatch, not an instruction for an agent
running in CLI / Web / Desktop / IM / headless / cron.
