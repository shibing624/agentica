# Contributing to Agentica

Agentica is built by and for developers pushing local-first AI agents across CLI, Web, Desktop, IM, and SDKs.

That said, it is also ours.

Agentica is built and maintained by a small core team with a clear vision. We are explicitly **NOT INTERESTED** in unsolicited new-feature PRs from outside the team unless a maintainer asked for one in an issue first.

We are bottlenecked by review capacity, not code volume, ideas, or tokens. In almost every case, reviewing and maintaining a PR costs far more effort than writing it.

If you are looking for a casual repo to land drive-by feature PRs in, look elsewhere — unsolicited feature PRs will almost certainly be closed.

So who should contribute? Daily Agentica users hitting concrete bugs that have not been fixed yet.

Things we are explicitly **NOT INTERESTED** in from unsolicited PRs (and will close):

- New features without prior maintainer agreement in an issue
- UI overhauls in `web/` or `desktop/`
- Workarounds or special-cases for specific third-party LLM relays/proxies (keep transport and provider handling generic)
- Architecture overhauls (plugin frameworks, new server protocols, duplicate compaction or approval pipelines)
- New IM channel integrations, auth backends, or additional OS/packaging targets

In case that wasn't clear: the primary reason to open an outside PR is **fixing a bug**. If you want anything from the list above, open an [issue](https://github.com/shibing624/agentica/issues) to discuss it first.

Now that this is out of the way, here is how to contribute effectively.

## The best way to help

Help us triage and close stale work.

- **Duplicates.** Comment with a link to the original issue or PR.
- **Already fixed.** If an open issue no longer reproduces on the latest release, say so and include the version.
- **Dead PRs.** If an open PR was superseded or abandoned, link the commit or PR that replaced it.

A `+1` or a minimal reproduction on an existing issue is ALWAYS better than opening another PR. Search open issues and PRs before starting; if one already covers your bug, test it and comment with what you saw.

Report bugs and propose ideas in [GitHub Issues](https://github.com/shibing624/agentica/issues).

## Rules for a PR

These rules apply to every outside PR, drafts included. Following the rules does not guarantee a review or a merge.

<a id="prior-approval"></a>

### Fix a bug

A PR must fix a real bug. A crash, a regression, a protocol mismatch, and a verified performance or memory bug are bugs. Changing how the product behaves is a feature, even when the PR title calls it a fix.

- A small fix for an obvious bug needs no prior issue.
- Larger or cross-module fixes must link the issue showing the bug.
- Non-bug PRs require explicit maintainer approval in an issue; link that approval in the PR description.

<a id="one-problem"></a>

### One problem per PR

Fix one problem cleanly. Include every change that fix needs across core (`agentica/`), gateway (`gateway/`), clients (`web/`, `desktop/`, `sdk-ts/`), tests, and docs. Unrelated cleanups, refactors, and a second fix belong in their own PRs.

<a id="verification"></a>

### Show that it works

Say how you found and reproduced the bug, how you verified the fix, and what you observed. **"Tests pass" alone is not evidence.**

- Tests must assert on real decisions and behavior (argv, branch, protocol frame, state transition), not tautologies or mocks of the behavior under test.
- UI changes (`web/` or `desktop/`) require before-and-after screenshots (and a short recording for interaction or timing fixes) uploaded directly in the PR description. Do not commit screenshots into the repository.

<a id="ai-code"></a>

### AI-assisted code and accountability

Agentica is an AI coding agent, so using AI tools to help write code is fine — **unreviewed AI slop is not**.

You are responsible for every line you submit, regardless of what wrote it. PRs with unverified claims, bloated defensive fallbacks, unused abstractions, or code the author clearly did not read or run will be closed.

<a id="open-pr-limit"></a>

### 3 open PRs per person

Keep at most 3 open PRs at a time. A fourth will be closed when opened. Get one merged or closed before opening another.

<a id="conflict-window"></a>

### Keep your PR mergeable

Rebase on `main` and resolve conflicts promptly. A conflicting PR with no activity after 7 days is closed.

## Bans

- If you spam the repo with automated issues or PRs, you will be blocked.
- If you make maintainers' lives harder — repeated pings, arguing over a closed PR, or using alternate accounts to bypass limits — you will be blocked.

<a id="closure-and-reconsideration"></a>

## When your PR is closed

A closed PR means it did not fit our scope, rules, or review budget. If you missed a rule, fix the problem and reply on the PR, or open a focused replacement PR that links the closed one.

## Forks and branding

If you want changes outside our scope, you are welcome to fork the [Apache-2.0](./LICENSE) source code. That license covers the source code only — not the **Agentica** name, logo, or official branding. Any fork or derivative project must use its own branding and make it clear that it is unofficial and not affiliated with Agentica.

## Setup and local checks

Read [`AGENTS.md`](./AGENTS.md) and [`CLAUDE.md`](./CLAUDE.md) before making changes — they document bare-CI rules and core architecture invariants.

### Local environment

```sh
pip install -e ".[dev]" -e "./gateway[all]"
```

### Required checks before opening a PR

1. **Bare-CI import & version lockstep checks** (CI runs core tests with `pip install -e .` and no extras; unguarded imports from `agentica_gateway` or optional extras abort pytest collection):

```sh
python scripts/check_bare_ci_imports.py
python scripts/versions.py check
```

2. **Python test suites**:

```sh
python -m pytest tests -q -n 8 --dist loadfile             # fast local parallel run
python -m pytest tests/ evaluation/code_benchmark/tests/ -q --tb=short  # bare-CI equivalent
python -m pytest tests/gateway tests/cron -q --tb=short    # gateway & cron suite
```

(`-n` is a local `pytest-xdist` convenience only — never add `-n` to `pyproject.toml` `addopts`, since bare CI installs without `[dev]`.)

3. **Frontend, Desktop, and TypeScript SDK** (when touching `web/`, `desktop/`, or `sdk-ts/`):

```sh
npm --prefix web test && npm --prefix web run build
npm --prefix desktop test
npm --prefix sdk-ts test
```
