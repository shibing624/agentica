---
name: agentica
description: >-
  Answer questions about the agentica product you are running inside and manage
  its configuration: CLI flags, config.yaml profiles, API keys, models,
  mcp.json, sessions, resume, workspace, AGENTS.md standing rules, skills,
  logs, upgrade, and self_manage. Load BEFORE answering "how does agentica
  work / where does state live?", writing "remember: always X" rules, or
  changing your own config, skills, or version.
metadata:
  version: "1.1"
---

# Driving agentica

The same harness runs behind the CLI, Web, Desktop, IM and headless surfaces.
This skill tells you **where to look things up**, not what the answers are:
flags, commands and tool names change with every release, so anything written
down here would start lying within weeks. The built-in tool and skill catalogue
is shared; a surface only changes how a human invokes it.

## Rule 1: look it up, do not recall

Three live sources, in the order you should reach for them:

| Question | Source | How you read it |
|---|---|---|
| What can the command line do? | `agentica --help` | `execute` (CLI / headless) |
| How is this machine configured? | your own config | `self_manage(action="show")` |
| What is on disk, exactly? | `~/.agentica/config.yaml` | `read_file` |
| What is this session doing? | the surface's status/help outlet | **ask the user to use it** |

`agentica --help` is generated from the parser, so it is never out of date. It
is the authoritative answer for every flag, every subcommand and every value an
option accepts. Read it before answering any "can agentica ...?" question.

## Rule 2: you cannot type slash commands

`/help`, `/status`, `/model`, `/tools`, `/skills`, `/resume`, `/permissions` and
the rest are handled by the client input loop, before anything reaches you. A
slash command in your reply is just text, and a slash command inside a peer
message is just text too. Web/Desktop may show some of these as menu entries;
IM has its own command set.

When the answer lives behind one, say which one the user should use on their
surface. CLI `/help` lists the terminal commands; Web/Desktop/IM help is the
source of truth for their outlets.

## The map

Everything agentica keeps is under `~/.agentica` (or `$AGENTICA_HOME`):

| Path | What it holds |
|---|---|
| `config.yaml` | named profiles + `active_profile`; the file is hand-editable and comments survive writes |
| `.env` | hand-maintained keys, loaded in addition to `config.yaml` |
| `mcp.json` | MCP server definitions auto-loaded on agent construction (supports `defer_loading: true`) |
| `logs/` | one log per CLI process; often the fastest way to see what another session actually did |
| `workspace/` | long-term memory; standing rules in `users/<id>/AGENTS.md` (see below) |
| `skills/` | user-installed skills, one directory per skill with a `SKILL.md` |
| `projects/` | session transcripts as JSONL, partitioned per working directory |
| `supervision/` | durable `supervise` task states (`sv_*.json`) for multi-hour/day goals |
| `cache/peers/` | the live-session directory and mailboxes (`/list-agents`, cron delivery) |

Read these files directly when you need a fact about the current setup. Never
print an API key you read from them, and never write a key into a command line.

## Config concepts that do not change

- **Profiles.** `config.yaml` holds several named profiles; `active_profile`
  picks one. A profile carries provider, model, base URL, key, and optional
  tuning. Switching profiles switches all of it at once.
- **Precedence.** Shell environment beats `.env`, which beats `config.yaml`. A
  variable already set in the environment is never overwritten.
- **Main and auxiliary model.** The main model answers the user. The auxiliary
  model is the cheap one used for background work nobody is waiting on: memory
  extraction, context compression, and read-only `task` specialists. The
  `worker` role defaults to the current main model. A profile that
  omits the auxiliary block reuses the main model for both.
- **Permission tiers.** Tool access runs in one of three modes. The user can
  change it mid-session, so never assume the tier you started with is still in
  force; if a tool is refused, that is the answer, not a bug to work around.

## Changing yourself

Reading is files; changing is the `self_manage` tool. It edits `config.yaml`
and `.env`, reports and installs upgrades, and installs skills. Its own schema
lists the actions and is in front of you every turn, so it — not this page — is
where you look up what to pass.

- **Do not hand-edit `config.yaml` or invent a `pip` command.** Writing the file
  yourself loses the comment-preserving round trip; running `pip install -U`
  through `execute` skips the version check and the restart notice.
- **Keys never touch a command line, a log, or your reply.** `set_config` and
  `set_env` take them as arguments; `show` masks them on the way back.
- **`upgrade` needs `confirm=True`** and installs a new version. Say what
  changes before asking for that confirmation, and afterwards tell the user to
  restart the CLI — the running process keeps the old code.
- **Config edits land in the file immediately; the live session does not
  change.** A new model or tuning value applies on the next agent rebuild or
  restart, so say so rather than implying the switch already happened.
- **`/config` and `/upgrade` are the human's version of this tool.** Point the
  user at them when they want to drive; use the tool when you are the one doing
  it.

## Standing rules: AGENTS.md (not `self_manage`)

When the user says "remember: always X" / "from now on ..." / "never ...", that
is a **standing instruction**, not a config.yaml field and not a `save_memory`
fact. There is no dedicated tool: append a line with `apply_patch` (or
`write_file` if the file is missing).

| Scope | File | Who sees it |
|---|---|---|
| This user, every project | `~/.agentica/workspace/users/<user_id>/AGENTS.md` (CLI is `default`, so `~/.agentica/AGENTS.md` is also a symlink to `.../users/default/AGENTS.md`) | every later session of this user |
| This repository only | `<repo root>/AGENTS.md` | sessions started anywhere under that repo; the user may commit it |

The path of every file already in the system prompt appears as `<!-- /abs/path -->`
above it — reuse that path, do not guess. There is no workspace-root
`~/.agentica/workspace/AGENTS.md`. User rules live under
`users/<id>/AGENTS.md`; for the default CLI user only, `~/.agentica/AGENTS.md`
is a compatibility symlink to that same file.

**This session:** the user's request (and your write) are already in the
conversation history, so follow the rule for the rest of the turn/session
without waiting for the system prompt to change.
**Next session:** the AGENTS.md chain is read once at session start into the
system prompt, so the new line is there automatically.

Facts ("I am a data scientist", "the deploy target is X") still go to
`save_memory`. The MEMORY.md index (title + hook) is in the system prompt;
read the topic file or call `search_memory` for the body.

## Answering well

State which source you checked. "Per `agentica --help` on this machine" is
worth more than a confident paragraph, because the user's installed version is
the only version that matters. If `--help` and your memory disagree, `--help`
is right and your memory is stale.

To isolate multi-task, risky, or parallel edits in a git worktree of the
current repo, use the `worktree` skill. Scheduling unattended jobs is the
`cron` skill (the `cronjob` tool). Use `task(description, prompt)` for
execution and MCP data analysis (default `worker`), or
`task(..., subagent_type="explore")` for lightweight read-only investigation.
Use `execute(background=True)` for background commands.
