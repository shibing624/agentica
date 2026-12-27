---
name: long-running-jobs
description: >-
  Launch, monitor, and coordinate long-running or detached jobs (model
  training, evals, benchmarks, servers, remote SSH/cluster queues, multi-hour
  pipelines) using tmux/nohup/setsid, `agentica watch`, and durable `supervise`
  state. Load BEFORE starting or monitoring any job longer than a single turn
  or that must survive session/Gateway restarts — instead of foreground sleep
  loops or minute-level cron polling.
metadata:
  version: "2.2"
---

# Long-running jobs

## Which tool

Choose by **goal lifespan and structure**, not by how many `term_N` processes exist right now:

| Situation | Do |
|---|---|
| Single-shot command owned by Agentica (minutes; ending with the session is fine; just wait for exit) | `execute(background=True)` |
| Standalone detached job (`tmux`, `nohup`/`setsid`, `ssh`, queue) where the whole goal is just "notify me when this one job finishes" | Launch detached with foreground `execute`, then `execute(background=True)` an `agentica watch` (survives Gateway restarts) |
| Multi-phase, multi-job, or multi-hour/day goal that should survive compaction or restarts with goal + milestones + logs — **even if only one aggregated `agentica watch` is running right now** | `supervise(action="create", ..., monitor_ids=["term_N"])` (or `attach` right after starting each `term_N` / `sa_...` / `r_...`) |
| The very next step of this turn needs a background id's result | `wait(id)` |

`wait` only blocks on an id that `execute(background=True)` returned; it cannot reach a pid, a tmux session or another host. Without a next
step that needs the result, do not `wait`: end the turn, the report arrives on
its own.

**Prefer `agentica watch` over a hand-written `while ...; sleep` loop** when
restart survival or `supervise` tracking matters: `agentica watch` is automatically
re-attached after an `agentica-gateway` restart and handles probe failures (`75`),
stalls (`76`), and unknown results (`124`) without misclassifying SSH hiccups.
If you need custom multi-command bash logic and still want Gateway-restart
persistence, put that logic in small scripts and run `agentica watch --done ...`.
Do not use `task` or
`write_todos` for durable monitoring: workers and read-only specialists live
in this process, `write_todos` tracks this conversation, and `supervise` is the
long-running task state.

## agentica watch

```
agentica watch --done CMD [--progress CMD] [--result CMD] [--interval SECONDS] [--stall-seconds SECONDS]
```

Each option is a shell command, judged by exit code only:

- `--done`: exit 0 = the job has finished, 1 = still running, anything else =
  the check itself failed (ssh down, timeout). A failed check is retried, never
  read as the job failing; after 10 in a row the watch exits 75: lost contact,
  the job may still be running.
- `--progress`: prints recent output; its last line is the progress shown on
  the card.
- `--result`: runs once after `--done`; its output goes into the report and its
  exit code is the job's. Without it, a finished job reports exit 0. If this
  check times out, the watch exits 124 and the log says the job finished but
  its exit code is unknown — that is not lost contact, and not the job's code.
- `--stall-seconds`: optional; if `--progress` prints no new lines for N
  seconds while still running, exit 76 (stalled) so the session wakes up early.
  When `--done` recovers after temporary probe failures, the stall timer is not
  reset until `--progress` emits new lines — so a probe outage longer than
  `--stall-seconds` can trigger exit 76 on the first recovered tick if no new
  output arrived meanwhile.
- `--structured`: optional mode for progress probes that print one JSON object
  with `completed` and optional `total`, `eta_seconds`, `metrics`, `event` and
  stable `event_id`. Structured watches keep running across stall/contact-loss
  incidents and write compact telemetry into their background record; terminal
  completion is still reported only when `--done` finishes. Use it when a
  supervised task needs progress cards or event-driven review without hourly LLM
  cron polling.

Structured progress example:

```
agentica watch \
  --structured \
  --interval 300 \
  --stall-seconds 1800 \
  --done 'ssh gpu "test -f /w/run.exit && exit 0; exit 1"' \
  --progress 'ssh gpu "cat /w/progress.json"' \
  --result 'ssh gpu "tail -n 30 /w/run.log; exit $(cat /w/run.exit)"'
```

The progress JSON is a protocol, not a log parser. Make the producer write a
real JSON object such as:

```
{"completed": 320, "total": 1000, "metrics": {"score": 0.72}}
```

If it needs to wake the supervisor for a milestone/resource event, include an
`event` from `milestone`, `resource_available`, `metric_anomaly`, or `blocked`
and a stable `event_id` so retries do not duplicate the event.

## supervise

Use `supervise` for a durable goal that spans multiple phases, jobs, compactions, or restarts — including when a single aggregated `agentica watch` tracks one stage (e.g. a 16-GPU phase of a 24-hour experiment).

**`supervise` is a passive state ledger, not a timer.** It persists goal, attached monitors, milestones, and `.events.jsonl` across compacts/restarts and updates the UI card. It does **not** automatically wake the model on `review_interval_seconds`; `notify` and `budget` are advisory metadata only. Only add a low-frequency `cronjob` if you genuinely need a scheduled safety check.

Typical sequence:

1. `supervise(action="create", name="...", goal="...", monitor_ids=["term_83"])` — you can pass existing `term_N` / `sa_...` / `r_...` directly on `create` (or omit `monitor_ids` and attach right after launch).
2. Start the jobs / watches with `execute(background=True)` (or background subagents with `task(background=True)`).
3. `supervise(action="attach", task_id="sv_...", monitor_ids=["term_83", "term_84"])` (or single `monitor_id="..."`, optional `kind="watch"|"command"|"subagent"` and `label`). `kind` and `label` are auto-inferred from the linked job/subagent if omitted.
4. Let structured watches update the task card, or add explicit events with
   `supervise(action="event", kind="milestone" | "blocked" | "resource_available", ...)`.
5. Inspect status with `supervise(action="get", task_id="sv_...", monitor_filter="active"|"failed"|"all")` (returns a compact active-first, newest-first digest + greppable `state` and `events.jsonl` file paths). Query deep history with `supervise(action="events", task_id="sv_...", kind="milestone", search="...", limit=20)` or `grep` on `.events.jsonl`. Remove obsolete/ghost monitors with `supervise(action="detach", task_id="sv_...", monitor_id="...")`.
6. For a task-level watcher, use `agentica supervise done sv_...` or
   `agentica supervise status sv_...` in
   `agentica watch --done`; do not import `agentica.supervision.store` in shell
   commands.
7. When the whole goal is truly done, call `supervise(action="complete", ...)`
   or `supervise(action="fail", ...)`.

Optional metadata: `notify` (`silent`, `exception`, `milestone`, `digest`) and
`review_interval_seconds` (default 21600s, min 300s) are stored for display
and due-timestamp tracking only — they do not suppress notifications or wake the
model. Normal progress belongs in the supervision state/card, not in a chat
reply every few minutes.

Shell scripts and `agentica watch --done` use the public CLI, not Python imports:

```
agentica supervise status sv_abc123def456 --json
agentica supervise done sv_abc123def456
agentica watch --done "agentica supervise done sv_abc123def456" --progress "..."
```

`status` exits 0 only when the task status is in `--exit-when` (default:
`completed,failed,stopped,killed`), exits 1 on a non-match, and exits 2 when the
task is missing. `done` is the quiet shortcut for watch probes. Terminal does
not mean successful: distinguish `stopped` (requested stop, SIGINT or SIGTERM)
from `killed` (SIGKILL, e.g. 137; check for OOM before attributing a cause)
and `failed` (program error). Stopping only a watch pauses monitoring; it says
nothing about the remote job. Check the event's `payload.exit_code` and logs.

## Launch so the end is checkable

The job must leave a marker even when it crashes:

```
execute(command="tmux new-session -d -s train 'python train.py > train.log 2>&1; echo $? > train.exit'")
execute(
    command="agentica watch --done 'test -f train.exit' --progress 'tail -n 3 train.log' --result 'tail -n 30 train.log; exit $(cat train.exit)'",
    description="训练 Qwen 7B",
    background=True,
)
```

On another machine over ssh, map "running" to exit 1 explicitly (ssh's own
failure is 255, which counts as a failed check and is retried):

```
execute(command="ssh gpu 'cd /w && setsid nohup sh -c \"python train.py > run.log 2>&1; echo \\$? > run.exit\" >/dev/null 2>&1 < /dev/null &'")
execute(
    command="agentica watch --interval 60 --done \"ssh gpu 'test -f /w/run.exit && exit 0; exit 1'\" --progress \"ssh gpu 'tail -n 3 /w/run.log'\" --result \"ssh gpu 'tail -n 30 /w/run.log; exit \\$(cat /w/run.exit)'\"",
    description="GPU 训练",
    background=True,
)
```

A job you did not start: pick whatever marks it done
(`--done 'tmux has-session -t x && exit 1 || exit 0'`, a queue status) and
watch it the same way. With no exit-code marker, leave out `--result`.

## Hand-written `while` background loop (fallback)

A plain `execute(background=True)` `while true; do ...; sleep N; done` loop is
acceptable when you need ad-hoc bash logic across multiple checks in one
background terminal, **with one key trade-off**: `agentica-gateway` stops plain
`command` children (`SIGTERM`, `stop_requested=true`) on shutdown and does **not**
auto-reattach them after restart (if attached to `supervise`, that monitor
becomes `stopped`).

If you write a `while` monitor, follow this pattern:

1. **Keep the real work detached** on the target host (`tmux` / `setsid` /
   `nohup`), never inline inside the poll loop, so stopping or restarting the
   watcher never kills the job.
2. **Guard every probe**: use explicit `RUN` vs `DONE` markers, tolerate
   transient SSH/command errors (`|| true`), strip `\r`, and bound output size
   (`tail -n`). Never treat an empty or failed SSH check as completion.
3. **Exit cleanly on completion**: `break` once the `DONE` condition is confirmed,
   and sleep `60–300s` between polls.

```bash
while true; do
  OUT=$(ssh gpu "if pgrep -f run_train.sh >/dev/null; then echo RUN; else echo DONE; fi; tail -n 5 /w/train.log 2>/dev/null" 2>&1 | tr -d '\r' || true)
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') ==="
  echo "$OUT" | tail -n 8
  if echo "$OUT" | grep -q "^DONE$"; then
    break
  fi
  sleep 180
done
```

For anything that must survive a Gateway restart (especially when attached to
`supervise`), prefer `agentica watch`.

## What to tell the user

- Exit 75 means the checks lost contact, not that the job failed. Say the link
  is down and the job may still be running.
- Stopping the watch (the user's Stop, the session ending) never touches the
  job. Stopping the job is its own command (`tmux kill-session -t train`,
  `ssh gpu 'kill -- -<pgid>'`).
- Exit 76 means `--progress` produced no new lines for `--stall-seconds`; the
  job itself was not stopped. Check the remote process/logs and re-attach.
- If `--result` runs and the remote command itself exits `75`, `76`, or `124`,
  structured `watch_outcome` keeps it reported as the job's real exit code
  rather than a watch alert.
- Gateway restarts automatically reconcile and re-attach saved `agentica watch`
  jobs; in standalone CLI, inspect persisted jobs anytime via `agentica jobs`
  (or `agentica jobs --json`).
- A supervised watch belongs to both the background job list and the supervision
  task. The background job remains the terminal/process view; supervision is the
  compact task state used for long goals.

If the user keeps a wrapper that launches, re-attaches and stops jobs on their
machines, launch and stop with it, and give its checks to `agentica watch`.
