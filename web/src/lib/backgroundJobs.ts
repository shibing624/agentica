import type { BackgroundJob, SubagentDetail, SubagentRun, SupervisionTask } from "../api";
import type { ApprovalRequest } from "../store";

export const isLiveJob = (job: BackgroundJob) =>
  job.status === "running" || job.status === "unwatched" || job.status === "stop_unknown";

export const isLiveSubagent = (run: Pick<SubagentRun, "status" | "response">) =>
  run.response == null && ["queued", "running", "stopping"].includes(run.status);

function matchesApproval(run: SubagentDetail, { subagent }: ApprovalRequest) {
  return run.status === "running" && subagent?.agent_id === run.agent_id && subagent.run_id === run.run_id;
}

export const subagentApproval = (run: SubagentDetail, approvals: readonly ApprovalRequest[] = []) =>
  approvals.find(req => matchesApproval(run, req));

/** A delegated approval has its own decision id. Only expand the corresponding parent row. */
export function approvalRowId(req?: ApprovalRequest, runs?: readonly SubagentRun[]) {
  if (!req?.subagent) return req?.toolCallId;
  return runs?.find(run => matchesApproval(run, req))?.parent_call_id ?? undefined;
}

/** Same child keeps the first-run title; later follow-ups must not rename it. */
export function stableSubagentLabel(
  runs: ReadonlyArray<Pick<SubagentRun, "agent_id" | "label" | "task" | "started_ms">>,
  agentId: string,
  fallback = "",
): string {
  const first = runs
    .filter((row) => row.agent_id === agentId)
    .sort((a, b) => (a.started_ms || 0) - (b.started_ms || 0))[0];
  const line = (first?.label || first?.task || fallback).split("\n", 1)[0]?.trim();
  return line || fallback;
}

export function groupSubagents(runs: ReadonlyArray<SubagentRun>, dismissed?: ReadonlySet<string>, inspecting?: SubagentDetail | null) {
  const live: SubagentRun[] = [];
  const settled: SubagentDetail[] = [];
  const selected = (r: SubagentDetail) => r.run_id === inspecting?.run_id && r.agent_id === inspecting?.agent_id;
  for (const r of runs) {
    if (isLiveSubagent(r)) {
      live.push(r);
    } else if (selected(r) || (r.background && !dismissed?.has(r.run_id))) {
      settled.push(r);
    }
  }
  // Inspect a retired run without adding it back to the live session feed.
  if (inspecting && !isLiveSubagent(inspecting) && !runs.some(selected)) settled.push(inspecting);
  return { live, settled };
}

export type BackgroundPane = "supervision" | "subagents" | "terminals";

export function pickDefaultBackgroundPane({
  activeSv, svCount, liveSub, subCount, hasLiveJob, terminals,
}: {
  activeSv: number; svCount: number; liveSub: number; subCount: number; hasLiveJob: boolean; terminals: number;
}): BackgroundPane {
  if (liveSub > 0 && !activeSv && !hasLiveJob) return "subagents";
  if (svCount > 0 && (activeSv || (!hasLiveJob && !liveSub && !terminals))) return "supervision";
  if (terminals > 0 && (hasLiveJob || !subCount)) return "terminals";
  if (subCount > 0) return "subagents";
  if (svCount > 0) return "supervision";
  return "terminals";
}

/** Live jobs oldest-first, then finished ones newest-first (tie-broken by start). */
export function orderJobs(jobs: BackgroundJob[]): BackgroundJob[] {
  return [...jobs].sort((a, b) => {
    if (isLiveJob(a) !== isLiveJob(b)) return isLiveJob(a) ? -1 : 1;
    if (isLiveJob(a)) return a.started_at_ms - b.started_at_ms;
    const diff = (b.finished_at_ms ?? b.started_at_ms) - (a.finished_at_ms ?? a.started_at_ms);
    return diff !== 0 ? diff : a.started_at_ms - b.started_at_ms;
  });
}

/** Elapsed time in at most two adjacent units: 8s, 3m 5s, 1h 2m. */
export function jobDuration(job: BackgroundJob, now: number): string {
  const total = Math.max(0, Math.floor(((job.finished_at_ms ?? now) - job.started_at_ms) / 1000));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor(total / 60) % 60;
  if (hours) return `${hours}h ${minutes}m`;
  if (minutes) return `${minutes}m ${total % 60}s`;
  return `${total}s`;
}

/** Header badge count (dsh style): live count while work runs, else visible settled count. */
export function visibleJobBadgeCount(liveCount: number, settledCount: number): number {
  return liveCount || settledCount;
}

export function groupSupervision(tasks: SupervisionTask[], cleared?: ReadonlySet<string>) {
  const active: SupervisionTask[] = [], history: SupervisionTask[] = [];
  for (const t of tasks) {
    if (["completed", "failed", "stopped", "killed"].includes(t.status)) {
      if (!cleared?.has(t.id)) history.push(t);
    } else {
      active.push(t);
    }
  }
  active.sort((a, b) => Number(b.status === "blocked") - Number(a.status === "blocked"));
  return { active, history };
}

export function supervisionEvents(task: SupervisionTask) {
  return task.events.filter(e => e.kind !== "created" && e.kind !== "attached")
    .reverse().sort((a, b) => b.at_ms - a.at_ms);
}

const SETTLED_MONITOR_STATUSES = new Set([
  "completed", "failed", "stopped", "killed", "paused",
  "error", "cancelled", "interrupted", "timeout", "max_turns", "tool_call_limit", "truncated",
]);
const ACTIVE_ALERT_STATUSES = new Set(["lost", "stalled", "unknown", "stop_unknown", "unwatched"]);
const FAILED_STATUSES = new Set(["failed", "killed", "error", "timeout", "max_turns", "tool_call_limit", "truncated"]);

export type MonitorRow = {
  monitor: SupervisionTask["monitors"][number];
  job?: BackgroundJob;
  subagent?: SubagentRun;
  status?: string;
};

export function monitorRows(
  task: SupervisionTask,
  jobs: ReadonlyMap<string, BackgroundJob>,
  subagents?: ReadonlyArray<SubagentRun>,
): MonitorRow[] {
  return task.monitors.map(m => {
    const isSubagent = m.kind === "subagent" || m.id.startsWith("sa_") || m.id.startsWith("r_") || m.id.startsWith("run_");
    // term_N is local to a session, not a globally unique job id.
    const job = !isSubagent && (!m.session_id || m.session_id === task.session_id) ? jobs.get(m.id) : undefined;
    const subagent = isSubagent && subagents
      ? subagents.find(r => r.agent_id === m.id || r.run_id === m.id)
      : undefined;
    const health = job?.status === "running" ? job.telemetry?.health : undefined;
    const status = task.monitor_status[m.id] ?? (health === "unreachable" ? "lost" : health ?? job?.status ?? subagent?.status);
    return { monitor: m, job, subagent, status };
  });
}

/** Split monitor rows into active and settled groups, both ordered newest-first. */
export function partitionMonitorRows(rows: ReadonlyArray<MonitorRow>) {
  const indexed = rows.map((row, idx) => ({ row, idx }));
  indexed.sort((a, b) => {
    const tsDiff = (b.row.monitor.attached_at_ms ?? 0) - (a.row.monitor.attached_at_ms ?? 0);
    return tsDiff !== 0 ? tsDiff : b.idx - a.idx;
  });
  const active: MonitorRow[] = [];
  const settled: MonitorRow[] = [];
  for (const { row } of indexed) {
    if (row.status && SETTLED_MONITOR_STATUSES.has(row.status)) settled.push(row);
    else active.push(row);
  }
  return { active, settled };
}

/** Surface only live/unsettled alerts or the latest failure when relevant, never a 2-week-old resolved failure. */
export function pickSupervisionAlert(rows: ReadonlyArray<MonitorRow>, taskStatus: SupervisionTask["status"]): MonitorRow | undefined {
  const { active, settled } = partitionMonitorRows(rows);
  const liveAlert = active.find(r => r.status && ACTIVE_ALERT_STATUSES.has(r.status));
  if (liveAlert) return liveAlert;
  if (taskStatus === "failed" || taskStatus === "blocked" || taskStatus === "killed") {
    return settled.find(r => r.status && FAILED_STATUSES.has(r.status));
  }
  // If the very latest attached monitor (across active + settled) just failed, still surface it.
  const newest = [...rows].reverse().sort((a, b) => (b.monitor.attached_at_ms ?? 0) - (a.monitor.attached_at_ms ?? 0))[0];
  if (newest?.status && FAILED_STATUSES.has(newest.status)) return newest;
  return undefined;
}

/** A transcript is a snapshot, never a source of live job or stop controls. */
export function supervisionSnapshots(text: string): SupervisionTask[] | null {
  try {
    const result = JSON.parse(text);
    if (!result?.success || result.linked_record === false) return null;
    const tasks = result.task ? [result.task] : result.tasks;
    return Array.isArray(tasks) && tasks.every(t => typeof t?.id === "string" && typeof t.name === "string"
      && Array.isArray(t.monitors) && Array.isArray(t.events) && t.monitor_status) ? tasks : null;
  } catch { return null; } // A truncated tool result still has its raw text view.
}

/** When the latest request a person wrote began. Automated turns (a job's own
 *  report, another session's message) and mid-run steers are not new requests,
 *  so a job's report arriving does not start a fresh scope. */
export function currentRequestStartMs(
  msgs: ReadonlyArray<{ role: string; ts?: number; automated?: boolean; steer?: boolean }>,
): number | undefined {
  for (let i = msgs.length - 1; i >= 0; i--) {
    const m = msgs[i];
    if (m.role === "user" && !m.automated && !m.steer) return m.ts;
  }
  return undefined;
}

/** Finished jobs belong to the request that started them: once the next request
 *  begins, they leave the header. Running jobs are never dropped, whichever
 *  request started them, so they stay visible and stoppable. */
export function settledInRequest<T extends { id: string; started_at_ms: number }>(
  settled: T[],
  requestStartMs: number | undefined,
  cleared?: ReadonlySet<string>,
  inspecting?: string | null,
): T[] {
  return settled.filter(j => j.id === inspecting || (
    !cleared?.has(j.id) && (requestStartMs === undefined || j.started_at_ms >= requestStartMs)
  ));
}

const BG_START_RE = /^Started background command #(\d+)\s+\(PID\s+(\d+),\s*id:\s*([A-Za-z0-9_-]+)\)\.(?:\s*\nLog:\s*(.+))?/m;

export type ParsedBackgroundStart = {
  num: number;
  pid: number;
  id: string;
  logPath: string;
};

/** A terminal id can be reused after a restart; match the original receipt too. */
export function terminalForReceipt(jobs: BackgroundJob[] | undefined, id: string, num: number, logPath: string) {
  return jobs?.find(job => job.id === id && job.num === num && (!logPath || job.log_path === logPath));
}

/** Parse `execute(..., background=True)` launch receipt from tool result text. */
export function parseBackgroundStart(resultText: string): ParsedBackgroundStart | null {
  if (!resultText) return null;
  const m = BG_START_RE.exec(resultText.trim());
  if (!m) return null;
  return {
    num: Number(m[1]),
    pid: Number(m[2]),
    id: m[3],
    logPath: (m[4] || "").trim(),
  };
}
