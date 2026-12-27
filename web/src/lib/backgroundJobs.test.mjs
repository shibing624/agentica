import assert from "node:assert/strict";
import test, { after } from "node:test";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const B = await vite.ssrLoadModule("/src/lib/backgroundJobs.ts");
after(() => vite.close());

const job = (id, status, started, finished = null) => ({
  id, status, started_at_ms: started, finished_at_ms: finished,
});

test("live jobs come first oldest-first, finished ones newest-first", () => {
  const ordered = B.orderJobs([
    job("old-done", "completed", 0, 10),
    job("live-late", "running", 50),
    job("new-done", "failed", 5, 40),
    job("live-early", "running", 20),
  ]);
  assert.deepEqual(ordered.map((j) => j.id), ["live-early", "live-late", "new-done", "old-done"]);
});

test("a finished job's duration stops at its finish time, a live one follows the clock", () => {
  assert.equal(B.jobDuration(job("a", "completed", 0, 8000), 999999), "8s");
  assert.equal(B.jobDuration(job("b", "running", 0), 185000), "3m 5s");
  assert.equal(B.jobDuration(job("c", "running", 0), 3720000), "1h 2m");
});

test("visibleJobBadgeCount shows live count when work is running, else settled count", () => {
  assert.equal(B.visibleJobBadgeCount(2, 5), 2);
  assert.equal(B.visibleJobBadgeCount(0, 3), 3);
  assert.equal(B.visibleJobBadgeCount(0, 0), 0);
});

test("worker approval state follows the exact run and clears on completion", () => {
  const run = { status: "running", agent_id: "sa_a", run_id: "r_2" };
  const approvals = [{ subagent: { agent_id: "sa_a", run_id: "r_1" } }, {}];
  assert.equal(B.subagentApproval(run, approvals), undefined);
  approvals.push({ subagent: { agent_id: "sa_a", run_id: "r_2" } });
  assert.equal(B.subagentApproval(run, approvals), approvals[2]);
  assert.equal(B.subagentApproval({ ...run, status: "completed" }, approvals), undefined);
});

test("subagents group live runs and clearable settled background runs", () => {
  const runs = [
    { run_id: "r_live", status: "running", background: true },
    { run_id: "r_fg", status: "completed", background: false, response: "inline done" },
    { run_id: "r_bg1", status: "completed", background: true, response: "bg done 1" },
    { run_id: "r_bg2", status: "error", background: true, response: "" },
  ];
  assert.equal(B.isLiveSubagent(runs[0]), true);
  assert.equal(B.isLiveSubagent(runs[2]), false);
  const { live, settled } = B.groupSubagents(runs, new Set(["r_bg2"]));
  assert.deepEqual(live.map(r => r.run_id), ["r_live"]);
  assert.deepEqual(settled.map(r => r.run_id), ["r_bg1"]);
  const inspecting = B.groupSubagents(runs, new Set(["r_bg2"]), runs[1]);
  assert.deepEqual(inspecting.settled.map(r => r.run_id), ["r_fg", "r_bg1"]);
  const linked = B.groupSubagents(runs, new Set(["r_bg2"]), runs[3]);
  assert.deepEqual(linked.settled.map(r => r.run_id), ["r_bg1", "r_bg2"]);
  assert.deepEqual(B.groupSubagents([], new Set(), runs[3]).settled, [runs[3]]);
  assert.deepEqual(B.groupSubagents([], new Set(), runs[0]).live, []);
});

test("pickDefaultBackgroundPane surfaces live subagents when they are the active work", () => {
  assert.equal(B.pickDefaultBackgroundPane({
    activeSv: 0, svCount: 1, liveSub: 1, subCount: 1, hasLiveJob: false, terminals: 1,
  }), "subagents");
  assert.equal(B.pickDefaultBackgroundPane({
    activeSv: 1, svCount: 1, liveSub: 0, subCount: 1, hasLiveJob: false, terminals: 1,
  }), "supervision");
  assert.equal(B.pickDefaultBackgroundPane({
    activeSv: 0, svCount: 0, liveSub: 0, subCount: 1, hasLiveJob: false, terminals: 0,
  }), "subagents");
});

test("parseBackgroundStart extracts id, num, pid, and log path from execute(background=True) receipt", () => {
  const parsed = B.parseBackgroundStart(
    "Started background command #3 (PID 74981, id: term_3).\nLog: /Users/me/.agentica/projects/default/x/background/20261111-term_3.log",
  );
  assert.deepEqual(parsed, {
    num: 3,
    pid: 74981,
    id: "term_3",
    logPath: "/Users/me/.agentica/projects/default/x/background/20261111-term_3.log",
  });
  assert.equal(B.parseBackgroundStart("hello world\n[Exit code: 0]"), null);
});

test("a finished job leaves the header once the next request begins; a running one stays", () => {
  const msgs = [
    { role: "user", ts: 100 },
    { role: "assistant", ts: 101 },
    { role: "user", ts: 500 },
  ];
  const start = B.currentRequestStartMs(msgs);
  assert.equal(start, 500);
  const done = job("prev-done", "completed", 120, 300);
  const doneNow = job("this-done", "completed", 520, 560);
  assert.deepEqual(B.settledInRequest([done, doneNow], start).map((j) => j.id), ["this-done"]);
  // Running jobs are not part of the settled list, so they are never filtered.
  assert.deepEqual(B.settledInRequest([done], B.currentRequestStartMs([{ role: "user", ts: 100 }])).map((j) => j.id), ["prev-done"]);
});

test("inspecting a report temporarily includes only its hidden terminal without undoing clear", () => {
  const old = job("term_1", "completed", 100, 150);
  const hidden = job("term_2", "failed", 300, 350);
  const recent = job("term_3", "completed", 400, 450);
  const rows = [recent, hidden, old];
  const cleared = new Set([hidden.id]);
  assert.deepEqual(B.settledInRequest(rows, 200, cleared, old.id), [recent, old]);
  assert.deepEqual(B.settledInRequest(rows, 200, cleared, hidden.id), [recent, hidden]);
  assert.deepEqual(B.settledInRequest(rows, 200, cleared, recent.id), [recent]);
  assert.deepEqual(B.settledInRequest(rows, 200, cleared), [recent]);
  assert.deepEqual(B.settledInRequest(rows, undefined, cleared), [recent, old]);
});

test("a job's report turn and a steer do not start a new request scope", () => {
  const msgs = [
    { role: "user", ts: 100 },
    { role: "user", ts: 400, steer: true },
    { role: "user", ts: 900, automated: true },
  ];
  assert.equal(B.currentRequestStartMs(msgs), 100);
  assert.equal(B.currentRequestStartMs([]), undefined);
  const j = job("a", "completed", 150, 300);
  assert.deepEqual(B.settledInRequest([j], undefined), [j]);
});

test("unwatched jobs are treated as live alongside running, while watch alert states are settled", () => {
  assert.equal(B.isLiveJob(job("r", "running", 10)), true);
  assert.equal(B.isLiveJob(job("u", "unwatched", 10)), true);
  for (const s of ["completed", "failed", "stopped", "lost", "stalled", "unknown"]) {
    assert.equal(B.isLiveJob(job(s, s, 10, 20)), false);
  }
  const ordered = B.orderJobs([
    job("l1", "lost", 10, 40),
    job("u1", "unwatched", 30),
    job("r1", "running", 20),
  ]);
  assert.deepEqual(ordered.map((j) => j.id), ["r1", "u1", "l1"]);
});

test("supervision history stays accessible without marking it as live", () => {
  const tasks = [
    { id: "sv_1", status: "running" },
    { id: "sv_2", status: "blocked" },
    { id: "sv_3", status: "completed" },
  ];
  const { active, history } = B.groupSupervision([...tasks, { id: 'sv_4', status: 'failed' }]);
  assert.deepEqual(active.map(t => t.id), ['sv_2', 'sv_1']);
  assert.deepEqual(history.map(t => t.id), ['sv_3', 'sv_4']);
  assert.equal(B.visibleJobBadgeCount(2, 5), 2);
  assert.equal(B.isLiveJob(job('a', 'stop_unknown', 5)), true);
});

test('stopped and force-killed tasks are history, unlike paused watches', () => {
  const tasks = ['stopped', 'killed', 'paused'].map(status => ({ id: status, status }));
  const { active, history } = B.groupSupervision(tasks);
  assert.deepEqual(history.map(t => t.status), ['stopped', 'killed']);
  assert.deepEqual(active.map(t => t.status), ['paused']);
});

test('clearing all history survives refetch without hiding active, resumed or newly finished tasks', () => {
  const history = Array.from({ length: 6 }, (_, i) => ({ id: `old-${i}`, status: i % 2 ? 'failed' : 'completed' }));
  const cleared = new Set(history.map(t => t.id));
  const { active, history: visible } = B.groupSupervision([
    ...history, { id: 'new', status: 'failed' }, { id: 'blocked', status: 'blocked' }, { id: 'paused', status: 'paused' },
  ], cleared);
  assert.deepEqual(visible.map(t => t.id), ['new']);
  assert.deepEqual(active.map(t => t.id), ['blocked', 'paused']);
  assert.equal(B.groupSupervision([{ id: 'old-1', status: 'running' }], cleared).active.length, 1);
});

test('monitor rows respect session scope, terminal facts, and watch health', () => {
  const jobs = new Map([['term_1', { ...job('term_1', 'running', 5), telemetry: { health: 'unreachable' } }]]);
  const task = { session_id: 'a', monitor_status: {}, monitors: [{ id: 'term_1', session_id: 'b' }] };
  assert.equal(B.monitorRows(task, jobs)[0].job, undefined);
  task.monitors[0].session_id = 'a';
  assert.equal(B.monitorRows(task, jobs)[0].status, 'lost');
  task.monitor_status.term_1 = 'completed';
  assert.equal(B.monitorRows(task, jobs)[0].status, 'completed');
  assert.equal(B.monitorRows(task, new Map())[0].status, 'completed');
});

test('supervision tool result supports snapshots, lists and truncated history', () => {
  const task = { id: 'sv_1', status: 'paused', name: 'demo', monitors: [], events: [], monitor_status: {} };
  assert.deepEqual(B.supervisionSnapshots(JSON.stringify({success:true, task})), [task]);
  assert.deepEqual(B.supervisionSnapshots(JSON.stringify({success:true, tasks:[task]})), [task]);
  assert.equal(B.supervisionSnapshots(JSON.stringify({success:true, linked_record:false, task})), null);
  assert.equal(B.supervisionSnapshots('{"success":true,"task":'), null);
  assert.equal(B.supervisionSnapshots('{"success":false}'), null);
});

test("supervision events ignore bookkeeping and keep newest first for ties", () => {
  const task = {
    events: [
      { kind: "created", summary: "created", at_ms: 1 },
      { kind: "resource_available", summary: "gpu free", at_ms: 2 },
      { kind: "milestone", at_ms: 2 },
      { kind: "attached", at_ms: 3 },
    ],
  };
  assert.deepEqual(B.supervisionEvents(task).map(e => e.kind), ['milestone', 'resource_available']);
  assert.equal(task.events[0].kind, 'created');
});

test("partitionMonitorRows puts active and newest monitors first and pickSupervisionAlert ignores stale resolved failures", () => {
  const jobs = new Map([
    ["term_90", job("term_90", "running", 90)],
  ]);
  const subagents = [
    { agent_id: "sa_abc", run_id: "r_1", status: "running", label: "Audit worker" },
  ];
  const task = {
    session_id: "s1",
    status: "running",
    monitor_status: { term_6: "failed", term_50: "completed", term_80: "completed" },
    monitors: [
      { id: "term_6", kind: "watch", session_id: "s1", attached_at_ms: 600 },
      { id: "term_50", kind: "watch", session_id: "s1", attached_at_ms: 5000 },
      { id: "term_80", kind: "watch", session_id: "s1", attached_at_ms: 8000 },
      { id: "term_90", kind: "watch", session_id: "s1", attached_at_ms: 9000 },
      { id: "sa_abc", kind: "subagent", session_id: "s1", attached_at_ms: 9500 },
    ],
  };
  const rows = B.monitorRows(task, jobs, subagents);
  const { active, settled } = B.partitionMonitorRows(rows);
  assert.deepEqual(active.map(r => r.monitor.id), ["sa_abc", "term_90"]);
  assert.deepEqual(settled.map(r => r.monitor.id), ["term_80", "term_50", "term_6"]);
  assert.equal(active[0].subagent?.agent_id, "sa_abc");
  // Old resolved failure term_6 must not hijack the running task alert badge.
  assert.equal(B.pickSupervisionAlert(rows, "running"), undefined);
  // But if the task itself is failed, surface the most recent failed monitor.
  assert.equal(B.pickSupervisionAlert(rows, "failed")?.monitor.id, "term_6");
});

test("stableSubagentLabel keeps the first-run title across follow-ups", () => {
  const runs = [
    { agent_id: "sa_1", label: "inspect bug", task: "inspect bug thoroughly", started_ms: 10 },
    { agent_id: "sa_1", label: "fix it", task: "apply the minimal fix", started_ms: 40 },
    { agent_id: "sa_2", label: "other", task: "other", started_ms: 20 },
  ];
  assert.equal(B.stableSubagentLabel(runs, "sa_1", "sa_1"), "inspect bug");
  assert.equal(B.stableSubagentLabel(runs, "sa_missing", "fallback"), "fallback");
});
