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

test("supervision tasks are counted separately from background terminal jobs", () => {
  const tasks = [
    { id: "sv_1", status: "running" },
    { id: "sv_2", status: "blocked" },
    { id: "sv_3", status: "completed" },
  ];
  assert.equal(B.visibleSupervisionCount(tasks), 2);
  assert.equal(B.visibleJobBadgeCount(0, 0, tasks), 2);
  assert.equal(B.visibleJobBadgeCount(2, 5, tasks), 4);
});

test("latest supervision event ignores creation bookkeeping", () => {
  const task = {
    events: [
      { kind: "created", summary: "created", at_ms: 1 },
      { kind: "resource_available", summary: "gpu free", at_ms: 2 },
    ],
  };
  assert.equal(B.latestSupervisionEvent(task).kind, "resource_available");
  assert.equal(B.supervisionStatusLabel({ status: "running", next_review_at_ms: 3000 }, 1000), "running · review in 2s");
});
