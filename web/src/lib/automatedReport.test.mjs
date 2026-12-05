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
const { parseAutomatedReport } = await vite.ssrLoadModule("/src/lib/automatedReport.ts");
after(() => vite.close());

const GUIDANCE = "<automatic_report>\n"
  + "Automatic report: a command you started in the background has finished. "
  + "No reply is needed unless the work depends on this. Continue what you "
  + "were doing; if nothing was in flight, stop here.\n"
  + "</automatic_report>";

const SINGLE = [
  "[Background terminal #62 (term_62) finished: exit 0 after 6h3m19s]",
  "Command: cd /repo && pytest -q",
  "Log: /tmp/term_62.log",
  "",
  "Output tail (last 20 lines):",
  "30 passed in 1.2s",
  "",
  GUIDANCE,
].join("\n");

const WATCHED = [
  "[Background terminal #7 (term_7) unwatched: exit 0 after 2m]",
  "Command: agentica watch",
  "Log: /tmp/term_7.log",
  "",
  "The watchdog lost the process; the log is the only record of it.",
  "",
  GUIDANCE,
].join("\n");

const BATCH = [
  "[4 background terminals finished]",
  "- #1 (term_1) finished: exit 0 after 2m — pytest -q",
  "  Log: /tmp/term_1.log",
  "- #2 (term_2) failed: exit 1 after 3m — make build",
  "",
  "  Output tail (#2, last 15 lines):",
  "step 1 ok",
  "error: boom",
  "  Log: /tmp/term_2.log",
  "- #3 (term_3) stopped: SIGTERM after 1m — sleep 100",
  "  Log: /tmp/term_3.log",
  "- #4 (term_4) failed: exit 2 after 5s — npm test",
  "",
  "  Output tail (#4, last 15 lines):",
  "assertion failed",
  "  Log: /tmp/term_4.log",
  "",
  GUIDANCE,
].join("\n");

test("a single report keeps its facts and drops the model guidance", () => {
  const report = parseAutomatedReport(SINGLE);
  assert.equal(report.jobs.length, 1);
  assert.deepEqual(report.jobs[0], {
    num: "62",
    id: "term_62",
    status: "finished",
    detail: "exit 0",
    elapsed: "6h3m19s",
    command: "cd /repo && pytest -q",
    log: "/tmp/term_62.log",
    note: "",
    tail: "30 passed in 1.2s",
  });
  assert.equal(JSON.stringify(report).includes("No reply is needed"), false);
});

test("a watch note between the log and the tail is kept", () => {
  const job = parseAutomatedReport(WATCHED).jobs[0];
  assert.equal(job.status, "unwatched");
  assert.equal(job.note, "The watchdog lost the process; the log is the only record of it.");
  assert.equal(job.tail, "");
});

test("a batch report keeps unindented multi-line tails per job and its log path", () => {
  const jobs = parseAutomatedReport(BATCH).jobs;
  assert.deepEqual(jobs.map((job) => [job.num, job.status, job.command, job.log]), [
    ["1", "finished", "pytest -q", "/tmp/term_1.log"],
    ["2", "failed", "make build", "/tmp/term_2.log"],
    ["3", "stopped", "sleep 100", "/tmp/term_3.log"],
    ["4", "failed", "npm test", "/tmp/term_4.log"],
  ]);
  assert.equal(jobs[0].tail, "");
  assert.equal(jobs[1].tail, "step 1 ok\nerror: boom");
  assert.equal(jobs[1].detail, "exit 1");
  assert.equal(jobs[3].tail, "assertion failed");
});

test("anything that is not a background report stays a plain notice", () => {
  assert.equal(parseAutomatedReport("Another session says hello."), null);
  assert.equal(parseAutomatedReport(""), null);
  assert.equal(parseAutomatedReport("[Something else]\nbody"), null);
});
