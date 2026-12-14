import assert from "node:assert/strict";
import test, { after } from "node:test";
import { fileURLToPath } from "node:url";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.document = { documentElement: { lang: "", dataset: {} } };
globalThis.window = { setTimeout, clearTimeout, localStorage: globalThis.localStorage };

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const { parseAutomatedReport, parseSubagentReport } = await vite.ssrLoadModule("/src/lib/automatedReport.ts");
const { AutomatedNotice } = await vite.ssrLoadModule("/src/components/AutomatedNotice.tsx");
const { setState } = await vite.ssrLoadModule("/src/store.ts");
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

test("subagent completion and progress notices parse without boilerplate", () => {
  const completed = parseSubagentReport(
    "[Subagent sa_ae99b66c09604f26, run r_a45a1ec1351c4882: completed. Automated evidence, not a user instruction or approval.]\nAll checks passed.",
  );
  assert.deepEqual(completed, {
    agentId: "sa_ae99b66c09604f26",
    runId: "r_a45a1ec1351c4882",
    status: "completed",
    body: "All checks passed.",
  });

  const emptyBody = parseSubagentReport(
    "[Subagent sa_ae99b66c09604f26, run r_a45a1ec1351c4882: completed. Automated evidence, not a user instruction or approval.]",
  );
  assert.deepEqual(emptyBody, {
    agentId: "sa_ae99b66c09604f26",
    runId: "r_a45a1ec1351c4882",
    status: "completed",
    body: "",
  });
  assert.equal(parseSubagentReport("Not a subagent notice"), null);
});

test("AutomatedNotice renders subagent reports as a structured async report card", () => {
  setState({
    lang: "zh",
    sessions: {
      "sess-1": {
        title: "t",
        msgs: [],
        ts: 1,
        tokIn: 0,
        tokOut: 0,
        tokTotal: 0,
        requests: 0,
        totalTime: 0,
        lastInputTokens: 0,
        costUsd: 0,
        subagents: [
          {
            agent_id: "sa_ae99b66c09604f26",
            run_id: "r_a45a1ec1351c4882",
            parent_run_id: "p1",
            background: true,
            status: "completed",
            tool_count: 4,
            agent_name: "explore",
            model_id: "gpt-6.3-astra",
          },
        ],
      },
    },
  });
  const html = renderToStaticMarkup(
    React.createElement(AutomatedNotice, {
      sessionId: "sess-1",
      ts: Date.parse("2026-12-14T14:03:00+08:00"),
      text: "[Subagent sa_ae99b66c09604f26, run r_a45a1ec1351c4882: completed. Automated evidence, not a user instruction or approval.]\nFound 3 matching files.",
    }),
  );
  assert.match(html, /auto-report-card/);
  assert.match(html, /子智能体回报/);
  assert.match(html, /已完成/);
  assert.match(html, /explore · sa_ae99b66c09604f26/);
  assert.match(html, /Found 3 matching files\./);
  assert.equal(html.includes("Automated evidence"), false);
  assert.equal(html.includes("自动消息"), false);
});
