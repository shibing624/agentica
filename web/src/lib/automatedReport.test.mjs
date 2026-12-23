import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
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
const { AutomatedJobDetail, AutomatedNotice } = await vite.ssrLoadModule("/src/components/AutomatedNotice.tsx");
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

test("a terminal report links the session's matching record separately from the disclosure", () => {
  const job = { id: "term_62", num: 62, log_path: "/tmp/term_62.log" };
  setState({ lang: "zh", bgJobsBySession: { demo: [job], other: [{ ...job, log_path: "/tmp/another.log" }] } });
  const render = sessionId => renderToStaticMarkup(React.createElement(AutomatedNotice, { sessionId, text: SINGLE }));
  const html = render("demo");
  assert.match(html, /后台终端回报/);
  assert.match(html, /aria-expanded="false"[^>]*>.*<\/button>.*<button[^>]*title="后台终端 · term_62"[^>]*>#62 · term_62/);
  for (const session of ["other", "missing"]) {
    const unlinked = render(session);
    assert.match(unlinked, /#62 · term_62/);
    assert.doesNotMatch(unlinked, /title="后台终端 · term_62"/);
  }
});

test("each batch detail links its own terminal, including failed jobs", () => {
  const jobs = parseAutomatedReport(BATCH).jobs;
  setState({ lang: "zh", bgJobsBySession: { demo: jobs.map(j => ({ id: j.id, num: Number(j.num), log_path: j.log })) } });
  const header = renderToStaticMarkup(React.createElement(AutomatedNotice, { sessionId: "demo", text: BATCH }));
  assert.match(header, /4 个终端/);
  for (const job of jobs) {
    const html = renderToStaticMarkup(React.createElement(AutomatedJobDetail, { sessionId: "demo", job, showHeader: true }));
    assert.ok(html.includes(`title="后台终端 · ${job.id}"`));
    assert.ok(header.includes(`title="后台终端 · ${job.id}"`));
  }
  setState({ bgJobsBySession: {} });
});

test("a single report keeps its facts and drops the model guidance", () => {
  const report = parseAutomatedReport(SINGLE);
  assert.equal(report.jobs.length, 1);
  assert.deepEqual(report.jobs[0], {
    num: "62",
    id: "term_62",
    status: "finished",
    detail: "exit 0",
    elapsed: "6h3m19s",
    description: "",
    command: "cd /repo && pytest -q",
    log: "/tmp/term_62.log",
    note: "",
    tail: "30 passed in 1.2s",
  });
  assert.equal(JSON.stringify(report).includes("No reply is needed"), false);
});

test("single and batch reports parse Description without colliding with multi-line commands", () => {
  const singleText = [
    "[Background terminal #12 (term_12) finished: exit 0 after 18s]",
    "Description: Run regression test suite",
    "Command: python3 - <<'EOF'",
    "Description: inside heredoc should stay in command",
    "EOF",
    "Log: /tmp/term_12.log",
    "",
    GUIDANCE,
  ].join("\n");
  const single = parseAutomatedReport(singleText).jobs[0];
  assert.equal(single.description, "Run regression test suite");
  assert.equal(single.command, "python3 - <<'EOF'\nDescription: inside heredoc should stay in command\nEOF");

  const batchText = [
    "[2 background terminals finished]",
    "- #1 (term_1) finished: exit 0 after 2m — pytest -q",
    "  Log: /tmp/term_1.log",
    "  Description: Run backend tests",
    "- #2 (term_2) failed: exit 1 after 5s — npm test",
    "",
    "  Output tail (#2, last 15 lines):",
    "  Description: inside output tail",
    "  Log: /tmp/term_2.log",
    "  Description: Run web tests",
  ].join("\n");
  const batch = parseAutomatedReport(batchText).jobs;
  assert.equal(batch[0].description, "Run backend tests");
  assert.equal(batch[1].description, "Run web tests");
  assert.equal(batch[1].tail, "Description: inside output tail");
});

test("AutomatedNotice displays description from report text or linked background job record", () => {
  // Historical report without Description: falls back to linked top-right panel label.
  setState({
    lang: "zh",
    bgJobsBySession: {
      demo: [{ id: "term_62", num: 62, log_path: "/tmp/term_62.log", label: "跑全量回归测试" }],
    },
  });
  const linkedHtml = renderToStaticMarkup(React.createElement(AutomatedNotice, { sessionId: "demo", text: SINGLE }));
  assert.match(linkedHtml, /class="auto-job-desc"[^>]*>跑全量回归测试<\/span>/);
  assert.match(linkedHtml, /title="后台终端 · term_62"/);

  // New report with Description: displays even without a linked record in bgJobsBySession.
  const withDescText = [
    "[Background terminal #63 (term_63) finished: exit 0 after 12s]",
    "Description: 检查前端构建产物",
    "Command: npm run build",
    "Log: /tmp/term_63.log",
  ].join("\n");
  const unlinkedHtml = renderToStaticMarkup(React.createElement(AutomatedNotice, { sessionId: "missing", text: withDescText }));
  assert.match(unlinkedHtml, /class="auto-job-desc"[^>]*>检查前端构建产物<\/span>/);

  // Batch report shows per-job description in collapsed header and expanded job detail.
  const jobs = parseAutomatedReport(BATCH).jobs;
  setState({
    lang: "zh",
    bgJobsBySession: {
      demo: jobs.map((j, i) => ({ id: j.id, num: Number(j.num), log_path: j.log, label: `任务描述 ${i + 1}` })),
    },
  });
  const batchHeader = renderToStaticMarkup(React.createElement(AutomatedNotice, { sessionId: "demo", text: BATCH }));
  assert.match(batchHeader, /terminal-report-ids with-desc/);
  assert.match(batchHeader, /terminal-report-item-desc[^>]*>任务描述 1<\/span>/);
  assert.match(batchHeader, /terminal-report-item-desc[^>]*>任务描述 4<\/span>/);

  const detailHtml = renderToStaticMarkup(React.createElement(AutomatedJobDetail, { sessionId: "demo", job: jobs[0], showHeader: true }));
  assert.match(detailHtml, /class="auto-job-desc">任务描述 1<\/span>/);
  setState({ bgJobsBySession: {} });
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
  assert.match(html, /sa_ae99b66c09604f26 · r_a45a1ec1351c4882/);
  assert.match(html, /后台子智能体/);
  assert.match(html, /Found 3 matching files\./);
  assert.equal(html.includes("Automated evidence"), false);
  assert.equal(html.includes("自动消息"), false);
});

test("a resumed agent's newer run must not supply a historical report's task or link", () => {
  setState({ lang: "zh", sessions: { demo: { subagents: [
    { agent_id: "sa_a", run_id: "r_new", agent_name: "different", task: "wrong task" },
  ] } } });
  const html = renderToStaticMarkup(React.createElement(AutomatedNotice, {
    sessionId: "demo", text: "[Subagent sa_a, run r_old: completed. Automated evidence.]\nOld answer",
  }));
  assert.match(html, /sa_a · r_old/);
  assert.doesNotMatch(html, /different|wrong task|后台子智能体/);
});

test("a multi-line command in a single or batch report stays intact instead of spilling into note", () => {
  const singleMulti = [
    "[Background terminal #9 (term_9) finished: exit 0 after 12s]",
    "Command: python3 - <<'EOF'",
    "print('line 1')",
    "print('line 2')",
    "EOF",
    "Log: /tmp/term_9.log",
    "",
    "Output tail (last 20 lines):",
    "line 1",
    "line 2",
    "",
    GUIDANCE,
  ].join("\n");
  const single = parseAutomatedReport(singleMulti).jobs[0];
  assert.equal(single.command, "python3 - <<'EOF'\nprint('line 1')\nprint('line 2')\nEOF");
  assert.equal(single.log, "/tmp/term_9.log");
  assert.equal(single.note, "");
  assert.equal(single.tail, "line 1\nline 2");

  const batchMulti = [
    "[2 background terminals finished]",
    "- #1 (term_1) failed: exit 1 after 5s — python3 - <<'EOF'",
    "raise SystemExit(1)",
    "EOF",
    "",
    "  Output tail (#1, last 15 lines):",
    "boom",
    "  Log: /tmp/term_1.log",
    "- #2 (term_2) finished: exit 0 after 1s — echo ok",
    "  Log: /tmp/term_2.log",
  ].join("\n");
  const batch = parseAutomatedReport(batchMulti).jobs;
  assert.equal(batch[0].command, "python3 - <<'EOF'\nraise SystemExit(1)\nEOF");
  assert.equal(batch[0].log, "/tmp/term_1.log");
  assert.equal(batch[0].tail, "boom");
});

test("AutomatedJobDetail shows only command, log, and output without 说明, using ToolResultBox style", () => {
  setState({ lang: "zh", sessions: {} });
  const job = parseAutomatedReport(SINGLE).jobs[0];
  const html = renderToStaticMarkup(
    React.createElement(AutomatedJobDetail, {
      job: { ...job, note: "legacy note" },
      showHeader: false,
    }),
  );
  assert.match(html, /命令/);
  assert.match(html, /日志/);
  assert.match(html, /输出/);
  assert.match(html, /tool-res-box/);
  assert.match(html, /tool-copy-btn/);
  assert.doesNotMatch(html, /说明/);
  assert.doesNotMatch(html, /legacy note/);
});

test("AutomatedNotice keeps an outer bordered card container for standalone turn reports", () => {
  const css = readFileSync(new URL("../style.css", import.meta.url), "utf8");
  const cardRule = /\.auto-report-card\{([^}]*)\}/.exec(css);
  assert.ok(cardRule, ".auto-report-card rule exists");
  assert.match(cardRule[1], /border:1px solid var\(--border\)/);
  assert.match(cardRule[1], /border-radius:10px/);
  assert.match(cardRule[1], /background:var\(--bg2\)/);
});

test("parseAutomatedReport extracts Supervision context line in single and batch reports", () => {
  const single = [
    "[Background terminal #12 (term_12) finished: exit 0 after 1m]",
    "Command: python eval.py",
    "Log: /tmp/term_12.log",
    "Supervision: sv_abcdef123456 (2-week exp) — status=running, active=3/90",
    "",
    "Output tail (last 20 lines):",
    "done",
  ].join("\n");
  const parsed = parseAutomatedReport(single);
  assert.equal(parsed.jobs.length, 1);
  assert.equal(parsed.jobs[0].supervision, "sv_abcdef123456 (2-week exp) — status=running, active=3/90");
  assert.equal(parsed.jobs[0].tail, "done");
});
