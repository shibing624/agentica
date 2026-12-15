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
  ssr: { noExternal: ["react-router"] },
  server: { middlewareMode: true },
});
const { TaskCard } = await vite.ssrLoadModule("/src/components/TaskCard.tsx");
const { WorkGroup } = await vite.ssrLoadModule("/src/components/WorkGroup.tsx");
const { MemoryRouter } = await vite.ssrLoadModule("react-router");
const { setState } = await vite.ssrLoadModule("/src/store.ts");
after(() => vite.close());

test("a lone task is a single disclosure with the live tool, not another folded group", () => {
  const run = { agent_id: "sa", run_id: "r", status: "running", tool_count: 1, tool_name: "glob", info: "*.py" };
  setState({ lang: "zh", curSess: "demo", sessions: { demo: { msgs: [], subagents: [run] } } });
  const items = [{ kind: "tool", name: "task", argsStr: JSON.stringify({ description: "Inspect" }),
    result: JSON.stringify({ agent_id: "sa", run_id: "r", background: true, status: "queued" }) }];
  const html = renderToStaticMarkup(React.createElement(MemoryRouter, {}, React.createElement(WorkGroup, { items })));
  assert.doesNotMatch(html, /wg-head/);
  assert.match(html, /Inspect.*glob.*执行中/);
});

test("chat and expanded worker details show the same pending decision as the header", () => {
  const run = { agent_id: "sa", run_id: "r", status: "running", tool_count: 0, subagent_type: "worker", model_id: "m" };
  const pendingApprovals = [{ toolCallId: "scoped", subagent: { agent_id: "sa", run_id: "r", role: "worker" } }];
  setState({ lang: "zh", curSess: "demo", sessions: { demo: { msgs: [], subagents: [run] } }, streams: { demo: { pendingApprovals } } });
  const items = [{ kind: "tool", name: "task", argsStr: "{}", result: JSON.stringify({ ...run, background: true }) }];
  const row = renderToStaticMarkup(React.createElement(MemoryRouter, {}, React.createElement(WorkGroup, { items })));
  const card = renderToStaticMarkup(React.createElement(TaskCard, { run, sessionId: "demo", brief: "", result: null }));
  assert.match(row, /等待批准/);
  assert.match(card, /等待批准.*worker/);
  setState({ streams: {} });
});

test("a background receipt follows its own run with interleaved updates and tool state", () => {
  setState({ lang: "zh" });
  const run = {
    agent_id: "sa_a", run_id: "r_1", status: "completed", background: true,
    model_id: "model-b", tool_count: 2, total_tokens: 4200, started_ms: 1000, ended_ms: 4200,
    activity: [
      { seq: 1, kind: "tool", name: "glob", info: "*.py", status: "completed" },
      { seq: 2, kind: "message", info: "First finding" },
      { seq: 3, kind: "input", info: "Check B" },
      { seq: 4, kind: "tool", name: "grep", info: "needle", status: "error" },
    ], response: "Audit finished",
  };
  const html = renderToStaticMarkup(React.createElement(TaskCard, {
    brief: "Check A", run, result: { agentId: "sa_a", runId: "r_1", background: true, status: "queued", steps: [] },
  }));
  assert.match(html, /已完成/);
  assert.doesNotMatch(html, /已提交/);
  assert.match(html, /model-b/);
  assert.match(html, /4\.2K tok/);
  assert.match(html, /glob.*First finding.*追加输入.*Check B.*grep.*needle.*Audit finished/s);
  assert.match(html, /task-copy-btn/);
});

test("TaskCard shows subagent input (including get_task_result task) and copy button on result", () => {
  setState({ lang: "zh" });
  const html = renderToStaticMarkup(
    React.createElement(TaskCard, {
      brief: "",
      subagentType: "explore",
      result: {
        success: true,
        status: "completed",
        subagentName: "explore",
        subagentType: "explore",
        toolCount: 2,
        steps: [],
        task: "Check why copy button was misplaced",
        result: "Found issue in BackgroundJobs.tsx",
        error: "",
        agentId: "sa_1",
        runId: "r_1",
      },
    }),
  );
  assert.match(html, /任务输入/);
  assert.match(html, /Check why copy button was misplaced/);
  assert.match(html, /task-copy-btn/);
  assert.match(html, /Found issue in BackgroundJobs\.tsx/);
});
