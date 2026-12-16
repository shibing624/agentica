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
const { parseTaskResult } = await vite.ssrLoadModule("/src/lib/workActivity.ts");
const { approvalRowId } = await vite.ssrLoadModule("/src/lib/backgroundJobs.ts");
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
  const pendingApprovals = [{ toolCallId: "scoped", name: "apply_patch", subagent: { agent_id: "sa", run_id: "r", role: "worker" } }];
  setState({ lang: "zh", curSess: "demo", sessions: { demo: { msgs: [], subagents: [run] } }, streams: { demo: { pendingApprovals } } });
  const items = [{ kind: "tool", name: "task", argsStr: "{}", result: JSON.stringify({ ...run, background: true }) }];
  const row = renderToStaticMarkup(React.createElement(MemoryRouter, {}, React.createElement(WorkGroup, { items })));
  const card = renderToStaticMarkup(React.createElement(TaskCard, { run, sessionId: "demo", brief: "", result: null }));
  assert.match(row, /等待批准/);
  assert.match(card, /task-status warn.*等待批准.*apply_patch.*worker/);
  setState({ streams: {} });
});

test("the delegated decision opens only its spawning row and keeps its own approval id", () => {
  const run = { agent_id: "sa", run_id: "r", status: "running", parent_call_id: "spawn", subagent_type: "worker" };
  const req = { toolCallId: "scoped", name: "execute", subagent: { agent_id: "sa", run_id: "r", role: "worker" } };
  const runs = [{ ...run, run_id: "old", parent_call_id: "other" }, run];
  const pendingToolCallId = approvalRowId(req, runs);
  assert.equal(pendingToolCallId, "spawn");
  assert.equal(req.toolCallId, "scoped");
  assert.equal(approvalRowId(req, [runs[0]]), undefined);
  assert.equal(approvalRowId({ toolCallId: "direct" }, runs), "direct");
  setState({ lang: "zh", curSess: "demo", sessions: { demo: { msgs: [], subagents: runs } }, streams: { demo: { pendingApprovals: [req] } } });
  const items = ["other", "spawn"].map(toolCallId => ({ kind: "tool", name: "task", argsStr: "{}", toolCallId }));
  const row = renderToStaticMarkup(React.createElement(MemoryRouter, {}, React.createElement(WorkGroup, { items, live: true, pendingToolCallId })));
  assert.match(row, /data-tool-call-id="other".*aria-expanded="false".*data-tool-call-id="spawn".*aria-expanded="true"/);
  assert.equal(row.split("等待批准").length - 1, 1);
  setState({ streams: {} });
});

test("the background panel uses compact input/output headers and keeps diagnostics out of its details", () => {
  setState({ lang: "zh" });
  const run = { agent_id: "sa_a", run_id: "r_1", status: "completed", task: "长输入".repeat(200),
    response: "done", unavailable_tools: ["lookup"] };
  const html = renderToStaticMarkup(React.createElement(TaskCard, { run, brief: "", result: null, inBackgroundPanel: true }));
  assert.match(html, /class="task-sec-label">输入</);
  assert.match(html, /class="task-sec-label">输出</);
  assert.doesNotMatch(html, /任务输入|不可用工具|lookup|运行 ID/);
});

test("a live worker uses the effective tier and limits, not the requested tier", () => {
  setState({ lang: "zh" });
  const run = { subagent_type: "worker", status: "running", model_tier: "auxiliary", model_id: "fast", timeout: 0,
    max_turns: 200, unavailable_tools: ["lookup"] };
  const html = renderToStaticMarkup(React.createElement(TaskCard, { run, modelTier: "main", brief: "", result: null }));
  assert.match(html, /aux · fast/);
  assert.match(html, /无时间限制.*200 轮/);
  assert.match(html, /不可用工具.*lookup/);
});

test("a saved pinned result never displays the fallback tier and legacy limits stay unknown", () => {
  setState({ lang: "zh" });
  const result = parseTaskResult(JSON.stringify({ success: true, subagent_type: "review", profile: "fixed", model: "custom",
    model_tier: "auxiliary", timeout: 120, unavailable_tools: ["lookup"] }));
  const html = renderToStaticMarkup(React.createElement(TaskCard, { brief: "", result }));
  assert.match(html, /profile: fixed · custom/);
  assert.doesNotMatch(html, /aux ·/);
  assert.match(html, /时限 2m.*不可用工具.*lookup/);
  const legacy = parseTaskResult(JSON.stringify({ success: true, subagent_type: "explore" }));
  const old = renderToStaticMarkup(React.createElement(TaskCard, { brief: "", result: legacy }));
  assert.match(old, /explore/);
  assert.doesNotMatch(old, /worker|无时间限制|不可用工具/);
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
  assert.match(html, /tool-copy-btn/);
  assert.doesNotMatch(html, />复制</);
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
  assert.match(html, />输入</);
  assert.match(html, /Check why copy button was misplaced/);
  assert.match(html, /tool-copy-btn/);
  assert.match(html, /Found issue in BackgroundJobs\.tsx/);
});
