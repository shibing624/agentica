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
const { SubagentThreadPanel } = await vite.ssrLoadModule("/src/components/SubagentThreadView.tsx");
const {
  closeSubagentView,
  getState,
  isSubagentDrawerDismissed,
  openSubagentView,
  setState,
} = await vite.ssrLoadModule("/src/store.ts");
after(() => vite.close());

test("openSubagentView / closeSubagentView manage tab, drawer, and per-session dismiss", () => {
  setState({ lang: "zh", subagentView: null });
  openSubagentView("s_1", "drawer", "sa_aaa", "r_1");
  assert.deepEqual(getState().subagentView, {
    sessionId: "s_1",
    mode: "drawer",
    agentId: "sa_aaa",
    runId: "r_1",
  });
  assert.equal(isSubagentDrawerDismissed("s_1"), false);

  closeSubagentView("s_1", { dismissAuto: true });
  assert.equal(getState().subagentView, null);
  assert.equal(isSubagentDrawerDismissed("s_1"), true);

  // Explicit reopen clears auto-open dismissal.
  openSubagentView("s_1", "drawer", "sa_bbb", null);
  assert.equal(isSubagentDrawerDismissed("s_1"), false);
  assert.equal(getState().subagentView?.agentId, "sa_bbb");

  // Promoting drawer to tab preserves target agent/run.
  openSubagentView("s_1", "tab", null, null);
  assert.deepEqual(getState().subagentView, {
    sessionId: "s_1",
    mode: "tab",
    agentId: "sa_bbb",
    runId: null,
  });
  closeSubagentView("s_1");
  assert.equal(getState().subagentView, null);
});

test("SubagentThreadPanel renders multi-turn thread list and handles empty state", () => {
  setState({ lang: "zh" });
  const threads = [
    {
      agent_id: "sa_07dd9422878b4baa",
      child_session_id: "s_1.subagent.sa_07dd9422878b4baa",
      subagent_type: "worker",
      model_id: "gemini-4-neon",
      status: "completed",
      live: false,
      label: "重构子智能体视图",
      run_count: 2,
      tool_count: 14,
      total_tokens: 12000,
      latest_message: "已验证完成",
      runs: [
        { run_id: "r_1", status: "completed", task: "第一步", tool_count: 10 },
        { run_id: "r_2", status: "completed", task: "继续修", tool_count: 4 },
      ],
    },
  ];
  const tabHtml = renderToStaticMarkup(
    React.createElement(SubagentThreadPanel, {
      sessionId: "s_1",
      mode: "tab",
      selectedAgentId: "sa_07dd9422878b4baa",
      threads,
      threadsLoading: false,
      onRefreshThreads() {},
      onSelectAgent() {},
      onClose() {},
    }),
  );
  assert.match(tabHtml, /重构子智能体视图/);
  assert.match(tabHtml, /2 轮/);
  assert.match(tabHtml, /worker/);
  assert.match(tabHtml, /gemini-4-neon/);
  assert.match(tabHtml, /sa_07dd9422878b4baa/);
  assert.match(tabHtml, /停靠底部/);

  const drawerHtml = renderToStaticMarkup(
    React.createElement(SubagentThreadPanel, {
      sessionId: "s_1",
      mode: "drawer",
      selectedAgentId: "sa_07dd9422878b4baa",
      threads,
      threadsLoading: false,
      onRefreshThreads() {},
      onSelectAgent() {},
      onClose() {},
    }),
  );
  assert.match(drawerHtml, /mode-drawer/);
  assert.match(drawerHtml, /放大为标签页/);

  const emptyHtml = renderToStaticMarkup(
    React.createElement(SubagentThreadPanel, {
      sessionId: "s_empty",
      mode: "tab",
      selectedAgentId: null,
      threads: [],
      threadsLoading: false,
      onRefreshThreads() {},
      onSelectAgent() {},
      onClose() {},
    }),
  );
  assert.match(emptyHtml, /当前会话暂无子智能体对话/);
});
