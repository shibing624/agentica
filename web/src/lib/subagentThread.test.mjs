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
const { SubagentBreadcrumbTitle, SubagentThreadPane } = await vite.ssrLoadModule("/src/components/SubagentThreadView.tsx");
const { subagentThreadToChatMsgs } = await vite.ssrLoadModule("/src/lib/subagentThreadMsgs.ts");
const { shareTurnKey } = await vite.ssrLoadModule("/src/lib/shareExport.ts");
const {
  closeTab,
  initialTabs,
  openTab,
  restoreSessionPanel,
  serializeSessionPanel,
  subagentKey,
} = await vite.ssrLoadModule("/src/lib/panelTabs.ts");
const {
  clearPendingSubagentOpen,
  closeSubagentMain,
  getState,
  openSubagentMain,
  requestOpenSubagentTab,
  setState,
} = await vite.ssrLoadModule("/src/store.ts");
after(() => vite.close());

test("panelTabs supports opening, updating, serializing, restoring, and closing subagent tabs", () => {
  const agentId = "sa_07dd9422878b4baa";
  const key = subagentKey(agentId);
  assert.equal(key, `subagent:${agentId}`);

  let state = initialTabs();
  state = openTab(state, { kind: "subagent", key, agentId, label: "天气查询", runId: "r_1" });
  assert.equal(state.active, key);
  assert.equal(state.tabs.length, 2);

  // Re-opening the same subagent updates label/runId in place without duplicating tabs.
  state = openTab(state, { kind: "subagent", key, agentId, label: "北京未来一周天气查询", runId: "r_2" });
  assert.equal(state.tabs.length, 2);
  const tab = state.tabs[1];
  assert.equal(tab.kind, "subagent");
  assert.equal(tab.label, "北京未来一周天气查询");
  assert.equal(tab.runId, "r_2");

  // Round-trip serialization preserves valid subagent tabs and rejects invalid ids.
  const serialized = serializeSessionPanel({ ...state, open: true });
  const restored = restoreSessionPanel(serialized);
  assert.equal(restored?.open, true);
  assert.equal(restored?.active, key);
  assert.equal(restored?.tabs.length, 2);
  assert.deepEqual(restored?.tabs[1], {
    key,
    kind: "subagent",
    agentId,
    label: "北京未来一周天气查询",
  });

  const invalid = restoreSessionPanel(JSON.stringify({
    open: true,
    active: "subagent:bad",
    tabs: [{ kind: "subagent", agentId: "bad" }],
  }));
  assert.equal(invalid?.tabs.length, 1);

  const closed = closeTab(state, key);
  assert.equal(closed.tabs.length, 1);
  assert.equal(closed.active, "files");
});

test("requestOpenSubagentTab and clearPendingSubagentOpen hand off pending sidebar opens", () => {
  setState({ pendingSubagentOpen: null });
  requestOpenSubagentTab("s_1", "sa_07dd9422878b4baa", { label: "分析代码", runId: "r_1" });
  const pending = getState().pendingSubagentOpen;
  assert.equal(pending?.sessionId, "s_1");
  assert.equal(pending?.agentId, "sa_07dd9422878b4baa");
  assert.equal(pending?.label, "分析代码");
  assert.equal(pending?.runId, "r_1");

  // Stale nonce must not clear a newer request.
  clearPendingSubagentOpen((pending?.nonce ?? 0) + 99);
  assert.equal(getState().pendingSubagentOpen?.agentId, "sa_07dd9422878b4baa");

  clearPendingSubagentOpen(pending.nonce);
  assert.equal(getState().pendingSubagentOpen, null);
});

test("openSubagentMain and closeSubagentMain control main-area subagent focus", () => {
  setState({ activeSubagent: null });
  openSubagentMain("s_1", "sa_07dd9422878b4baa", { label: "北京天气查询", runId: "r_1" });
  assert.deepEqual(getState().activeSubagent, {
    sessionId: "s_1",
    agentId: "sa_07dd9422878b4baa",
    label: "北京天气查询",
    runId: "r_1",
  });
  closeSubagentMain();
  assert.equal(getState().activeSubagent, null);
});

test("SubagentThreadPane and SubagentBreadcrumbTitle render composer and lineage breadcrumb", () => {
  setState({ lang: "zh" });
  const sidebarHtml = renderToStaticMarkup(
    React.createElement(SubagentThreadPane, {
      sessionId: "s_1",
      agentId: "sa_07dd9422878b4baa",
      visible: true,
    }),
  );
  assert.match(sidebarHtml, /sa-th-pane/);
  assert.match(sidebarHtml, /sa_07dd9422878b4baa/);
  assert.match(sidebarHtml, /当前会话暂无子智能体对话/);
  assert.match(sidebarHtml, /input-area sa-input-area is-sidebar/);
  assert.match(sidebarHtml, /input-box sa-input-box/);
  assert.match(sidebarHtml, /act-btn has-hint hint-end send/);
  assert.match(sidebarHtml, /向该子智能体继续提问/);

  const mainHtml = renderToStaticMarkup(
    React.createElement(SubagentThreadPane, {
      sessionId: "s_1",
      agentId: "sa_07dd9422878b4baa",
      visible: true,
      mode: "main",
      onOpenInSidebar() {},
    }),
  );
  assert.match(mainHtml, /is-main/);
  assert.match(mainHtml, /sa-th-msgs/);
  assert.match(mainHtml, /input-area sa-input-area/);
  assert.match(mainHtml, /input-box sa-input-box/);
  assert.match(mainHtml, /act-btn has-hint hint-end send/);
  assert.doesNotMatch(mainHtml, /sa-th-composer/);
  assert.doesNotMatch(mainHtml, /sa-th-stop-btn/);
  assert.match(mainHtml, /在侧边栏打开/);

  const crumbHtml = renderToStaticMarkup(
    React.createElement(SubagentBreadcrumbTitle, {
      sessionId: "s_1",
      agentId: "sa_07dd9422878b4baa",
      label: "北京未来一周天气查询",
      onSelectMain() {},
      onOpenAside() {},
    }),
  );
  assert.match(crumbHtml, /北京未来一周天气查询/);
});

test("subagentThreadToChatMsgs keeps the final reply uuid unique for share", () => {
  const msgs = subagentThreadToChatMsgs({
    agent_id: "sa_07dd9422878b4baa",
    child_session_id: "s_1.subagent.sa_07dd9422878b4baa",
    subagent_type: "worker",
    status: "completed",
    live: false,
    label: "inspect bug",
    turns: [{
      run_id: "r_1",
      status: "completed",
      task: "inspect bug",
      task_input: "inspect bug",
      response: "final answer",
      reply_uuid: "reply-final",
      items: [
        { kind: "assistant", text: "partial" },
        { kind: "input", source: "user", text: "also check tests" },
        { kind: "assistant", text: "final answer" },
      ],
    }],
  });
  const assistants = msgs.filter((m) => m.role === "assistant");
  assert.equal(assistants.length, 2);
  assert.notEqual(assistants[0].uuid, "reply-final");
  assert.equal(assistants[1].uuid, "reply-final");
  assert.equal(shareTurnKey(assistants[1]), "uuid:reply-final");
});
