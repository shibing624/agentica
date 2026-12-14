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
const { TaskCard } = await vite.ssrLoadModule("/src/components/TaskCard.tsx");
const { setState } = await vite.ssrLoadModule("/src/store.ts");
after(() => vite.close());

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
