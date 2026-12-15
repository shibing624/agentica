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
const { SupervisionCard } = await vite.ssrLoadModule("/src/components/SupervisionCard.tsx");
const { setState } = await vite.ssrLoadModule("/src/store.ts");
after(() => vite.close());

test("collapsed SupervisionCard shows monitor term_xx ids in its summary line", () => {
  setState({ lang: "zh" });
  const task = {
    id: "sv_1",
    name: "训练监控",
    goal: "等待训练完成",
    status: "running",
    notify: "milestone",
    session_id: "sess-1",
    created_at_ms: 1000,
    updated_at_ms: 2000,
    next_review_at_ms: 0,
    review_interval_seconds: 600,
    monitors: [
      { id: "term_12", kind: "command", session_id: "sess-1" },
      { id: "term_15", kind: "command", session_id: "sess-1" },
    ],
    monitor_status: {},
    events: [
      { id: "e1", kind: "milestone", at_ms: 2000, summary: "epoch 1" },
    ],
  };
  const html = renderToStaticMarkup(React.createElement(SupervisionCard, { task }));
  assert.match(html, /sv-meta/);
  assert.match(html, /term_12/);
  assert.match(html, /term_15/);
});
