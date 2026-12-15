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
const { BackgroundJobItem } = await vite.ssrLoadModule("/src/components/BackgroundJobs.tsx");
const { setState } = await vite.ssrLoadModule("/src/store.ts");
after(() => vite.close());

test("collapsed SupervisionCard keeps term_xx ids out of its summary line unless reporting an alerted monitor", () => {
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
  assert.doesNotMatch(html, /term_12/);
  assert.doesNotMatch(html, /term_15/);
});

test("collapsed BackgroundJobItem shows term_xx id for both live and settled jobs", () => {
  setState({ lang: "zh" });
  const liveHtml = renderToStaticMarkup(React.createElement(BackgroundJobItem, {
    job: {
      id: "term_12",
      num: 12,
      kind: "watch",
      label: "Watch gpu4 remaining evals queue (PID 2098960)",
      command: "bash watch.sh",
      status: "running",
      started_at_ms: 1000,
      progress: "Shared connection closed.",
    },
    now: 5000,
    isOpen: false,
    cwd: "/tmp",
    armed: false,
    stopping: false,
    output: "",
    onToggle: () => {},
    onPressStop: () => {},
  }));
  assert.match(liveHtml, /class="bg-id">term_12<\/code>/);
  assert.match(liveHtml, /Watch gpu4 remaining evals queue/);

  const settledHtml = renderToStaticMarkup(React.createElement(BackgroundJobItem, {
    job: {
      id: "term_15",
      num: 15,
      kind: "command",
      label: "Run eval suite",
      command: "pytest",
      status: "completed",
      started_at_ms: 1000,
      finished_at_ms: 4000,
    },
    now: 5000,
    isOpen: false,
    cwd: "/tmp",
    armed: false,
    stopping: false,
    output: "",
    onToggle: () => {},
    onPressStop: () => {},
  }));
  assert.match(settledHtml, /class="bg-id">term_15<\/code>/);
});
