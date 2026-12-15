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
const { TimelineSystemDivider, ForkTimelineDivider } = await vite.ssrLoadModule("/src/components/TimelineDivider.tsx");
const { setState } = await vite.ssrLoadModule("/src/store.ts");
after(() => vite.close());

test("collapsible TimelineSystemDivider renders chevron and toggles open state", () => {
  setState({ lang: "zh" });
  const collapsed = renderToStaticMarkup(React.createElement(TimelineSystemDivider, {
    label: "上下文已自动压缩",
    expanded: false,
    actionLabel: "展开压缩笔记",
    onAction: () => {},
  }));
  assert.match(collapsed, /tl-divider-pill action"/);
  assert.match(collapsed, /aria-expanded="false"/);
  assert.match(collapsed, /tl-divider-chev/);

  const expanded = renderToStaticMarkup(React.createElement(TimelineSystemDivider, {
    label: "上下文已自动压缩",
    expanded: true,
    actionLabel: "隐藏压缩笔记",
    onAction: () => {},
  }));
  assert.match(expanded, /tl-divider-pill action open"/);
  assert.match(expanded, /aria-expanded="true"/);
  assert.match(expanded, /tl-divider-chev/);
});

test("non-collapsible ForkTimelineDivider does not render a toggle chevron", () => {
  setState({ lang: "zh" });
  const html = renderToStaticMarkup(React.createElement(ForkTimelineDivider, {
    sourceTitle: "原会话",
    onOpenSource: () => {},
  }));
  assert.doesNotMatch(html, /tl-divider-chev/);
});
