import assert from "node:assert/strict";
import test, { after } from "node:test";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const cua = await vite.ssrLoadModule("/src/lib/cuaFloat.ts");
const { eventsToChatMsgs } = await vite.ssrLoadModule("/src/lib/hydrateMessages.ts");
after(() => vite.close());

test("sizeForLongEdge and computeDefaultFloatRect preserve aspect ratio and stay in viewport", () => {
  const s1 = cua.sizeForLongEdge(360, 16 / 10);
  assert.equal(s1.width, 360);
  assert.equal(s1.height, 225);

  const portrait = cua.sizeForLongEdge(360, 9 / 16);
  assert.equal(portrait.height, 360);
  assert.equal(portrait.width, 203);

  const def = cua.computeDefaultFloatRect({ width: 1200, height: 800 });
  assert.ok(def.x >= cua.CUA_FLOAT_MARGIN);
  assert.ok(def.y >= cua.CUA_FLOAT_MARGIN);
  assert.ok(def.x + def.width <= 1200 - cua.CUA_FLOAT_MARGIN);
  assert.ok(def.y + def.height <= 800 - cua.CUA_FLOAT_MARGIN);
});

test("resizeFloatRect clamps long edge to 240..720 and keeps viewport bounds", () => {
  const vp = { width: 1200, height: 900 };
  const start = { x: 400, y: 300, width: 360, height: 225 };

  const shrunk = cua.resizeFloatRect(start, "se", -300, -300, 16 / 10, vp);
  assert.equal(Math.max(shrunk.width, shrunk.height), 240);

  const grown = cua.resizeFloatRect(start, "se", 600, 600, 16 / 10, vp);
  assert.equal(Math.max(grown.width, grown.height), 720);

  const nw = cua.resizeFloatRect(start, "nw", -100, -60, 16 / 10, vp);
  assert.ok(nw.width > start.width);
  assert.equal(nw.x + nw.width, start.x + start.width);
});

test("formatCuaRelativeTime and shouldAutoHideCuaFloat behave cleanly", () => {
  assert.equal(cua.formatCuaRelativeTime(1000, 1020, true), "刚刚");
  assert.equal(cua.formatCuaRelativeTime(1000, 1180, true), "3分钟前");
  assert.equal(cua.formatCuaRelativeTime(1000, 1180, false), "3m ago");

  assert.equal(cua.shouldAutoHideCuaFloat({ floatOpen: true, pinned: false, cuaStatus: "done", turnBusy: false }), true);
  assert.equal(cua.shouldAutoHideCuaFloat({ floatOpen: true, pinned: true, cuaStatus: "done", turnBusy: false }), false);
  assert.equal(cua.shouldAutoHideCuaFloat({ floatOpen: true, pinned: false, cuaStatus: "running", turnBusy: true }), false);
  assert.equal(cua.cuaPipUrl("abc/1"), "/cua-pip?session=abc%2F1");
});

test("isInterruptedBannerVisible and eventsToChatMsgs track sealed interrupted turns", () => {
  const sess = { interrupted: true, sizeBytes: 512, running: false, msgs: [{ uuid: "m-1" }] };
  assert.equal(cua.isInterruptedBannerVisible({
    session: sess, busy: false, loadingChat: false, hasPendingApproval: false, hasPendingQuestion: false,
  }), true);
  assert.equal(cua.isInterruptedBannerVisible({
    session: sess, busy: true, loadingChat: false, hasPendingApproval: false, hasPendingQuestion: false,
  }), false);
  assert.equal(cua.isInterruptedBannerVisible({
    session: sess, busy: false, loadingChat: false, hasPendingApproval: false, hasPendingQuestion: false, dismissedMarker: "u:m-1",
  }), false);
  assert.equal(cua.isInterruptedBannerVisible({
    session: { ...sess, msgs: [{ uuid: "m-2" }] }, busy: false, loadingChat: false, hasPendingApproval: false, hasPendingQuestion: false, dismissedMarker: "u:m-1",
  }), true);

  const msgs = eventsToChatMsgs([
    {
      type: "user",
      content: "run task",
      row: { automated: false, steer: false, text: "run task", images: [], window: null },
      timestamp: "2026-12-19T00:00:00Z",
    },
    { type: "assistant", content: "[Session ended before the assistant replied]", finish_reason: "interrupted", partial_content: "", timestamp: "2026-12-19T00:00:02Z" },
  ]);
  assert.equal(msgs.at(-1)?.interrupted, true);
  assert.equal(msgs.at(-1)?.aborted, true);
});
