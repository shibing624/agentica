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

test("the float reopens at the remembered position and size", () => {
  const vp = { width: 1200, height: 800 };
  const store = new Map();
  const storage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
  };

  // Nothing stored yet: the default bottom-right spot, flagged as not restored.
  const first = cua.restoreFloatRect(storage, vp);
  assert.equal(first.restored, false);
  assert.deepEqual(first.rect, cua.computeDefaultFloatRect(vp));

  // After a move/resize, the next open reuses exactly that rect.
  const moved = { x: 120, y: 90, width: 520, height: 325 };
  cua.writeStoredFloatRect(storage, moved);
  const second = cua.restoreFloatRect(storage, vp);
  assert.equal(second.restored, true);
  assert.deepEqual(second.rect, moved);

  // A smaller window clamps it back inside instead of losing it off-screen.
  const small = cua.restoreFloatRect(storage, { width: 480, height: 360 });
  assert.equal(small.restored, true);
  assert.ok(small.rect.x + small.rect.width <= 480 - cua.CUA_FLOAT_MARGIN);
  assert.ok(small.rect.y + small.rect.height <= 360 - cua.CUA_FLOAT_MARGIN);

  // Junk, partial and undersized rects fall back to the default.
  for (const bad of ["not json", "{}", '{"x":1,"y":2}', '{"x":1,"y":2,"width":10,"height":10}', '{"x":"a","y":2,"width":300,"height":200}']) {
    store.set(cua.CUA_FLOAT_RECT_KEY, bad);
    assert.equal(cua.restoreFloatRect(storage, vp).restored, false);
  }

  // No storage at all (private mode) must not throw.
  assert.equal(cua.restoreFloatRect(null, vp).restored, false);
  cua.writeStoredFloatRect(null, moved);
});

test("formatCuaRelativeTime and shouldAutoHideCuaFloat behave cleanly", () => {
  assert.equal(cua.formatCuaRelativeTime(1000, 1020, true), "刚刚");
  assert.equal(cua.formatCuaRelativeTime(1000, 1180, true), "3分钟前");
  assert.equal(cua.formatCuaRelativeTime(1000, 1180, false), "3m ago");

  assert.equal(cua.shouldAutoHideCuaFloat({ floatOpen: true, pinned: false, cuaStatus: "done", turnBusy: false }), true);
  assert.equal(cua.shouldAutoHideCuaFloat({ floatOpen: true, pinned: true, cuaStatus: "done", turnBusy: false }), false);
  assert.equal(cua.shouldAutoHideCuaFloat({ floatOpen: true, pinned: false, cuaStatus: "running", turnBusy: true }), false);
  assert.equal(cua.shouldAutoHideCuaFloat({
    floatOpen: true, pinned: false, cuaStatus: "done", turnBusy: false, hasPendingApproval: true,
  }), false);
  assert.equal(cua.shouldAutoHideCuaFloat({
    floatOpen: true, pinned: false, cuaStatus: "done", turnBusy: false, hasPendingQuestion: true,
  }), false);
  assert.equal(cua.resolveCuaDisplayState({ cuaStatus: "running", hasPendingApproval: true }), "paused_approval");
  assert.equal(cua.resolveCuaDisplayState({ cuaStatus: "running", hasPendingQuestion: true }), "paused_question");
  assert.equal(cua.resolveCuaDisplayState({ cuaStatus: "running" }), "running");
  assert.equal(cua.resolveCuaDisplayState({ cuaStatus: "error" }), "error");
  assert.equal(cua.resolveCuaDisplayState({ cuaStatus: "done" }), "idle");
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
