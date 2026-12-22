import assert from "node:assert/strict";
import test, { after, beforeEach } from "node:test";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const store = new Map();
globalThis.sessionStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => { store.set(k, String(v)); },
  removeItem: (k) => { store.delete(k); },
  clear: () => { store.clear(); },
};

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const mod = await vite.ssrLoadModule("/src/lib/previewScroll.ts");
after(() => vite.close());

beforeEach(() => {
  store.clear();
  mod._resetPreviewScrollCache();
});

test("readPreviewScroll and writePreviewScroll persist offsets across cache resets", () => {
  const key = mod.previewScrollKey("sess_1", "README.md", "markdown");
  assert.equal(mod.readPreviewScroll(key), 0);

  mod.writePreviewScroll(key, 482.4);
  assert.equal(mod.readPreviewScroll(key), 482);

  // Simulate full reload by dropping in-memory cache while keeping sessionStorage.
  mod._resetPreviewScrollCache();
  assert.equal(mod.readPreviewScroll(key), 482);

  // Scrolling back to top removes the entry cleanly.
  mod.writePreviewScroll(key, 0);
  assert.equal(mod.readPreviewScroll(key), 0);
  mod._resetPreviewScrollCache();
  assert.equal(mod.readPreviewScroll(key), 0);
});

test("writePreviewScroll caps stored entries with LRU eviction", () => {
  for (let i = 0; i < 210; i++) {
    mod.writePreviewScroll(`k_${i}`, 100 + i);
  }
  assert.equal(mod.readPreviewScroll("k_0"), 0);
  assert.equal(mod.readPreviewScroll("k_9"), 0);
  assert.equal(mod.readPreviewScroll("k_10"), 110);
  assert.equal(mod.readPreviewScroll("k_209"), 309);
});

test("different sessions or view modes keep independent scroll keys", () => {
  const mdA = mod.previewScrollKey("s_a", "doc.md", "markdown");
  const codeA = mod.previewScrollKey("s_a", "doc.md", "code");
  const mdB = mod.previewScrollKey("s_b", "doc.md", "markdown");
  mod.writePreviewScroll(mdA, 320);
  mod.writePreviewScroll(codeA, 910);
  mod.writePreviewScroll(mdB, 140);

  assert.equal(mod.readPreviewScroll(mdA), 320);
  assert.equal(mod.readPreviewScroll(codeA), 910);
  assert.equal(mod.readPreviewScroll(mdB), 140);
});
