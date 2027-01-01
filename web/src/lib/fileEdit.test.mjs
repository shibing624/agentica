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
const E = await vite.ssrLoadModule("/src/lib/fileEdit.ts");
after(() => vite.close());

test("isViewEditable enables code and text views only when not truncated", () => {
  assert.equal(E.isViewEditable("code", false), true);
  assert.equal(E.isViewEditable("text", false), true);
  assert.equal(E.isViewEditable("code", undefined), true);
  assert.equal(E.isViewEditable("text", undefined), true);

  assert.equal(E.isViewEditable("markdown", false), false);
  assert.equal(E.isViewEditable("web", false), false);
  assert.equal(E.isViewEditable("table", false), false);
  assert.equal(E.isViewEditable(null, false), false);

  assert.equal(E.isViewEditable("code", true), false);
  assert.equal(E.isViewEditable("text", true), false);
});

test("line ending helpers preserve CRLF and LF round-trips", () => {
  assert.equal(E.detectLineEnding("a\r\nb\r\n"), "\r\n");
  assert.equal(E.detectLineEnding("a\nb\n"), "\n");
  assert.equal(E.detectLineEnding("single"), "\n");

  const lf = E.normalizeToLf("line1\r\nline2\r\n");
  assert.equal(lf, "line1\nline2\n");
  assert.equal(E.applyLineEnding(lf, "\r\n"), "line1\r\nline2\r\n");
  assert.equal(E.applyLineEnding(lf, "\n"), "line1\nline2\n");
});

test("shouldSkipBackgroundReload protects dirty, saving, and conflicted buffers", () => {
  assert.equal(E.shouldSkipBackgroundReload({ dirty: false, saving: false, status: "idle" }), false);
  assert.equal(E.shouldSkipBackgroundReload({ dirty: false, saving: false, status: "saved" }), false);
  assert.equal(E.shouldSkipBackgroundReload({ dirty: true, saving: false, status: "dirty" }), true);
  assert.equal(E.shouldSkipBackgroundReload({ dirty: false, saving: true, status: "saving" }), true);
  assert.equal(E.shouldSkipBackgroundReload({ dirty: false, saving: false, status: "conflict" }), true);
});
