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
const C = await vite.ssrLoadModule("/src/lib/diffComments.ts");
after(() => vite.close());

test("formatDiffComments sorts deterministically and includes code excerpts", () => {
  const out = C.formatDiffComments([
    {
      id: "2",
      path: "src/b.ts",
      side: "new",
      startLine: 20,
      endLine: 22,
      excerpt: ["const x = 1;", "const y = 2;"],
      body: "Extract helper",
      createdAt: 200,
    },
    {
      id: "1",
      path: "src/a.ts",
      side: "old",
      startLine: 8,
      endLine: 8,
      excerpt: ["return null;"],
      body: "Keep fallback behavior",
      createdAt: 100,
    },
  ]);

  assert.ok(out.startsWith("Please address the following code review comments:"));
  const idxA = out.indexOf("File: src/a.ts");
  const idxB = out.indexOf("File: src/b.ts");
  assert.ok(idxA > 0 && idxB > idxA, "files sorted lexicographically");
  assert.ok(out.includes("Line: 8 (removed)"));
  assert.ok(out.includes("Lines: 20-22"));
  assert.ok(out.includes("Excerpt:\n```\nconst x = 1;\nconst y = 2;\n```"));
  assert.ok(out.includes("Comment: Extract helper"));
});

test("formatDiffComments switches fence when excerpt contains triple backticks", () => {
  const out = C.formatDiffComments([
    {
      id: "1",
      path: "README.md",
      side: "new",
      startLine: 3,
      endLine: 3,
      excerpt: ["```python"],
      body: "Fix snippet",
      createdAt: 1,
    },
  ]);
  assert.ok(out.includes("~~~\n```python\n~~~"));
});

test("formatDiffComments ignores blank comments and returns empty string when none remain", () => {
  assert.equal(
    C.formatDiffComments([
      { id: "1", path: "a.py", side: "new", startLine: 1, endLine: 1, excerpt: [], body: "   \n ", createdAt: 1 },
    ]),
    "",
  );
});

test("diffFileFingerprint is stable for identical hunks and changes when lines change", () => {
  const f1 = { path: "a.py", edits: [[{ oldStart: 1, oldLines: 1, newStart: 1, newLines: 1, lines: ["-a", "+b"] }]] };
  const f2 = { path: "a.py", edits: [[{ oldStart: 1, oldLines: 1, newStart: 1, newLines: 1, lines: ["-a", "+b"] }]] };
  const f3 = { path: "a.py", edits: [[{ oldStart: 1, oldLines: 1, newStart: 1, newLines: 1, lines: ["-a", "+c"] }]] };
  assert.equal(C.diffFileFingerprint(f1), C.diffFileFingerprint(f2));
  assert.notEqual(C.diffFileFingerprint(f1), C.diffFileFingerprint(f3));
});
