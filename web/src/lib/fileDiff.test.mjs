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
const D = await vite.ssrLoadModule("/src/lib/fileDiff.ts");
after(() => vite.close());

// The exact shape agentica.tools.helpers.files_unified_diff writes.
const TWO_FILES = [
  "diff -- a.py",
  "@@ -34,4 +34,4 @@",
  " ctx1",
  "-old",
  "+new",
  " ctx2",
  "",
  "diff -- new.md",
  "@@ -0,0 +1 @@",
  "+hello",
].join("\n");

test("parseFileDiffs splits files and reads hunk ranges, defaulting a missing count to 1", () => {
  const files = D.parseFileDiffs(TWO_FILES);
  assert.deepEqual(files.map((f) => f.path), ["a.py", "new.md"]);
  assert.deepEqual(files[0].hunks[0], {
    oldStart: 34, oldLines: 4, newStart: 34, newLines: 4, lines: [" ctx1", "-old", "+new", " ctx2"],
  });
  assert.deepEqual(
    [files[1].hunks[0].oldStart, files[1].hunks[0].oldLines, files[1].hunks[0].newStart, files[1].hunks[0].newLines],
    [0, 0, 1, 1],
  );
});

test("parseFileDiffs drops the gateway's clip marker instead of drawing it as a line", () => {
  const files = D.parseFileDiffs("diff -- a.py\n@@ -1 +1 @@\n-x\n+y\n... (120 more chars)");
  assert.deepEqual(files[0].hunks[0].lines, ["-x", "+y"]);
});

test("hunkRows numbers context on both sides, deletions old-only, additions new-only", () => {
  const [h] = D.parseFileDiffs(TWO_FILES)[0].hunks;
  assert.deepEqual(D.hunkRows(h), [
    { kind: "context", old: 34, new: 34, text: "ctx1" },
    { kind: "del", old: 35, text: "old" },
    { kind: "add", new: 35, text: "new" },
    { kind: "context", old: 36, new: 36, text: "ctx2" },
  ]);
});

test("splitRows pairs a deletion run with the addition run after it", () => {
  const h = { oldStart: 1, oldLines: 3, newStart: 1, newLines: 2, lines: ["-a", "-b", "+A", " c"] };
  assert.deepEqual(D.splitRows(h), [
    { left: { no: 1, text: "a", kind: "del" }, right: { no: 1, text: "A", kind: "add" } },
    { left: { no: 2, text: "b", kind: "del" } },
    { left: { no: 3, text: "c", kind: "context" }, right: { no: 2, text: "c", kind: "context" } },
  ]);
});

test("fileDiffsOf groups edits per workspace-relative path in call order and skips other tools", () => {
  const steps = [
    { type: "tool", name: "apply_patch", diff: "diff -- /ws/a.py\n@@ -1 +1 @@\n-x\n+y" },
    { type: "tool", name: "execute", result: "ok" },
    { type: "tool", name: "write_file", diff: "diff -- a.py\n@@ -1 +1,2 @@\n y\n+z" },
    { type: "tool", name: "write_file", diff: "diff -- /elsewhere/b.py\n@@ -0,0 +1 @@\n+q" },
  ];
  const byPath = D.fileDiffsOf(steps, "/ws");
  assert.deepEqual([...byPath.keys()], ["a.py"]);
  const a = byPath.get("a.py");
  assert.equal(a.edits.length, 2);
  assert.deepEqual(D.diffCounts(a.edits), { added: 2, removed: 1 });
  assert.equal(D.oneSided(a.edits), false);
  assert.equal(D.oneSided([[{ oldStart: 0, oldLines: 0, newStart: 1, newLines: 1, lines: ["+q"] }]]), true);
});

test("renderedEdits cuts at the line budget and says so", () => {
  const h = { oldStart: 1, oldLines: 3, newStart: 1, newLines: 3, lines: [" a", " b", " c"] };
  const { edits, truncated } = D.renderedEdits([[h], [h]], 4);
  assert.equal(truncated, true);
  assert.deepEqual(edits.map((hs) => hs.map((x) => x.lines.length)), [[3], [1]]);
  assert.equal(D.renderedEdits([[h]], 3).truncated, false);
});

test("verifyFileMatchesHunks, computeDiffGaps, sliceGapRows, and expandGapState handle top, middle, and bottom gaps", () => {
  const fileLines = Array.from({ length: 60 }, (_, i) => `line ${i + 1}`);
  fileLines[10] = "line 11 added";
  const hunks = [
    {
      oldStart: 10, oldLines: 2, newStart: 10, newLines: 3,
      lines: [" line 10", "+line 11 added", " line 12"],
    },
    {
      oldStart: 40, oldLines: 2, newStart: 41, newLines: 2,
      lines: [" line 41", " line 42"],
    },
  ];
  assert.equal(D.verifyFileMatchesHunks(hunks, fileLines), true);
  assert.equal(D.verifyFileMatchesHunks(hunks, ["changed"]), false);

  const gaps = D.computeDiffGaps(hunks, fileLines.length);
  assert.deepEqual(gaps, [
    { index: 0, newStart: 1, newEnd: 9, delta: 0, position: "top" },
    { index: 1, newStart: 13, newEnd: 40, delta: 1, position: "middle" },
    { index: 2, newStart: 43, newEnd: 60, delta: 1, position: "bottom" },
  ]);

  // Expand 20 lines down from middle gap (28 lines total -> 8 remaining)
  const exp1 = D.expandGapState(gaps[1], undefined, "down", 20);
  const s1 = D.sliceGapRows(gaps[1], exp1, fileLines);
  assert.equal(s1.topRows.length, 20);
  assert.equal(s1.remaining, 8);
  assert.equal(s1.bottomRows.length, 0);
  assert.deepEqual(s1.topRows[0], { kind: "context", old: 12, new: 13, text: "line 13" });

  // Expand 20 lines up from remaining 8 -> clamps cleanly to 0 remaining, no overlap
  const exp2 = D.expandGapState(gaps[1], exp1, "up", 20);
  const s2 = D.sliceGapRows(gaps[1], exp2, fileLines);
  assert.equal(s2.topRows.length, 20);
  assert.equal(s2.bottomRows.length, 8);
  assert.equal(s2.remaining, 0);
  assert.equal(s2.bottomRows[0].new, 33);
  assert.equal(s2.bottomRows[0].old, 32);
  assert.equal(s2.bottomRows[7].new, 40);
  assert.equal(s2.bottomRows[7].old, 39);
});

test("computeDiffGaps handles pure-deletion hunks (newLines === 0) without line-number drift", () => {
  const fileLines = Array.from({ length: 10 }, (_, i) => `row ${i + 1}`);
  const hunks = [{ oldStart: 5, oldLines: 1, newStart: 4, newLines: 0, lines: ["-gone"] }];
  assert.equal(D.verifyFileMatchesHunks(hunks, fileLines), true);
  const gaps = D.computeDiffGaps(hunks, fileLines.length);
  assert.deepEqual(gaps, [
    { index: 0, newStart: 1, newEnd: 4, delta: 0, position: "top" },
    { index: 1, newStart: 5, newEnd: 10, delta: -1, position: "bottom" },
  ]);
  const bot = D.sliceGapRows(gaps[1], D.expandGapState(gaps[1], undefined, "all"), fileLines);
  assert.equal(bot.topRows[0].old, 6);
  assert.equal(bot.topRows[0].new, 5);
});
