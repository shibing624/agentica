import assert from "node:assert/strict";
import test, { after } from "node:test";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const M = await vite.ssrLoadModule("/src/lib/messageFiles.ts");
globalThis.localStorage = { getItem: () => null, setItem() {} };
const { MessageFilesCard } = await vite.ssrLoadModule("/src/workspace/MessageFilesCard.tsx");
after(() => vite.close());

const edit = (path, content = "first\nsecond\n") => ({
  type: "tool", name: "write_file", argsStr: JSON.stringify({ file_path: path, content }), result: "ok",
});
const card = (steps) => renderToStaticMarkup(createElement(MessageFilesCard, {
  steps, workspace: "/repo", onOpenFile() {}, onOpenDiff() {},
}));

test("a recorded edit renders on the first paint without waiting for a workspace stat", () => {
  const html = card([edit("/repo/src/main.js")]);
  assert.match(html, /Edited main\.js/);
  assert.match(html, /<span class="add">\+2<\/span>/);
  assert.doesNotMatch(html, /mfc-row/, "one file is the header, not a duplicate row");
});

test("the edit summary shows total changes and folds after four files", () => {
  const html = card(Array.from({ length: 5 }, (_, i) => edit(`src/file${i}.js`)));
  assert.match(html, /Edited 5 files/);
  assert.match(html, /<span class="add">\+10<\/span>/);
  assert.equal(html.match(/class="mfc-row"/g)?.length, 4);
  assert.match(html, /All 5 files/);
});

test("unfinished and failed edits do not create an edited-file card", () => {
  assert.equal(card([{ ...edit("pending.js"), result: undefined }, { ...edit("failed.js"), result: "Error: failed" }]), "");
});

test("a recorded comparison provides removals that write_file arguments cannot report", () => {
  const html = card([{ ...edit("src/main.js"), diff: "diff -- src/main.js\n@@ -1 +1 @@\n-old\n+new" }]);
  assert.match(html, /<span class="add">\+1<\/span><span class="del">-1<\/span>/);
});

test("mention candidates exclude recorded edits but keep named, read and uploaded paths", () => {
  const ws = "/repo";
  const steps = [
    { type: "tool", name: "write_file", argsStr: JSON.stringify({ file_path: "/repo/src/a.ts", content: "x\n" }), result: "ok" },
    { type: "tool", name: "read_file", argsStr: JSON.stringify({ file_path: "/repo/README.md" }), result: "..." },
  ];
  const got = M.mentionedFileCandidates({ content: "see `src/a.ts` and `docs/b.md`", steps, files: ["up.csv"] }, ws);
  assert.deepEqual(got, ["docs/b.md", "README.md", "up.csv"]);
});

test("a path that climbs out of the workspace is not a candidate", () => {
  assert.deepEqual(M.mentionedFileCandidates({ content: "`../secret.txt`" }, "/repo"), []);
});

test("only-read or mentioned turns render no bottom card", () => {
  const readOnly = { type: "tool", name: "read_file", argsStr: JSON.stringify({ file_path: "/repo/README.md" }), result: "ok" };
  assert.equal(card([readOnly]), "");
});

test("inline file mention resolver matches exact paths, aliases, and unique basenames while skipping ambiguous or unknown tokens", () => {
  const edits = [{ path: "src/app.ts", added: 1, removed: 0 }];
  const steps = [
    { type: "tool", name: "edit_file", argsStr: JSON.stringify({ file_path: "/repo/src/app.ts" }), result: "ok" },
    { type: "tool", name: "read_file", argsStr: JSON.stringify({ file_path: "/repo/a/index.ts" }), result: "ok" },
    { type: "tool", name: "read_file", argsStr: JSON.stringify({ file_path: "/repo/b/index.ts" }), result: "ok" },
  ];
  const resolver = M.createInlineFileMentionResolver({
    edits,
    steps,
    mentioned: ["a/index.ts", "b/index.ts", "docs/guide.md"],
    workspace: "/repo",
  });
  assert.ok(resolver);
  assert.deepEqual(resolver.resolve("src/app.ts"), { path: "src/app.ts", title: "/repo/src/app.ts" });
  assert.deepEqual(resolver.resolve("./src/app.ts"), { path: "src/app.ts", title: "/repo/src/app.ts" });
  assert.deepEqual(resolver.resolve("/repo/src/app.ts"), { path: "src/app.ts", title: "/repo/src/app.ts" });
  assert.deepEqual(resolver.resolve("app.ts"), { path: "src/app.ts", title: "/repo/src/app.ts" });
  assert.deepEqual(resolver.resolve("guide.md"), { path: "docs/guide.md", title: "/repo/docs/guide.md" });
  assert.equal(resolver.resolve("index.ts"), undefined, "ambiguous basename must stay inert");
  assert.equal(resolver.resolve("a/index.ts")?.path, "a/index.ts");
  assert.equal(resolver.resolve("missing.ts"), undefined);
  assert.equal(resolver.resolve("npm test"), undefined);
});

test("inline file mention resolver matches unique subpath suffixes and subdir-scoped candidates", () => {
  const ws = "/Users/xuming/Documents/Codes/memhub/exp";
  const steps = [
    { type: "tool", name: "read_file", argsStr: JSON.stringify({ file_path: `${ws}/rsi_closed_loop/scripts/run_math_loop.py` }), result: "ok" },
    { type: "tool", name: "read_file", argsStr: JSON.stringify({ file_path: `${ws}/rsi_closed_loop/scripts/launch_p0_realigned.sh` }), result: "ok" },
  ];
  const content = [
    `整个 ${ws}/rsi_closed_loop/ 目录：`,
    "- `scripts/analyze_retention.py`",
    "- `scripts/prepare_math_splits.py` / `build_math_data.py` / `eval_math_suite.py` / `run_math_loop.py`",
    "- `scripts/launch_p0_realigned.sh`",
  ].join("\n");

  const candidates = M.mentionedFileCandidates({ content, steps }, ws);
  assert.ok(candidates.includes("rsi_closed_loop/scripts/analyze_retention.py"));
  assert.ok(candidates.includes("rsi_closed_loop/scripts/prepare_math_splits.py"));
  assert.ok(candidates.includes("rsi_closed_loop/scripts/build_math_data.py"));
  assert.ok(candidates.includes("rsi_closed_loop/scripts/eval_math_suite.py"));
  assert.ok(candidates.includes("rsi_closed_loop/scripts/launch_p0_realigned.sh"));

  const resolver = M.createInlineFileMentionResolver({
    edits: [],
    steps,
    mentioned: [
      "rsi_closed_loop/scripts/analyze_retention.py",
      "rsi_closed_loop/scripts/prepare_math_splits.py",
      "rsi_closed_loop/scripts/build_math_data.py",
      "rsi_closed_loop/scripts/eval_math_suite.py",
      "rsi_closed_loop/scripts/run_math_loop.py",
      "rsi_closed_loop/scripts/launch_p0_realigned.sh",
      "a/scripts/dup.py",
      "b/scripts/dup.py",
    ],
    workspace: ws,
  });
  assert.equal(resolver.resolve("scripts/analyze_retention.py")?.path, "rsi_closed_loop/scripts/analyze_retention.py");
  assert.equal(resolver.resolve("./scripts/launch_p0_realigned.sh")?.path, "rsi_closed_loop/scripts/launch_p0_realigned.sh");
  assert.equal(resolver.resolve("scripts/launch_p0_realigned.sh")?.path, "rsi_closed_loop/scripts/launch_p0_realigned.sh");
  assert.equal(resolver.resolve("build_math_data.py")?.path, "rsi_closed_loop/scripts/build_math_data.py");
  assert.equal(resolver.resolve("eval_math_suite.py")?.path, "rsi_closed_loop/scripts/eval_math_suite.py");
  assert.equal(resolver.resolve("run_math_loop.py")?.path, "rsi_closed_loop/scripts/run_math_loop.py");
  assert.equal(resolver.resolve("scripts/dup.py"), undefined, "ambiguous subpath suffix stays inert");
});

test("createInlineFileMentionResolver strips a redundant leading workspace folder prefix", () => {
  const ws = "/Users/xuming/Codes/ai_sales";
  const resolver = M.createInlineFileMentionResolver({
    edits: [],
    steps: [],
    mentioned: ["prompts/sales_after.md"],
    workspace: ws,
  });
  assert.equal(resolver.resolve("ai_sales/prompts/sales_after.md")?.path, "prompts/sales_after.md");
  assert.equal(resolver.resolve("prompts/sales_after.md")?.path, "prompts/sales_after.md");
});

test("createInlineFileMentionResolver strips :line / #L suffixes while returning target line metadata", () => {
  const resolver = M.createInlineFileMentionResolver({
    edits: [],
    steps: [],
    mentioned: ["web/src/workspace/WorkspaceBrowser.tsx", "agentica/acp/handlers.py"],
    workspace: "/Users/xuming/Documents/Codes/agentica",
  });
  assert.deepEqual(resolver.resolve("WorkspaceBrowser.tsx:161"), {
    path: "web/src/workspace/WorkspaceBrowser.tsx",
    title: "/Users/xuming/Documents/Codes/agentica/web/src/workspace/WorkspaceBrowser.tsx:161",
    line: 161,
  });
  assert.deepEqual(resolver.resolve("agentica/acp/handlers.py#L42-L50"), {
    path: "agentica/acp/handlers.py",
    title: "/Users/xuming/Documents/Codes/agentica/agentica/acp/handlers.py:42-50",
    line: 42,
    endLine: 50,
  });
});
