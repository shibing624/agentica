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
const {
  formatSubagentToolSummary,
  formatToolDisplay,
  formatTraceToolSummary,
  layoutToolDisplay,
  synthesizeToolDiff,
  toolImageSources,
} = await vite.ssrLoadModule("/src/lib/toolDisplay.ts");
after(() => vite.close());

test("execute keeps the complete command in the expanded call body", () => {
  const command = `python -c '${"print(1);".repeat(80)}' --output /tmp/a-very-long-result.json`;

  assert.deepEqual(layoutToolDisplay("execute", command), {
    header: "",
    body: command,
    bodyKind: "call",
  });
});

test("ordinary one-line tool arguments stay in the summary", () => {
  assert.deepEqual(layoutToolDisplay("get_skill_info", "skill_name='agentica'"), {
    header: "skill_name='agentica'",
    body: "",
    bodyKind: "args",
  });
});

test("headless multi-line displays remain in the expanded body", () => {
  const display = "◐ Locate the renderer\n    ○ Update the UI";

  assert.deepEqual(layoutToolDisplay("write_todos", display), {
    header: "",
    body: display,
    bodyKind: "args",
  });
});

test("task rows show subagent_type without inventing a model", () => {
  // The chat row has no live session to resolve the subagent's model from,
  // so no ``model=`` label is added.
  const inherited = formatToolDisplay("task", { description: "Find it", prompt: "find it in src/", subagent_type: "explore" });
  assert.equal(inherited.split("\n")[0], "description='Find it', subagent_type='explore'");
  assert.equal(inherited.split("\n")[1].trim(), "find it in src/");
  assert.ok(!inherited.includes("model="));
});

test("an image analysis call lists deduped images and formats short display paths", () => {
  assert.deepEqual(toolImageSources("analyze_image", { images: [" /tmp/a.png "] }), ["/tmp/a.png"]);
  assert.deepEqual(
    toolImageSources("analyze_image", { images: [" /tmp/a.png ", "https://x/y.png", "/tmp/a.png", "  "], question: "?" }),
    ["/tmp/a.png", "https://x/y.png"],
  );
  assert.deepEqual(toolImageSources("analyze_image", { images: ["  "] }), []);
  assert.deepEqual(toolImageSources("analyze_image", {}), []);
  assert.deepEqual(toolImageSources("read_file", { images: ["/tmp/a.png"] }), []);
  assert.equal(
    formatToolDisplay("analyze_image", { images: ["/repo/a.png", "/repo/b.png", "/repo/c.png", "/repo/d.png"] }, "/repo"),
    "a.png, b.png, c.png +1",
  );
});

test("subagent and trace execute summaries prefer description over raw command/JSON", () => {
  assert.equal(
    formatSubagentToolSummary("execute", { command: "ls -la /tmp", description: "Check wrapper script" }, "ls -la /tmp"),
    "Check wrapper script",
  );
  assert.equal(
    formatSubagentToolSummary("execute", { command: "ls -la /tmp" }, "fallback"),
    "ls -la /tmp",
  );
  assert.equal(
    formatTraceToolSummary("execute", 'execute {"command":"sleep 90","description":"Wait 90s then check tmux"}'),
    "Wait 90s then check tmux",
  );
  assert.equal(
    formatTraceToolSummary("execute", "execute Already summarized description"),
    "Already summarized description",
  );
});

test("synthesizeToolDiff produces unified diffs for edit_file and apply_patch", () => {
  const editDiff = synthesizeToolDiff("edit_file", { file_path: "src/a.ts", old_string: "a = 1", new_string: "a = 2" });
  assert.match(editDiff, /diff -- src\/a\.ts\n@@ -1,1 \+1,1 @@\n-a = 1\n\+a = 2/);
  const patchDiff = synthesizeToolDiff("apply_patch", {
    patch: "*** Begin Patch\n*** Update File: src/b.ts\n@@\n keep\n-old\n+new\n*** End Patch",
  });
  assert.match(patchDiff, /diff -- src\/b\.ts\n@@ -1,2 \+1,2 @@\n keep\n-old\n\+new/);
});
