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
const G = await vite.ssrLoadModule("/src/workspace/codeViewer/grammar.ts");
after(() => vite.close());

test("grammarIdForFilename resolves common languages, JSX/TSX, diffs, and special filenames", () => {
  assert.equal(G.grammarIdForFilename("src/app.tsx"), "tsx");
  assert.equal(G.grammarIdForFilename("src/app.ts"), "typescript");
  assert.equal(G.grammarIdForFilename("src/widget.jsx"), "jsx");
  assert.equal(G.grammarIdForFilename("main.py"), "python");
  assert.equal(G.grammarIdForFilename("changes.patch"), "diff");
  assert.equal(G.grammarIdForFilename("Dockerfile"), "dockerfile");
  assert.equal(G.grammarIdForFilename("CMakeLists.txt"), "cmake");
  assert.equal(G.grammarIdForFilename("config.toml"), "toml");
  assert.equal(G.grammarIdForFilename("unknown.xyz123"), "");
  assert.equal(G.grammarIdForFilename(undefined), "");
});

test("lazyGrammar memoizes successful loads and retries after failure", async () => {
  let calls = 0;
  const loader = G.lazyGrammar(async () => {
    calls += 1;
    if (calls === 1) throw new Error("transient network error");
    return { marker: "ok" };
  });

  await assert.rejects(() => loader(), /transient network error/);
  const first = await loader();
  const second = await loader();
  assert.equal(calls, 2);
  assert.strictEqual(first, second);
});

test("grammarForFilename loads python and diff extensions lazily", async () => {
  const pyLoader = G.grammarForFilename("agentica/runner.py");
  assert.equal(typeof pyLoader, "function");
  const pyExt = await pyLoader();
  assert.ok(pyExt);

  const diffLoader = G.grammarForFilename("fix.diff");
  assert.equal(typeof diffLoader, "function");
  const diffExt = await diffLoader();
  assert.ok(diffExt);
});
