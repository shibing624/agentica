import assert from "node:assert/strict";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const { hasMathDelimiters } = await vite.ssrLoadModule("/src/lib/markdownMath.ts");

test("hasMathDelimiters detects inline/block LaTeX delimiters and ignores plain prose", async () => {
  assert.equal(hasMathDelimiters("plain markdown **bold** and `code`"), false);
  assert.equal(hasMathDelimiters("price $100 or $x^2$"), true);
  assert.equal(hasMathDelimiters("inline \\(a+b\\)"), true);
  assert.equal(hasMathDelimiters("block \\[E=mc^2\\]"), true);
  await vite.close();
});
