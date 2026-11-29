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
after(() => vite.close());
const {
  FONT_SIZE_SPECS,
  applyFontSizesToRoot,
  normalizeFontSize,
  readStoredFontSizes,
  secondaryContentFontSize,
} = await vite.ssrLoadModule("/src/lib/fontSize.ts");

test("normalizeFontSize clamps to role bounds and falls back on non-numeric input", () => {
  assert.equal(normalizeFontSize("text", null), FONT_SIZE_SPECS.text.default);
  assert.equal(normalizeFontSize("text", true), FONT_SIZE_SPECS.text.default);
  assert.equal(normalizeFontSize("text", "abc"), FONT_SIZE_SPECS.text.default);
  assert.equal(normalizeFontSize("text", 6), FONT_SIZE_SPECS.text.min);
  assert.equal(normalizeFontSize("text", 30), FONT_SIZE_SPECS.text.max);
  assert.equal(normalizeFontSize("text", "18"), 18);
  assert.equal(normalizeFontSize("code", 25), FONT_SIZE_SPECS.code.max);
  assert.equal(normalizeFontSize("terminal", 8), FONT_SIZE_SPECS.terminal.min);
});

test("readStoredFontSizes and applyFontSizesToRoot write expected CSS custom properties", () => {
  const store = new Map([
    [FONT_SIZE_SPECS.text.storageKey, "18"],
    [FONT_SIZE_SPECS.code.storageKey, "14"],
    [FONT_SIZE_SPECS.terminal.storageKey, "16"],
  ]);
  const sizes = readStoredFontSizes({ getItem: (k) => store.get(k) ?? null });
  assert.deepEqual(sizes, { text: 18, code: 14, terminal: 16 });

  const props = new Map();
  const fakeRoot = {
    style: { setProperty: (k, v) => props.set(k, v) },
  };
  applyFontSizesToRoot(fakeRoot, sizes);
  assert.equal(props.get("--content-font-size"), "18px");
  assert.equal(props.get("--content-font-delta"), "3px");
  assert.equal(props.get("--content-font-size-secondary"), `${secondaryContentFontSize(18)}px`);
  assert.equal(props.get("--code-font-size"), "14px");
  assert.equal(props.get("--terminal-font-size"), "16px");
});
