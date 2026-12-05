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
  resolveDesktopShortcut,
  secondaryContentFontSize,
  stepFontSizes,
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

test("stepFontSizes adjusts content roles within bounds and resets on 0", () => {
  const bigger = stepFontSizes({ text: 15, code: 12, terminal: 12 }, 1);
  assert.deepEqual(bigger, { text: 16, code: 13, terminal: 13 });
  const capped = stepFontSizes({ text: FONT_SIZE_SPECS.text.max, code: FONT_SIZE_SPECS.code.max, terminal: 19 }, 1);
  assert.deepEqual(capped, { text: FONT_SIZE_SPECS.text.max, code: FONT_SIZE_SPECS.code.max, terminal: 20 });
  assert.deepEqual(stepFontSizes(bigger, 0), {
    text: FONT_SIZE_SPECS.text.default,
    code: FONT_SIZE_SPECS.code.default,
    terminal: FONT_SIZE_SPECS.terminal.default,
  });
});

test("resolveDesktopShortcut blocks Ctrl/Cmd+R reload (except Ctrl+R in terminal) and maps font zoom keys", () => {
  assert.deepEqual(
    resolveDesktopShortcut({ key: "r", ctrlKey: true, metaKey: false, altKey: false, shiftKey: false }),
    { kind: "block-reload" },
  );
  assert.deepEqual(
    resolveDesktopShortcut({ key: "R", ctrlKey: false, metaKey: true, altKey: false, shiftKey: true }),
    { kind: "block-reload" },
  );
  assert.deepEqual(
    resolveDesktopShortcut({ key: "F5", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false }),
    { kind: "block-reload" },
  );
  assert.equal(
    resolveDesktopShortcut({ key: "r", ctrlKey: true, metaKey: false, altKey: false, shiftKey: false, inTerminal: true }),
    null,
  );
  assert.deepEqual(
    resolveDesktopShortcut({ key: "+", code: "Equal", ctrlKey: true, metaKey: false, altKey: false, shiftKey: true }),
    { kind: "font-step", delta: 1 },
  );
  assert.deepEqual(
    resolveDesktopShortcut({ key: "-", code: "Minus", ctrlKey: false, metaKey: true, altKey: false, shiftKey: false }),
    { kind: "font-step", delta: -1 },
  );
  assert.deepEqual(
    resolveDesktopShortcut({ key: "0", code: "Digit0", ctrlKey: true, metaKey: false, altKey: false, shiftKey: false }),
    { kind: "font-step", delta: 0 },
  );
});
