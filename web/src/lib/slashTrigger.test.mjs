import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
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
const { detectSlashTrigger, insertSkillToken, spliceOutSpan } = await vite.ssrLoadModule("/src/lib/slashTrigger.ts");
after(() => vite.close());

const atEnd = (text) => detectSlashTrigger(text, text.length);

test("detectSlashTrigger triggers at start, after whitespace, punctuation, and CJK text", () => {
  assert.deepEqual(atEnd("/"), { query: "", position: "leading", start: 0, end: 1 });
  assert.deepEqual(atEnd("/pa"), { query: "pa", position: "leading", start: 0, end: 3 });
  assert.deepEqual(atEnd("  \n /go"), { query: "go", position: "leading", start: 4, end: 7 });
  assert.deepEqual(atEnd("帮我看下 /pa"), { query: "pa", position: "inline", start: 5, end: 8 });
  assert.deepEqual(atEnd("帮我看下/"), { query: "", position: "inline", start: 4, end: 5 });
  assert.deepEqual(atEnd("帮我看下/pa"), { query: "pa", position: "inline", start: 4, end: 7 });
  assert.deepEqual(atEnd("第一行\n/co"), { query: "co", position: "inline", start: 4, end: 7 });
  assert.deepEqual(atEnd("see (/go"), { query: "go", position: "inline", start: 5, end: 8 });
  assert.deepEqual(atEnd("note: /go"), { query: "go", position: "inline", start: 6, end: 9 });
});

test("detectSlashTrigger ignores URLs, POSIX/Windows paths, dates, and mid-word slashes", () => {
  assert.equal(atEnd("https://example"), null);
  assert.equal(atEnd("see https://a.b/c/d"), null);
  assert.equal(atEnd("C:/Users/me"), null);
  assert.equal(atEnd("src/app.ts"), null);
  assert.equal(atEnd("./scripts/run.sh"), null);
  assert.equal(atEnd("../README.md"), null);
  assert.equal(atEnd("~/Documents"), null);
  assert.equal(atEnd("2026/12/21"), null);
  assert.equal(atEnd("/goal already has space"), null);
});

test("detectSlashTrigger respects mid-text caret position", () => {
  assert.deepEqual(detectSlashTrigger("帮我 /pa 这篇论文", 6), {
    query: "pa", position: "inline", start: 3, end: 6,
  });
  assert.equal(detectSlashTrigger("/goal", 0), null);
});

test("insertSkillToken preserves existing text and adds clean whitespace boundaries", () => {
  assert.deepEqual(insertSkillToken("", 0, 0, "/paper-analysis"), {
    text: "/paper-analysis ", caret: 16,
  });
  // Picking a skill from `+` after half-typed Chinese text keeps the prefix.
  assert.deepEqual(insertSkillToken("帮我分析这篇论文", 8, 8, "/paper-analysis"), {
    text: "帮我分析这篇论文 /paper-analysis ", caret: 25,
  });
  // Already has trailing space: no double space.
  assert.deepEqual(insertSkillToken("帮我分析这篇论文 ", 9, 9, "/paper-analysis"), {
    text: "帮我分析这篇论文 /paper-analysis ", caret: 25,
  });
  // Replacing an inline `/pa` typed right after Chinese text without a space.
  assert.deepEqual(insertSkillToken("帮我看下/pa", 4, 7, "/paper-analysis"), {
    text: "帮我看下 /paper-analysis ", caret: 21,
  });
  // Replacing an inline `/pa` in the middle of a sentence preserves both sides.
  assert.deepEqual(insertSkillToken("帮我看 /pa 这篇论文", 4, 7, "/paper-analysis"), {
    text: "帮我看 /paper-analysis 这篇论文", caret: 20,
  });
  // Inserting at mid-sentence caret via `+` preserves both sides.
  assert.deepEqual(insertSkillToken("请用检查代码", 2, 2, "/code-review"), {
    text: "请用 /code-review 检查代码", caret: 16,
  });
});

test("spliceOutSpan removes only the trigger token and collapses duplicate spaces", () => {
  assert.deepEqual(spliceOutSpan("/model", 0, 6), { text: "", caret: 0 });
  assert.deepEqual(spliceOutSpan("  /model", 2, 8), { text: "", caret: 0 });
  assert.deepEqual(spliceOutSpan("帮我看下 /model", 5, 11), { text: "帮我看下 ", caret: 5 });
  assert.deepEqual(spliceOutSpan("帮我看下 /model 这个问题", 5, 11), { text: "帮我看下 这个问题", caret: 5 });
  assert.deepEqual(spliceOutSpan("帮我看下/goal", 4, 9), { text: "帮我看下", caret: 4 });
});

test("composer file input does not restrict accept to image/* so all file types stay selectable", () => {
  const src = readFileSync(new URL("../pages/ChatPage.tsx", import.meta.url), "utf8");
  const match = /<input\b[^>]*id="fileInput"[^>]*>/.exec(src);
  assert.ok(match, "composer fileInput exists");
  assert.doesNotMatch(match[0], /\baccept=/);
});
