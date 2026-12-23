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
const S = await vite.ssrLoadModule("/src/lib/shareExport.ts");
after(() => vite.close());

const LABELS = {
  user: "User",
  assistant: "Assistant",
  processTitle: (n, hasThink) => `${hasThink ? "Thought · " : ""}${n} tool step(s)`,
  thinkingLabel: "Thinking",
  brandTagline: "Open-source local-first AI agent",
  scanRepo: "Scan for GitHub repo",
  copyCode: "Copy",
  copiedCode: "Copied",
};

test("extractShareTurns groups Q&A pairs, skips commands/steers, and preserves tool summaries", () => {
  const msgs = [
    { role: "user", content: "/compact", command: true },
    { role: "user", content: "Explain share export", ts: 1000 },
    {
      role: "assistant",
      content: "fallback",
      model: "claude-opus-4-6",
      durationMs: 2400,
      ts: 3400,
      parts: [
        { kind: "think", text: "Check existing routes first." },
        { kind: "tool", name: "read_file", argsStr: JSON.stringify({ file_path: "/repo/a.py" }), result: "1\tx", isError: false },
        { kind: "tool", name: "execute", argsStr: JSON.stringify({ command: "pytest", description: "Run tests" }), result: "1 failed", isError: false, exitCode: 1 },
        { kind: "text", text: "Here is the design." },
      ],
    },
    { role: "user", content: "hurry", steer: true },
    { role: "user", content: "expanded skill prompt", skill: { name: "review", args: "HEAD" }, ts: 4000 },
    { role: "assistant", content: "Looks good.", ts: 5000 },
  ];

  const turns = S.extractShareTurns(msgs, "/repo");
  assert.equal(turns.length, 2);
  assert.equal(turns[0].userText, "Explain share export");
  assert.equal(turns[0].assistantText, "Here is the design.");
  assert.equal(turns[0].thinking, "Check existing routes first.");
  assert.equal(turns[0].tools.length, 2);
  assert.equal(turns[0].tools[1].summary, "Run tests");
  assert.equal(turns[0].tools[1].exitCode, 1);
  assert.equal(turns[0].assistantMsgIdx, 2);
  assert.equal(turns[1].userText, "/review HEAD");
  assert.equal(turns[1].assistantMsgIdx, 5);
});

test("selectShareTurns handles turn, answer_only, up_to_turn, and custom checkbox selection", () => {
  const turns = [
    { id: "turn-0", index: 1, userMsgIdx: 0, assistantMsgIdx: 1, userText: "Q1", assistantText: "A1", tools: [] },
    { id: "turn-1", index: 2, userMsgIdx: 2, assistantMsgIdx: 3, userText: "Q2", assistantText: "A2", tools: [] },
    { id: "turn-2", index: 3, userMsgIdx: 4, assistantMsgIdx: 5, userText: "Q3", assistantText: "A3", tools: [] },
  ];

  assert.deepEqual(S.selectShareTurns(turns, "turn", 3).map((t) => t.id), ["turn-1"]);
  const ansOnly = S.selectShareTurns(turns, "answer_only", 3);
  assert.equal(ansOnly.length, 1);
  assert.equal(ansOnly[0].userText, undefined);
  assert.equal(ansOnly[0].assistantText, "A2");
  assert.deepEqual(S.selectShareTurns(turns, "up_to_turn", 3).map((t) => t.id), ["turn-0", "turn-1"]);
  assert.deepEqual(
    S.selectShareTurns(turns, "session", undefined, new Set(["turn-0", "turn-2"])).map((t) => t.id),
    ["turn-0", "turn-2"],
  );
});

test("sanitizeShareText masks workspace paths, home dirs, and API secrets", () => {
  const raw = [
    "File: /Users/alice/work/agentica/web/src/App.tsx",
    "Home: /home/bob/.env",
    "Key: sk-proj-1234567890abcdefghijklmnop",
    "Token: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature12345",
    "GitHub: ghp_1234567890abcdef1234567890abcdef",
    "Env: COS_SECRET_KEY=my_super_secret_value_12345",
  ].join("\n");

  const clean = S.sanitizeShareText(raw, "/Users/alice/work/agentica");
  assert.match(clean, /<workspace>\/web\/src\/App\.tsx/);
  assert.match(clean, /~\/\.env/);
  assert.doesNotMatch(clean, /alice|bob|1234567890abcdef|my_super_secret_value/);
  assert.match(clean, /sk-\*\*\*REDACTED\*\*\*/);
  assert.match(clean, /ghp_\*\*\*REDACTED\*\*\*/);
  assert.match(clean, /COS_SECRET_KEY=\*\*\*REDACTED\*\*\*/);
});

test("renderShareMarkdown and renderShareHtml respect process, sanitization, and brand toggles", () => {
  const doc = {
    title: "Debug /Users/alice/proj",
    model: "deepseek-v4",
    generatedAt: Date.UTC(2026, 11, 23, 9, 30),
    turns: [{
      id: "turn-0",
      index: 1,
      userText: "Check /Users/alice/proj/app.py with sk-1234567890abcdefghij",
      assistantText: "Fixed it.\n\n```py\nprint('ok')\n```",
      thinking: "Inspecting app.py",
      tools: [{ name: "read_file", category: "read", summary: "/Users/alice/proj/app.py", isError: false }],
      model: "deepseek-v4",
    }],
  };

  const md = S.renderShareMarkdown(doc, {
    includeProcess: true,
    sanitize: true,
    showBrand: true,
    theme: "light",
    workspaceDir: "/Users/alice/proj",
  }, LABELS);
  assert.match(md, /# Debug <workspace>/);
  assert.match(md, /<details>/);
  assert.match(md, /github\.com\/shibing624\/agentica/);
  assert.doesNotMatch(md, /alice|sk-1234567890/);

  const html = S.renderShareHtml(doc, {
    includeProcess: false,
    sanitize: true,
    showBrand: true,
    theme: "dark",
    workspaceDir: "/Users/alice/proj",
  }, LABELS);
  assert.match(html, /^<!doctype html>/);
  assert.match(html, /data-theme="dark"/);
  assert.doesNotMatch(html, /<details class="proc">/);
  assert.match(html, /https:\/\/github\.com\/shibing624\/agentica/);
  assert.match(html, /viewBox="0 0 33 33"/);
  assert.doesNotMatch(html, /alice|sk-1234567890/);

  const htmlNoBrand = S.renderShareHtml(doc, {
    includeProcess: false,
    sanitize: false,
    showBrand: false,
    theme: "auto",
  }, LABELS);
  assert.doesNotMatch(htmlNoBrand, /<footer class="sheet-foot">/);
  assert.match(htmlNoBrand, /alice/);
});

test("resolvePngPixelRatio scales down tall cards and flags over-limit heights", () => {
  assert.deepEqual(S.resolvePngPixelRatio(3000), { ratio: 2, tooTall: false });
  assert.deepEqual(S.resolvePngPixelRatio(9000), { ratio: 1.5, tooTall: false });
  assert.deepEqual(S.resolvePngPixelRatio(12000), { ratio: 1, tooTall: false });
  assert.deepEqual(S.resolvePngPixelRatio(18000), { ratio: 1, tooTall: true });
});

test("shareFilename produces safe cross-platform filenames", () => {
  assert.equal(S.shareFilename("Fix: /api/share?v=1", "png"), "agentica-Fix-api-share-v=1.png");
  assert.equal(S.shareFilename("", "html"), "agentica-share.html");
});
