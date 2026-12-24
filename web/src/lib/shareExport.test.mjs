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

test("shareTurnKey anchors on identity, never on the array index", () => {
  assert.equal(S.shareTurnKey({ role: "assistant", content: "A", uuid: "u-1", ts: 5 }), "uuid:u-1");
  const noUuid = { role: "user", content: "hello", ts: 7 };
  assert.equal(S.shareTurnKey(noUuid), S.shareTurnKey({ ...noUuid }));
  assert.notEqual(S.shareTurnKey(noUuid), S.shareTurnKey({ ...noUuid, content: "other" }));
  assert.equal(S.shareTurnKey(undefined), "");
});

test("sanitizeShareText keeps short directories and partial path names intact", () => {
  assert.equal(S.sanitizeShareText("a /a/b and banana", "/a"), "a /a/b and banana");
  const clean = S.sanitizeShareText("/repo/src and /repo-old and x/repo", "/repo");
  assert.match(clean, /<workspace>\/src/);
  assert.match(clean, /\/repo-old/);
  assert.match(clean, /x\/repo/);
});

test("exported HTML escapes hostile text and honours lang / extraCss", () => {
  const doc = {
    title: "<script>alert(1)</script>",
    generatedAt: Date.UTC(2026, 11, 23),
    turns: [{
      id: "turn-0",
      index: 1,
      userText: "<img src=x onerror=alert(1)>",
      assistantText: "[click](javascript:alert(1)) <b>bold</b>",
      thinking: "</style><script>alert(2)</script>",
      tools: [{ name: "execute", category: "shell", summary: "<iframe src=//evil>", isError: true }],
    }],
  };
  const html = S.renderShareHtml(doc, {
    includeProcess: true,
    sanitize: false,
    showBrand: true,
    theme: "light",
    lang: "en",
  }, LABELS, undefined, ".katex{font-size:1em}");

  assert.match(html, /<html lang="en"/);
  assert.match(html, /<style>\.katex\{font-size:1em\}<\/style>/);
  assert.match(html, /&lt;img src=x onerror=alert\(1\)&gt;/);
  assert.doesNotMatch(html, /<script>alert/);
  assert.doesNotMatch(html, /<img/);
  assert.doesNotMatch(html, /<iframe/);
  assert.doesNotMatch(html, /href="javascript:/);
  assert.doesNotMatch(html, /<\/style><script>/);
});

test("the standalone copy script reuses an app-rendered code frame", () => {
  const rendered = new Map([[
    "turn-0",
    '<div class="code-frame"><div class="code-frame-bar"><span class="code-frame-lang">py</span></div>'
    + '<div class="code-scroll"><pre class="code-frame-pre"><code class="hljs">print(1)</code></pre></div></div>',
  ]]);
  const html = S.renderShareHtml({
    title: "t",
    generatedAt: 0,
    turns: [{ id: "turn-0", index: 1, assistantText: "```py\nprint(1)\n```", tools: [] }],
  }, { includeProcess: false, sanitize: false, showBrand: false, theme: "light" }, LABELS, rendered);

  assert.match(html, /class="code-frame-bar"/);
  assert.match(html, /var frame = pre\.closest\('\.code-frame'\)/);
  assert.match(html, /bar\.appendChild\(btn\)/);
});

test("fallbackMarkdownToHtml renders headings, fences and inline marks safely", () => {
  const html = S.fallbackMarkdownToHtml("# Title\n\ntext `code` **bold**\n\n```py\nprint('<x>')\n```");
  assert.match(html, /<h1>Title<\/h1>/);
  assert.match(html, /<code>code<\/code>/);
  assert.match(html, /<strong>bold<\/strong>/);
  assert.match(html, /<pre><code class="language-py">print\(&#39;&lt;x&gt;&#39;\)<\/code><\/pre>/);
});
