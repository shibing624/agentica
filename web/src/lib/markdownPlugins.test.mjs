import assert from "node:assert/strict";
import test, { after } from "node:test";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

globalThis.localStorage = {
  getItem: () => null,
  setItem: () => {},
  removeItem: () => {},
};
if (!globalThis.self) globalThis.self = globalThis;

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const { ChatMarkdown, MarkdownLink } = await vite.ssrLoadModule("/src/components/ChatMarkdown.tsx");
const { FilesPanel } = await vite.ssrLoadModule("/src/workspace/FilesPanel.tsx");
const { planPreviewLoad } = await vite.ssrLoadModule("/src/workspace/WorkspaceBrowser.tsx");
const { bustPreviewAssetUrl } = await vite.ssrLoadModule("/src/lib/markdownPlugins.ts");
const read = (path) => readFile(new URL(path, `file://${fileURLToPath(new URL("../../..", import.meta.url))}/`), "utf8");
after(() => vite.close());

function render(text, streaming) {
  return renderToStaticMarkup(React.createElement(ChatMarkdown, { text, streaming }));
}

test("numeric ranges do not turn into strikethrough in chat markdown", () => {
  const text = "- **策略数与\"少打扰\"冲突**：`产品方案:171/:298` 的 P2 = 300~1,500 条/周，按 500 账户算 = 每账户每 2~3 天一条策略，和 §3.4\"没有变化不通知、少而有用\"的承诺张力明显。";
  for (const streaming of [true, false]) {
    const html = render(text, streaming);
    assert.equal(html.includes("<del>"), false, `streaming=${streaming} must not create <del>`);
    assert.match(html, /300~1,500 条\/周/);
    assert.match(html, /每账户每 2~3 天一条策略/);
  }
});

test("local chat links emit an exact workspace download URL in both rendering modes", () => {
  const cases = [
    ["file:///tmp/paper.pdf", "/tmp", "paper.pdf"],
    ["computer:///tmp/a%20b.md", "/tmp", "a b.md"],
    ["file:///C:/report.pdf", "C:/", "report.pdf"],
    ["file://localhost/tmp/source.tar.gz", "/tmp", "source.tar.gz"],
  ];
  for (const streaming of [true, false]) {
    for (const [fileUrl, root, path] of cases) {
      const html = render(`[local](${fileUrl} "Artifact")`, streaming);
      const href = html.match(/<a [^>]*href="([^"]+)"/)?.[1]?.replaceAll("&amp;", "&");
      assert.equal(href, `/api/workspace/content?${new URLSearchParams({ root, path, download: "1" })}`, html);
      assert.match(html, /\bdownload=""/);
      assert.match(html, /\btitle="Artifact"/);
    }
  }
});

test("only a plain click on a previewable file is intercepted", () => {
  const opened = [];
  const onOpenFile = (path) => opened.push(path);
  const el = MarkdownLink({ localPath: "/tmp/a b.md", children: "notes", onOpenFile });
  assert.equal(typeof el.props.onClick, "function");
  let prevented = false;
  const click = { button: 0, preventDefault() { prevented = true; } };
  el.props.onClick({ ...click, metaKey: true });
  assert.equal(prevented, false);
  assert.deepEqual(opened, []);
  el.props.onClick(click);
  assert.equal(prevented, true);
  assert.deepEqual(opened, ["/tmp/a b.md"]);

  const archive = MarkdownLink({ localPath: "/tmp/source.tar.gz", children: "archive", onOpenFile });
  assert.equal(archive.props.download, true);
  assert.equal(archive.props.onClick, undefined);
  const noPanel = MarkdownLink({ localPath: "/tmp/paper.pdf", children: "paper" });
  assert.equal(noPanel.props.download, true);
  assert.equal(noPanel.props.onClick, undefined);
});

test("ordinary web links never become local actions based on their query string", () => {
  const href = "https://example.com/api/workspace/content?root=/tmp&path=source.tar.gz&local_file=1";
  const link = MarkdownLink({ href, children: "web" });
  assert.equal(link.props.href, href);
  assert.equal(link.props.onClick, undefined);
  assert.equal(link.props.download, undefined);
});

test("chat file menu is exposed only for structured local links and respects host access", () => {
  const text = "[report](file:///repo/report.pdf) [private](file:///elsewhere/readme.md) [website](https://example.com/report.pdf)";
  const markup = (canOpenHost) => renderToStaticMarkup(React.createElement(ChatMarkdown, {
    text, onOpenFile() {}, fileContext: { sessionId: "test", workspace: "/repo", canOpenHost },
  }));
  const admin = markup(true);
  assert.equal((admin.match(/aria-haspopup="menu"/g) || []).length, 2);
  assert.match(admin, /<a [^>]*href="https:\/\/example\.com\/report\.pdf">website<\/a>/);
  const member = markup(false);
  assert.equal((member.match(/aria-haspopup="menu"/g) || []).length, 1);
  assert.match(member, /<button [^>]*aria-haspopup="menu"[^>]*>.*<\/svg>report<\/button> private /);
  assert.doesNotMatch(member, /root=|%2Felsewhere/);
});

test("workspace file tabs offer file actions without treating other tabs or unscoped member files as files", () => {
  const panel = {
    open: true, width: 600, active: "file:report.csv", canTerminal: false,
    scope: { root: "/repo", session_id: "test", binding: "test-binding" },
    tabs: [
      { key: "files", kind: "files" },
      { key: "file:report.csv", kind: "file", path: "report.csv" },
      { key: "file:/elsewhere/private.md", kind: "file", path: "/elsewhere/private.md" },
      { key: "browser:page", kind: "browser", url: "https://example.test" },
    ],
  };
  const html = renderToStaticMarkup(React.createElement(FilesPanel, { root: "/repo", panel }));
  assert.equal((html.match(/aria-haspopup="menu"/g) || []).length, 1);
  assert.match(html, /<div [^>]*role="tab"[^>]*title="report\.csv"[^>]*aria-haspopup="menu"/);
});

test("local image URLs and nonlocal file hosts do not generate workspace requests", () => {
  for (const streaming of [true, false]) {
    const html = render("![image](file:///tmp/figure.png) [network](file://remote.example/notes.md)", streaming);
    assert.doesNotMatch(html, /(?:href|src)="(?:file:|\/api\/workspace\/content|")/);
  }
});

test("local and extensionless markdown images resolve cleanly for admin and obey workspace scope for members", () => {
  const dshObj = "/Users/xuming/.dsh/attachments/v1/objects/60/60fa211ddd227da2541f3911949c3fc84880458e6436df268929871080e785d0";
  const md = [
    `![CUA 实际操作 TextEdit](<${dshObj}>)`,
    "![home](~/shots/demo.png)",
    "![file](file:///tmp/figure.png)",
    "![rel](assets/pic.png)",
    "![inside](/repo/assets/in.png)",
    "![escape](../secret.png)",
    "![web](https://example.com/a.png)",
  ].join(" ");
  const adminCtx = { sessionId: "s1", workspace: "/repo", canOpenHost: true };
  for (const streaming of [true, false]) {
    const adminHtml = renderToStaticMarkup(React.createElement(ChatMarkdown, {
      text: md, streaming, fileContext: adminCtx,
    })).replaceAll("&amp;", "&");
    assert.match(adminHtml, new RegExp(`src="/api/workspace/content\\?root=${encodeURIComponent("/Users/xuming/.dsh/attachments/v1/objects/60").replaceAll("%", "%")}&path=60fa`));
    assert.match(adminHtml, /src="\/api\/workspace\/content\?root=%7E%2Fshots&path=demo\.png"/);
    assert.match(adminHtml, /src="\/api\/workspace\/content\?root=%2Ftmp&path=figure\.png"/);
    assert.match(adminHtml, /src="\/api\/workspace\/content\?root=%2Frepo&path=assets%2Fpic\.png"/);
    assert.match(adminHtml, /src="\/api\/workspace\/content\?root=%2Frepo&path=assets%2Fin\.png"/);
    assert.match(adminHtml, /src="https:\/\/example\.com\/a\.png"/);
    assert.doesNotMatch(adminHtml, /secret\.png/);
  }

  const memberCtx = {
    sessionId: "s1",
    workspace: "/repo",
    canOpenHost: false,
    scope: { root: "/repo", session_id: "s1", binding: "b1" },
  };
  const memberHtml = renderToStaticMarkup(React.createElement(ChatMarkdown, {
    text: md, streaming: false, fileContext: memberCtx,
  })).replaceAll("&amp;", "&");
  assert.match(memberHtml, /src="\/api\/workspace\/content\?session_id=s1&binding=b1&path=assets%2Fpic\.png"/);
  assert.match(memberHtml, /src="\/api\/workspace\/content\?session_id=s1&binding=b1&path=assets%2Fin\.png"/);
  assert.doesNotMatch(memberHtml, /60fa211|demo\.png|figure\.png|secret\.png/);
});

test("double tildes still render strikethrough in chat markdown", () => {
  const text = "~~obsolete~~ and 300~1,500";
  for (const streaming of [true, false]) {
    const html = render(text, streaming);
    assert.match(html, /<del>obsolete<\/del>/);
    assert.match(html, /300~1,500/);
  }
});

test("LLM <br> / <br/> / <br /> render as line breaks in prose and GFM tables without enabling raw HTML", () => {
  const prose =
    "① 199 / 199 题（100%） 严格跨两个不同历史日期（d_old < d_new < d_probe），客户在 d_new 亲口声明“将旧值改为新值、旧值作废”，直接触发自建 Jev 的 ADD_OVERRIDE 归档旧节点（而 ADD-only 的 mem0 无法删除旧节点）；<br>② fact_1（仅新值）与 superseded（仅旧值）100% 零重叠";
  for (const streaming of [true, false]) {
    const html = render(prose, streaming);
    assert.equal(html.includes("&lt;br&gt;"), false, `streaming=${streaming} should render <br> instead of escaping`);
    assert.match(html, /<br\s*\/?>/);
    assert.match(html, /d_old &lt; d_new &lt; d_probe/);
  }

  const table = [
    "| 指标 | **Internal-1108**<br>(4B / 9B %) |",
    "|---|---|",
    "| 覆盖 | ① 第一条<br/>② 第二条<br />③ 第三条 |",
  ].join("\n");
  for (const streaming of [true, false]) {
    const html = render(table, streaming);
    assert.equal(html.includes("&lt;br"), false);
    assert.equal((html.match(/<br\s*\/?>/g) || []).length, 3);
    assert.match(html, /<div class="md-table"><table>/);
  }
});

test("code spans, code fences, and non-br HTML tags stay safely escaped", () => {
  const text = "行内 `<br>`、占位符 <user_id> 与 <script>alert(1)</script>\n\n```html\n<div>a<br>b</div>\n```";
  for (const streaming of [true, false]) {
    const html = render(text, streaming);
    assert.match(html, /<code>&lt;br&gt;<\/code>/);
    assert.match(html, /&lt;user_id&gt;/);
    assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);
    assert.equal(html.includes("<script>"), false);
    assert.equal(/<br\s*\/?>/i.test(html), false, `streaming=${streaming} must not emit a real <br> inside code`);
    assert.match(html, streaming ? /a&lt;br&gt;b/ : /&lt;<span class="hljs-name">br<\/span>&gt;/);
  }
});

test("inline code file paths link only on settled renders, never inside anchors or code fences", async () => {
  const { createInlineFileMentionResolver } = await vite.ssrLoadModule("/src/lib/messageFiles.ts");
  const resolver = createInlineFileMentionResolver({
    edits: [{ path: "src/app.ts", added: 1, removed: 0 }],
    mentioned: ["docs/guide.md"],
    workspace: "/repo",
  });
  const fileContext = { sessionId: "s1", workspace: "/repo", canOpenHost: true };
  const text = [
    "Edit `src/app.ts`, read `guide.md`, keep `missing.ts` plain,",
    "skip [`src/app.ts`](https://example.com) inside links,",
    "\n```ts\nsrc/app.ts\n```",
  ].join(" ");
  const settled = renderToStaticMarkup(React.createElement(ChatMarkdown, {
    text, streaming: false, fileContext, fileMentions: resolver, onOpenFile() {},
  }));
  assert.equal((settled.match(/class="chat-file-link"/g) || []).length, 2);
  assert.match(settled, /<code><a[^>]*class="chat-file-link"[^>]*>.*?src\/app\.ts<\/a><\/code>/);
  assert.match(settled, /<code><a[^>]*class="chat-file-link"[^>]*>.*?guide\.md<\/a><\/code>/);
  assert.match(settled, /<code>missing\.ts<\/code>/);
  assert.match(settled, /<a href="https:\/\/example\.com"><code>src\/app\.ts<\/code><\/a>/);

  const live = renderToStaticMarkup(React.createElement(ChatMarkdown, {
    text, streaming: true, fileContext, fileMentions: resolver, onOpenFile() {},
  }));
  assert.equal((live.match(/class="chat-file-link"/g) || []).length, 0);
});

test("inline relative file links resolve their href against workspace/scope instead of an empty root", async () => {
  const { createInlineFileMentionResolver } = await vite.ssrLoadModule("/src/lib/messageFiles.ts");
  const resolver = createInlineFileMentionResolver({
    edits: [],
    mentioned: ["agentica/cli/interactive/stream_loop.py"],
    workspace: "/Users/xuming/Documents/Codes/agentica",
  });
  const html = renderToStaticMarkup(React.createElement(ChatMarkdown, {
    text: "See `agentica/cli/interactive/stream_loop.py`.",
    streaming: false,
    fileContext: {
      sessionId: "s1",
      workspace: "/Users/xuming/Documents/Codes/agentica",
      canOpenHost: true,
    },
    fileMentions: resolver,
    onOpenFile() {},
  })).replaceAll("&amp;", "&");
  assert.match(
    html,
    /href="\/api\/workspace\/content\?root=%2FUsers%2Fxuming%2FDocuments%2FCodes%2Fagentica&path=agentica%2Fcli%2Finteractive%2Fstream_loop\.py&download=1"/,
  );
});

test("planPreviewLoad reloads an already-open file preview when revision changes while preserving mode", () => {
  const targetKey = "/tmp/report.html\0/tmp\0report.html";
  assert.equal(planPreviewLoad({ targetKey: "", revision: "" }, { active: true, targetKey, revision: "10:1:0" }), "load");
  assert.equal(planPreviewLoad({ targetKey, revision: "10:1:0" }, { active: true, targetKey, revision: "10:1:0" }), "skip");
  assert.equal(planPreviewLoad({ targetKey, revision: "10:1:0" }, { active: false, targetKey, revision: "10:2:0" }), "skip");
  assert.equal(planPreviewLoad({ targetKey, revision: "10:1:0" }, { active: true, targetKey, revision: "10:2:0" }), "reload");
  assert.equal(planPreviewLoad({ targetKey, revision: "10:1:0" }, { active: true, targetKey: "other", revision: "10:1:0" }), "load");
});

test("bare local filesystem markdown links with :line open in the side panel with line position preserved", () => {
  const md = "[WorkspaceBrowser.tsx:161](/Users/xuming/Documents/Codes/agentica/web/src/workspace/WorkspaceBrowser.tsx:161)";
  const html = renderToStaticMarkup(React.createElement(ChatMarkdown, {
    text: md,
    streaming: false,
    fileContext: {
      sessionId: "s1",
      workspace: "/Users/xuming/Documents/Codes/agentica",
      canOpenHost: true,
    },
    onOpenFile() {},
  })).replaceAll("&amp;", "&");
  assert.match(html, /class="chat-file-link"/);
  assert.match(html, /class="ft-icon ft-code"/);
  assert.match(
    html,
    /href="\/api\/workspace\/content\?root=%2FUsers%2Fxuming%2FDocuments%2FCodes%2Fagentica%2Fweb%2Fsrc%2Fworkspace&path=WorkspaceBrowser\.tsx&download=1"/,
  );
  assert.doesNotMatch(html, /WorkspaceBrowser\.tsx%3A161/);

  const scopedHtml = renderToStaticMarkup(React.createElement(ChatMarkdown, {
    text: md,
    streaming: false,
    fileContext: {
      sessionId: "s1",
      workspace: "/Users/xuming/Documents/Codes/agentica",
      canOpenHost: true,
      scope: { root: "/Users/xuming/Documents/Codes/agentica", session_id: "s1", binding: "b1" },
    },
    onOpenFile() {},
  })).replaceAll("&amp;", "&");
  assert.match(
    scopedHtml,
    /href="\/api\/workspace\/content\?session_id=s1&binding=b1&path=web%2Fsrc%2Fworkspace%2FWorkspaceBrowser\.tsx&download=1"/,
  );
  const memberHtml = renderToStaticMarkup(React.createElement(ChatMarkdown, {
    text: md,
    streaming: false,
    fileContext: {
      sessionId: "s1",
      workspace: "/Users/xuming/Documents/Codes/agentica",
      canOpenHost: false,
      scope: { root: "/Users/xuming/Documents/Codes/agentica", session_id: "s1", binding: "b1" },
    },
    onOpenFile() {},
  }));
  assert.match(memberHtml, /<button[^>]*class="chat-file-link"[^>]*>.*WorkspaceBrowser\.tsx:161<\/button>/);

  const opened = [];
  const link = MarkdownLink({
    localPath: "/Users/xuming/Documents/Codes/agentica/web/src/workspace/WorkspaceBrowser.tsx:161",
    children: "WorkspaceBrowser.tsx:161",
    onOpenFile: (p) => opened.push(p),
  });
  let prevented = false;
  link.props.onClick({ button: 0, preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.deepEqual(opened, ["/Users/xuming/Documents/Codes/agentica/web/src/workspace/WorkspaceBrowser.tsx:161"]);
});

test("relative directory links in chat markdown support both left-click open and right-click context menu", () => {
  const md = "- [实验数据与中间结果](./correction_learnability/data/)";
  const html = renderToStaticMarkup(React.createElement(ChatMarkdown, {
    text: md,
    streaming: false,
    fileContext: {
      sessionId: "s1",
      workspace: "/Users/xuming/Documents/Codes/agentica",
      canOpenHost: true,
      scope: { root: "/Users/xuming/Documents/Codes/agentica", session_id: "s1", binding: "b1" },
    },
    onOpenFile() {},
  }));
  assert.match(html, /<button[^>]*class="chat-file-link"[^>]*aria-haspopup="menu"[^>]*>.*实验数据与中间结果<\/button>/);
  assert.equal(html.includes("download="), false);

  const opened = [];
  const dirLink = MarkdownLink({
    localPath: "./correction_learnability/data/",
    children: "实验数据与中间结果",
    onOpenFile: (p) => opened.push(p),
  });
  let prevented = false;
  dirLink.props.onClick({ button: 0, preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.deepEqual(opened, ["./correction_learnability/data/"]);
});

test("manual preview refresh cache-busts markdown image URLs", () => {
  const ext = "https://raw.githubusercontent.com/shibing624/selfloop-rl/main/docs/assets/benchmark_selfloop.png";
  assert.equal(bustPreviewAssetUrl(ext, 0), ext);
  assert.equal(bustPreviewAssetUrl(ext, 3), `${ext}?_v=3`);
  assert.equal(
    bustPreviewAssetUrl("https://example.com/a.png?raw=1#frag", 2),
    "https://example.com/a.png?raw=1&_v=2#frag",
  );
  assert.equal(
    bustPreviewAssetUrl("/api/workspace/content?root=%2Ftmp&path=a.png", 4),
    "/api/workspace/content?root=%2Ftmp&path=a.png&_v=4",
  );
  // data/blob and signed cloud URLs must keep their exact URL.
  for (const url of [
    "data:image/png;base64,AAAA",
    "blob:http://localhost/abc",
    "https://bucket.s3.amazonaws.com/a.png?X-Amz-Signature=deadbeef&X-Amz-Credential=abc",
    "https://cdn.example.com/a.png?OSSAccessKeyId=x&Signature=y",
  ]) {
    assert.equal(bustPreviewAssetUrl(url, 5), url);
  }
});

test("markdown preview forwards the refresh token to image URLs", async () => {
  const browser = await read("web/src/workspace/WorkspaceBrowser.tsx");
  assert.match(browser, /bustPreviewAssetUrl\(resolved, cacheBust \?\? 0\)/);
  assert.match(browser, /refreshGenerations\.set\(targetKey, next\)/);
  assert.match(browser, /cacheBust=\{cacheBust\}/);
});

