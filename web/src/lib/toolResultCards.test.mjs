import assert from "node:assert/strict";
import test, { after } from "node:test";
import { fileURLToPath } from "node:url";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const { CARD_MAX_ROWS, cardCounts, parseToolResultCard } = await vite.ssrLoadModule("/src/lib/toolResultCards.ts");
const { ToolResultCardView } = await vite.ssrLoadModule("/src/components/ToolResultCardView.tsx");
after(() => vite.close());

// Real tool output, as `BuiltinFileTool` returns it.
const READ = "     1\timport os\n     2\tprint('hello')\n     3\t# TODO fix";
const READ_PAGED = "     2\tprint('hello')\n\n[Showing lines 2-2 of 3 total lines]";
const GREP = "/repo/a.py:3:# TODO fix\n/repo/b.ts:1:// TODO later";
const GREP_WINDOW = "/repo/a.py:12: col=40, line_len=900: ...the match...";
const GREP_CAPPED = "/repo/a.py:3:x\n... (7 more results truncated)";
const GREP_NONE = "No matches found for 'ZZZ_nope'";
const GLOB = '[\n  "/repo/a.py",\n  "/repo/b.ts"\n]';

const labels = {
  showAll: (n) => `Show all ${n}`,
  noMatches: "No matches",
  truncated: (n) => `${n} more truncated`,
  questionsTitle: "Recent user questions",
  savedTo: (path) => `Saved to ${path}`,
};
const render = (card, onOpenFile) =>
  renderToStaticMarkup(React.createElement(ToolResultCardView, { card, labels, onOpenFile }));

test("read_file card keeps the line numbers the tool printed", () => {
  const card = parseToolResultCard("read_file", READ);
  assert.deepEqual(card, {
    kind: "read",
    lines: [
      { number: 1, text: "import os" },
      { number: 2, text: "print('hello')" },
      { number: 3, text: "# TODO fix" },
    ],
    note: "",
  });
  assert.deepEqual(cardCounts(card), { lines: 3, matches: 0, files: 0, paths: 0, truncated: 0, hits: 0, questions: 0 });
});

test("read_file card keeps the paging trailer as a note", () => {
  const card = parseToolResultCard("read_file", READ_PAGED);
  assert.equal(card.lines.length, 1);
  assert.equal(card.note, "[Showing lines 2-2 of 3 total lines]");
});

test("grep card groups matches by file and counts them", () => {
  const card = parseToolResultCard("grep", GREP);
  assert.equal(card.total, 2);
  assert.deepEqual(card.files.map((file) => [file.path, file.matches.length]), [["/repo/a.py", 1], ["/repo/b.ts", 1]]);
  assert.deepEqual(card.files[0].matches[0], { lineNumber: 3, line: "# TODO fix" });
  assert.deepEqual(cardCounts(card), { lines: 0, matches: 2, files: 2, paths: 0, truncated: 0, hits: 0, questions: 0 });
});

test("grep card drops the long-line window prefix and reads the truncation trailer", () => {
  assert.equal(parseToolResultCard("grep", GREP_WINDOW).files[0].matches[0].line, "...the match...");
  const capped = parseToolResultCard("grep", GREP_CAPPED);
  assert.equal(capped.truncated, 7);
  assert.equal(capped.total, 1);
});

test("grep card says so when nothing matched", () => {
  const card = parseToolResultCard("grep", GREP_NONE);
  assert.deepEqual(card, { kind: "grep", files: [], total: 0, truncated: 0 });
  assert.match(render(card), /No matches/);
});

test("glob card reads the JSON list and salvages a truncated one", () => {
  assert.deepEqual(parseToolResultCard("glob", GLOB), { kind: "glob", paths: ["/repo/a.py", "/repo/b.ts"] });
  const cut = parseToolResultCard("glob", '[\n  "/repo/a.py",\n\n[Result truncated: too long]');
  assert.deepEqual(cut.paths, ["/repo/a.py"]);
});

test("anything that is not one of the three results keeps the old row", () => {
  assert.equal(parseToolResultCard("read_file", "Error: no such file"), null);
  assert.equal(parseToolResultCard("grep", "Error: rg exploded"), null);
  assert.equal(parseToolResultCard("glob", "not json at all"), null);
  assert.equal(parseToolResultCard("execute", READ), null);
  assert.equal(parseToolResultCard("read_file", ""), null);
});

test("read_file card shows head and tail lines around a collapsed middle", () => {
  const lines = Array.from({ length: 12 }, (_, i) => `     ${i + 1}\tline ${i + 1}`).join("\n");
  const html = render(parseToolResultCard("read_file", lines));
  assert.equal(CARD_MAX_ROWS, 8);
  assert.match(html, /line 1/);
  assert.match(html, /line 4/);
  assert.doesNotMatch(html, /line 5/);
  assert.doesNotMatch(html, /line 8/);
  assert.match(html, /line 9/);
  assert.match(html, /line 12/);
  assert.match(html, /Show all 12/);
});

test("read_file card keeps empty-file notice instead of falling back to raw JSON", () => {
  const card = parseToolResultCard("read_file", "File is empty: /repo/empty.py");
  assert.deepEqual(card, { kind: "read", lines: [], note: "File is empty: /repo/empty.py" });
  const html = render(card);
  assert.match(html, /File is empty: \/repo\/empty\.py/);
});

test("grep card keeps the top eight rows behind show-all", () => {
  const lines = Array.from({ length: 10 }, (_, i) => `/repo/a.py:${i + 1}:match ${i + 1}`).join("\n");
  const html = render(parseToolResultCard("grep", lines));
  // File header occupies row 1 of the 8-row cap, leaving lines 1..7 visible.
  assert.match(html, /match 7/);
  assert.doesNotMatch(html, /match 8/);
  assert.match(html, /Show all 11/);
});

test("grep card renders a header per file and the truncation note", () => {
  const html = render(parseToolResultCard("grep", GREP + "\n... (7 more results truncated)"));
  assert.match(html, /trc-file/);
  assert.match(html, /\/repo\/a\.py/);
  assert.match(html, /7 more truncated/);
});

test("glob paths open the file when the row can", () => {
  const card = parseToolResultCard("glob", GLOB);
  assert.match(render(card, () => {}), /<button[^>]*class="trc-link"/);
  assert.doesNotMatch(render(card), /trc-link/);
});

// fetch_url: `UrlCrawlerTool.url_crawl` JSON inside the external-content wrapper.
const FETCH = '<external_content source="fetch_url" url="https://example.com/a">\n'
  + '{"url": "https://example.com/a", "content": "Title\\nBody line", "save_path": "/tmp/a.txt"}\n'
  + "</external_content>";

test("fetch_url card reads the crawler JSON through the external-content wrapper", () => {
  const card = parseToolResultCard("fetch_url", FETCH);
  assert.deepEqual(card, {
    kind: "fetch",
    url: "https://example.com/a",
    lines: ["Title", "Body line"],
    savePath: "/tmp/a.txt",
  });
  const html = render(card);
  assert.match(html, /<a[^>]*href="https:\/\/example\.com\/a"/);
  assert.match(html, /Saved to \/tmp\/a\.txt/);
  assert.equal(parseToolResultCard("fetch_url", "Error: connection refused"), null);
});

// search_session, as `context_tool.py` prints it.
const SEARCH = "2 hit(s) for 'timeout':\n"
  + "- 12-05 22:31 [1a2b3c4d] user: why does the timeout fire\n"
  + "- 12-05 22:33 [5e6f7a8b] (auto) assistant: the watchdog died\n"
  + "- notes: the same watchdog\n"
  + "\n"
  + "Recent user questions (newest first, 1):\n"
  + "- 12-05 22:40 [9c0d1e2f] and now?";

test("search_session card keeps hits, notes and the questions block apart", () => {
  const card = parseToolResultCard("search_session", SEARCH);
  assert.equal(card.hits.length, 2);
  assert.deepEqual(card.hits[0], {
    stamp: "12-05 22:31",
    uuid: "1a2b3c4d",
    auto: false,
    type: "user",
    snippet: "why does the timeout fire",
  });
  assert.equal(card.hits[1].auto, true);
  assert.equal(card.notes, "the same watchdog");
  assert.equal(card.questions.length, 1);
  assert.deepEqual(cardCounts(card).hits, 2);
  const html = render(card);
  assert.match(html, /Recent user questions/);
  assert.match(html, /auto assistant/);
});

test("a search_session result that is not a hit list keeps the old row", () => {
  assert.equal(parseToolResultCard("search_session", "No session-log matches for 'x'."), null);
  assert.equal(parseToolResultCard("search_session", "scope must be session, project or all."), null);
});

test("web_search has no card: every backend returns its own JSON", () => {
  assert.equal(parseToolResultCard("web_search", '[{"title": "a", "url": "b"}]'), null);
});

test("ToolResultCardView renders a copy button on the result header when rawText is given", () => {
  const card = parseToolResultCard("glob", GLOB);
  const html = renderToStaticMarkup(React.createElement(ToolResultCardView, {
    card,
    rawText: GLOB,
    labels: { ...labels, copy: "复制", copied: "已复制" },
  }));
  assert.match(html, /trc-wrap/);
  assert.match(html, /tool-copy-btn/);
  assert.match(html, /复制/);
});
