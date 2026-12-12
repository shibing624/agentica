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
const H = await vite.ssrLoadModule("/src/lib/highlight.ts");
const FP = await vite.ssrLoadModule("/src/lib/filePath.ts");
after(() => vite.close());

test("python fences tagged python3 / py3 are highlighted as python", () => {
  for (const tag of ["python", "py", "python3", "py3"]) {
    assert.equal(H.resolveLanguage(tag), "python", tag);
    assert.match(H.highlightToHtml("def f():\n    return 1\n", tag), /hljs-keyword">def</, tag);
  }
});

test("a large source file still gets colors: the cap covers the 256 KB preview", () => {
  const body = "def f(x):\n    return x  # n\n".repeat(4000); // ~120 KB, like runner/loop.py
  assert.ok(body.length > 64 * 1024 && body.length <= H.HIGHLIGHT_LIMIT);
  assert.match(H.highlightToHtml(body, "python", body.length <= H.HIGHLIGHT_LIMIT), /hljs-comment/);
});

test("LaTeX files (.tex, .sty, .cls, .bib) resolve to latex highlighting and code preview", () => {
  for (const name of ["paper/main.tex", "style.sty", "neurips.cls", "refs.bib"]) {
    assert.equal(H.languageFromFilename(name), "latex", name);
    assert.equal(FP.classifyPreviewTarget(name), "code", name);
    assert.equal(FP.isFilePathLike(name), true, name);
  }
  const html = H.highlightToHtml("\\documentclass{article}\n\\section{Intro} % comment\n", "tex");
  assert.match(html, /hljs-keyword">\\documentclass</);
  assert.match(html, /hljs-comment">% comment/);
});

test("unknown extensions and dotless files default to plain-text preview while known binaries stay unsupported", () => {
  for (const name of ["notes.txt", "README", "LICENSE", "output.custom", "run.out", "foo.constructor"]) {
    assert.equal(FP.classifyPreviewTarget(name), "text", name);
  }
  assert.equal(H.languageFromFilename("foo.constructor"), "");
  assert.equal(H.resolveLanguage("constructor"), "");
  for (const bin of ["archive.zip", "video.mp4", "weights.safetensors", "module.pyc", "slides.pptx"]) {
    assert.equal(FP.classifyPreviewTarget(bin), "unsupported", bin);
  }
  assert.equal(FP.classifyPreviewTarget("figure.png"), "image");
  assert.equal(FP.classifyPreviewTarget("paper.pdf"), "pdf");
  assert.equal(FP.classifyPreviewTarget("index.html"), "html");
  assert.equal(FP.classifyPreviewTarget("README.md"), "md");
  for (const name of ["data.csv", "DATA.TSV", "rows.psv"]) assert.equal(FP.classifyPreviewTarget(name), "table", name);
  for (const name of ["sheet.xlsx", "legacy.xls", "calc.ods"]) assert.equal(FP.classifyPreviewTarget(name), "workbook", name);
});

test("home-relative ~/.agentica session notes resolve against their own parent directory and extract from bare text", () => {
  const notes = "~/.agentica/projects/default/-Users-xuming-Documents-Codes-agentica-2037c358/s_25vv1np1mw6iz4iy.notes.md";
  const target = FP.splitExternalTarget(notes, "/Users/xuming/Documents/Codes/agentica");
  assert.equal(target.isExternal, true);
  assert.equal(target.targetRoot, "~/.agentica/projects/default/-Users-xuming-Documents-Codes-agentica-2037c358");
  assert.equal(target.targetRel, "s_25vv1np1mw6iz4iy.notes.md");
  assert.equal(target.absPath, notes);
  assert.equal(FP.classifyPreviewTarget(notes), "md");
  assert.equal(FP.normalizeMentionedPath(notes, "/Users/xuming/Documents/Codes/agentica"), notes);
  assert.deepEqual(
    FP.extractFilePaths(`${notes} 在web下侧边栏无法显示内容`),
    [notes],
  );
});

test("bare absolute paths are extracted regardless of their top-level directory", () => {
  assert.deepEqual(
    FP.extractFilePaths("见 /data/runs/out.json 和 /mnt/x/report.md，以及 ~/a/b.py。"),
    ["/data/runs/out.json", "/mnt/x/report.md", "~/a/b.py"],
  );
  assert.deepEqual(FP.extractFilePaths("ratio 1/2 and a/b"), []);
});

test("file previews keep Windows drive roots and exact filenames", () => {
  assert.deepEqual(FP.splitExternalTarget("C:/report.pdf", "/tmp/workspace"), {
    targetRoot: "C:/", targetRel: "report.pdf", absPath: "C:/report.pdf", isExternal: true,
  });
  assert.deepEqual(FP.splitExternalTarget("/tmp/ report.md ", "/tmp/workspace"), {
    targetRoot: "/tmp", targetRel: " report.md ", absPath: "/tmp/ report.md ", isExternal: true,
  });
  assert.equal(FP.isAbsOrHomePath("C:/docs/report.md"), true);
  assert.equal(FP.isAbsOrHomePath("C:report.md"), false);
  assert.equal(FP.normalizeMentionedPath("C:/docs/report.md", "C:/work"), "C:/docs/report.md");
  assert.equal(FP.normalizeMentionedPath("C:/work/report.md", "C:/work"), "report.md");
});

test("a relative file in a document at the gateway filesystem root stays rooted", () => {
  assert.equal(FP.splitExternalTarget("sibling.md", "/").absPath, "/sibling.md");
});

test("splitHighlightedHtmlLines wraps each line and balances multiline hljs spans across lines", () => {
  const py = 'def demo():\n    """multi-line\n    docstring"""\n    return {"a": 1}';
  const rawHtml = H.highlightToHtml(py, "python", true);
  const { html, lineCount } = H.splitHighlightedHtmlLines(rawHtml);
  assert.equal(lineCount, 4);
  const rows = html.split("\n");
  assert.equal(rows.length, 4);
  for (const row of rows) {
    assert.match(row, /^<span class="line">.*<\/span>$/);
    // Every opened span inside the line must be closed within that same line.
    const opens = (row.match(/<span\b/g) || []).length;
    const closes = (row.match(/<\/span>/g) || []).length;
    assert.equal(opens, closes, row);
  }
  // Stripping tags yields the exact original source text (newline-separated, no line numbers).
  const plain = html
    .replace(/<[^>]+>/g, "")
    .replace(/&quot;/g, '"')
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
  assert.equal(plain, py);
});

test("YAML (.yaml / .yml) and Python (.py) files resolve to highlighted code preview", () => {
  for (const [name, lang] of [["config.yaml", "yaml"], ["ci.yml", "yaml"], ["app.py", "python"]]) {
    assert.equal(FP.classifyPreviewTarget(name), "code", name);
    assert.equal(H.languageFromFilename(name), lang, name);
  }
  const yamlHtml = H.highlightToHtml("model:\n  name: gpt-5\n  timeout: 120\n", "yaml", true);
  const split = H.splitHighlightedHtmlLines(yamlHtml.slice(0, -1));
  assert.equal(split.lineCount, 3);
  assert.match(split.html, /hljs-attr/);
});

test("resolveHostPath and expandHomePath produce absolute paths for relative, home, and absolute inputs", () => {
  assert.equal(
    FP.resolveHostPath("agentica/cli/interactive/stream_loop.py", "/Users/xuming/Documents/Codes/agentica", "/Users/xuming"),
    "/Users/xuming/Documents/Codes/agentica/agentica/cli/interactive/stream_loop.py",
  );
  assert.equal(
    FP.resolveHostPath("./src/app.ts", "~/Codes/agentica/", "/Users/xuming"),
    "/Users/xuming/Codes/agentica/src/app.ts",
  );
  assert.equal(
    FP.resolveHostPath("~/.agentica/skills/foo.md", "/Users/xuming/Documents/Codes/agentica", "/Users/xuming"),
    "/Users/xuming/.agentica/skills/foo.md",
  );
  assert.equal(
    FP.resolveHostPath("/Users/xuming/Documents/temp/report.html", "/Users/xuming/Documents/Codes/agentica", "/Users/xuming"),
    "/Users/xuming/Documents/temp/report.html",
  );
  assert.equal(
    FP.expandHomePath("~/notes.md", "/Users/xuming"),
    "/Users/xuming/notes.md",
  );
});

test("splitFilePathPosition parses :line, :line:col, :line-endLine, and #L fragments without breaking URLs or Windows drives", () => {
  assert.deepEqual(
    FP.splitFilePathPosition("/Users/xuming/Documents/Codes/agentica/web/src/workspace/WorkspaceBrowser.tsx:161"),
    { path: "/Users/xuming/Documents/Codes/agentica/web/src/workspace/WorkspaceBrowser.tsx", line: 161 },
  );
  assert.deepEqual(
    FP.splitFilePathPosition("src/app.ts:42:7"),
    { path: "src/app.ts", line: 42, column: 7 },
  );
  assert.deepEqual(
    FP.splitFilePathPosition("src/app.ts:10-24"),
    { path: "src/app.ts", line: 10, endLine: 24 },
  );
  assert.deepEqual(
    FP.splitFilePathPosition("C:/repo/file.py#L18-L30"),
    { path: "C:/repo/file.py", line: 18, endLine: 30 },
  );
  assert.deepEqual(
    FP.splitFilePathPosition("http://localhost:8080"),
    { path: "http://localhost:8080" },
  );
  assert.equal(FP.isFilePathLike("WorkspaceBrowser.tsx:161"), true);
  assert.equal(FP.isFilePathLike("src/app.py:42:5"), true);
  assert.equal(FP.parseLocalFileUrl("file:///repo/app.py#L42"), "/repo/app.py:42");
  assert.equal(FP.isLocalFilesystemLinkTarget("/Users/xuming/Documents/Codes/agentica/web/src/workspace/WorkspaceBrowser.tsx:161"), true);
  assert.equal(FP.isLocalFilesystemLinkTarget("https://example.com/app.py:42"), false);
  assert.equal(FP.isLocalFilesystemLinkTarget("/chat/session-1"), false);
  assert.equal(FP.isDirectoryLinkPath("./correction_learnability/data/"), true);
  assert.equal(FP.isDirectoryLinkPath("/Users/xuming/data/"), true);
  assert.equal(FP.isDirectoryLinkPath("/"), false);
  assert.equal(FP.parseLocalFileUrl("file:///repo/data/"), "/repo/data/");
  assert.equal(FP.isLocalFilesystemLinkTarget("./correction_learnability/data/"), true);
  assert.equal(FP.isLocalFilesystemLinkTarget("correction_learnability/data/"), true);
  assert.equal(FP.isLocalFilesystemLinkTarget("./correction_learnability/data"), true);
  assert.equal(FP.isLocalFilesystemLinkTarget("~/data/"), true);
  assert.equal(FP.isLocalFilesystemLinkTarget("/Users/xuming/data/"), true);
  assert.equal(FP.isLocalFilesystemLinkTarget("https://example.com/data/"), false);
});
