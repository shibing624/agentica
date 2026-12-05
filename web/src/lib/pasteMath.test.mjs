import assert from "node:assert/strict";
import test, { after } from "node:test";
import { fileURLToPath } from "node:url";
import katex from "katex";
import { createServer } from "vite";

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const { extractTextWithMathFromDom, pasteTextFromHtml } = await vite.ssrLoadModule("/src/lib/pasteMath.ts");
after(() => vite.close());

const VOID_TAGS = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"]);

function decodeEntities(s) {
  return s
    .replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCodePoint(parseInt(h, 16)))
    .replace(/&#(\d+);/g, (_, d) => String.fromCodePoint(parseInt(d, 10)))
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, "\"")
    .replace(/&#39;/g, "'")
    .replace(/&nbsp;/g, "\u00a0")
    .replace(/&amp;/g, "&");
}

function makeEl(nodeName, attrs = {}) {
  const node = {
    nodeType: 1,
    nodeName: nodeName.toUpperCase(),
    childNodes: [],
    getAttribute: (k) => (Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null),
    get textContent() {
      return this.childNodes.map((c) => c.textContent ?? "").join("");
    },
  };
  return node;
}

/** Tiny HTML tree builder for exercising extractTextWithMathFromDom against real KaTeX HTML. */
function parseHtml(html) {
  const root = makeEl("body");
  const stack = [root];
  const tokenRe = /<(\/?)([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(html)) !== null) {
    if (m[4] !== undefined) {
      stack[stack.length - 1].childNodes.push({
        nodeType: 3,
        nodeName: "#text",
        textContent: decodeEntities(m[4]),
        childNodes: [],
      });
      continue;
    }
    const closing = m[1] === "/";
    const tag = m[2].toLowerCase();
    const rawAttrs = m[3] || "";
    if (closing) {
      for (let i = stack.length - 1; i >= 1; i--) {
        if (stack[i].nodeName.toLowerCase() === tag) {
          stack.length = i;
          break;
        }
      }
      continue;
    }
    const attrs = {};
    const attrRe = /([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g;
    let am;
    while ((am = attrRe.exec(rawAttrs)) !== null) {
      if (am[1] === "/") continue;
      attrs[am[1]] = decodeEntities(am[2] ?? am[3] ?? am[4] ?? "");
    }
    const el = makeEl(tag, attrs);
    stack[stack.length - 1].childNodes.push(el);
    const selfClose = VOID_TAGS.has(tag) || rawAttrs.trimEnd().endsWith("/");
    if (!selfClose) stack.push(el);
  }
  return root;
}

test("real KaTeX inline formulas become $...$ without MathML line-splitting", () => {
  const yStar = katex.renderToString("y^*", { displayMode: false });
  const range = katex.renderToString("0<p<1", { displayMode: false });
  const html = [
    `<p>把修通的干净代码 ${yStar} （剥掉报错对话）写回权重。`,
    `一旦学会，下一代这道题就从 0/4 跨进 ${range} 前沿区</p>`,
  ].join("");
  const result = extractTextWithMathFromDom(parseHtml(html));
  assert.equal(
    result,
    "把修通的干净代码 $y^*$ （剥掉报错对话）写回权重。一旦学会，下一代这道题就从 0/4 跨进 $0<p<1$ 前沿区",
  );
});

test("real KaTeX display formulas become $$...$$ blocks", () => {
  const eq = katex.renderToString("\\mathcal{L} = \\sum_i x_i^2", { displayMode: true });
  const html = `<p>Loss:</p>${eq}<p>Done.</p>`;
  const result = extractTextWithMathFromDom(parseHtml(html));
  assert.equal(result, "Loss:\n\n$$\\mathcal{L} = \\sum_i x_i^2$$\n\nDone.");
});

test("multi-line display formulas keep their newlines inside $$ blocks", () => {
  const eq = katex.renderToString("\\begin{aligned}\na &= 1 \\\\\nb &= 2\n\\end{aligned}", { displayMode: true });
  const result = extractTextWithMathFromDom(parseHtml(`<div>${eq}</div>`));
  assert.equal(result, "$$\n\\begin{aligned}\na &= 1 \\\\\nb &= 2\n\\end{aligned}\n$$");
});

test("MathJax mjx-container, script[math/tex], Wikipedia alttext, and data-tex all restore cleanly", () => {
  const html = [
    `<p>A <mjx-container><mjx-assistive-mml><math><annotation encoding="application/x-tex">\\alpha + \\beta</annotation></math></mjx-assistive-mml></mjx-container></p>`,
    `<p>B <math alttext="{\\displaystyle E = mc^2}">ignored</math></p>`,
    `<p>C <span class="ztext-math" data-tex="\\theta_t">visual</span></p>`,
    `<script type="math/tex; mode=display">x_0 = 1</script>`,
  ].join("\n");
  const result = extractTextWithMathFromDom(parseHtml(html));
  assert.equal(result, "A $\\alpha + \\beta$\n\nB $E = mc^2$\n\nC $\\theta_t$\n\n$$x_0 = 1$$");
});

test("preformatted code blocks alongside math preserve indentation and newlines", () => {
  const yStar = katex.renderToString("y^*", { displayMode: false });
  const html = `<p>Code for ${yStar}:</p><pre><code>def f(x):\n    return x + 1</code></pre>`;
  const result = extractTextWithMathFromDom(parseHtml(html));
  assert.equal(result, "Code for $y^*$:\n\ndef f(x):\n    return x + 1");
});

test("HTML without recoverable math returns null so regular plain-text paste is untouched", () => {
  assert.equal(extractTextWithMathFromDom(parseHtml("<p>Just <b>plain</b> text</p>")), null);
  assert.equal(extractTextWithMathFromDom(parseHtml("<math><msup><mi>y</mi><mo>*</mo></msup></math>")), null);
  assert.equal(pasteTextFromHtml(""), null);
});

test("split selection leaving sibling .katex-mathml and .katex-html restores once without duplicating visual text", () => {
  const yStar = katex.renderToString("y^*", { displayMode: false });
  const strippedOuter = yStar.replace(/^<span class="katex">/, "").replace(/<\/span>$/, "");
  const result = extractTextWithMathFromDom(parseHtml(`<p>Code ${strippedOuter} ok</p>`));
  assert.equal(result, "Code $y^*$ ok");
});
