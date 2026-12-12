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
const { hasMathDelimiters } = await vite.ssrLoadModule("/src/lib/markdownMath.ts");
const { remarkMathCompat } = await vite.ssrLoadModule("/src/lib/mathCompat.ts");
const { unified } = await vite.ssrLoadModule("unified");
const { default: remarkParse } = await vite.ssrLoadModule("remark-parse");
const { default: remarkGfm } = await vite.ssrLoadModule("remark-gfm");
const { default: remarkMath } = await vite.ssrLoadModule("remark-math");
const { default: remarkRehype } = await vite.ssrLoadModule("remark-rehype");
const { default: rehypeKatex } = await vite.ssrLoadModule("rehype-katex");
after(() => vite.close());

function renderHtml(md) {
  const processor = unified()
    .use(remarkParse)
    .use(remarkGfm, { singleTilde: false })
    .use(remarkMathCompat)
    .use(remarkMath)
    .use(remarkRehype)
    .use(rehypeKatex);
  return processor.run(processor.parse(md));
}

function findNodes(node, pred, out = []) {
  if (!node || typeof node !== "object") return out;
  if (pred(node)) out.push(node);
  if (Array.isArray(node.children)) {
    for (const child of node.children) findNodes(child, pred, out);
  }
  return out;
}

test("hasMathDelimiters detects inline/block LaTeX delimiters and ignores plain prose", async () => {
  assert.equal(hasMathDelimiters("plain markdown **bold** and `code`"), false);
  assert.equal(hasMathDelimiters("price $100 or $x^2$"), true);
  assert.equal(hasMathDelimiters("inline \\(a+b\\)"), true);
  assert.equal(hasMathDelimiters("block \\[E=mc^2\\]"), true);
});

test("remarkMathCompat renders multiline \\[...\\] display math with standalone minus lines without turning them into lists", async () => {
  const md = [
    "\\[",
    "S(\\tau)=",
    "\\alpha \\cdot G_{\\text{transfer}}(\\tau)",
    "-",
    "\\beta \\cdot R_{\\text{artifact}}(\\tau)",
    "-",
    "\\gamma \\cdot D_{\\text{damage}}(\\tau)",
    "\\]",
  ].join("\n");
  const hast = await renderHtml(md);
  assert.equal(findNodes(hast, (n) => n.tagName === "ul").length, 0);
  const katexDisplay = findNodes(
    hast,
    (n) => Array.isArray(n.properties?.className) && n.properties.className.includes("katex-display"),
  );
  assert.equal(katexDisplay.length, 1);
});

test("remarkMathCompat renders inline \\(...\\), single-line \\[...\\], and same-line $$...$$ while ignoring code and escaped prose brackets", async () => {
  const md = [
    "Inline \\(a + b\\) and escaped \\[1\\] in prose, plus `\\[x\\]`.",
    "",
    "\\[ E = mc^2 \\]",
    "",
    "$$ \\int_0^1 x\\,dx = \\frac{1}{2} $$",
  ].join("\n");
  const hast = await renderHtml(md);
  const katexNodes = findNodes(
    hast,
    (n) => Array.isArray(n.properties?.className) && n.properties.className.includes("katex"),
  );
  assert.equal(katexNodes.length, 3);
  const katexDisplay = findNodes(
    hast,
    (n) => Array.isArray(n.properties?.className) && n.properties.className.includes("katex-display"),
  );
  assert.equal(katexDisplay.length, 2);
});
