/** Extract clean Markdown + LaTeX (`$...$` / `$$...$$`) when pasting HTML that
 *  contains KaTeX / MathJax / MathML math annotations.
 *
 *  Copying rendered math from a browser page puts broken multi-line MathML +
 *  visual HTML fragments into `text/plain` (e.g. `y\n*\ny\n*` instead of
 *  `$y^*$`), while `text/html` still carries the LaTeX source inside
 *  `<annotation encoding="application/x-tex">`, `alttext`, `data-tex`, or
 *  `script[type^="math/tex"]`. When no math formula with recoverable LaTeX is
 *  found, `pasteTextFromHtml` returns `null` so plain-text pastes are untouched.
 */

export interface PasteHtmlNode {
  readonly nodeType: number;
  readonly nodeName: string;
  readonly textContent: string | null;
  readonly childNodes: ArrayLike<PasteHtmlNode>;
  getAttribute?(name: string): string | null;
}

const BLOCK_TAGS = new Set([
  "address", "article", "aside", "blockquote", "dd", "details", "dialog",
  "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form",
  "h1", "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr", "li",
  "main", "nav", "ol", "p", "pre", "section", "table", "tr", "ul",
]);

const PARA_TAGS = new Set([
  "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "ol", "p", "pre", "table", "ul",
]);

const SKIP_TAGS = new Set(["noscript", "style", "template"]);

function attr(node: PasteHtmlNode, name: string): string {
  return node.getAttribute?.(name) ?? "";
}

function classList(node: PasteHtmlNode): string[] {
  const cls = attr(node, "class").trim();
  return cls ? cls.split(/\s+/) : [];
}

function hasClass(node: PasteHtmlNode, name: string): boolean {
  return classList(node).includes(name);
}

function findFirst(
  root: PasteHtmlNode,
  predicate: (node: PasteHtmlNode) => boolean,
): PasteHtmlNode | null {
  for (let i = 0; i < root.childNodes.length; i++) {
    const child = root.childNodes[i];
    if (child.nodeType !== 1) continue;
    if (predicate(child)) return child;
    const nested = findFirst(child, predicate);
    if (nested) return nested;
  }
  return null;
}

function stripWrapperDisplayStyle(tex: string): string {
  const trimmed = tex.trim();
  for (const prefix of ["{\\displaystyle ", "{\\textstyle "]) {
    if (trimmed.startsWith(prefix) && trimmed.endsWith("}")) {
      return trimmed.slice(prefix.length, -1).trim();
    }
  }
  return trimmed;
}

function extractTexFromMathSubtree(node: PasteHtmlNode): string {
  const texAnn = findFirst(
    node,
    (el) => el.nodeName.toLowerCase() === "annotation"
      && attr(el, "encoding").toLowerCase().includes("x-tex"),
  );
  if (texAnn?.textContent?.trim()) return stripWrapperDisplayStyle(texAnn.textContent);

  const anyAnn = findFirst(node, (el) => el.nodeName.toLowerCase() === "annotation");
  if (anyAnn?.textContent?.trim()) return stripWrapperDisplayStyle(anyAnn.textContent);

  const mathEl = node.nodeName.toLowerCase() === "math"
    ? node
    : findFirst(node, (el) => el.nodeName.toLowerCase() === "math");
  const alt = mathEl ? attr(mathEl, "alttext").trim() : "";
  if (alt) return stripWrapperDisplayStyle(alt);

  const mathScript = findFirst(
    node,
    (el) => el.nodeName.toLowerCase() === "script"
      && attr(el, "type").toLowerCase().startsWith("math/tex"),
  );
  if (mathScript?.textContent?.trim()) return stripWrapperDisplayStyle(mathScript.textContent);

  for (const key of ["data-tex", "data-formula", "data-latex"]) {
    const val = attr(node, key).trim();
    if (val) return stripWrapperDisplayStyle(val);
  }
  return "";
}

function formatLatex(rawTex: string, block: boolean): string {
  const tex = rawTex.trim();
  if (!tex) return "";
  if (block) {
    return tex.includes("\n") ? `$$\n${tex}\n$$` : `$$${tex}$$`;
  }
  return `$${tex.replace(/\s*\n\s*/g, " ")}$`;
}

function matchMathNode(node: PasteHtmlNode): { latex: string; block: boolean } | null {
  const tag = node.nodeName.toLowerCase();
  if (tag === "script") {
    const type = attr(node, "type").toLowerCase();
    if (!type.startsWith("math/tex")) return null;
    const block = type.includes("mode=display");
    const latex = formatLatex(node.textContent ?? "", block);
    return latex ? { latex, block } : null;
  }

  if (hasClass(node, "katex-display")) {
    const tex = extractTexFromMathSubtree(node);
    const latex = formatLatex(tex, true);
    return latex ? { latex, block: true } : null;
  }

  if (hasClass(node, "katex")) {
    const mathEl = findFirst(node, (el) => el.nodeName.toLowerCase() === "math");
    const block = mathEl ? attr(mathEl, "display").toLowerCase() === "block" : false;
    const tex = extractTexFromMathSubtree(node);
    const latex = formatLatex(tex, block);
    return latex ? { latex, block } : null;
  }

  if (tag === "mjx-container") {
    const block = attr(node, "display").toLowerCase() === "true";
    const tex = extractTexFromMathSubtree(node);
    const latex = formatLatex(tex, block);
    return latex ? { latex, block } : null;
  }

  if (tag === "math") {
    const block = attr(node, "display").toLowerCase() === "block";
    const tex = extractTexFromMathSubtree(node);
    const latex = formatLatex(tex, block);
    return latex ? { latex, block } : null;
  }

  for (const key of ["data-tex", "data-formula", "data-latex"]) {
    const val = attr(node, key).trim();
    if (!val) continue;
    const block = attr(node, "data-display").toLowerCase() === "block"
      || attr(node, "data-display").toLowerCase() === "true"
      || hasClass(node, "math-display");
    const latex = formatLatex(val, block);
    return latex ? { latex, block } : null;
  }

  return null;
}

export function extractTextWithMathFromDom(root: PasteHtmlNode): string | null {
  let out = "";
  let foundMath = false;

  const ensureNewlines = (count: number) => {
    if (!out) return;
    let tailNewlines = 0;
    for (let i = out.length - 1; i >= 0 && out[i] === "\n"; i--) tailNewlines++;
    while (tailNewlines < count) {
      out += "\n";
      tailNewlines++;
    }
  };

  const walk = (node: PasteHtmlNode, inPre: boolean) => {
    if (node.nodeType === 3) {
      const raw = node.textContent ?? "";
      if (!raw) return;
      if (inPre) {
        out += raw;
        return;
      }
      if (/^[ \t\r\n]+$/.test(raw)) {
        if (raw.includes("\n") || raw.includes("\r")) return;
        if (!out || out.endsWith("\n") || out.endsWith("\t") || out.endsWith(" ")) return;
        out += " ";
        return;
      }
      const collapsed = raw.replace(/[ \t\r\n]+/g, " ");
      if (!out || out.endsWith("\n") || out.endsWith("\t")) {
        out += collapsed.replace(/^ +/, "");
      } else if (out.endsWith(" ") && collapsed.startsWith(" ")) {
        out += collapsed.slice(1);
      } else {
        out += collapsed;
      }
      return;
    }

    if (node.nodeType !== 1) return;
    const tag = node.nodeName.toLowerCase();
    if (SKIP_TAGS.has(tag)) return;
    if (hasClass(node, "katex-html")) return;

    const math = matchMathNode(node);
    if (math) {
      foundMath = true;
      if (math.block) {
        ensureNewlines(2);
        out += math.latex;
        ensureNewlines(2);
      } else {
        out += math.latex;
      }
      return;
    }

    if (tag === "script") return;
    if (tag === "br") {
      out += "\n";
      return;
    }
    if (tag === "hr") {
      ensureNewlines(2);
      return;
    }

    if (tag === "td" || tag === "th") {
      if (out && !out.endsWith("\n") && !out.endsWith("\t")) out += "\t";
    }

    const isBlock = BLOCK_TAGS.has(tag);
    const isPara = PARA_TAGS.has(tag);
    if (isBlock) ensureNewlines(isPara ? 2 : 1);

    const nextPre = inPre || tag === "pre";
    for (let i = 0; i < node.childNodes.length; i++) {
      walk(node.childNodes[i], nextPre);
    }

    if (isBlock) ensureNewlines(isPara ? 2 : 1);
  };

  walk(root, false);
  if (!foundMath) return null;
  return out.replace(/\n{3,}/g, "\n\n").replace(/^\n+|\n+$/g, "");
}

export function pasteTextFromHtml(html: string): string | null {
  if (!html || typeof DOMParser === "undefined") return null;
  // Fast skip when the clipboard HTML has no math markers at all.
  if (!/katex|<math|mjx-container|math\/tex|data-tex|data-formula|data-latex|alttext/i.test(html)) {
    return null;
  }
  const doc = new DOMParser().parseFromString(html, "text/html");
  if (!doc?.body) return null;
  return extractTextWithMathFromDom(doc.body);
}

export function insertIntoTextarea(
  ta: HTMLTextAreaElement,
  text: string,
  onUpdate: (next: string) => void,
): void {
  ta.focus();
  // execCommand preserves the native undo stack and fires React's input listener.
  if (typeof document.execCommand === "function" && document.execCommand("insertText", false, text)) {
    onUpdate(ta.value);
    return;
  }
  const start = ta.selectionStart ?? ta.value.length;
  const end = ta.selectionEnd ?? ta.value.length;
  ta.setRangeText(text, start, end, "end");
  onUpdate(ta.value);
}
