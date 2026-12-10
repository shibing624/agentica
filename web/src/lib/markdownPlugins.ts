import remarkGfm from "remark-gfm";
import type { PluggableList } from "unified";
import { defaultUrlTransform, type ExtraProps, type UrlTransform } from "react-markdown";
import { workspaceContentUrl, type WorkspaceScope } from "../api";
import { isAbsOrHomePath, isLocalFilesystemLinkTarget, parseLocalFileUrl, splitExternalTarget, toWorkspaceRelative } from "./filePath";

const HTML_BR_RE = /^(?:<br\s*\/?>\s*)+$/i;
const SINGLE_BR_RE = /<br\s*\/?>/gi;
const BLOCK_CONTAINERS = new Set(["root", "blockquote", "listItem"]);

type MdastNode = {
  type: string;
  value?: string;
  children?: MdastNode[];
};

/**
 * Turn literal `<br>` / `<br/>` / `<br />` HTML tokens emitted by LLMs
 * (especially inside GFM table cells and numbered points) into standard
 * Markdown `break` nodes without enabling `rehype-raw` on untrusted chat text.
 * Code spans/fences (`inlineCode` / `code`), `<` comparisons, and arbitrary
 * `<tag>` strings stay untouched and escaped.
 */
export function remarkHtmlBreak() {
  const walk = (parent: MdastNode) => {
    const children = parent.children;
    if (!Array.isArray(children)) return;
    for (let i = 0; i < children.length; i++) {
      const child = children[i];
      if (child.type === "html" && typeof child.value === "string" && HTML_BR_RE.test(child.value.trim())) {
        const count = child.value.match(SINGLE_BR_RE)?.length || 1;
        const breaks: MdastNode[] = Array.from({ length: count }, () => ({ type: "break" }));
        if (BLOCK_CONTAINERS.has(parent.type)) {
          children.splice(i, 1, { type: "paragraph", children: breaks });
        } else {
          children.splice(i, 1, ...breaks);
          i += breaks.length - 1;
        }
        continue;
      }
      walk(child);
    }
  };
  return (tree: MdastNode) => walk(tree);
}

/** Single `~` is a numeric range in Chinese prose; GFM strikethrough needs `~~`. */
export const GFM_PLUGINS: PluggableList = [
  [remarkGfm, { singleTilde: false }],
  remarkHtmlBreak,
];

// Keep file paths on the parsed anchor, not in an href ordinary URLs can imitate.
const localFilePaths = new WeakMap<NonNullable<ExtraProps["node"]>, string>();

export const markdownUrlTransform: UrlTransform = (url, key, node) => {
  const safe = defaultUrlTransform(url);
  if (!safe && ((key === "href" && node.tagName === "a") || (key === "src" && node.tagName === "img"))) {
    const path = parseLocalFileUrl(url);
    if (path !== null) localFilePaths.set(node, path);
  } else if (safe && key === "href" && node.tagName === "a" && isLocalFilesystemLinkTarget(url)) {
    localFilePaths.set(node, url.trim());
  }
  return safe || undefined;
};

export function localMarkdownPath(node: ExtraProps["node"]): string | undefined {
  return node && localFilePaths.get(node);
}

export type MarkdownImageContext = {
  sessionId: string;
  workspace: string;
  canOpenHost: boolean;
  scope?: WorkspaceScope | null;
};

const SAFE_IMAGE_URL_RE = /^(?:https?:|blob:)/i;
const SAFE_DATA_IMAGE_RE = /^data:image\/(?:png|jpeg|jpg|gif|webp|bmp);base64,/i;
const URL_SCHEME_RE = /^[a-z][a-z0-9+.-]*:/i;

export function resolveMarkdownImageSrc(
  src: string | undefined,
  localPath: string | undefined,
  fileContext?: MarkdownImageContext,
): string | undefined {
  let target = localPath;
  if (target === undefined) {
    if (!src) return undefined;
    if (SAFE_IMAGE_URL_RE.test(src) || SAFE_DATA_IMAGE_RE.test(src) || src.startsWith("/api/")) {
      return src;
    }
    if (src.startsWith("#") || src.startsWith("//") || URL_SCHEME_RE.test(src)) {
      return undefined;
    }
    target = src;
  }
  if (!fileContext || target.includes("\0")) return undefined;
  const ws = fileContext.workspace ? fileContext.workspace.replaceAll("\\", "/") : null;
  const rel = isAbsOrHomePath(target)
    ? toWorkspaceRelative(target, ws)
    : toWorkspaceRelative(target, "");
  if (rel !== null) {
    if (fileContext.scope) return workspaceContentUrl(fileContext.scope, rel);
    if (fileContext.canOpenHost && fileContext.workspace) return workspaceContentUrl(fileContext.workspace, rel);
    return undefined;
  }
  if (isAbsOrHomePath(target) && fileContext.canOpenHost) {
    const { targetRoot, targetRel } = splitExternalTarget(target, "");
    return workspaceContentUrl(targetRoot, targetRel);
  }
  return undefined;
}
