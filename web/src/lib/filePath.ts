import { DELIMITED_EXTS, WORKBOOK_EXTS } from "./spreadsheet";

/**
 * Whether inline code in a message looks like a file path (penguin's heuristic).
 * No whitespace, no URL scheme, ends with a known extension.
 */
const KNOWN_EXTENSIONS = new Set([
  "txt", "md", "json", "js", "mjs", "cjs", "ts", "tsx", "jsx", "py", "sh", "bash",
  "yaml", "yml", "toml", "css", "html", "htm", "csv", "log", "xml", "ini", "conf",
  "rs", "go", "java", "c", "h", "cpp", "hpp", "sql", "rb", "php",
  "png", "jpg", "jpeg", "gif", "webp", "svg", "pdf",
  "tex", "latex", "bib", "sty", "cls", "rst", "adoc", "mdx",
  "jsonl", "ndjson", "jsonc", "ipynb", "mts", "cts", "pyi", "pyw",
  "kt", "kts", "swift", "scss", "less", "vue", "svelte", "diff", "patch",
  "mk", "cfg", "properties", "tsv", "xlsx", "xls", "ods",
]);

export const IMAGE_EXTS = new Set(["png", "jpg", "jpeg", "gif", "webp", "svg", "bmp", "ico"]);
export const HTML_EXTS = new Set(["html", "htm"]);
export const MD_EXTS = new Set(["md", "markdown", "mdx"]);
const CODE_TEXT_EXTS = new Set([
  "py", "pyi", "pyw", "js", "mjs", "cjs", "jsx", "ts", "tsx", "mts", "cts",
  "json", "jsonc", "jsonl", "ndjson", "ipynb", "yaml", "yml", "toml",
  "sh", "bash", "zsh", "fish", "css", "scss", "sass", "less", "xml", "vue",
  "rs", "go", "java", "kt", "kts", "swift", "c", "h", "cpp", "hpp", "cc", "cxx", "hh", "hxx",
  "cs", "rb", "php", "sql", "ini", "conf", "cfg", "properties", "env", "gitignore",
  "diff", "patch", "tex", "latex", "sty", "cls", "bib", "mk", "makefile", "dockerfile",
  "csv", "tsv", "log", "rst", "adoc", "lua", "r", "jl", "dart", "scala",
  "clj", "cljs", "edn", "erl", "hrl", "ex", "exs", "hs", "fs", "fsi", "fsx",
  "pl", "pm", "v", "sv", "svh", "graphql", "gql", "proto", "tf", "tfvars",
  "hcl", "nix", "svelte", "cmake", "gradle", "groovy", "bat", "cmd", "ps1",
]);

/**
 * Known binary container suffixes without a text representation (mirrors dsh's
 * `UNVIEWABLE_BINARY_EXTENSIONS`). Any suffix not listed here falls back to a
 * NUL-checked plain-text preview so `.tex` and unknown extensions open instead
 * of dead-ending on "unsupported".
 */
export const UNVIEWABLE_BINARY_EXTS = new Set([
  // video
  "mp4", "mov", "avi", "mkv", "webm", "flv", "wmv", "m4v",
  // audio
  "mp3", "wav", "flac", "ogg", "m4a", "aac", "wma", "opus",
  // archives
  "zip", "gz", "tgz", "bz2", "xz", "zst", "7z", "rar", "tar", "jar", "whl",
  // office documents (spreadsheets other than Numbers open in the table view)
  "doc", "docx", "ppt", "pptx", "odt", "odp", "pages", "numbers",
  // executables and compiled objects
  "exe", "dll", "so", "dylib", "bin", "o", "a", "class", "pyc", "pyo", "pyd", "wasm",
  // fonts
  "ttf", "otf", "woff", "woff2", "eot",
  // disk images and databases
  "dmg", "iso", "img", "sqlite", "sqlite3", "db",
  // design documents, unsupported raster formats, and binary tensor/data blobs
  "psd", "ai", "sketch", "tiff", "tif", "heic", "heif", "avif",
  "npy", "npz", "pt", "pth", "ckpt", "safetensors", "onnx", "parquet", "feather", "arrow", "pkl", "pickle",
]);

export type PreviewTargetKind = "image" | "pdf" | "html" | "md" | "table" | "workbook" | "code" | "text" | "unsupported";

/**
 * Classify how the side-panel preview should open `name`:
 * - known code/markup suffixes (including `.tex`, `.bib`, `.sty`, `.cls`) -> `"code"` (Code view + Plain text option)
 * - `.txt` and unknown or dotless filenames -> `"text"` (Plain text default + Code option)
 * - CSV / TSV -> `"table"` (Table view + Code / Plain text options)
 * - XLSX / XLS / ODS workbooks -> `"workbook"` (Table view only)
 * - known binary containers -> `"unsupported"`
 */
export function classifyPreviewTarget(name: string): PreviewTargetKind {
  const base = name.includes("/") ? name.slice(name.lastIndexOf("/") + 1) : name;
  const lower = base.toLowerCase();
  const dot = lower.lastIndexOf(".");
  const ext = dot > 0 ? lower.slice(dot + 1) : "";
  if (IMAGE_EXTS.has(ext)) return "image";
  if (ext === "pdf") return "pdf";
  if (HTML_EXTS.has(ext)) return "html";
  if (MD_EXTS.has(ext)) return "md";
  if (DELIMITED_EXTS.has(ext)) return "table";
  if (WORKBOOK_EXTS.has(ext)) return "workbook";
  if (UNVIEWABLE_BINARY_EXTS.has(ext)) return "unsupported";
  if (
    lower === "dockerfile" || lower.startsWith("dockerfile.") ||
    lower === "makefile" || lower === "gnumakefile" || lower === "cmakelists.txt" ||
    (dot === 0 && CODE_TEXT_EXTS.has(lower.slice(1))) ||
    CODE_TEXT_EXTS.has(ext)
  ) {
    return "code";
  }
  return "text";
}

const URL_SCHEME_RE = /^[a-z][a-z0-9+.-]*:\/\//i;
const WINDOWS_DRIVE_ROOT = /^[A-Za-z]:\//;
const POSITION_SUFFIX_RE = /:(\d+)(?::(\d+)|-(\d+))?$/;
const POSITION_HASH_RE = /^#L(\d+)(?:C(\d+)|-L?(\d+))?$/i;
const INLINE_HASH_POSITION_RE = /#L(\d+)(?:C(\d+)|-L?(\d+))?$/i;
const POSIX_HOST_ROOTS = [
  "/Users/", "/home/", "/tmp/", "/var/", "/etc/", "/opt/",
  "/private/", "/Volumes/", "/root/", "/workspace/", "/workspaces/",
];
const MAX_PATH_LEN = 512;
const FILE_ARG_KEYS = ["file_path", "path", "target_file", "file"];

export type FilePathPosition = {
  path: string;
  line?: number;
  column?: number;
  endLine?: number;
};

/** Split trailing `:line[:col | -endLine]` or `#Lline[Ccol | -L?endLine]` from a file reference. */
export function splitFilePathPosition(raw: string, hash = ""): FilePathPosition {
  const trimmed = raw.trim();
  if (!trimmed) return { path: trimmed };
  let base = trimmed;
  let hashPart = hash;
  if (!hashPart) {
    const hm = INLINE_HASH_POSITION_RE.exec(base);
    if (hm) {
      hashPart = hm[0];
      base = base.slice(0, -hm[0].length);
    }
  }
  // Avoid treating `http://host:8080` or bare `C:12` (no slash) as a line suffix.
  const sm = !URL_SCHEME_RE.test(base) ? POSITION_SUFFIX_RE.exec(base) : null;
  const validSuffix = sm !== null && sm.index > 0 && !/^[A-Za-z]$/.test(base.slice(0, sm.index));
  const match = (validSuffix ? sm : null) ?? POSITION_HASH_RE.exec(hashPart);
  if (!match?.[1]) return { path: trimmed };
  const line = Number.parseInt(match[1], 10);
  const column = match[2] ? Number.parseInt(match[2], 10) : undefined;
  const endLine = match[3] ? Number.parseInt(match[3], 10) : undefined;
  const cleanPath = validSuffix ? base.slice(0, -sm![0].length) : base;
  return {
    path: cleanPath,
    ...(line > 0 ? { line } : {}),
    ...(column && column > 0 ? { column } : {}),
    ...(line > 0 && endLine && endLine > line ? { endLine } : {}),
  };
}

export function formatFilePathPosition(pos: FilePathPosition): string {
  if (!pos.line) return pos.path;
  if (pos.endLine && pos.endLine > pos.line) return `${pos.path}:${pos.line}-${pos.endLine}`;
  return `${pos.path}:${pos.line}${pos.column ? `:${pos.column}` : ""}`;
}

/**
 * Decode a structured `file:` / `computer:` URL into the local path it names.
 * Percent escapes, Windows drive letters and `~/` references are normalized;
 * every other URL is left to the Markdown sanitizer.
 */
export function parseLocalFileUrl(href: string): string | null {
  let url: URL;
  try { url = new URL(href); } catch { return null; }
  if (url.protocol !== "file:" && url.protocol !== "computer:") return null;
  if (url.hostname && url.hostname !== "localhost") return null;
  let decoded: string;
  try { decoded = decodeURIComponent(url.pathname); } catch { return null; }
  if (!decoded.startsWith("/") || decoded.startsWith("//") || decoded === "/" || decoded.includes("\0")) return null;
  const withoutSlash = decoded.slice(1);
  const filePath = WINDOWS_DRIVE_ROOT.test(withoutSlash) || withoutSlash.startsWith("~/") ? withoutSlash : decoded;
  if (!url.hash) return filePath;
  const pos = splitFilePathPosition(filePath, url.hash);
  return pos.line ? formatFilePathPosition(pos) : filePath;
}

/** True when a local filesystem path explicitly denotes a directory (trailing slash, `.`, or `..`). */
export function isDirectoryLinkPath(path: string): boolean {
  const s = splitFilePathPosition(path).path.trim();
  if (!s || s === "/") return false;
  return s === "." || s === ".." || s.endsWith("/") || s.endsWith("\\");
}

/**
 * Detect bare filesystem links in Markdown anchors like `[a.ts:10](/Users/me/a.ts:10)`
 * `[a.ts](src/a.ts#L10)`, or `[data](./data/)` without capturing web URLs,
 * `#anchors`, or SPA routes.
 */
export function isLocalFilesystemLinkTarget(href: string): boolean {
  const s = href.trim();
  if (!s || s.startsWith("#") || s.startsWith("//") || /\s/.test(s) || s.includes("\0")) return false;
  if (URL_SCHEME_RE.test(s) || /^[a-z][a-z0-9+.-]*:/i.test(s) && !WINDOWS_DRIVE_ROOT.test(s)) return false;
  const pos = splitFilePathPosition(s);
  if (!pos.path) return false;
  const isDir = isDirectoryLinkPath(pos.path);
  if (pos.path.startsWith("~/") || WINDOWS_DRIVE_ROOT.test(pos.path)) {
    return pos.line !== undefined || isDir || isFilePathLike(pos.path);
  }
  if (POSIX_HOST_ROOTS.some((prefix) => pos.path.startsWith(prefix))) {
    return pos.line !== undefined || isDir || isFilePathLike(pos.path);
  }
  return !pos.path.startsWith("/") && (isDir || pos.path.startsWith("./") || pos.path.startsWith("../") || isFilePathLike(s));
}

/** Recognize absolute paths on the gateway, regardless of the browser's OS. */
export function isAbsOrHomePath(path: string): boolean {
  return path.startsWith("/") || path === "~" || path.startsWith("~/") || WINDOWS_DRIVE_ROOT.test(path);
}

export function expandHomePath(path: string, homeDir?: string): string {
  const home = homeDir ? homeDir.replace(/[\\/]+$/, "") : "";
  if (!home) return path;
  if (path === "~") return home;
  if (path.startsWith("~/")) return `${home}/${path.slice(2)}`;
  if (path.startsWith("~\\")) return `${home}\\${path.slice(2)}`;
  return path;
}

export function resolveHostPath(path: string, workspaceRoot?: string, homeDir?: string): string {
  const expanded = expandHomePath(path, homeDir);
  if (isAbsOrHomePath(expanded)) return expanded;
  const root = expandHomePath(workspaceRoot || "", homeDir).replace(/[\\/]+$/, "");
  if (!root) return expanded;
  const cleanRel = expanded.replace(/^\.[\\/]+/, "").replace(/^[\\/]+/, "");
  return cleanRel ? `${root}/${cleanRel}` : root;
}

/**
 * Resolve `filePath` into `{ targetRoot, targetRel, absPath, isExternal }` for
 * `/api/workspace/content` and `/api/open`. Both `/abs/path` and `~/.agentica/...`
 * resolve against their own parent directory instead of the project `root`.
 */
export function splitExternalTarget(filePath: string, workspaceRoot: string): {
  targetRoot: string;
  targetRel: string;
  absPath: string;
  isExternal: boolean;
} {
  if (isAbsOrHomePath(filePath)) {
    const slash = filePath.lastIndexOf("/");
    const rootLength = WINDOWS_DRIVE_ROOT.test(filePath) ? 3 : 1;
    return {
      targetRoot: filePath.slice(0, Math.max(slash, rootLength)),
      targetRel: filePath.slice(slash + 1),
      absPath: filePath,
      isExternal: true,
    };
  }
  const rootClean = workspaceRoot.replace(/\/+$/, "");
  return {
    targetRoot: workspaceRoot,
    targetRel: filePath,
    absPath: workspaceRoot ? `${rootClean}/${filePath}` : filePath,
    isExternal: false,
  };
}

export function isFilePathLike(text: string): boolean {
  const s = text.trim();
  if (s.length === 0 || s.length > 200) return false;
  if (/\s/.test(s)) return false;
  if (URL_SCHEME_RE.test(s) || s.startsWith("www.")) return false;
  const clean = splitFilePathPosition(s).path;
  const m = /\.([A-Za-z0-9]{1,8})$/.exec(clean);
  if (!m) return false;
  const ext = m[1]!.toLowerCase();
  if (/^\d+$/.test(ext)) return false;
  return KNOWN_EXTENSIONS.has(ext);
}

export function joinWorkspacePath(base: string, name: string): string {
  return base === "" ? name : `${base}/${name}`;
}

export function extractFilePaths(markdown: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const add = (raw: string) => {
    const text = raw.trim().replace(/[),.;:!?，。；：！？]+$/, "");
    if (!isFilePathLike(text) || seen.has(text)) return;
    seen.add(text);
    out.push(text);
  };
  for (const m of markdown.matchAll(/`([^`\n]+)`/g)) {
    add(m[1]!);
  }
  // Any bare `~/…` or `/…/…` token; whether it exists is decided by
  // /api/workspace/stat, not by guessing from its prefix.
  for (const m of markdown.matchAll(/(?:^|[\s(（"'“‘，。；：、])(~?\/[^\s/`"'”’<>()（），。；：！？、][^\s`"'”’<>()（），。；：！？、]*\/[^\s`"'”’<>()（），。；：！？、]+)/gm)) {
    add(m[1]!);
  }
  return out;
}

export function extractToolPaths(steps?: Array<Record<string, any>>): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const st of steps || []) {
    if (st.type !== "tool" || !st.argsStr) continue;
    let args: Record<string, unknown>;
    try { args = JSON.parse(st.argsStr); } catch { continue; }
    for (const key of FILE_ARG_KEYS) {
      const v = args[key];
      if (typeof v !== "string" || !v || seen.has(v)) continue;
      seen.add(v);
      out.push(v);
    }
  }
  return out;
}

/** Normalize a mentioned path to workspace-relative, or null if it escapes. */
export function toWorkspaceRelative(path: string, workspace: string | null): string | null {
  const s = path.trim();
  if (s.length === 0 || s.length > MAX_PATH_LEN) return null;
  if (s.startsWith("~")) return null;
  const ws = workspace && workspace.length > 0 ? workspace.replace(/\/+$/, "") : null;
  const absolute = s.startsWith("/") || WINDOWS_DRIVE_ROOT.test(s);
  let rel = s;
  if (absolute) {
    if (ws === null || !s.startsWith(ws + "/")) return null;
    rel = s.slice(ws.length + 1);
  }
  const stack: string[] = [];
  for (const seg of rel.split("/")) {
    if (seg === "" || seg === ".") continue;
    if (seg === "..") {
      if (stack.length === 0) return null;
      stack.pop();
      continue;
    }
    stack.push(seg);
  }
  return stack.length > 0 ? stack.join("/") : null;
}

/**
 * Like `toWorkspaceRelative`, but keeps external `~/...` and `/...` file paths
 * intact (instead of returning `null`) when they have no `..` traversal, so
 * built-in files under `~/.agentica/...` appear in `MessageFilesCard` and open
 * in the side panel.
 */
export function normalizeMentionedPath(path: string, workspace: string | null): string | null {
  const rel = toWorkspaceRelative(path, workspace);
  if (rel !== null) return rel;
  const s = path.trim();
  if (s.length === 0 || s.length > MAX_PATH_LEN || !isAbsOrHomePath(s)) return null;
  const prefix = s.startsWith("~") ? "~/" : WINDOWS_DRIVE_ROOT.test(s) ? s.slice(0, 3) : "/";
  const body = s.slice(prefix.length);
  const stack: string[] = [];
  for (const seg of body.split("/")) {
    if (seg === "" || seg === ".") continue;
    if (seg === "..") return null;
    stack.push(seg);
  }
  if (stack.length === 0) return null;
  return prefix + stack.join("/");
}
