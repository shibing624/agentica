/**
 * Lazy CodeMirror 6 grammar loaders keyed by normalized language id.
 * Each dynamic `import()` splits into its own chunk so language parsers stay
 * out of the initial bundle and out of the base CodeViewer chunk until needed.
 */
import type { Extension } from "@codemirror/state";
import { StreamLanguage } from "@codemirror/language";

/**
 * Memoize an async extension factory so repeated opens reuse one Language
 * instance, while clearing rejected promises so retries recover.
 */
export function lazyGrammar(load: () => Promise<Extension>): () => Promise<Extension> {
  let pending: Promise<Extension> | undefined;
  return () => {
    pending ??= load().catch((err: unknown) => {
      pending = undefined;
      throw err;
    });
    return pending;
  };
}

const cppGrammar = lazyGrammar(async () => (await import("@codemirror/lang-cpp")).cpp().language);
const shellGrammar = lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/shell")).shell));
const propertiesGrammar = lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/properties")).properties));

export const LAZY_GRAMMARS = new Map<string, () => Promise<Extension>>([
  ["diff", lazyGrammar(async () => (await import("./diff")).diffExtensions)],
  ["typescript", lazyGrammar(async () => (await import("@codemirror/lang-javascript")).javascript({ typescript: true }).language)],
  ["tsx", lazyGrammar(async () => (await import("@codemirror/lang-javascript")).javascript({ jsx: true, typescript: true }).language)],
  ["javascript", lazyGrammar(async () => (await import("@codemirror/lang-javascript")).javascript().language)],
  ["jsx", lazyGrammar(async () => (await import("@codemirror/lang-javascript")).javascript({ jsx: true }).language)],
  ["python", lazyGrammar(async () => (await import("@codemirror/lang-python")).python().language)],
  ["json", lazyGrammar(async () => (await import("@codemirror/lang-json")).json().language)],
  ["html", lazyGrammar(async () => (await import("@codemirror/lang-html")).html().language)],
  ["css", lazyGrammar(async () => (await import("@codemirror/lang-css")).css().language)],
  ["markdown", lazyGrammar(async () => (await import("@codemirror/lang-markdown")).markdown().language)],
  ["yaml", lazyGrammar(async () => (await import("@codemirror/lang-yaml")).yaml().language)],
  ["sql", lazyGrammar(async () => {
    const mod = await import("@codemirror/lang-sql");
    return mod.sql({ dialect: mod.StandardSQL }).language;
  })],
  ["rust", lazyGrammar(async () => (await import("@codemirror/lang-rust")).rust().language)],
  ["go", lazyGrammar(async () => (await import("@codemirror/lang-go")).go().language)],
  ["java", lazyGrammar(async () => (await import("@codemirror/lang-java")).java().language)],
  ["c", cppGrammar],
  ["cpp", cppGrammar],
  ["xml", lazyGrammar(async () => (await import("@codemirror/lang-xml")).xml().language)],
  ["bash", shellGrammar],
  ["toml", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/toml")).toml))],
  ["ini", propertiesGrammar],
  ["dockerfile", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/dockerfile")).dockerFile))],
  ["ruby", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/ruby")).ruby))],
  ["swift", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/swift")).swift))],
  ["kotlin", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/clike")).kotlin))],
  ["csharp", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/clike")).csharp))],
  ["scala", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/clike")).scala))],
  ["dart", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/clike")).dart))],
  ["latex", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/stex")).stex))],
  ["lua", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/lua")).lua))],
  ["r", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/r")).r))],
  ["powershell", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/powershell")).powerShell))],
  ["perl", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/perl")).perl))],
  ["proto", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/protobuf")).protobuf))],
  ["cmake", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/cmake")).cmake))],
  ["groovy", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/groovy")).groovy))],
  ["haskell", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/haskell")).haskell))],
  ["clojure", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/clojure")).clojure))],
  ["erlang", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/erlang")).erlang))],
  ["julia", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/julia")).julia))],
  ["http", lazyGrammar(async () => StreamLanguage.define((await import("@codemirror/legacy-modes/mode/http")).http))],
  ["scss", lazyGrammar(async () => (await import("@codemirror/lang-css")).css().language)],
]);

const EXT_TO_GRAMMAR: Record<string, string> = {
  ts: "typescript",
  mts: "typescript",
  cts: "typescript",
  tsx: "tsx",
  js: "javascript",
  mjs: "javascript",
  cjs: "javascript",
  jsx: "jsx",
  py: "python",
  pyi: "python",
  pyw: "python",
  json: "json",
  jsonc: "json",
  jsonl: "json",
  ndjson: "json",
  ipynb: "json",
  html: "html",
  htm: "html",
  vue: "html",
  xml: "xml",
  svg: "xml",
  plist: "xml",
  css: "css",
  scss: "scss",
  less: "css",
  md: "markdown",
  markdown: "markdown",
  mdx: "markdown",
  yml: "yaml",
  yaml: "yaml",
  toml: "toml",
  sql: "sql",
  rs: "rust",
  go: "go",
  java: "java",
  c: "c",
  h: "c",
  cpp: "cpp",
  cc: "cpp",
  cxx: "cpp",
  hpp: "cpp",
  hh: "cpp",
  hxx: "cpp",
  sh: "bash",
  bash: "bash",
  zsh: "bash",
  fish: "bash",
  ini: "ini",
  cfg: "ini",
  conf: "ini",
  properties: "ini",
  env: "ini",
  gitignore: "ini",
  diff: "diff",
  patch: "diff",
  rb: "ruby",
  swift: "swift",
  kt: "kotlin",
  kts: "kotlin",
  cs: "csharp",
  scala: "scala",
  dart: "dart",
  tex: "latex",
  latex: "latex",
  sty: "latex",
  cls: "latex",
  bib: "latex",
  lua: "lua",
  r: "r",
  ps1: "powershell",
  pl: "perl",
  pm: "perl",
  proto: "proto",
  cmake: "cmake",
  groovy: "groovy",
  gradle: "groovy",
  hs: "haskell",
  clj: "clojure",
  cljs: "clojure",
  erl: "erlang",
  jl: "julia",
  http: "http",
};

export function grammarIdForFilename(name: string | undefined): string {
  if (!name) return "";
  const base = name.includes("/") ? name.slice(name.lastIndexOf("/") + 1) : name;
  const lower = base.toLowerCase();
  if (lower === "dockerfile" || lower.startsWith("dockerfile.")) return "dockerfile";
  if (lower === "cmakelists.txt") return "cmake";
  if (lower === ".gitignore" || lower === ".env" || lower.startsWith(".env.")) return "ini";
  const dot = lower.lastIndexOf(".");
  if (dot < 0) return "";
  const ext = lower.slice(dot + 1);
  return EXT_TO_GRAMMAR[ext] ?? "";
}

export function grammarForFilename(name: string | undefined): (() => Promise<Extension>) | undefined {
  const id = grammarIdForFilename(name);
  return id ? LAZY_GRAMMARS.get(id) : undefined;
}
