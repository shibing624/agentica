import { fileEditsOf, type FileEdit } from "./fileEdits";
import {
  extractFilePaths, extractToolPaths, formatFilePathPosition, isAbsOrHomePath, isFilePathLike,
  normalizeMentionedPath, splitFilePathPosition, toWorkspaceRelative,
} from "./filePath";

const MAX_DIR_PREFIXES = 12;

function extractDirectoryPrefixes(
  content: string,
  steps: Array<Record<string, any>> | undefined,
  edits: FileEdit[],
  prosePaths: string[],
  workspace: string | null,
): { subprojectRoots: string[]; allDirs: string[] } {
  const subprojectRoots: string[] = [];
  const subprojectSeen = new Set<string>();
  const allDirs: string[] = [];
  const allSeen = new Set<string>();
  const addDir = (list: string[], seen: Set<string>, val: string) => {
    if (!val || seen.has(val) || list.length >= MAX_DIR_PREFIXES) return;
    seen.add(val);
    list.push(val);
  };
  const addAncestors = (dirRel: string, asRoot: boolean) => {
    const parts = dirRel.split("/").filter(Boolean);
    for (let i = parts.length; i >= 1; i--) {
      const prefix = parts.slice(0, i).join("/");
      addDir(allDirs, allSeen, prefix);
      // Explicit directory mentions (or ancestor folders of >=2-level tool paths)
      // act as sub-project roots for relative `dir/file` references in prose.
      if (asRoot || i < parts.length) addDir(subprojectRoots, subprojectSeen, prefix);
    }
  };
  const addFromRaw = (raw: string) => {
    const clean = raw.trim().replace(/[),.;:!?，。；：！？]+$/, "");
    const rel = toWorkspaceRelative(clean, workspace);
    if (rel === null) return;
    if (!isFilePathLike(clean.replace(/\/+$/, ""))) {
      addAncestors(rel, true);
    } else {
      const slash = rel.lastIndexOf("/");
      if (slash > 0) addAncestors(rel.slice(0, slash), false);
    }
  };

  for (const e of edits) addFromRaw(e.path);
  for (const raw of extractToolPaths(steps)) addFromRaw(raw);
  for (const m of content.matchAll(/`([^`\n]+)`/g)) {
    const tok = m[1]!.trim();
    if (tok && !/\s/.test(tok)) addFromRaw(tok);
  }
  for (const m of content.matchAll(/(?:^|[\s(（"'“‘，。；：、])(~?\/[^\s/`"'”’<>()（），。；：！？、][^\s`"'”’<>()（），。；：！？、]*\/[^\s`"'”’<>()（），。；：！？、]*)/gm)) {
    addFromRaw(m[1]!);
  }

  // Combine subproject roots (e.g. `rsi_closed_loop`) with relative subdirs
  // mentioned in prose (e.g. `scripts/analyze_retention.py` -> `scripts`) so
  // bare filenames (`build_math_data.py`) also resolve under `rsi_closed_loop/scripts/`.
  for (const rel of prosePaths) {
    if (isAbsOrHomePath(rel)) continue;
    const slash = rel.lastIndexOf("/");
    if (slash <= 0) continue;
    const sub = rel.slice(0, slash);
    for (const p of subprojectRoots) {
      if (p !== sub && !p.endsWith("/" + sub)) addDir(allDirs, allSeen, `${p}/${sub}`);
    }
  }
  return { subprojectRoots, allDirs };
}

/** Files the reply edited, workspace-relative, first edit of each path, deletions dropped. */
export function messageEdits(steps: Array<Record<string, any>> | undefined, workspace: string | null): FileEdit[] {
  const out: FileEdit[] = [];
  const seen = new Set<string>();
  for (const e of fileEditsOf(steps)) {
    const rel = toWorkspaceRelative(e.path, workspace);
    if (rel === null || seen.has(rel) || e.deleted) continue;
    seen.add(rel);
    out.push({ ...e, path: rel });
  }
  return out;
}

export type InlineFileMatch = {
  /** Workspace-relative or absolute/home path ready for `ChatFileLink` / preview. */
  path: string;
  /** Full display path for hover tooltip (`title`). */
  title: string;
  line?: number;
  endLine?: number;
};

export type InlineFileMentionResolver = {
  resolve: (token: string) => InlineFileMatch | undefined;
};

function basenameOfPath(path: string): string {
  const normalized = path.replaceAll("\\", "/");
  const slash = normalized.lastIndexOf("/");
  return slash >= 0 ? normalized.slice(slash + 1) : normalized;
}

function absDisplayPath(workspace: string | null, relOrAbs: string): string {
  if (!workspace || isAbsOrHomePath(relOrAbs)) return relOrAbs;
  return workspace.replace(/\/+$/, "") + "/" + relOrAbs;
}

/**
 * Resolve inline-code file tokens in settled prose (dsh `producedFileMentions`
 * model): exact target, normalized workspace-relative target, raw tool
 * argument alias, or unique basename across the turn's edited and verified
 * mentioned/read files. Ambiguous or unverified tokens stay inert.
 */
export function createInlineFileMentionResolver({
  edits,
  steps,
  mentioned = [],
  workspace,
}: {
  edits: FileEdit[];
  steps?: Array<Record<string, any>>;
  mentioned?: string[];
  workspace: string | null;
}): InlineFileMentionResolver | undefined {
  const canonical: string[] = [];
  const canonicalSet = new Set<string>();
  const addCanonical = (path: string) => {
    if (!path || canonicalSet.has(path)) return;
    canonicalSet.add(path);
    canonical.push(path);
  };
  for (const e of edits) addCanonical(e.path);
  for (const m of mentioned) addCanonical(m);
  if (canonical.length === 0) return undefined;

  // Map raw tool arguments (e.g. `/repo/src/a.ts` or `./src/a.ts`) to canonical targets.
  const rawAliases = new Map<string, Set<string>>();
  const addAlias = (raw: string, target: string) => {
    if (!raw || !canonicalSet.has(target)) return;
    const bucket = rawAliases.get(raw) ?? new Set<string>();
    bucket.add(target);
    rawAliases.set(raw, bucket);
  };
  for (const e of fileEditsOf(steps)) {
    const rel = toWorkspaceRelative(e.path, workspace);
    if (rel !== null) addAlias(e.path, rel);
  }
  for (const raw of extractToolPaths(steps)) {
    const rel = normalizeMentionedPath(raw, workspace);
    if (rel !== null) addAlias(raw, rel);
  }

  return {
    resolve(token: string): InlineFileMatch | undefined {
      if (!token || /\s/.test(token)) return undefined;
      const pos = splitFilePathPosition(token);
      const bareToken = pos.path;
      const matches = new Set<string>();
      const stripped = bareToken.replace(/^\.\//, "");
      const wsName = workspace ? basenameOfPath(workspace.replace(/[\\/]+$/, "")) : "";
      const withoutWsPrefix = wsName && stripped.startsWith(wsName + "/")
        ? stripped.slice(wsName.length + 1)
        : "";
      if (canonicalSet.has(bareToken)) matches.add(bareToken);
      if (canonicalSet.has(stripped)) matches.add(stripped);
      if (withoutWsPrefix && canonicalSet.has(withoutWsPrefix)) matches.add(withoutWsPrefix);
      const normalized = normalizeMentionedPath(bareToken, workspace);
      if (normalized !== null && canonicalSet.has(normalized)) matches.add(normalized);
      const aliased = rawAliases.get(bareToken);
      if (aliased) {
        for (const p of aliased) matches.add(p);
      }
      const trySuffix = (needle: string) => {
        const isSubpath = needle.includes("/");
        for (const p of canonical) {
          if (isSubpath ? p.endsWith("/" + needle) : basenameOfPath(p) === needle) {
            matches.add(p);
          }
        }
      };
      trySuffix(stripped);
      if (withoutWsPrefix && matches.size === 0) trySuffix(withoutWsPrefix);
      if (matches.size !== 1) return undefined;
      const path = matches.values().next().value!;
      const titleBase = absDisplayPath(workspace, path);
      return {
        path,
        title: pos.line ? formatFilePathPosition({ path: titleBase, line: pos.line, column: pos.column, endLine: pos.endLine }) : titleBase,
        ...(pos.line ? { line: pos.line } : {}),
        ...(pos.endLine ? { endLine: pos.endLine } : {}),
      };
    },
  };
}

/** Only mentions need an existence check; edits are historical records. */
export function mentionedFileCandidates(
  m: { content?: string; steps?: Array<Record<string, any>>; files?: string[] },
  workspace: string | null,
  edits = messageEdits(m.steps, workspace),
): string[] {
  const content = m.content || "";
  const proseRaw = extractFilePaths(content);
  const raw = [
    ...proseRaw,
    ...extractToolPaths(m.steps),
    ...(m.files || []),
  ];
  const out: string[] = [];
  const editsSet = new Set(edits.map((e) => e.path));
  const seen = new Set(editsSet);
  const pushCandidate = (item: string) => {
    const clean = splitFilePathPosition(item).path;
    const rel = normalizeMentionedPath(clean, workspace);
    if (rel === null || seen.has(rel)) return;
    seen.add(rel);
    out.push(rel);
  };
  for (const item of raw) pushCandidate(item);

  const proseRel: string[] = [];
  for (const item of proseRaw) {
    const rel = normalizeMentionedPath(item, workspace);
    if (rel !== null && !editsSet.has(rel)) proseRel.push(rel);
  }
  const { subprojectRoots, allDirs } = extractDirectoryPrefixes(content, m.steps, edits, proseRel, workspace);
  for (const rel of proseRel) {
    if (isAbsOrHomePath(rel)) continue;
    const prefixes = rel.includes("/") ? subprojectRoots : allDirs;
    for (const prefix of prefixes) {
      if (rel !== prefix && !rel.startsWith(prefix + "/")) {
        pushCandidate(`${prefix}/${rel}`);
      }
    }
  }
  return out;
}
