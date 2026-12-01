import { fileEditsOf, type FileEdit } from "./fileEdits";
import {
  extractFilePaths, extractToolPaths, isAbsOrHomePath, normalizeMentionedPath, toWorkspaceRelative,
} from "./filePath";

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
      const matches = new Set<string>();
      const stripped = token.replace(/^\.\//, "");
      if (canonicalSet.has(token)) matches.add(token);
      if (canonicalSet.has(stripped)) matches.add(stripped);
      const normalized = normalizeMentionedPath(token, workspace);
      if (normalized !== null && canonicalSet.has(normalized)) matches.add(normalized);
      const aliased = rawAliases.get(token);
      if (aliased) {
        for (const p of aliased) matches.add(p);
      }
      for (const p of canonical) {
        if (basenameOfPath(p) === token) matches.add(p);
      }
      if (matches.size !== 1) return undefined;
      const path = matches.values().next().value!;
      return { path, title: absDisplayPath(workspace, path) };
    },
  };
}

/** Only mentions need an existence check; edits are historical records. */
export function mentionedFileCandidates(
  m: { content?: string; steps?: Array<Record<string, any>>; files?: string[] },
  workspace: string | null,
  edits = messageEdits(m.steps, workspace),
): string[] {
  const raw = [
    ...extractFilePaths(m.content || ""),
    ...extractToolPaths(m.steps),
    ...(m.files || []),
  ];
  const out: string[] = [];
  const seen = new Set(edits.map((e) => e.path));
  for (const item of raw) {
    const rel = normalizeMentionedPath(item, workspace);
    if (rel === null || seen.has(rel)) continue;
    seen.add(rel);
    out.push(rel);
  }
  return out;
}
