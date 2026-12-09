/**
 * Inline diff review comments and file-level reviewed identity (Orca-style
 * deterministic review payload with code excerpts to resist line-number drift).
 */
import type { FileEdits } from "./fileDiff";

export type DiffCommentSide = "new" | "old";

export type DiffComment = {
  id: string;
  path: string;
  side: DiffCommentSide;
  startLine: number;
  endLine: number;
  /** Exact code lines from the diff hunk so the agent can locate the target
   *  even if line numbers shift before the comment is applied. */
  excerpt: string[];
  body: string;
  createdAt: number;
};

/** Normalize inline comment text without stripping intentional line breaks. */
function cleanBody(raw: string): string {
  return raw.replace(/\r\n?/g, "\n").trim();
}

/** Pick a fence that cannot collide with the excerpt contents. */
function fenceFor(lines: string[]): string {
  const joined = lines.join("\n");
  if (!joined.includes("```")) return "```";
  if (!joined.includes("~~~")) return "~~~";
  return "````";
}

/** Deterministic, LLM-friendly review payload for all pending comments. */
export function formatDiffComments(comments: DiffComment[]): string {
  const valid = comments
    .map((c) => ({ ...c, body: cleanBody(c.body) }))
    .filter((c) => c.body.length > 0);
  if (!valid.length) return "";

  const sorted = [...valid].sort((a, b) =>
    a.path.localeCompare(b.path)
    || (a.startLine - b.startLine)
    || (a.endLine - b.endLine)
    || (a.side === b.side ? 0 : a.side === "old" ? -1 : 1)
    || (a.createdAt - b.createdAt),
  );

  const blocks = sorted.map((c) => {
    const start = Math.min(c.startLine, c.endLine);
    const end = Math.max(c.startLine, c.endLine);
    const sideSuffix = c.side === "old" ? " (removed)" : "";
    const lineHeader = start === end
      ? `Line: ${start}${sideSuffix}`
      : `Lines: ${start}-${end}${sideSuffix}`;
    const excerptLines = c.excerpt.slice(0, 12);
    const out = [`File: ${c.path}`, lineHeader];
    if (excerptLines.length > 0) {
      const fence = fenceFor(excerptLines);
      out.push("Excerpt:", fence, ...excerptLines, fence);
    }
    out.push(`Comment: ${c.body}`);
    return out.join("\n");
  });

  return "Please address the following code review comments:\n\n" + blocks.join("\n\n---\n\n");
}

/** Deterministic fingerprint of one file's diff hunks so "Reviewed" resets
 *  automatically if the file's diff changes in a later round. */
export function diffFileFingerprint(file: FileEdits): string {
  let h = 0x811c9dc5;
  const feed = (s: string) => {
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 0x01000193);
    }
  };
  feed(file.path);
  feed("\0");
  for (const hunks of file.edits) {
    feed("|");
    for (const hunk of hunks) {
      feed(`@@-${hunk.oldStart},${hunk.oldLines}+${hunk.newStart},${hunk.newLines}@@`);
      for (const line of hunk.lines) {
        feed("\n");
        feed(line);
      }
    }
  }
  return (h >>> 0).toString(16).padStart(8, "0");
}
