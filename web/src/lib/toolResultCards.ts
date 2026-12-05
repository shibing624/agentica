/** Result cards for the three read-only file tools (read_file / grep / glob).
 *
 *  dsh derives its read / grep / glob cards from structured metadata the tool
 *  attaches to the result. Ours return plain text, so the card is parsed from
 *  that text here — which also gives every transcript already on disk a card.
 *  Anything that does not parse returns null and the row keeps its old look.
 */

export type ReadCardLine = { number: number; text: string };
export type ReadCard = { kind: "read"; lines: ReadCardLine[]; note: string };
export type GrepMatch = { lineNumber: number; line: string };
export type GrepFile = { path: string; matches: GrepMatch[] };
export type GrepCard = { kind: "grep"; files: GrepFile[]; total: number; truncated: number };
export type GlobCard = { kind: "glob"; paths: string[] };
export type ToolResultCard = ReadCard | GrepCard | GlobCard;

/** Rows a card shows before its "show all" toggle. dsh's chat rows use 8. */
export const CARD_MAX_ROWS = 8;

// read_file: `f"{n:6d}\t{text}"` per line, plus a `[Showing lines …]` trailer.
const READ_LINE = /^\s*(\d+)\t([\s\S]*)$/;
const READ_NOTE = /^\[Showing lines .*\]$/;
// grep: `path:line:content`; a long line is a window, `path:line: col=N, line_len=M: …`.
const GREP_LINE = /^(.+?):(\d+):([\s\S]*)$/;
const GREP_WINDOW = /^ col=\d+, line_len=\d+: /;
const GREP_TRUNCATED = /^\.\.\. \((\d+) more results truncated\)$/;
const GREP_NONE = /^No matches found for /;
const GLOB_STRING = /"([^"\n]+)"/g;

function parseRead(text: string): ReadCard | null {
  const lines: ReadCardLine[] = [];
  let note = "";
  for (const raw of text.split("\n")) {
    const line = READ_LINE.exec(raw);
    if (line) {
      lines.push({ number: Number(line[1]), text: line[2] });
      continue;
    }
    const trimmed = raw.trim();
    if (READ_NOTE.test(trimmed)) note = trimmed;
  }
  return lines.length ? { kind: "read", lines, note } : null;
}

function parseGrep(text: string): GrepCard | null {
  const files: GrepFile[] = [];
  const byPath = new Map<string, GrepFile>();
  let total = 0;
  let truncated = 0;
  for (const raw of text.split("\n")) {
    if (!raw) continue;
    const cut = GREP_TRUNCATED.exec(raw);
    if (cut) {
      truncated = Number(cut[1]);
      continue;
    }
    if (GREP_NONE.test(raw)) return { kind: "grep", files: [], total: 0, truncated: 0 };
    const match = GREP_LINE.exec(raw);
    if (!match) continue;
    const path = match[1];
    let file = byPath.get(path);
    if (!file) {
      file = { path, matches: [] };
      byPath.set(path, file);
      files.push(file);
    }
    file.matches.push({ lineNumber: Number(match[2]), line: match[3].replace(GREP_WINDOW, "") });
    total += 1;
  }
  return files.length ? { kind: "grep", files, total, truncated } : null;
}

function parseGlob(text: string): GlobCard | null {
  try {
    const data: unknown = JSON.parse(text);
    if (Array.isArray(data) && data.every((path) => typeof path === "string")) {
      return { kind: "glob", paths: data as string[] };
    }
    return null;
  } catch {
    // `truncate_if_too_long` cut the JSON array and appended a guidance line;
    // the paths it did keep are still the result.
    const paths = [...text.matchAll(GLOB_STRING)].map((match) => match[1]);
    return paths.length ? { kind: "glob", paths } : null;
  }
}

export function parseToolResultCard(name: string, resultText: string): ToolResultCard | null {
  if (!resultText) return null;
  if (name === "read_file") return parseRead(resultText);
  if (name === "grep") return parseGrep(resultText);
  if (name === "glob") return parseGlob(resultText);
  return null;
}

export function cardCounts(card: ToolResultCard) {
  if (card.kind === "read") return { lines: card.lines.length, matches: 0, files: 0, paths: 0, truncated: 0 };
  if (card.kind === "grep") {
    return { lines: 0, matches: card.total, files: card.files.length, paths: 0, truncated: card.truncated };
  }
  return { lines: 0, matches: 0, files: 0, paths: card.paths.length, truncated: 0 };
}