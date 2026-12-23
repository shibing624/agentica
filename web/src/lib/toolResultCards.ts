/** Result cards for the read-only tools whose result is worth reading in place.
 *
 *  dsh derives its read / grep / glob cards from structured metadata the tool
 *  attaches to the result. Ours return plain text, so the card is parsed from
 *  that text here — which also gives every transcript already on disk a card.
 *  Anything that does not parse returns null and the row keeps its old look.
 *
 *  ``web_search`` is deliberately absent: its result shape is whatever the
 *  configured backend returns (baidu / duckduckgo / exa / bocha / serper /
 *  zhipu / mcp each have their own JSON), so a card here would be guessing.
 */

export type ReadCardLine = { number: number; text: string };
export type ReadCard = { kind: "read"; lines: ReadCardLine[]; note: string };
export type GrepMatch = { lineNumber: number; line: string };
export type GrepFile = { path: string; matches: GrepMatch[] };
export type GrepCard = { kind: "grep"; files: GrepFile[]; total: number; truncated: number };
export type GlobCard = { kind: "glob"; paths: string[] };
export type FetchCard = { kind: "fetch"; url: string; lines: string[]; savePath: string };
export type SessionHit = { stamp: string; uuid: string; type: string; auto: boolean; snippet: string };
export type SessionSearchCard = {
  kind: "sessionSearch";
  hits: SessionHit[];
  notes: string;
  questions: SessionHit[];
};
export type ToolResultCard = ReadCard | GrepCard | GlobCard | FetchCard | SessionSearchCard;

/** Rows a card shows before its "show all" toggle. dsh's chat rows use 8. */
export const CARD_MAX_ROWS = 8;

// read_file: `f"{n:6d}\t{text}"` per line, plus a `[Showing lines …]` trailer.
const READ_LINE = /^\s*(\d+)\t([\s\S]*)$/;
const READ_NOTE = /^\[Showing lines .*\]$/;
const READ_EMPTY = /^(?:File is empty:|Offset \d+ is beyond end of file:)\s*(.+)$/;
// grep: `path:line:content`; a long line is a window, `path:line: col=N, line_len=M: …`.
const GREP_LINE = /^(.+?):(\d+):([\s\S]*)$/;
const GREP_WINDOW = /^ col=\d+, line_len=\d+: /;
const GREP_TRUNCATED = /^\.\.\. \((\d+) more results truncated\)$/;
const GREP_NONE = /^No matches found for /;
const GLOB_STRING = /"([^"\n]+)"/g;
// fetch_url / web_search wrap their payload in `<external_content …>…</external_content>`.
const EXTERNAL_BLOCK = /^<external_content[^>]*>\n([\s\S]*)\n<\/external_content>$/;
// search_session, as `context_tool.py` prints it.
const HITS_HEADER = /^\d+ hit\(s\) for /;
const QUESTIONS_HEADER = /^Recent user questions \(newest first, \d+\):$/;
const HIT_LINE = /^- (?:(.*?) )?\[([0-9a-f]{8})\] ([\s\S]*)$/;
const HIT_BODY = /^(?:\(auto\) )?(?:([a-z_]+): )?([\s\S]*)$/;
const NOTES_LINE = /^- notes: ([\s\S]*)$/;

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
  if (lines.length) return { kind: "read", lines, note };
  const empty = READ_EMPTY.exec(text.trim());
  return empty ? { kind: "read", lines: [], note: empty[0] } : null;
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

/** `UrlCrawlerTool.url_crawl` returns `{url, content, save_path}` as JSON. */
function parseFetch(text: string): FetchCard | null {
  const block = EXTERNAL_BLOCK.exec(text.trim());
  let data: unknown;
  try {
    data = JSON.parse(block ? block[1] : text);
  } catch {
    return null;
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) return null;
  const record = data as Record<string, unknown>;
  if (typeof record.content !== "string") return null;
  return {
    kind: "fetch",
    url: typeof record.url === "string" ? record.url : "",
    lines: record.content.split("\n"),
    savePath: typeof record.save_path === "string" ? record.save_path : "",
  };
}

function parseHit(line: string): SessionHit | null {
  const match = HIT_LINE.exec(line);
  if (!match) return null;
  const body = HIT_BODY.exec(match[3]);
  return {
    stamp: match[1] ?? "",
    uuid: match[2],
    auto: match[3].startsWith("(auto) "),
    type: body?.[1] ?? "",
    snippet: body?.[2] ?? match[3],
  };
}

function parseSessionSearch(text: string): SessionSearchCard | null {
  const lines = text.split("\n");
  if (!HITS_HEADER.test(lines[0] ?? "")) return null;
  const hits: SessionHit[] = [];
  const questions: SessionHit[] = [];
  let notes = "";
  let inQuestions = false;
  for (const raw of lines) {
    if (!raw) continue;
    if (QUESTIONS_HEADER.test(raw)) {
      inQuestions = true;
      continue;
    }
    const note = NOTES_LINE.exec(raw);
    if (note && !inQuestions) {
      notes = note[1];
      continue;
    }
    const hit = parseHit(raw);
    if (!hit) continue;
    (inQuestions ? questions : hits).push(hit);
  }
  return hits.length || questions.length ? { kind: "sessionSearch", hits, notes, questions } : null;
}

export function parseToolResultCard(name: string, resultText: string): ToolResultCard | null {
  if (!resultText) return null;
  if (name === "read_file") return parseRead(resultText);
  if (name === "grep") return parseGrep(resultText);
  if (name === "glob") return parseGlob(resultText);
  if (name === "fetch_url") return parseFetch(resultText);
  if (name === "search_session") return parseSessionSearch(resultText);
  return null;
}

export function cardCounts(card: ToolResultCard) {
  const empty = { lines: 0, matches: 0, files: 0, paths: 0, truncated: 0, hits: 0, questions: 0 };
  if (card.kind === "read") return { ...empty, lines: card.lines.length };
  if (card.kind === "grep") {
    return { ...empty, matches: card.total, files: card.files.length, truncated: card.truncated };
  }
  if (card.kind === "glob") return { ...empty, paths: card.paths.length };
  if (card.kind === "fetch") return { ...empty, lines: card.lines.length };
  return { ...empty, hits: card.hits.length, questions: card.questions.length };
}
