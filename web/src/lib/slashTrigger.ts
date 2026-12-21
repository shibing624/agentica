/**
 * Caret-aware `/` trigger detection and non-destructive text edits for the
 * web composer (modeled after deepseek-harness `ui-input-trigger/core/detect`).
 */

export type SlashTriggerHit = {
  /** Characters between `/` and the caret (empty right after typing `/`). */
  query: string;
  /** `"leading"` when `/` is the first non-whitespace char in `text`, else `"inline"`. */
  position: "leading" | "inline";
  /** Index of `/`. */
  start: number;
  /** Caret offset. */
  end: number;
};

const WHITESPACE = /\s/;
const ASCII_WORD = /[A-Za-z0-9_]/;

/**
 * Word-boundary rule for `/`:
 * - Opens at start of text, after whitespace/newline, after punctuation, or
 *   after CJK text (Chinese users commonly type `帮我看下/skill` without a space).
 * - Stays dead inside ASCII paths/ratios (`src/app.ts`, `a/b`, `2026/12/21`),
 *   relative/home paths (`./run`, `../foo`, `~/dir`), and URLs (`https://`,
 *   `mailto:/`, `C:/`).
 */
function slashBoundaryOk(text: string, index: number): boolean {
  if (index === 0) return true;
  const prev = text.charAt(index - 1);
  if (WHITESPACE.test(prev)) return true;
  if (ASCII_WORD.test(prev)) return false;
  if (prev === "/" || prev === "." || prev === "~") return false;
  if (prev === ":" && index >= 2 && !WHITESPACE.test(text.charAt(index - 2))) return false;
  return true;
}

/**
 * Detect an active `/...` trigger token immediately left of `caret`.
 * Scans backward to the nearest whitespace; invalid slashes (such as inside
 * URLs or paths) are treated as ordinary characters.
 */
export function detectSlashTrigger(text: string, caret: number): SlashTriggerHit | null {
  const end = Math.max(0, Math.min(caret, text.length));
  if (end === 0) return null;
  for (let i = end - 1; i >= 0; i--) {
    const ch = text.charAt(i);
    if (WHITESPACE.test(ch)) return null;
    if (ch !== "/") continue;
    if (!slashBoundaryOk(text, i)) continue;
    return {
      query: text.slice(i + 1, end),
      position: text.search(/\S/) === i ? "leading" : "inline",
      start: i,
      end,
    };
  }
  return null;
}

/**
 * Replace `[start, end)` with a skill slash command (e.g. `/paper-analysis`),
 * preserving surrounding text and ensuring clean whitespace boundaries.
 */
export function insertSkillToken(
  text: string,
  start: number,
  end: number,
  cmd: string,
): { text: string; caret: number } {
  const a = Math.max(0, Math.min(start, text.length));
  const b = Math.max(a, Math.min(end, text.length));
  const before = text.slice(0, a);
  const after = text.slice(b);
  const lead = before.length > 0 && !/\s$/.test(before) ? " " : "";
  const hasFollowingSpace = /^\s/.test(after);
  const trail = hasFollowingSpace ? "" : " ";
  const nextText = before + lead + cmd + trail + after;
  const nextCaret = before.length + lead.length + cmd.length + (after.startsWith(" ") ? 1 : trail.length);
  return { text: nextText, caret: nextCaret };
}

/**
 * Remove only the active `[start, end)` trigger token from `text` when an
 * action command (e.g. `/model`, `/permission`, `/goal`, `/compact`) is picked,
 * keeping all surrounding draft text intact.
 */
export function spliceOutSpan(
  text: string,
  start: number,
  end: number,
): { text: string; caret: number } {
  const a = Math.max(0, Math.min(start, text.length));
  const b = Math.max(a, Math.min(end, text.length));
  const before = text.slice(0, a);
  let after = text.slice(b);
  if (/[ \t]$/.test(before) && /^[ \t]/.test(after)) {
    after = after.slice(1);
  }
  const combined = before + after;
  if (!combined.trim()) return { text: "", caret: 0 };
  return { text: combined, caret: before.length };
}
