import { finalAnswerOf } from "./msgParts";
import type { TurnOutlineItem } from "../api";
import type { ChatMsg } from "../store";

/** Show the rail once there are at least two user turns to jump between. */
export const CHAT_NAV_MIN_TICKS = 2;

/**
 * Preview budgets, sized to the popover's clamps (one prompt line, three
 * answer lines) and mirrored from dsh `turn-navigation.ts`: a rail entry that
 * cannot be read in one glance is not a preview, and copying whole turns into
 * navigation state would grow with every token of a live turn.
 */
export const PROMPT_PREVIEW_LIMIT = 50;
export const ANSWER_PREVIEW_LIMIT = 120;

export type ChatNavTick = {
  /** 1-based global turn number in the session. */
  turn: number;
  /** Index in loaded `msgs`, or `null` when the turn is still unloaded on the server. */
  idx: number | null;
  query: string;
  /** The turn's final answer, already bounded for the popover. */
  answer: string;
};

export type BuildChatNavTicksOptions = {
  olderTurns?: number;
  hasOlder?: boolean;
  hasNewer?: boolean;
  outline?: readonly TurnOutlineItem[];
};

/**
 * A preview is one glance, not a document: Markdown that only reads well when
 * rendered (a table's pipe grid, a fence, a `---` rule) turns into noise at 50
 * characters. Structural lines are dropped and inline markers stripped, so the
 * popover shows the words the turn was about rather than its formatting.
 *
 * This is a render-time downgrade of a known format, not a reading of what the
 * text means: no line is classified by its wording, only by the syntax that is
 * already unambiguous in Markdown.
 */
function plainText(text: string): string {
  const kept: string[] = [];
  let inFence = false;
  for (const raw of text.split("\n")) {
    let line = raw.trim();
    if (/^(```|~~~)/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    // A table row or its `|---|` rule: every cell boundary is punctuation, so
    // the line survives only as a row of pipes.
    if (line.startsWith("|") || /^\|?[\s:-]*-{3,}[\s:|-]*$/.test(line)) continue;
    // A horizontal rule, or a heading marker with nothing after it.
    if (/^([-*_])\1{2,}$/.test(line)) continue;
    // Block markers are per line: joined into one paragraph, `^` would no
    // longer be the start of the heading and `## 1.` would leak into the text.
    line = line.replace(/^#{1,6}\s+/, "").replace(/^\s*>\s?/, "");
    kept.push(line);
  }
  return kept.join(" ")
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/[*_`~]+/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Collapse whitespace and cap at `n`, marking the cut with an ellipsis so a
 * clipped preview never reads as the whole turn (dsh `preview()`).
 */
export function previewText(text: string, n = PROMPT_PREVIEW_LIMIT): string {
  const normalized = plainText(text);
  if (normalized.length > n - 1) return normalized.slice(0, n - 1).trimEnd() + "…";
  return normalized;
}

/** One tick per real user query across the whole session.
 *
 *  Loaded `msgs` supply live previews and DOM anchors (`idx`); when earlier
 *  pages are still on the server (`hasOlder`), `outline` fills in the unloaded
 *  prefix so the rail always represents the entire session instead of only the
 *  currently paged window.
 */
export function buildChatNavTicks(
  msgs: ChatMsg[],
  opts?: BuildChatNavTicksOptions,
): ChatNavTick[] {
  const baseTurn = Math.max(0, opts?.olderTurns || 0);
  const local: ChatNavTick[] = [];
  let lastTurn = baseTurn;
  for (let i = 0; i < msgs.length; i++) {
    const m = msgs[i];
    if (m.role !== "user" || m.steer || m.automated || m.command) continue;
    const turn = typeof m.turn === "number" && Number.isSafeInteger(m.turn) && m.turn >= 1
      ? m.turn
      : lastTurn + 1;
    lastTurn = Math.max(lastTurn, turn);
    local.push({
      turn,
      idx: i,
      query: previewText(m.content || ""),
      answer: "",
    });
  }
  // The answer of a turn is the last thing the model said in it: scan back
  // from the next question so a turn that ended with tool output still shows
  // the reply the reader remembers.
  for (let t = 0; t < local.length; t++) {
    const start = local[t].idx! + 1;
    const end = t + 1 < local.length ? local[t + 1].idx! : msgs.length;
    for (let i = end - 1; i >= start; i--) {
      const m = msgs[i];
      if (m.role !== "assistant" || m.compact || m.modelSwitch) continue;
      const text = finalAnswerOf(m) || m.content || "";
      if (!text.trim()) continue;
      local[t].answer = previewText(text, ANSWER_PREVIEW_LIMIT);
      break;
    }
  }

  const outline = opts?.outline;
  if ((!opts?.hasOlder && !opts?.hasNewer) || !outline?.length) return local;

  const outlineByTurn = new Map<number, TurnOutlineItem>();
  for (const raw of outline) {
    if (!raw || typeof raw.turn !== "number" || !Number.isSafeInteger(raw.turn) || raw.turn < 1) continue;
    outlineByTurn.set(raw.turn, raw);
  }
  const minLoadedTurn = local.length ? Math.min(...local.map((t) => t.turn)) : Infinity;
  const maxLoadedTurn = local.length ? Math.max(...local.map((t) => t.turn)) : -Infinity;
  const merged: ChatNavTick[] = [];
  for (const item of outlineByTurn.values()) {
    const isBefore = Boolean(opts?.hasOlder) && item.turn < minLoadedTurn;
    const isAfter = Boolean(opts?.hasNewer) && item.turn > maxLoadedTurn;
    if (!isBefore && !isAfter) continue;
    merged.push({
      turn: item.turn,
      idx: null,
      query: typeof item.query === "string" ? item.query : "",
      answer: typeof item.answer === "string" ? item.answer : "",
    });
  }
  for (const t of local) {
    const fallback = outlineByTurn.get(t.turn);
    merged.push({
      turn: t.turn,
      idx: t.idx,
      query: t.query || (typeof fallback?.query === "string" ? fallback.query : ""),
      answer: t.answer || (typeof fallback?.answer === "string" ? fallback.answer : ""),
    });
  }
  merged.sort((a, b) => a.turn - b.turn);
  return merged;
}

export function offsetIn(el: HTMLElement, container: HTMLElement): number {
  return el.getBoundingClientRect().top - container.getBoundingClientRect().top + container.scrollTop;
}

export function scrollChatToMessage(area: HTMLElement, idx: number): boolean {
  const el = area.querySelector("#msg-" + idx) ?? document.getElementById("msg-" + idx);
  if (!(el instanceof HTMLElement)) return false;
  try {
    // Smooth only for a short hop; across a long transcript layout shifts from
    // freshly mounted Markdown/images can cancel smooth scrolling mid-flight.
    const far = Math.abs(el.getBoundingClientRect().top - area.getBoundingClientRect().top) > area.clientHeight * 3;
    el.scrollIntoView({ behavior: far ? "auto" : "smooth", block: "start" });
  } catch {
    area.scrollTop = Math.max(0, offsetIn(el, area) - 12);
  }
  flashUserTurn(el);
  return true;
}

export function flashUserTurn(el: HTMLElement) {
  el.classList.remove("chat-nav-flash");
  void el.offsetWidth;
  el.classList.add("chat-nav-flash");
  const done = () => el.classList.remove("chat-nav-flash");
  el.addEventListener("animationend", done, { once: true });
}

export function activeTickTurn(ticks: ChatNavTick[], area: HTMLElement): number | null {
  if (!ticks.length) return null;
  let firstDom: number | null = null;
  let active: number | null = null;
  for (const t of ticks) {
    if (t.idx == null) continue;
    const el = area.querySelector("#msg-" + t.idx) ?? document.getElementById("msg-" + t.idx);
    if (!(el instanceof HTMLElement)) continue;
    if (firstDom == null) firstDom = t.turn;
    if (offsetIn(el, area) <= area.scrollTop + 64) active = t.turn;
    else break;
  }
  return active ?? firstDom;
}

export function ensureRailTickVisible(list: HTMLElement, turn: number) {
  const n = list.querySelector(`[data-turn="${turn}"]`);
  if (!(n instanceof HTMLElement)) return;
  const lr = list.getBoundingClientRect();
  const nr = n.getBoundingClientRect();
  const top = nr.top - lr.top + list.scrollTop;
  const bottom = top + nr.height;
  if (top < list.scrollTop) list.scrollTop = top;
  else if (bottom > list.scrollTop + list.clientHeight) {
    list.scrollTop = bottom - list.clientHeight + 1;
  }
}
