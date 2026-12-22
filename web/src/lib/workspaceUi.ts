/** Pure layout & ordering helpers shared by sidebar menus and workspace groups. */

export type AnchorRect = {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
};

/**
 * Position a fixed popup menu next to `anchor`, opening downward when there is
 * room and flipping upward near the bottom of the viewport so bottom sidebar
 * items are never clipped.
 */
export function computeFixedMenuPos(
  anchor: AnchorRect,
  menuWidth: number,
  menuHeight: number,
  viewportWidth: number,
  viewportHeight: number,
  margin = 8,
  gap = 4,
): { left: number; top: number; placement: "below" | "above" } {
  const below = anchor.bottom + gap;
  const above = anchor.top - menuHeight - gap;
  const fitsBelow = below + menuHeight <= viewportHeight - margin;
  const fitsAbove = above >= margin;

  let placement: "below" | "above";
  let top: number;
  if (fitsBelow) {
    placement = "below";
    top = below;
  } else if (fitsAbove) {
    placement = "above";
    top = above;
  } else {
    const spaceBelow = viewportHeight - margin - below;
    const spaceAbove = anchor.top - gap - margin;
    placement = spaceAbove >= spaceBelow ? "above" : "below";
    const maxTop = Math.max(margin, viewportHeight - menuHeight - margin);
    top = Math.min(Math.max(margin, placement === "above" ? above : below), maxTop);
  }

  const maxLeft = Math.max(margin, viewportWidth - menuWidth - margin);
  const left = Math.min(Math.max(margin, anchor.left), maxLeft);
  return { left, top, placement };
}

/** Sort sidebar workspace groups: pinned workspaces first, then newest activity first. */
export function sortWorkspaceGroups<T extends { pinned?: boolean }>(
  groups: readonly T[],
  scoreOf: (group: T) => number,
): T[] {
  return [...groups].sort((a, b) =>
    (Number(!!b.pinned) - Number(!!a.pinned)) || (scoreOf(b) - scoreOf(a)),
  );
}

/** Abbreviate POSIX or Windows user home prefix to `~` for compact display. */
export function abbreviateHomePath(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return "";
  const posix = trimmed.replace(/^\/(?:Users|home)\/[^/]+(?=\/|$)/, "~");
  if (posix !== trimmed) return posix;
  return trimmed.replace(/^[A-Za-z]:\\Users\\[^\\]+(?=\\|$)/, "~");
}

/**
 * Keep both the leading root (`~/` or first folder) and trailing leaf segments
 * readable when a directory path or branch name exceeds `maxLen`.
 */
export function middleTruncate(text: string, maxLen = 40): string {
  if (!text || text.length <= maxLen || maxLen < 8) return text;
  const sep = text.includes("\\") && !text.includes("/") ? "\\" : "/";
  const keepHead = Math.max(4, Math.floor((maxLen - 1) * 0.36));
  const keepTail = Math.max(4, maxLen - 1 - keepHead);
  let head = text.slice(0, keepHead);
  let tail = text.slice(-keepTail);
  // Snap the tail cut to a path separator when one sits close by so leaf folder
  // names stay intact.
  const slashInTail = tail.indexOf(sep);
  if (slashInTail > 0 && slashInTail <= 6 && tail.length - slashInTail >= 6) {
    tail = tail.slice(slashInTail);
    const extra = maxLen - 1 - tail.length;
    if (extra > head.length) head = text.slice(0, extra);
  }
  return `${head}…${tail}`;
}

/**
 * Format a sidebar hover-card timestamp combining relative age and a concise
 * absolute clock stamp (e.g. `3 分钟前 · 今天 14:22` / `3m · Today 14:22`).
 */
export function formatHoverTimestamp(
  ts: number,
  lang: "zh" | "en",
  agoText: string,
  nowMs = Date.now(),
): string {
  if (!Number.isFinite(ts) || ts <= 0) return agoText;
  const d = new Date(ts);
  const now = new Date(nowMs);
  const pad2 = (n: number) => String(n).padStart(2, "0");
  const hm = `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  const sameYear = d.getFullYear() === now.getFullYear();
  const sameDay = sameYear && d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
  const yesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
  const isYesterday =
    d.getFullYear() === yesterday.getFullYear()
    && d.getMonth() === yesterday.getMonth()
    && d.getDate() === yesterday.getDate();

  let abs: string;
  if (sameDay) {
    abs = lang === "zh" ? `今天 ${hm}` : `Today ${hm}`;
  } else if (isYesterday) {
    abs = lang === "zh" ? `昨天 ${hm}` : `Yesterday ${hm}`;
  } else if (sameYear) {
    if (lang === "zh") {
      abs = `${d.getMonth() + 1}月${d.getDate()}日 ${hm}`;
    } else {
      const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
      abs = `${months[d.getMonth()]} ${d.getDate()}, ${hm}`;
    }
  } else {
    abs = `${d.getFullYear()}/${pad2(d.getMonth() + 1)}/${pad2(d.getDate())} ${hm}`;
  }

  return agoText ? `${agoText} · ${abs}` : abs;
}

/**
 * Position a sidebar session hover card to the right of `anchor` (flipping left
 * only when the right edge would clip), vertically clamped inside the viewport.
 */
export function computeHoverCardPos(
  anchor: AnchorRect,
  cardWidth: number,
  cardHeight: number,
  viewportWidth: number,
  viewportHeight: number,
  margin = 8,
  gap = 8,
): { left: number; top: number; side: "right" | "left" } {
  const rightLeft = anchor.right + gap;
  const leftLeft = anchor.left - cardWidth - gap;
  let side: "right" | "left" = "right";
  let left = rightLeft;
  if (rightLeft + cardWidth > viewportWidth - margin && leftLeft >= margin) {
    side = "left";
    left = leftLeft;
  } else {
    const maxLeft = Math.max(margin, viewportWidth - cardWidth - margin);
    left = Math.min(Math.max(margin, rightLeft), maxLeft);
  }
  const desiredTop = anchor.top - 6;
  const maxTop = Math.max(margin, viewportHeight - cardHeight - margin);
  const top = Math.min(Math.max(margin, desiredTop), maxTop);
  return { left, top, side };
}

export type HoverStatusKind = "attention" | "busy" | "bg" | "unread" | "snoozed" | "settled" | "idle";

export type HoverStatusInfo = {
  kind: HoverStatusKind;
  text: string;
};

/**
 * Resolve the hover-card status badge aligned with dsh (`进行中` / `等待审批` /
 * `等待回答` / `未读` / `空闲`) and T3 Code triage states (`稍后处理` / `已搞定`).
 * Archived rows suppress idle and unread reminders, matching dsh.
 */
export function resolveSessionHoverStatus(opts: {
  triageState: "needs_you" | "working" | "active" | "snoozed" | "settled";
  running: boolean;
  hasApproval: boolean;
  hasQuestion: boolean;
  backgroundJobs: number;
  unread: boolean;
  archived: boolean;
  labels: {
    waitingApproval: string;
    waitingAnswer: string;
    running: string;
    bgCount: (n: number) => string;
    unread: string;
    snoozed: string;
    settled: string;
    idle: string;
  };
}): HoverStatusInfo | null {
  if (opts.hasApproval) return { kind: "attention", text: opts.labels.waitingApproval };
  if (opts.hasQuestion) return { kind: "attention", text: opts.labels.waitingAnswer };
  if (opts.running) return { kind: "busy", text: opts.labels.running };
  if (opts.backgroundJobs > 0) return { kind: "bg", text: opts.labels.bgCount(opts.backgroundJobs) };
  if (opts.archived) return null;
  if (opts.unread) return { kind: "unread", text: opts.labels.unread };
  if (opts.triageState === "snoozed") return { kind: "snoozed", text: opts.labels.snoozed };
  if (opts.triageState === "settled") return { kind: "settled", text: opts.labels.settled };
  return { kind: "idle", text: opts.labels.idle };
}
