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
 * Format a sidebar hover-card timestamp as a calm, coarse relative age without
 * an exact HH:MM clock stamp (e.g. `刚刚` / `5分钟前` / `2小时前` / `1天前`,
 * `Just now` / `5min ago` / `2h ago` / `1d ago`), matching dsh's hover time.
 */
export function formatHoverTimestamp(
  ts: number,
  lang: "zh" | "en",
  nowMs = Date.now(),
): string {
  if (!Number.isFinite(ts) || ts <= 0) return "";
  const d = Math.max(0, nowMs - ts);
  if (d < 5 * 60_000) return lang === "zh" ? "刚刚" : "Just now";
  if (d < 60 * 60_000) {
    const mins = Math.max(5, Math.floor(Math.floor(d / 60_000) / 5) * 5);
    return lang === "zh" ? `${mins}分钟前` : `${mins}min ago`;
  }
  if (d < 24 * 3_600_000) {
    const hrs = Math.floor(d / 3_600_000);
    return lang === "zh" ? `${hrs}小时前` : `${hrs}h ago`;
  }
  if (d < 30 * 86_400_000) {
    const days = Math.floor(d / 86_400_000);
    return lang === "zh" ? `${days}天前` : `${days}d ago`;
  }
  if (d < 365 * 86_400_000) {
    const months = Math.floor(d / (30 * 86_400_000));
    return lang === "zh" ? `${months}个月前` : `${months}mo ago`;
  }
  const years = Math.floor(d / (365 * 86_400_000));
  return lang === "zh" ? `${years}年前` : `${years}y ago`;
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
