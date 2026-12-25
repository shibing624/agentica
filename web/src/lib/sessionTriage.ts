/**
 * T3 Code-inspired session triage logic: classifies non-archived sessions into
 * orthogonal buckets (`needs_you`, `working`, `active`, `snoozed`, `settled`),
 * builds Snooze preset timestamps, and drives sidebar filter pills & folding.
 */
import type { Session } from "../store";

export type TriageState = "needs_you" | "working" | "active" | "snoozed" | "settled";
export type TriageFilter = "active" | "needs_you" | "working" | "snoozed" | "settled";
export type ArchiveFilter = "hide" | "all" | "only";
export type SnoozePreset = "1h" | "tonight" | "tomorrow" | "next_week";

export function readArchiveFilter(raw: string | null | undefined): ArchiveFilter {
  if (raw === "all" || raw === "only") return raw;
  return "hide";
}

export function matchesArchiveFilter(archived: boolean | undefined, filter: ArchiveFilter): boolean {
  if (filter === "only") return Boolean(archived);
  if (filter === "all") return true;
  return !archived;
}

export function countArchivedSessions(sessions: Record<string, Pick<Session, "archived">>): number {
  let count = 0;
  for (const sess of Object.values(sessions)) {
    if (sess?.archived) count += 1;
  }
  return count;
}

type StreamLike = {
  pendingApprovals?: Array<{ name?: string }>;
  pendingQuestions?: Array<{ items?: Array<{ header?: string; prompt?: string }>; prompt?: string }>;
};

export function parseIsoMs(iso?: string | null): number {
  if (!iso || typeof iso !== "string") return 0;
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? ms : 0;
}

export function isSnoozeActive(snoozedUntil?: string | null, nowMs = Date.now()): boolean {
  const until = parseIsoMs(snoozedUntil);
  return until > nowMs;
}

export function resolveTriageState(
  sess: Pick<
    Session,
    "running" | "backgroundJobs" | "cliBusy" | "subagentsRunning" | "activeSupervision"
    | "pendingApproval" | "pendingQuestion" | "settledAt" | "snoozedUntil"
  >,
  live?: StreamLike,
  nowMs = Date.now(),
): TriageState {
  const hasLiveApproval = !!(live?.pendingApprovals && live.pendingApprovals.length > 0);
  const hasLiveQuestion = !!(live?.pendingQuestions && live.pendingQuestions.length > 0);
  if (hasLiveApproval || hasLiveQuestion || sess.pendingApproval || sess.pendingQuestion) {
    return "needs_you";
  }
  if (
    sess.running
    || (sess.backgroundJobs || 0) > 0
    || sess.cliBusy
    || (sess.subagentsRunning || 0) > 0
    || (sess.activeSupervision || 0) > 0
    || live
  ) {
    return "working";
  }
  if (isSnoozeActive(sess.snoozedUntil, nowMs)) {
    return "snoozed";
  }
  if (sess.settledAt) {
    return "settled";
  }
  return "active";
}

export function matchesTriageFilter(state: TriageState, filter: TriageFilter): boolean {
  if (filter === "active") {
    return state === "needs_you" || state === "working" || state === "active";
  }
  return state === filter;
}

export function computeTriageCounts(
  sessions: Record<string, Session>,
  streams: Record<string, StreamLike>,
  nowMs = Date.now(),
): Record<TriageFilter, number> {
  const counts: Record<TriageFilter, number> = {
    active: 0,
    needs_you: 0,
    working: 0,
    snoozed: 0,
    settled: 0,
  };
  for (const [id, sess] of Object.entries(sessions)) {
    if (sess.archived) continue;
    const state = resolveTriageState(sess, streams[id], nowMs);
    if (state === "needs_you") {
      counts.needs_you += 1;
      counts.active += 1;
    } else if (state === "working") {
      counts.working += 1;
      counts.active += 1;
    } else if (state === "active") {
      counts.active += 1;
    } else if (state === "snoozed") {
      counts.snoozed += 1;
    } else if (state === "settled") {
      counts.settled += 1;
    }
  }
  return counts;
}

export function computeSnoozeUntil(preset: SnoozePreset, now = new Date()): string {
  const base = new Date(now.getTime());
  if (preset === "1h") {
    return new Date(base.getTime() + 60 * 60 * 1000).toISOString();
  }
  if (preset === "tonight") {
    const target = new Date(base.getTime());
    target.setHours(20, 0, 0, 0);
    // If it's already 19:30 or later, push to tomorrow 20:00 so it's meaningfully in the future.
    if (target.getTime() - base.getTime() < 30 * 60 * 1000) {
      target.setDate(target.getDate() + 1);
    }
    return target.toISOString();
  }
  if (preset === "tomorrow") {
    const target = new Date(base.getTime());
    target.setDate(target.getDate() + 1);
    target.setHours(9, 0, 0, 0);
    return target.toISOString();
  }
  // next_week: next Monday 09:00 local time
  const target = new Date(base.getTime());
  const day = target.getDay(); // 0=Sun .. 6=Sat
  const daysUntilMonday = day === 0 ? 1 : 8 - day;
  target.setDate(target.getDate() + daysUntilMonday);
  target.setHours(9, 0, 0, 0);
  return target.toISOString();
}

export function formatSnoozeRemaining(
  snoozedUntil: string | null | undefined,
  nowMs: number,
  lang: "zh" | "en",
): string {
  const until = parseIsoMs(snoozedUntil);
  const diffMs = Math.max(0, until - nowMs);
  const totalMin = Math.max(1, Math.round(diffMs / 60_000));
  if (totalMin < 60) return lang === "zh" ? `${totalMin}分钟` : `${totalMin}m`;
  const diffHr = Math.round(totalMin / 60);
  if (diffHr < 48) return lang === "zh" ? `${diffHr}小时` : `${diffHr}h`;
  const diffDay = Math.round(totalMin / (24 * 60));
  return lang === "zh" ? `${diffDay}天` : `${diffDay}d`;
}

export type LeadingGutterKind = "busy" | "unread" | "pinned" | "automated" | null;
export type InlineLeadingMark = "pinned" | "automated";

/**
 * Places session identity marks (`pinned`, `automated`) on the left side of a
 * sidebar row without colliding with the live status slot (`busy` / `unread`).
 * When the row is idle, the primary mark occupies the left gutter so titles
 * remain vertically aligned; when busy or unread occupies the gutter, identity
 * marks sit inline immediately before the title.
 */
export function resolveRowLeadingMarks(opts: {
  side: "busy" | "unread" | "idle";
  pinned: boolean;
  automated: boolean;
}): { gutter: LeadingGutterKind; inlineMarks: InlineLeadingMark[] } {
  const marks: InlineLeadingMark[] = [];
  if (opts.pinned) marks.push("pinned");
  if (opts.automated) marks.push("automated");
  if (opts.side !== "idle") {
    return { gutter: opts.side, inlineMarks: marks };
  }
  const [first, ...rest] = marks;
  return { gutter: first ?? null, inlineMarks: rest };
}

export function hasDraftContent(text: string | undefined, fileCount: number | undefined): boolean {
  return !!(text && text.trim().length > 0) || (fileCount || 0) > 0;
}

/**
 * Only non-active sessions show the unsent-draft highlight in the sidebar;
 * while the user is actively typing in the currently open session, the
 * composer itself is on screen so the row stays clean.
 */
export function shouldShowDraftIndicator(
  sessionId: string,
  curSess: string | null | undefined,
  hasDraft: boolean,
): boolean {
  return !!sessionId && sessionId !== curSess && hasDraft;
}
