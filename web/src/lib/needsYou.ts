/**
 * Cross-session "Needs you" aggregation for the Web sidebar: merges server
 * catalog pending approval/question fields with live in-memory stream state.
 */
import type { Session } from "../store";
import { lastQueryTs } from "./format";

export type NeedsYouItem = {
  id: string;
  title: string;
  kind: "approval" | "question";
  detail: string;
  gitBranch?: string;
  ts: number;
};

type StreamLike = {
  pendingApprovals?: Array<{ name?: string; question?: string }>;
  pendingQuestions?: Array<{
    items?: Array<{ header?: string; prompt?: string }>;
    prompt?: string;
    questions?: Array<{ header?: string; question?: string }>;
  }>;
};

export function collectNeedsYou(
  sessions: Record<string, Session>,
  streams: Record<string, StreamLike>,
): NeedsYouItem[] {
  const items: NeedsYouItem[] = [];
  for (const [id, sess] of Object.entries(sessions)) {
    if (sess.archived) continue;
    const live = streams[id];
    const liveApp = live?.pendingApprovals?.[0];
    const liveQ = live?.pendingQuestions?.[0];

    const approvalDetail = liveApp?.name || sess.pendingApproval || "";
    const questionDetail = liveQ
      ? (
        liveQ.items?.[0]?.prompt
        || liveQ.items?.[0]?.header
        || liveQ.prompt
        || liveQ.questions?.[0]?.header
        || liveQ.questions?.[0]?.question
        || "question"
      )
      : (sess.pendingQuestion || "");

    if (approvalDetail) {
      items.push({
        id,
        title: sess.title || "Chat",
        kind: "approval",
        detail: approvalDetail,
        gitBranch: sess.gitBranch,
        ts: lastQueryTs(sess),
      });
    } else if (questionDetail) {
      items.push({
        id,
        title: sess.title || "Chat",
        kind: "question",
        detail: questionDetail,
        gitBranch: sess.gitBranch,
        ts: lastQueryTs(sess),
      });
    }
  }
  items.sort((a, b) => (b.ts - a.ts) || a.id.localeCompare(b.id));
  return items;
}
