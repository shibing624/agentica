import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import {
  fetchSubagentThread,
  fetchSubagentThreads,
  forkSubagentThread,
  sendSubagentInput,
  setSubagentFeedbackApi,
  stopSubagent,
  type SubagentThread,
  type SubagentThreadSummary,
  type SubagentThreadTurn,
  type SubagentTraceItem,
} from "../api";
import { useStrings } from "../i18n";
import {
  IconArrowDown,
  IconChevronDown,
  IconChevronRight,
  IconFork,
  IconRefresh,
  IconSend,
  IconShare,
  IconSidebarRight,
  IconSpinner,
  IconStop,
  IconSubagent,
  IconThumbDown,
  IconThumbUp,
} from "../icons";
import { fmtDurationMs, fmtRunDuration } from "../lib/format";
import { groupParts, type MsgPart } from "../lib/msgParts";
import { shareTurnKey } from "../lib/shareExport";
import { subagentThreadToChatMsgs } from "../lib/subagentThreadMsgs";
import { taskModelLabel } from "../lib/workActivity";
import { loadSessions, switchTo } from "../sessions";
import { closeSubagentMain, openShareDialog, showToast } from "../store";
import { CopyIconButton } from "./CopyButton";
import { CollapsibleUserText, FeedbackDialog } from "./MessageExtras";
import { WorkGroup } from "./WorkGroup";

const ChatMarkdown = lazy(() => import("./ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));

const POLL_MS = 2000;
const FOLLOW_BOTTOM_GAP_PX = 48;

// Keep unsent drafts across agent switches and main/sidebar switches.
const draftStore = new Map<string, string>();
const draftKeyOf = (sessionId: string, agentId: string) => `${sessionId}:${agentId}`;

function useLiveClock(active: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    setNow(Date.now());
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [active]);
  return now;
}

function statusTone(status: string): string {
  if (status === "running" || status === "queued" || status === "starting" || status === "stopping") return "run";
  if (status === "completed") return "ok";
  if (status === "error") return "err";
  return "warn";
}

function isTurnLive(status: string): boolean {
  return status === "running" || status === "queued" || status === "starting" || status === "stopping";
}

function findThread(threads: SubagentThreadSummary[], agentId: string): SubagentThreadSummary | undefined {
  for (const thread of threads) {
    if (thread.agent_id === agentId) return thread;
    const nested = thread.children ? findThread(thread.children, agentId) : undefined;
    if (nested) return nested;
  }
  return undefined;
}

function flattenThreads(
  threads: SubagentThreadSummary[],
  depth = 0,
): Array<{ thread: SubagentThreadSummary; depth: number }> {
  const out: Array<{ thread: SubagentThreadSummary; depth: number }> = [];
  for (const thread of threads) {
    out.push({ thread, depth });
    if (thread.children?.length) out.push(...flattenThreads(thread.children, depth + 1));
  }
  return out;
}

function sameThreadsSignature(prev: SubagentThreadSummary[], next: SubagentThreadSummary[]): boolean {
  if (prev.length !== next.length) return false;
  for (let i = 0; i < prev.length; i += 1) {
    const a = prev[i];
    const b = next[i];
    if (
      a.agent_id !== b.agent_id
      || a.status !== b.status
      || a.live !== b.live
      || a.run_count !== b.run_count
      || a.tool_count !== b.tool_count
      || a.updated_ms !== b.updated_ms
      || a.latest_message !== b.latest_message
      || a.label !== b.label
    ) return false;
    if (!sameThreadsSignature(a.children || [], b.children || [])) return false;
  }
  return true;
}

function anyThreadLive(threads: SubagentThreadSummary[]): boolean {
  return threads.some((thread) => thread.live || anyThreadLive(thread.children || []));
}

export function useSubagentThreads(
  sessionId: string | null,
  { enabled = true, liveHint = false }: { enabled?: boolean; liveHint?: boolean } = {},
) {
  const [threads, setThreads] = useState<SubagentThreadSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadedFor, setLoadedFor] = useState<string | null>(null);
  const pendingRef = useRef<AbortController | null>(null);
  const activeSessionRef = useRef(sessionId);
  activeSessionRef.current = sessionId;

  const refresh = useCallback(async (showLoading = false) => {
    if (!sessionId) return;
    pendingRef.current?.abort();
    const controller = new AbortController();
    pendingRef.current = controller;
    if (showLoading) setLoading(true);
    try {
      const { ok, data } = await fetchSubagentThreads(sessionId, controller.signal);
      if (controller.signal.aborted || activeSessionRef.current !== sessionId) return;
      if (ok && data?.subagents) {
        const list = data.subagents;
        setThreads((prev) => (sameThreadsSignature(prev, list) ? prev : list));
      }
      setLoadedFor(sessionId);
    } finally {
      if (pendingRef.current === controller) pendingRef.current = null;
      if (!controller.signal.aborted && activeSessionRef.current === sessionId) setLoading(false);
    }
  }, [sessionId]);

  useEffect(() => {
    if (!sessionId || !enabled) return;
    if (loadedFor !== sessionId) setThreads([]);
    void refresh(loadedFor !== sessionId);
    return () => {
      pendingRef.current?.abort();
      pendingRef.current = null;
    };
  }, [sessionId, enabled, loadedFor, refresh]);

  const anyLive = liveHint || anyThreadLive(threads);
  useEffect(() => {
    if (!sessionId || !enabled || !anyLive) return;
    const id = window.setInterval(() => {
      if (!document.hidden) void refresh(false);
    }, POLL_MS);
    return () => window.clearInterval(id);
  }, [sessionId, enabled, anyLive, refresh]);

  return { threads, loading, refresh };
}

export function useSubagentThread(
  sessionId: string | null,
  agentId: string | null,
  { enabled = true, liveHint = false }: { enabled?: boolean; liveHint?: boolean } = {},
) {
  const [thread, setThread] = useState<SubagentThread | null>(null);
  const [loading, setLoading] = useState(false);
  const pendingRef = useRef<AbortController | null>(null);
  const keyRef = useRef("");
  const currentKey = sessionId && agentId ? `${sessionId}:${agentId}` : "";
  keyRef.current = currentKey;

  const refresh = useCallback(async (showLoading = false) => {
    if (!sessionId || !agentId) return;
    pendingRef.current?.abort();
    const controller = new AbortController();
    pendingRef.current = controller;
    const reqKey = `${sessionId}:${agentId}`;
    if (showLoading) setLoading(true);
    try {
      const { ok, data } = await fetchSubagentThread(sessionId, agentId, controller.signal);
      if (controller.signal.aborted || keyRef.current !== reqKey) return;
      if (ok && data) setThread(data);
    } finally {
      if (pendingRef.current === controller) pendingRef.current = null;
      if (!controller.signal.aborted && keyRef.current === reqKey) setLoading(false);
    }
  }, [sessionId, agentId]);

  useEffect(() => {
    if (!sessionId || !agentId || !enabled) return;
    setThread((prev) => (prev?.agent_id === agentId ? prev : null));
    void refresh(true);
    return () => {
      pendingRef.current?.abort();
      pendingRef.current = null;
    };
  }, [sessionId, agentId, enabled, refresh]);

  const isLive = liveHint || Boolean(thread?.live);
  useEffect(() => {
    if (!sessionId || !agentId || !enabled || !isLive) return;
    const id = window.setInterval(() => {
      if (!document.hidden) void refresh(false);
    }, POLL_MS);
    return () => window.clearInterval(id);
  }, [sessionId, agentId, enabled, isLive, refresh]);

  return { thread, loading, refresh };
}

function SubagentSwitcherGlyph() {
  return (
    <svg viewBox="0 0 20 20" width="14" height="14" fill="none" aria-hidden="true">
      <path d="M6 12.7l2.96 2.25c.44.34.67.51.92.54.08.01.16.01.25 0 .25-.03.47-.2.92-.54L14 12.7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M14 7.74l-2.96-2.25c-.44-.34-.67-.51-.92-.54a1 1 0 00-.25 0c-.25.03-.47.2-.92.54L6 7.74" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/**
 * Top-left breadcrumb trailing segment for an active subagent in the main
 * workspace (modeled after DSH `SubagentHeaderLineage`): shows the current
 * subagent title and opens a dropdown of sibling subagents in the same parent
 * session.
 */
export function SubagentBreadcrumbTitle({
  sessionId,
  agentId,
  label,
  onSelectMain,
  onOpenAside,
}: {
  sessionId: string;
  agentId: string;
  label?: string;
  onSelectMain: (agentId: string, label?: string) => void;
  onOpenAside: (agentId: string, label?: string) => void;
}) {
  const S = useStrings();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const { threads, refresh } = useSubagentThreads(sessionId, { enabled: true });

  useEffect(() => {
    if (!open) return;
    void refresh(false);
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, refresh]);

  const current = findThread(threads, agentId);
  const title = current?.label || label || agentId;

  return (
    <div className="tb-crumb-sa" ref={rootRef}>
      <button
        type="button"
        className={"tb-chat-title-btn tb-crumb-sa-btn" + (open ? " open" : "")}
        aria-haspopup="menu"
        aria-expanded={open}
        title={S.chat.subagentThreadSwitch}
        onClick={() => setOpen((v) => !v)}
      >
        {current?.live && <span className="sa-th-dot run"><IconSpinner /></span>}
        <span className="tb-chat-title">{title}</span>
        <span className="tb-title-chev" aria-hidden="true"><SubagentSwitcherGlyph /></span>
      </button>
      {open && threads.length > 0 && (
        <div className="sa-th-switch-menu tb-crumb-sa-menu" role="menu">
          {flattenThreads(threads).map(({ thread: sib, depth }) => {
            const active = sib.agent_id === agentId;
            const sibLabel = sib.label || sib.agent_id;
            const tone = statusTone(sib.status);
            return (
              <div key={sib.agent_id} className="sa-th-switch-row" style={{ paddingLeft: depth * 12 }}>
                <button
                  type="button"
                  role="menuitemradio"
                  aria-checked={active}
                  className={"sa-th-switch-item" + (active ? " active" : "")}
                  onClick={() => {
                    setOpen(false);
                    if (!active) onSelectMain(sib.agent_id, sibLabel);
                  }}
                >
                  <span className={"sa-th-dot " + tone}>{sib.live && <IconSpinner />}</span>
                  <span className="sa-th-switch-label">{sibLabel}</span>
                  {sib.run_count > 1 && <span className="sa-th-turns-badge">{sib.run_count}</span>}
                </button>
                <button
                  type="button"
                  className="bg-open-aside"
                  title={S.chat.subagentThreadOpen}
                  aria-label={`${S.chat.subagentThreadOpen}: ${sibLabel}`}
                  onClick={() => {
                    setOpen(false);
                    onOpenAside(sib.agent_id, sibLabel);
                  }}
                >
                  <IconChevronRight />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

/** Prompt message rendered differently depending on sender:
 *  - `source === "user"`: exact same right-aligned user bubble as main chat (`.m.m-u`).
 *  - `source === "parent"`: distinct left-aligned delegated task card from main agent. */
function SubagentPromptMessage({
  text,
  source,
  followup = false,
  turnIndex,
  continued,
  ts,
}: {
  text: string;
  source: "parent" | "user";
  followup?: boolean;
  turnIndex?: number;
  continued?: boolean;
  ts?: number | null;
}) {
  const S = useStrings();
  if (source === "user") {
    return (
      <div className="m m-u" data-role="user" data-source="user">
        <div className="msg-stack">
          <div className="bub">
            <CollapsibleUserText>{text}</CollapsibleUserText>
          </div>
          <div className="msg-footer user">
            {ts != null && <span title={S.chat.msgTimeTip}>{S.chat.msgStamp(ts)}</span>}
            <CopyIconButton className="msg-act" text={text} />
          </div>
        </div>
      </div>
    );
  }
  return (
    <div className="m m-delegated" data-role="parent" data-source="parent">
      <div className="msg-stack">
        <div className={"sa-delegated-card" + (followup ? " is-followup" : "")}>
          <div className="sa-delegated-head">
            <span className="sa-delegated-badge">
              <IconSubagent />
              <span>{followup ? S.chat.subagentParentFollowup : S.chat.subagentDelegatedByParent}</span>
            </span>
            {turnIndex != null && (
              <span className="sa-delegated-meta">
                {S.chat.subagentThreadTurn(turnIndex + 1)}
                {continued ? ` · ${S.chat.subagentThreadContinued}` : ""}
              </span>
            )}
          </div>
          <div className="sa-delegated-body">
            <CollapsibleUserText>{text}</CollapsibleUserText>
          </div>
          <div className="msg-footer">
            <CopyIconButton className="msg-act" text={text} />
          </div>
        </div>
      </div>
    </div>
  );
}

type TurnBlockSegment =
  | { kind: "input"; source: "parent" | "user"; text: string }
  | { kind: "assistant"; parts: MsgPart[] };

function shouldAppendResponse(parts: MsgPart[], response: string): boolean {
  const resp = response.trim();
  if (!resp) return false;
  for (let i = parts.length - 1; i >= 0; i -= 1) {
    const p = parts[i];
    if (p.kind === "text") return p.text.trim() !== resp;
    if (p.kind === "tool") break;
  }
  return true;
}

function traceItemToMsgPart(item: Exclude<SubagentTraceItem, { kind: "input" }>): MsgPart {
  if (item.kind === "thinking") {
    return { kind: "think", text: item.text };
  }
  if (item.kind === "assistant") {
    return { kind: "text", text: item.text };
  }
  const running = item.status === "running";
  return {
    kind: "tool",
    name: item.name,
    argsStr: item.args,
    result: running ? undefined : (item.result ?? ""),
    diff: item.diff ?? undefined,
    ms: item.elapsed_ms ?? undefined,
    toolCallId: item.call_id,
    isError: item.status === "error",
    exitCode: item.exit_code,
  };
}

function splitTurnSegments(turn: SubagentThreadTurn): TurnBlockSegment[] {
  const segments: TurnBlockSegment[] = [];
  let parts: MsgPart[] = [];
  const flush = () => {
    if (!parts.length) return;
    segments.push({ kind: "assistant", parts });
    parts = [];
  };
  const initialPrompt = (turn.task_input || turn.task || "").trim();
  for (const item of turn.items) {
    if (item.kind === "input") {
      const txt = item.text.trim();
      if (!txt) continue;
      // Skip the initial prompt if live step overlay echoed it back into turn.items.
      if (segments.length === 0 && parts.length === 0 && initialPrompt && txt === initialPrompt) {
        continue;
      }
      flush();
      segments.push({
        kind: "input",
        source: item.source === "user" ? "user" : "parent",
        text: item.text,
      });
    } else {
      parts.push(traceItemToMsgPart(item));
    }
  }
  const resp = (turn.response || "").trim();
  const isErr = turn.status === "error" && Boolean(turn.error);
  if (!isErr && resp && shouldAppendResponse(parts, resp)) {
    parts.push({ kind: "text", text: resp });
  }
  flush();
  return segments;
}

function TurnMessages({
  turn,
  index,
  highlighted,
  sessionId,
  agentId,
  thread,
  onOpenFile,
  onRated,
  registerRef,
}: {
  turn: SubagentThreadTurn;
  index: number;
  highlighted: boolean;
  sessionId: string;
  agentId: string;
  thread: SubagentThread;
  onOpenFile?: (path: string, line?: number, endLine?: number) => void;
  onRated: () => void;
  registerRef: (runId: string, el: HTMLElement | null) => void;
}) {
  const S = useStrings();
  const promptText = (turn.task_input || turn.task || "").trim();
  const turnSource: "parent" | "user" = turn.source === "user" ? "user" : "parent";
  const turnLive = isTurnLive(turn.status);
  const durationMs = turn.started_ms && turn.ended_ms ? turn.ended_ms - turn.started_ms : 0;
  const showErr = turn.status === "error" && Boolean(turn.error);
  const segments = useMemo(() => splitTurnSegments(turn), [turn]);
  const copyText = (turn.response || turn.error || "").trim();
  const lastAssistantIdx = (() => {
    for (let i = segments.length - 1; i >= 0; i -= 1) {
      if (segments[i].kind === "assistant") return i;
    }
    return -1;
  })();
  const firstAssistantIdx = segments.findIndex((segment) => segment.kind === "assistant");
  const hasWork = segments.some((segment) => (
    segment.kind === "assistant" && segment.parts.some((p) => p.kind === "think" || p.kind === "tool")
  ));
  const [processOpen, setProcessOpen] = useState(turnLive || Boolean(turn.error));
  const [liveFolded, setLiveFolded] = useState(false);
  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const [rating, setRating] = useState<"up" | "down" | null>(turn.feedback?.rating ?? null);
  const liveNow = useLiveClock(turnLive);
  useEffect(() => {
    setRating(turn.feedback?.rating ?? null);
  }, [turn.feedback?.rating, turn.run_id]);
  useEffect(() => {
    if (turnLive || turn.error) setProcessOpen(true);
  }, [turnLive, turn.error]);
  const processOpenNow = turnLive ? !liveFolded : processOpen;
  const processLabel = turnLive
    ? S.chat.turnProcessRunningFor(fmtRunDuration(Math.max(0, liveNow - (turn.started_ms || liveNow)), S.chat.runDurationUnits))
    : turn.status !== "completed" && turn.status !== "running"
      ? (turn.status === "interrupted" ? S.chat.turnProcessStopped : S.chat.turnProcessFailed)
      : durationMs > 0
        ? `${S.chat.turnProcessTook}${fmtRunDuration(durationMs, S.chat.runDurationUnits)}`
        : S.chat.turnProcessWorked;

  const rate = (next: "up" | "down" | null, comment = "", tags: string[] = []) => {
    const uuid = turn.reply_uuid;
    if (!uuid) {
      showToast(S.chat.feedbackFailed, 2500);
      return;
    }
    const before = rating;
    setRating(next);
    void setSubagentFeedbackApi(sessionId, agentId, uuid, next, comment, tags).then(({ ok }) => {
      if (!ok) {
        setRating(before);
        showToast(S.chat.feedbackFailed, 2500);
        return;
      }
      if (next) showToast(S.chat.feedbackSaved);
      onRated();
    });
  };

  const forkTurn = async () => {
    const uuid = turn.reply_uuid;
    if (!uuid) {
      showToast(S.chat.forkNotSaved, 2500);
      return;
    }
    const { ok, data } = await forkSubagentThread(sessionId, agentId, uuid);
    if (!ok || !data?.session_id) {
      showToast(S.chat.forkFailed, 2500);
      return;
    }
    await loadSessions();
    closeSubagentMain();
    switchTo(data.session_id);
    showToast(S.chat.forkDone);
  };

  const shareTurn = () => {
    const msgs = subagentThreadToChatMsgs(thread);
    const key = shareTurnKey({
      role: "assistant",
      content: copyText,
      uuid: turn.reply_uuid || `asst:${turn.run_id}`,
    });
    openShareDialog({ sessionId, msgKey: key, msgs, title: thread.label });
  };

  return (
    <div
      className={"sa-turn-group" + (highlighted ? " is-target" : "")}
      ref={(el) => registerRef(turn.run_id, el)}
      data-run-id={turn.run_id}
    >
      {promptText && (
        <SubagentPromptMessage
          text={promptText}
          source={turnSource}
          turnIndex={index}
          continued={Boolean(turn.continued_from)}
          ts={turn.started_ms}
        />
      )}

      {segments.map((segment, segIdx) => {
        if (segment.kind === "input") {
          return (
            <SubagentPromptMessage
              key={`${turn.run_id}:in:${segIdx}`}
              text={segment.text}
              source={segment.source}
              followup
              ts={turn.started_ms}
            />
          );
        }
        const grouped = groupParts(segment.parts);
        const isFinalAssistant = segIdx === lastAssistantIdx;
        return (
          <div
            key={`${turn.run_id}:ai:${segIdx}`}
            data-role="assistant"
            className={"m m-a" + (turnLive && isFinalAssistant ? " streaming" : "")}
          >
            <div className="msg-stack">
              {segIdx === firstAssistantIdx && (hasWork || turnLive) && (
                <button
                  type="button"
                  className={"turn-process" + (processOpenNow ? " open" : "") + (turnLive ? " live" : "")}
                  aria-expanded={processOpenNow}
                  onClick={() => (turnLive ? setLiveFolded((v) => !v) : setProcessOpen((v) => !v))}
                >
                  <span className={"turn-process-label" + (turnLive ? " shimmer" : "")}>{processLabel}</span>
                  <span className="turn-process-chev"><IconChevronDown /></span>
                </button>
              )}
              {grouped.map((g, gIdx) => {
                const isLast = turnLive && isFinalAssistant && gIdx === grouped.length - 1;
                if (g.type === "work") {
                  if (!processOpenNow) return null;
                  return (
                    <WorkGroup
                      key={gIdx}
                      items={g.items}
                      isLast={isLast}
                      live={turnLive && isFinalAssistant}
                      onOpenFile={onOpenFile}
                    />
                  );
                }
                if (g.part.kind === "text" && g.part.text) {
                  return (
                    <div className={"bub" + (isLast ? " streaming-bub" : "")} key={gIdx}>
                      <Suspense fallback={<span className="markdown-fallback">{g.part.text}</span>}>
                        <ChatMarkdown
                          text={g.part.text}
                          streaming={isLast}
                          onOpenFile={onOpenFile}
                        />
                      </Suspense>
                    </div>
                  );
                }
                return null;
              })}
              {isFinalAssistant && showErr && turn.error && (
                <div className="msg-error">{turn.error}</div>
              )}
              {isFinalAssistant && !turnLive && (
                <div className="msg-footer">
                  {copyText && <CopyIconButton className="msg-act" text={copyText} />}
                  <button type="button" className={"msg-act" + (rating === "up" ? " on" : "")} title={S.chat.like}
                          aria-pressed={rating === "up"}
                          onClick={() => rate(rating === "up" ? null : "up")}>
                    <IconThumbUp />
                  </button>
                  <button type="button" className={"msg-act" + (rating === "down" ? " on" : "")} title={S.chat.dislike}
                          aria-pressed={rating === "down"}
                          onClick={() => (rating === "down" ? rate(null) : setFeedbackOpen(true))}>
                    <IconThumbDown />
                  </button>
                  <button type="button" className="msg-act" title={S.chat.fork} onClick={() => void forkTurn()}>
                    <IconFork />
                  </button>
                  <button type="button" className="msg-act" title={S.chat.shareTurn} aria-label={S.chat.shareTurn}
                          onClick={shareTurn}>
                    <IconShare />
                  </button>
                  {durationMs > 0 && <span title={S.chat.durationTip}>{fmtDurationMs(durationMs)}</span>}
                  {turn.ended_ms != null && (
                    <span title={S.chat.msgTimeTip}>{S.chat.msgStamp(turn.ended_ms)}</span>
                  )}
                  {feedbackOpen && (
                    <FeedbackDialog
                      initial={turn.feedback?.comment || ""}
                      initialTags={turn.feedback?.rating === "down" ? (turn.feedback.tags || []) : []}
                      onClose={() => setFeedbackOpen(false)}
                      onSubmit={(comment, tags) => { setFeedbackOpen(false); rate("down", comment.trim(), tags); }}
                    />
                  )}
                </div>
              )}
            </div>
          </div>
        );
      })}

      {segments.length === 0 && (showErr || turnLive) && (
        <div data-role="assistant" className={"m m-a" + (turnLive ? " streaming" : "")}>
          <div className="msg-stack">
            {turnLive && (
              <div className="sa-turn-live-hint">
                <IconSpinner />
                <span>{S.chat.taskStatus(turn.status)}</span>
              </div>
            )}
            {showErr && turn.error && <div className="msg-error">{turn.error}</div>}
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * Interactive multi-turn subagent conversation pane used in both:
 * - the right sidebar tab (`mode="sidebar"`, DSH `sidebar-chat`), and
 * - the main conversation area (`mode="main"`, matching the main Chat experience).
 * Reuses main chat `WorkGroup`, `.m.m-u`/`.m.m-a`/`.bub`, and `ChatMarkdown` styling,
 * while visually separating parent-delegated tasks from direct user follow-ups.
 */
export function SubagentThreadPane({
  sessionId,
  agentId,
  targetRunId,
  visible,
  mode = "sidebar",
  onLabel,
  onOpenSubagent,
  onOpenInSidebar,
  onOpenFile,
}: {
  sessionId: string;
  agentId: string;
  targetRunId?: string | null;
  visible: boolean;
  mode?: "sidebar" | "main";
  onLabel?: (label: string) => void;
  onOpenSubagent?: (agentId: string, label?: string) => void;
  onOpenInSidebar?: (agentId: string, label?: string) => void;
  onOpenFile?: (path: string, line?: number, endLine?: number) => void;
}) {
  const S = useStrings();
  const [optimisticLive, setOptimisticLive] = useState(false);
  const { thread, loading, refresh } = useSubagentThread(sessionId, agentId, {
    enabled: visible,
    liveHint: optimisticLive,
  });
  const { threads: siblings, refresh: refreshSiblings } = useSubagentThreads(sessionId, {
    enabled: visible,
    liveHint: optimisticLive || Boolean(thread?.live),
  });

  const [switcherOpen, setSwitcherOpen] = useState(false);
  const switcherRef = useRef<HTMLDivElement>(null);
  const currentDraftKey = draftKeyOf(sessionId, agentId);
  const [draft, setDraftState] = useState(() => draftStore.get(currentDraftKey) ?? "");
  const [sending, setSending] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [showJump, setShowJump] = useState(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const taRef = useRef<HTMLTextAreaElement | null>(null);
  const stickRef = useRef(true);
  const turnRefs = useRef<Map<string, HTMLElement>>(new Map());
  const scrolledRunRef = useRef<string | null>(null);
  const onLabelRef = useRef(onLabel);
  onLabelRef.current = onLabel;

  const setDraft = useCallback((next: string) => {
    if (next) draftStore.set(currentDraftKey, next);
    else draftStore.delete(currentDraftKey);
    setDraftState(next);
  }, [currentDraftKey]);

  useEffect(() => {
    scrolledRunRef.current = null;
    setSwitcherOpen(false);
    setOptimisticLive(false);
    stickRef.current = true;
    setShowJump(false);
    setDraftState(draftStore.get(currentDraftKey) ?? "");
  }, [currentDraftKey]);

  useLayoutEffect(() => {
    const ta = taRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, mode === "main" ? 220 : 140)}px`;
  }, [draft, mode]);

  useEffect(() => {
    if (!optimisticLive) return;
    if (thread?.live) {
      setOptimisticLive(false);
      return;
    }
    const timer = window.setTimeout(() => setOptimisticLive(false), 15000);
    return () => window.clearTimeout(timer);
  }, [optimisticLive, thread?.live]);

  useEffect(() => {
    if (thread?.label) onLabelRef.current?.(thread.label);
  }, [thread?.label]);

  useEffect(() => {
    if (!switcherOpen) return;
    const onDown = (e: MouseEvent) => {
      if (switcherRef.current && !switcherRef.current.contains(e.target as Node)) {
        setSwitcherOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSwitcherOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [switcherOpen]);

  const registerTurnRef = useCallback((runId: string, el: HTMLElement | null) => {
    if (el) turnRefs.current.set(runId, el);
    else turnRefs.current.delete(runId);
  }, []);

  const scrollToBottom = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    stickRef.current = true;
    setShowJump(false);
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, []);

  const handleScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
    const atBottom = dist <= FOLLOW_BOTTOM_GAP_PX;
    stickRef.current = atBottom;
    setShowJump(!atBottom && el.scrollHeight > el.clientHeight + 40);
  }, []);

  const threadSig = useMemo(() => {
    if (!thread) return "";
    const last = thread.turns[thread.turns.length - 1];
    return `${thread.agent_id}:${thread.turns.length}:${last?.run_id || ""}:${last?.items.length || 0}:${last?.response?.length || 0}:${last?.status || ""}`;
  }, [thread]);

  useLayoutEffect(() => {
    if (!visible || !thread || targetRunId) return;
    const el = scrollRef.current;
    if (!el || !stickRef.current) return;
    el.scrollTop = el.scrollHeight;
    setShowJump(false);
  }, [visible, threadSig, targetRunId, thread]);

  useEffect(() => {
    if (!visible || !targetRunId || !thread) return;
    if (scrolledRunRef.current === `${thread.agent_id}:${targetRunId}`) return;
    const el = turnRefs.current.get(targetRunId);
    if (!el) return;
    scrolledRunRef.current = `${thread.agent_id}:${targetRunId}`;
    stickRef.current = false;
    requestAnimationFrame(() => el.scrollIntoView({ behavior: "auto", block: "start" }));
  }, [visible, targetRunId, thread]);

  const summary = findThread(siblings, agentId) ?? null;
  const title = thread?.label || summary?.label || agentId;
  const status = thread?.status || summary?.status || "";
  const isLive = Boolean(thread?.live || summary?.live || optimisticLive);
  const hasDraft = Boolean(draft.trim());
  // Match main ChatPage / DSH InputBar: single primary button shows Stop only while running and draft is empty.
  const showStop = isLive && !hasDraft;
  const sendLabel = isLive ? S.chat.sendSteer : S.chat.send;
  const subagentType = thread?.subagent_type || summary?.subagent_type || "";
  const modelLabel = taskModelLabel(
    thread?.model_id ?? summary?.model_id,
    thread?.model_tier ?? summary?.model_tier,
    thread?.profile ?? summary?.profile ?? undefined,
  );
  const switcherRows = flattenThreads(siblings);
  const hasSiblings = mode === "sidebar" && switcherRows.length > 1 && Boolean(onOpenSubagent);

  const handleSend = async () => {
    const text = draft.trim();
    if (!text || sending) return;
    setSending(true);
    const { ok, data } = await sendSubagentInput(sessionId, agentId, text);
    setSending(false);
    if (!ok) {
      const detail = (data as { detail?: string; error?: string } | null)?.detail
        || (data as { error?: string } | null)?.error
        || S.chat.subagentSendFailed;
      showToast(detail, 3500);
      return;
    }
    setDraft("");
    setOptimisticLive(true);
    void refresh(false);
    void refreshSiblings(false);
    requestAnimationFrame(scrollToBottom);
  };

  const handleStop = async () => {
    if (stopping) return;
    setStopping(true);
    const { ok } = await stopSubagent(sessionId, agentId);
    setStopping(false);
    if (!ok) showToast(S.chat.bgStopFailed, 2500);
    void refresh(false);
    void refreshSiblings(false);
  };

  const onComposerKeyDown = (e: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Escape" && isLive && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void handleStop();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      if (showStop) {
        void handleStop();
        return;
      }
      void handleSend();
    }
  };

  return (
    <div className={"sa-th-pane" + (mode === "main" ? " is-main" : " is-sidebar")}>
      <div className={"sa-th-bar" + (mode === "main" ? " is-main" : "")}>
        <div className="sa-th-head-left">
          {status && (
            <span className={"task-status " + statusTone(status)}>
              {S.chat.taskStatus(status)}
            </span>
          )}
          {mode === "sidebar" && (
            hasSiblings ? (
              <div className="sa-th-switch-wrap" ref={switcherRef}>
                <button
                  type="button"
                  className={"sa-th-switch-btn" + (switcherOpen ? " open" : "")}
                  aria-expanded={switcherOpen}
                  title={S.chat.subagentThreadSwitch}
                  onClick={() => setSwitcherOpen((v) => !v)}
                >
                  <span className="sa-th-head-title">{title}</span>
                  <IconChevronDown />
                </button>
                {switcherOpen && (
                  <div className="sa-th-switch-menu" role="menu">
                    {switcherRows.map(({ thread: sib, depth }) => {
                      const current = sib.agent_id === agentId;
                      const tone = statusTone(sib.status);
                      return (
                        <button
                          key={sib.agent_id}
                          type="button"
                          role="menuitemradio"
                          aria-checked={current}
                          className={"sa-th-switch-item" + (current ? " active" : "")}
                          style={{ paddingLeft: 8 + depth * 12 }}
                          onClick={() => {
                            setSwitcherOpen(false);
                            if (!current) onOpenSubagent?.(sib.agent_id, sib.label || sib.agent_id);
                          }}
                        >
                          <span className={"sa-th-dot " + tone}>{sib.live && <IconSpinner />}</span>
                          <span className="sa-th-switch-label">{sib.label || sib.agent_id}</span>
                          {sib.run_count > 1 && (
                            <span className="sa-th-turns-badge">{sib.run_count}</span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            ) : (
              <span className="sa-th-head-title" title={title}>{title}</span>
            )
          )}
          {subagentType && <span className="task-agent">{subagentType}</span>}
          {modelLabel && <span className="task-model">{modelLabel}</span>}
        </div>
        <div className="sa-th-head-acts">
          {mode === "main" && onOpenInSidebar && (
            <button
              type="button"
              className="ib"
              title={S.chat.subagentThreadOpen}
              aria-label={S.chat.subagentThreadOpen}
              onClick={() => onOpenInSidebar(agentId, title)}
            >
              <IconSidebarRight />
            </button>
          )}
          {thread && thread.turns.length > 0 && (
            <button
              type="button"
              className="ib"
              title={S.chat.subagentThreadLatest}
              aria-label={S.chat.subagentThreadLatest}
              onClick={scrollToBottom}
            >
              <IconArrowDown />
            </button>
          )}
          <button
            type="button"
            className="ib"
            title={S.common.refresh}
            aria-label={S.common.refresh}
            onClick={() => {
              void refresh(false);
              void refreshSiblings(false);
            }}
          >
            <IconRefresh />
          </button>
        </div>
      </div>

      <div
        className={"chat sa-th-chat" + (mode === "sidebar" ? " is-sidebar" : "")}
        ref={scrollRef}
        onScroll={handleScroll}
      >
        <div className="msgs sa-th-msgs">
          {loading && !thread && (
            <div className="sa-trace-empty"><IconSpinner /><span>{S.common.loading}</span></div>
          )}
          {!loading && !thread && (
            <div className="sa-trace-empty">{S.chat.subagentThreadEmpty}</div>
          )}
          {thread && thread.turns.length === 0 && (
            <div className="sa-trace-empty">{S.chat.taskTraceEmpty}</div>
          )}
          {thread && thread.turns.map((turn, idx) => (
            <TurnMessages
              key={turn.run_id}
              turn={turn}
              index={idx}
              highlighted={Boolean(targetRunId && turn.run_id === targetRunId)}
              sessionId={sessionId}
              agentId={agentId}
              thread={thread}
              onOpenFile={onOpenFile}
              onRated={() => { void refresh(false); }}
              registerRef={registerTurnRef}
            />
          ))}
        </div>
        {showJump && (
          <button
            type="button"
            className="scroll-bottom-btn visible sa-th-jump has-hint hint-end"
            data-hint={S.chat.jumpLatest}
            aria-label={S.chat.jumpLatest}
            onClick={scrollToBottom}
          >
            <IconChevronDown />
          </button>
        )}
      </div>

      <div className={"input-area sa-input-area" + (mode === "sidebar" ? " is-sidebar" : "")}>
        <div className="input-box sa-input-box">
          <textarea
            ref={taRef}
            className="input-ta"
            rows={1}
            value={draft}
            disabled={sending}
            placeholder={isLive ? S.chat.subagentSteerPlaceholder : S.chat.subagentAskPlaceholder}
            aria-label={isLive ? S.chat.subagentSteerPlaceholder : S.chat.subagentAskPlaceholder}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={onComposerKeyDown}
          />
          <div className="input-foot">
            <div className="input-foot-l">
              {subagentType && <span className="foot-btn sa-foot-tag">{subagentType}</span>}
            </div>
            <div className="input-foot-r">
              {modelLabel && <span className="foot-btn model-sel sa-foot-tag">{modelLabel}</span>}
              <button
                type="button"
                className={"act-btn has-hint hint-end " + (showStop ? "stop" : "send")}
                disabled={showStop ? stopping : (sending || !hasDraft)}
                data-hint={showStop ? S.chat.subagentStop : sendLabel}
                aria-label={showStop ? S.chat.subagentStop : sendLabel}
                onClick={() => {
                  if (showStop) void handleStop();
                  else void handleSend();
                }}
              >
                {showStop ? <IconStop /> : sending ? <IconSpinner /> : <IconSend />}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
