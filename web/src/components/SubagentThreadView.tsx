import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import {
  fetchSubagentThread,
  fetchSubagentThreads,
  sendSubagentInput,
  stopSubagent,
  type SubagentThread,
  type SubagentThreadSummary,
  type SubagentThreadTurn,
  type SubagentTraceItem,
} from "../api";
import { useStrings } from "../i18n";
import {
  IconAlert,
  IconArrowDown,
  IconChevronDown,
  IconChevronRight,
  IconCopy,
  IconFoldVertical,
  IconRefresh,
  IconSend,
  IconSidebarRight,
  IconSpinner,
  IconStop,
  IconTick,
  IconUnfoldVertical,
} from "../icons";
import { fmtDurationMs, fmtN } from "../lib/format";
import { formatSubagentToolSummary, parseToolArgs } from "../lib/toolDisplay";
import { taskModelLabel } from "../lib/workActivity";
import { showToast } from "../store";
import { CopyResultButton, SubagentToolDetailView } from "./ToolResultCardView";

const ChatMarkdown = lazy(() => import("./ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));

const POLL_MS = 2000;
const AUTO_EXPAND_TOOL_LIMIT = 4;

type ToolItem = Extract<SubagentTraceItem, { kind: "tool" }>;

function statusTone(status: string): string {
  if (status === "running" || status === "queued" || status === "starting" || status === "stopping") return "run";
  if (status === "completed") return "ok";
  if (status === "error") return "err";
  return "warn";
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
    ) return false;
  }
  return true;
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

  const anyLive = liveHint || threads.some((t) => t.live);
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

  const current = threads.find((t) => t.agent_id === agentId);
  const title = label || current?.label || agentId;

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
        {threads.length > 1 && <span className="tb-title-chev" aria-hidden="true"><IconChevronDown /></span>}
      </button>
      {open && threads.length > 0 && (
        <div className="sa-th-switch-menu tb-crumb-sa-menu" role="menu">
          {threads.map((sib) => {
            const active = sib.agent_id === agentId;
            const sibLabel = sib.label || sib.agent_id;
            const tone = statusTone(sib.status);
            return (
              <div key={sib.agent_id} className="sa-th-switch-row">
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

function SubagentToolCard({
  item,
  open,
  onToggle,
}: {
  item: ToolItem;
  open: boolean;
  onToggle: () => void;
}) {
  const summary = formatSubagentToolSummary(item.name, parseToolArgs(item.args), "");
  const isErr = item.status === "error" || item.is_error;
  const isRunning = item.status === "running";
  return (
    <div className={"sa-trace-tool sa-th-tool" + (isErr ? " is-error" : "")}>
      <button type="button" className="sa-trace-tool-head" aria-expanded={open} onClick={onToggle}>
        <span className="sa-trace-chev">{open ? <IconChevronDown /> : <IconChevronRight />}</span>
        <span className={"task-step-icon " + (isRunning ? "running" : isErr ? "error" : "completed")}>
          {isRunning ? <IconSpinner /> : isErr ? <IconAlert /> : <IconTick />}
        </span>
        <span className="task-step-name">{item.name}</span>
        {summary && <span className="sa-trace-tool-sum">{summary}</span>}
        {item.elapsed_ms != null && item.elapsed_ms > 0 && (
          <span className="task-num">{fmtDurationMs(item.elapsed_ms)}</span>
        )}
      </button>
      {open && (
        <div className="sa-trace-tool-body">
          <SubagentToolDetailView
            name={item.name}
            argsStr={item.args}
            result={item.result}
            diff={item.diff}
            isError={Boolean(isErr)}
            running={isRunning}
            exitCode={item.exit_code}
            headerSummary={summary}
          />
        </div>
      )}
    </div>
  );
}

function shouldShowSeparateResponse(turn: SubagentThreadTurn): boolean {
  const resp = (turn.response || "").trim();
  if (!resp) return false;
  for (let i = turn.items.length - 1; i >= 0; i -= 1) {
    const it = turn.items[i];
    if (it.kind === "assistant") {
      return it.text.trim() !== resp;
    }
    if (it.kind === "tool" || it.kind === "input") break;
  }
  return true;
}

function TurnBlock({
  turn,
  index,
  highlighted,
  expandedTools,
  defaultToolOpen,
  onToggleTool,
  registerRef,
}: {
  turn: SubagentThreadTurn;
  index: number;
  highlighted: boolean;
  expandedTools: Record<string, boolean>;
  defaultToolOpen: boolean;
  onToggleTool: (key: string, next: boolean) => void;
  registerRef: (runId: string, el: HTMLElement | null) => void;
}) {
  const S = useStrings();
  const promptText = (turn.task_input || turn.task || "").trim();
  const durationMs = turn.started_ms && turn.ended_ms ? turn.ended_ms - turn.started_ms : null;
  const showResp = shouldShowSeparateResponse(turn);
  const showErr = turn.status === "error" && Boolean(turn.error);
  const tone = statusTone(turn.status);

  return (
    <section
      className={"sa-th-turn" + (highlighted ? " is-target" : "")}
      ref={(el) => registerRef(turn.run_id, el)}
      data-run-id={turn.run_id}
    >
      <div className="sa-th-turn-head">
        <span className="sa-th-turn-pill">{S.chat.subagentThreadTurn(index + 1)}</span>
        <span className={"task-status " + tone}>{S.chat.taskStatus(turn.status)}</span>
        {turn.continued_from && <span className="sa-th-cont-pill">{S.chat.subagentThreadContinued}</span>}
        <span className="sa-th-turn-id mono">{turn.run_id}</span>
        <span className="sa-th-turn-meta">
          {durationMs != null && durationMs > 0 && <span>{fmtDurationMs(durationMs)}</span>}
          {turn.tool_count > 0 && <span>{S.chat.taskMeta(turn.tool_count)}</span>}
          {turn.total_tokens != null && turn.total_tokens > 0 && <span>{fmtN(turn.total_tokens)} tok</span>}
        </span>
      </div>

      {promptText && (
        <div className="sa-th-user-msg">
          <div className="sa-th-msg-label">{S.chat.subagentInput}</div>
          <div className="sa-th-user-bubble">{promptText}</div>
        </div>
      )}

      {turn.items.length > 0 && (
        <div className="sa-th-items">
          {turn.items.map((item, idx) => {
            if (item.kind === "input") {
              return (
                <div key={idx} className="sa-th-user-msg is-followup">
                  <div className="sa-th-msg-label">{S.chat.subagentFollowupInput}</div>
                  <div className="sa-th-user-bubble">{item.text}</div>
                </div>
              );
            }
            if (item.kind === "thinking") {
              return (
                <details key={idx} className="sa-trace-thought sa-th-thought">
                  <summary>{S.chat.thinking}</summary>
                  <pre className="sa-trace-pre">{item.text}</pre>
                </details>
              );
            }
            if (item.kind === "assistant") {
              return (
                <div key={idx} className="sa-th-assistant-msg">
                  <Suspense fallback={<pre className="sa-trace-pre">{item.text}</pre>}>
                    <ChatMarkdown text={item.text} streaming={false} />
                  </Suspense>
                </div>
              );
            }
            const tKey = `${turn.run_id}:${idx}`;
            const isOpen = tKey in expandedTools ? expandedTools[tKey] : defaultToolOpen;
            return (
              <SubagentToolCard
                key={tKey}
                item={item}
                open={isOpen}
                onToggle={() => onToggleTool(tKey, !isOpen)}
              />
            );
          })}
        </div>
      )}

      {showErr && turn.error && (
        <div className="task-error-box sa-th-err">
          <div className="task-sec-bar">
            <span className="task-error-label">{S.chat.toolFailed}</span>
            <CopyResultButton text={turn.error} />
          </div>
          <div className="task-error">{turn.error}</div>
        </div>
      )}

      {showResp && !showErr && (
        <div className="sa-th-report">
          <div className="sa-th-report-head">
            <span>{S.chat.taskReport}</span>
            <CopyResultButton text={turn.response} />
          </div>
          <div className="sa-th-report-body">
            <Suspense fallback={<pre className="markdown-fallback">{turn.response}</pre>}>
              <ChatMarkdown text={turn.response} streaming={false} />
            </Suspense>
          </div>
        </div>
      )}
    </section>
  );
}

/**
 * Interactive multi-turn subagent conversation pane used in both:
 * - the right sidebar tab (`mode="sidebar"`, DSH `sidebar-chat`), and
 * - the main conversation area (`mode="main"`, with top-left lineage breadcrumb).
 * Supports direct user follow-up prompts and live run cancellation.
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
}: {
  sessionId: string;
  agentId: string;
  targetRunId?: string | null;
  visible: boolean;
  mode?: "sidebar" | "main";
  onLabel?: (label: string) => void;
  onOpenSubagent?: (agentId: string, label?: string) => void;
  onOpenInSidebar?: (agentId: string, label?: string) => void;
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
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [stopping, setStopping] = useState(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const turnRefs = useRef<Map<string, HTMLElement>>(new Map());
  const scrolledRunRef = useRef<string | null>(null);
  const onLabelRef = useRef(onLabel);
  onLabelRef.current = onLabel;

  useEffect(() => {
    setExpandedTools({});
    scrolledRunRef.current = null;
    setSwitcherOpen(false);
    setOptimisticLive(false);
    setDraft("");
  }, [agentId]);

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

  const allToolKeys = useMemo(() => {
    const keys: string[] = [];
    for (const turn of thread?.turns ?? []) {
      turn.items.forEach((it, idx) => {
        if (it.kind === "tool") keys.push(`${turn.run_id}:${idx}`);
      });
    }
    return keys;
  }, [thread]);

  const defaultToolOpen = useCallback((turn: SubagentThreadTurn) => {
    const count = turn.items.filter((it) => it.kind === "tool").length;
    return count > 0 && count <= AUTO_EXPAND_TOOL_LIMIT;
  }, []);

  const allExpanded = useMemo(() => {
    if (!allToolKeys.length) return false;
    return allToolKeys.every((key) => {
      if (key in expandedTools) return expandedTools[key];
      const runId = key.split(":", 1)[0];
      const turn = thread?.turns.find((t) => t.run_id === runId);
      return turn ? defaultToolOpen(turn) : false;
    });
  }, [allToolKeys, expandedTools, thread, defaultToolOpen]);

  const toggleAllTools = () => {
    const nextVal = !allExpanded;
    const next: Record<string, boolean> = {};
    for (const k of allToolKeys) next[k] = nextVal;
    setExpandedTools(next);
  };

  const registerTurnRef = useCallback((runId: string, el: HTMLElement | null) => {
    if (el) turnRefs.current.set(runId, el);
    else turnRefs.current.delete(runId);
  }, []);

  const scrollToRun = useCallback((runId: string) => {
    const el = turnRefs.current.get(runId);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  const scrollToBottom = useCallback(() => {
    const el = scrollRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, []);

  useEffect(() => {
    if (!visible || !targetRunId || !thread) return;
    if (scrolledRunRef.current === `${thread.agent_id}:${targetRunId}`) return;
    const el = turnRefs.current.get(targetRunId);
    if (!el) return;
    scrolledRunRef.current = `${thread.agent_id}:${targetRunId}`;
    requestAnimationFrame(() => el.scrollIntoView({ behavior: "auto", block: "start" }));
  }, [visible, targetRunId, thread]);

  const copyId = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      showToast(S.common.copied, 1400);
    } catch {
      showToast(text, 2200);
    }
  };

  const summary = siblings.find((t) => t.agent_id === agentId) ?? null;
  const title = thread?.label || summary?.label || agentId;
  const status = thread?.status || summary?.status || "";
  const isLive = Boolean(thread?.live || summary?.live || optimisticLive);
  const subagentType = thread?.subagent_type || summary?.subagent_type || "";
  const modelLabel = taskModelLabel(
    thread?.model_id ?? summary?.model_id,
    thread?.model_tier ?? summary?.model_tier,
    thread?.profile ?? summary?.profile ?? undefined,
  );
  const durationMs = thread?.started_ms && thread?.ended_ms ? thread.ended_ms - thread.started_ms : null;
  const hasSiblings = mode === "sidebar" && siblings.length > 1 && Boolean(onOpenSubagent);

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
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void handleSend();
    }
  };

  return (
    <div className={"sa-th-pane" + (mode === "main" ? " is-main" : "")}>
      <div className="sa-th-head">
        <div className="sa-th-head-left">
          {status && (
            <span className={"task-status " + statusTone(status)}>
              {S.chat.taskStatus(status)}
            </span>
          )}
          {hasSiblings ? (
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
                  {siblings.map((sib) => {
                    const current = sib.agent_id === agentId;
                    const tone = statusTone(sib.status);
                    return (
                      <button
                        key={sib.agent_id}
                        type="button"
                        role="menuitemradio"
                        aria-checked={current}
                        className={"sa-th-switch-item" + (current ? " active" : "")}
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
          {allToolKeys.length > 0 && (
            <button
              type="button"
              className="ib"
              title={allExpanded ? S.chat.taskCollapseAll : S.chat.taskExpandAll}
              aria-label={allExpanded ? S.chat.taskCollapseAll : S.chat.taskExpandAll}
              onClick={toggleAllTools}
            >
              {allExpanded ? <IconFoldVertical /> : <IconUnfoldVertical />}
            </button>
          )}
          {thread && thread.turns.length > 0 && (
            <button
              type="button"
              className="ib"
              title={S.chat.subagentThreadLatest}
              aria-label={S.chat.subagentThreadLatest}
              onClick={() => {
                const last = thread.turns[thread.turns.length - 1];
                if (last) scrollToRun(last.run_id);
              }}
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

      {thread && (
        <div className="sa-th-subhead">
          <div className="sa-th-ids">
            <button
              type="button"
              className="task-tag mono sa-th-copy-tag"
              title={S.common.copy}
              onClick={() => void copyId(thread.agent_id)}
            >
              <span>{thread.agent_id}</span>
              <IconCopy />
            </button>
            <span className="task-num">{S.chat.subagentThreadTurns(thread.run_count)}</span>
            {thread.tool_count > 0 && <span className="task-num">{S.chat.taskMeta(thread.tool_count)}</span>}
            {thread.total_tokens != null && thread.total_tokens > 0 && <span className="task-num">{fmtN(thread.total_tokens)} tok</span>}
            {durationMs != null && durationMs > 0 && <span className="task-num">{fmtDurationMs(durationMs)}</span>}
          </div>
          {thread.turns.length > 1 && (
            <div className="sa-th-turn-nav">
              {thread.turns.map((turn, idx) => (
                <button
                  key={turn.run_id}
                  type="button"
                  className={
                    "sa-th-nav-pill"
                    + (targetRunId === turn.run_id ? " active" : "")
                    + (turn.status === "error" ? " err" : "")
                  }
                  onClick={() => scrollToRun(turn.run_id)}
                >
                  #{idx + 1}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      <div className="sa-th-body" ref={scrollRef}>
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
          <TurnBlock
            key={turn.run_id}
            turn={turn}
            index={idx}
            highlighted={Boolean(targetRunId && turn.run_id === targetRunId)}
            expandedTools={expandedTools}
            defaultToolOpen={defaultToolOpen(turn)}
            onToggleTool={(k, next) => setExpandedTools((prev) => ({ ...prev, [k]: next }))}
            registerRef={registerTurnRef}
          />
        ))}
      </div>

      <div className="sa-th-composer">
        <div className="sa-th-composer-box">
          <textarea
            className="sa-th-composer-input"
            rows={1}
            value={draft}
            disabled={sending}
            placeholder={isLive ? S.chat.subagentSteerPlaceholder : S.chat.subagentAskPlaceholder}
            aria-label={isLive ? S.chat.subagentSteerPlaceholder : S.chat.subagentAskPlaceholder}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={onComposerKeyDown}
          />
          <div className="sa-th-composer-acts">
            {isLive && (
              <button
                type="button"
                className="sa-th-stop-btn"
                disabled={stopping}
                title={S.chat.subagentStop}
                aria-label={S.chat.subagentStop}
                onClick={() => void handleStop()}
              >
                <IconStop />
              </button>
            )}
            <button
              type="button"
              className="sa-th-send-btn"
              disabled={sending || !draft.trim()}
              title={S.chat.send}
              aria-label={S.chat.send}
              onClick={() => void handleSend()}
            >
              {sending ? <IconSpinner /> : <IconSend />}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
