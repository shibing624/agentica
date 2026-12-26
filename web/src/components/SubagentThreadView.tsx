import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  fetchSubagentThread,
  fetchSubagentThreads,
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
  IconClose,
  IconCopy,
  IconExpand,
  IconFoldVertical,
  IconPanelBottom,
  IconRefresh,
  IconSpinner,
  IconSubagent,
  IconTick,
  IconUnfoldVertical,
} from "../icons";
import { fmtDurationMs, fmtN } from "../lib/format";
import { formatSubagentToolSummary, parseToolArgs } from "../lib/toolDisplay";
import { taskModelLabel } from "../lib/workActivity";
import { closeSubagentView, openSubagentView, showToast } from "../store";
import { CopyResultButton, SubagentToolDetailView } from "./ToolResultCardView";

const ChatMarkdown = lazy(() => import("./ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));

const POLL_MS = 2000;
const DRAWER_HEIGHT_KEY = "ag_sa_drawer_h";
const DRAWER_MIN_H = 180;
const DRAWER_MAX_H = 620;
const DRAWER_DEFAULT_H = 300;
const AUTO_EXPAND_TOOL_LIMIT = 4;

type ToolItem = Extract<SubagentTraceItem, { kind: "tool" }>;

function statusTone(status: string): string {
  if (status === "running" || status === "queued" || status === "starting" || status === "stopping") return "run";
  if (status === "completed") return "ok";
  if (status === "error") return "err";
  return "warn";
}

function readDrawerHeight(): number {
  const raw = Number(localStorage.getItem(DRAWER_HEIGHT_KEY));
  if (Number.isFinite(raw) && raw >= DRAWER_MIN_H && raw <= DRAWER_MAX_H) return raw;
  return DRAWER_DEFAULT_H;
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
    if (!sessionId || !agentId || !enabled) {
      setThread(null);
      setLoading(false);
      return;
    }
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

export function SubagentThreadPanel({
  sessionId,
  mode,
  selectedAgentId,
  targetRunId,
  threads,
  threadsLoading,
  onRefreshThreads,
  onSelectAgent,
  onClose,
}: {
  sessionId: string;
  mode: "tab" | "drawer";
  selectedAgentId: string | null;
  targetRunId?: string | null;
  threads: SubagentThreadSummary[];
  threadsLoading: boolean;
  onRefreshThreads: () => void;
  onSelectAgent: (agentId: string) => void;
  onClose: () => void;
}) {
  const S = useStrings();
  const activeAgentId = useMemo(() => {
    if (selectedAgentId && threads.some((t) => t.agent_id === selectedAgentId)) return selectedAgentId;
    if (selectedAgentId && threads.length === 0) return selectedAgentId;
    return threads[0]?.agent_id ?? null;
  }, [selectedAgentId, threads]);

  const activeSummary = threads.find((t) => t.agent_id === activeAgentId) ?? null;
  const { thread, loading, refresh } = useSubagentThread(sessionId, activeAgentId, {
    enabled: Boolean(activeAgentId),
    liveHint: Boolean(activeSummary?.live),
  });

  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const turnRefs = useRef<Map<string, HTMLElement>>(new Map());
  const scrolledRunRef = useRef<string | null>(null);

  useEffect(() => {
    setExpandedTools({});
    scrolledRunRef.current = null;
  }, [activeAgentId]);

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

  useEffect(() => {
    if (!targetRunId || !thread) return;
    if (scrolledRunRef.current === `${thread.agent_id}:${targetRunId}`) return;
    const el = turnRefs.current.get(targetRunId);
    if (!el) return;
    scrolledRunRef.current = `${thread.agent_id}:${targetRunId}`;
    requestAnimationFrame(() => el.scrollIntoView({ behavior: "auto", block: "start" }));
  }, [targetRunId, thread]);

  const copyId = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      showToast(S.common.copied, 1400);
    } catch {
      showToast(text, 2200);
    }
  };

  const modelLabel = taskModelLabel(
    thread?.model_id ?? activeSummary?.model_id,
    thread?.model_tier ?? activeSummary?.model_tier,
    thread?.profile ?? activeSummary?.profile ?? undefined,
  );
  const status = thread?.status ?? activeSummary?.status ?? "";
  const durationMs = thread?.started_ms && thread?.ended_ms ? thread.ended_ms - thread.started_ms : null;

  const renderThreadList = () => (
    <div className={"sa-th-list" + (mode === "drawer" ? " is-compact" : "")} role="listbox" aria-label={S.chat.subagentsTab}>
      {threadsLoading && threads.length === 0 && (
        <div className="sa-th-list-empty"><IconSpinner /><span>{S.common.loading}</span></div>
      )}
      {!threadsLoading && threads.length === 0 && (
        <div className="sa-th-list-empty">{S.chat.subagentThreadEmpty}</div>
      )}
      {threads.map((t) => {
        const selected = t.agent_id === activeAgentId;
        const tone = statusTone(t.status);
        const mLabel = taskModelLabel(t.model_id, t.model_tier, t.profile ?? undefined);
        return (
          <button
            key={t.agent_id}
            type="button"
            role="option"
            aria-selected={selected}
            className={"sa-th-item" + (selected ? " active" : "") + (t.live ? " live" : "")}
            onClick={() => onSelectAgent(t.agent_id)}
          >
            <div className="sa-th-item-top">
              <span className={"sa-th-dot " + tone}>{t.live && <IconSpinner />}</span>
              <span className="sa-th-item-title" title={t.label}>{t.label || t.agent_id}</span>
              <span className="sa-th-turns-badge">{S.chat.subagentThreadTurns(t.run_count)}</span>
            </div>
            {mode === "tab" && (
              <>
                <div className="sa-th-item-meta">
                  {t.subagent_type && <span className="task-agent">{t.subagent_type}</span>}
                  {mLabel && <span className="sa-th-model" title={mLabel}>{mLabel}</span>}
                  {t.tool_count > 0 && <span className="task-num">{S.chat.taskMeta(t.tool_count)}</span>}
                  {t.total_tokens != null && t.total_tokens > 0 && <span className="task-num">{fmtN(t.total_tokens)} tok</span>}
                </div>
                {t.latest_message && (
                  <div className="sa-th-item-preview">{t.latest_message}</div>
                )}
              </>
            )}
          </button>
        );
      })}
    </div>
  );

  return (
    <div className={"sa-th-shell mode-" + mode}>
      {mode === "tab" && (
        <aside className="sa-th-sidebar">
          <div className="sa-th-side-head">
            <span className="sa-th-side-title">
              <IconSubagent />
              <span>{S.chat.subagentsTab}</span>
              {threads.length > 0 && <span className="sa-th-count">{threads.length}</span>}
            </span>
            <button
              type="button"
              className="ib"
              title={S.common.refresh}
              aria-label={S.common.refresh}
              onClick={onRefreshThreads}
            >
              <IconRefresh />
            </button>
          </div>
          {renderThreadList()}
        </aside>
      )}

      <div className="sa-th-main">
        <div className="sa-th-head">
          <div className="sa-th-head-left">
            {mode === "drawer" && (
              <span className="sa-th-drawer-badge">
                <IconSubagent />
                <span>{S.chat.subagentsTab}</span>
              </span>
            )}
            {status && <span className={"task-status " + statusTone(status)}>{S.chat.taskStatus(status)}</span>}
            {(thread?.subagent_type || activeSummary?.subagent_type) && (
              <span className="task-agent">{thread?.subagent_type || activeSummary?.subagent_type}</span>
            )}
            {modelLabel && <span className="task-model">{modelLabel}</span>}
            <span className="sa-th-head-title" title={thread?.label || activeSummary?.label || ""}>
              {thread?.label || activeSummary?.label || S.chat.subagentsTab}
            </span>
          </div>

          <div className="sa-th-head-acts">
            {activeAgentId && allToolKeys.length > 0 && (
              <button type="button" className="sa-trace-act-btn" onClick={toggleAllTools}>
                {allExpanded ? <IconFoldVertical /> : <IconUnfoldVertical />}
                <span>{allExpanded ? S.chat.taskCollapseAll : S.chat.taskExpandAll}</span>
              </button>
            )}
            {thread && thread.turns.length > 1 && (
              <button
                type="button"
                className="sa-trace-act-btn"
                title={S.chat.subagentThreadLatest}
                onClick={() => scrollToRun(thread.turns[thread.turns.length - 1].run_id)}
              >
                <IconArrowDown />
                {mode === "tab" && <span>{S.chat.subagentThreadLatest}</span>}
              </button>
            )}
            <button
              type="button"
              className="ib"
              title={S.common.refresh}
              aria-label={S.common.refresh}
              onClick={() => {
                onRefreshThreads();
                if (activeAgentId) void refresh(false);
              }}
            >
              <IconRefresh />
            </button>
            {mode === "drawer" ? (
              <button
                type="button"
                className="ib"
                title={S.chat.subagentThreadExpand}
                aria-label={S.chat.subagentThreadExpand}
                onClick={() => openSubagentView(sessionId, "tab", activeAgentId, targetRunId ?? null)}
              >
                <IconExpand />
              </button>
            ) : (
              <button
                type="button"
                className="ib"
                title={S.chat.subagentThreadDrawer}
                aria-label={S.chat.subagentThreadDrawer}
                onClick={() => openSubagentView(sessionId, "drawer", activeAgentId, targetRunId ?? null)}
              >
                <IconPanelBottom />
              </button>
            )}
            <button
              type="button"
              className="ib"
              title={mode === "drawer" ? S.chat.subagentDrawerDismiss : S.common.close}
              aria-label={mode === "drawer" ? S.chat.subagentDrawerDismiss : S.common.close}
              onClick={onClose}
            >
              <IconClose />
            </button>
          </div>
        </div>

        {mode === "drawer" && threads.length > 1 && renderThreadList()}

        {activeAgentId && (
          <div className="sa-th-subhead">
            <div className="sa-th-ids">
              <button type="button" className="task-tag mono sa-th-copy-tag" onClick={() => void copyId(activeAgentId)}>
                <span>{activeAgentId}</span>
                <IconCopy />
              </button>
              {thread && (
                <span className="task-num">
                  {S.chat.subagentThreadTurns(thread.run_count)}
                  {thread.tool_count > 0 ? ` · ${S.chat.taskMeta(thread.tool_count)}` : ""}
                  {thread.total_tokens != null && thread.total_tokens > 0 ? ` · ${fmtN(thread.total_tokens)} tok` : ""}
                  {durationMs != null && durationMs > 0 ? ` · ${fmtDurationMs(durationMs)}` : ""}
                </span>
              )}
            </div>
            {thread && thread.turns.length > 1 && (
              <div className="sa-th-turn-nav" role="navigation" aria-label={S.chat.subagentsTab}>
                {thread.turns.map((turn, idx) => (
                  <button
                    key={turn.run_id}
                    type="button"
                    className={"sa-th-nav-pill " + statusTone(turn.status) + (targetRunId === turn.run_id ? " active" : "")}
                    title={turn.task || turn.run_id}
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
          {!activeAgentId && (
            <div className="sa-trace-empty">
              {threadsLoading ? S.common.loading : (threads.length === 0 ? S.chat.subagentThreadEmpty : S.chat.subagentThreadSelect)}
            </div>
          )}
          {activeAgentId && loading && !thread && (
            <div className="sa-trace-empty"><IconSpinner /> <span>{S.common.loading}</span></div>
          )}
          {activeAgentId && !loading && !thread && (
            <div className="sa-trace-empty">{S.chat.taskTraceEmpty}</div>
          )}
          {thread && thread.turns.map((turn, idx) => (
            <TurnBlock
              key={turn.run_id}
              turn={turn}
              index={idx}
              highlighted={targetRunId === turn.run_id}
              expandedTools={expandedTools}
              defaultToolOpen={defaultToolOpen(turn)}
              onToggleTool={(key, next) => setExpandedTools((prev) => ({ ...prev, [key]: next }))}
              registerRef={registerTurnRef}
            />
          ))}
        </div>
      </div>
    </div>
  );
}

/**
 * Bottom-docked, drag-resizable Subagent drawer (DSH style).
 */
export function SubagentDrawer({
  sessionId,
  agentId,
  runId,
  threads,
  threadsLoading,
  onRefreshThreads,
}: {
  sessionId: string;
  agentId: string | null;
  runId?: string | null;
  threads: SubagentThreadSummary[];
  threadsLoading: boolean;
  onRefreshThreads: () => void;
}) {
  const [height, setHeight] = useState(readDrawerHeight);
  const [dragHeight, setDragHeight] = useState<number | null>(null);
  const resizeRef = useRef<{ y: number; h: number; final: number } | null>(null);

  const endResize = useCallback((commit: boolean) => {
    const active = resizeRef.current;
    if (!active) return;
    resizeRef.current = null;
    delete document.documentElement.dataset.resizing;
    setDragHeight(null);
    if (commit) {
      setHeight(active.final);
      localStorage.setItem(DRAWER_HEIGHT_KEY, String(active.final));
    }
  }, []);

  useEffect(() => () => { delete document.documentElement.dataset.resizing; }, []);

  const startResize = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!e.isPrimary || e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    document.documentElement.dataset.resizing = "y";
    resizeRef.current = { y: e.clientY, h: height, final: height };
    setDragHeight(height);
  };

  return (
    <div className="sa-drawer" style={{ height: dragHeight ?? height }}>
      <div
        className={"term-drawer-resize" + (dragHeight != null ? " dragging" : "")}
        onPointerDown={startResize}
        onPointerMove={(e) => {
          const active = resizeRef.current;
          if (!active) return;
          const next = Math.max(DRAWER_MIN_H, Math.min(DRAWER_MAX_H, Math.round(active.h + (active.y - e.clientY))));
          active.final = next;
          setDragHeight(next);
        }}
        onPointerUp={() => endResize(true)}
        onPointerCancel={() => endResize(false)}
      />
      <SubagentThreadPanel
        sessionId={sessionId}
        mode="drawer"
        selectedAgentId={agentId}
        targetRunId={runId}
        threads={threads}
        threadsLoading={threadsLoading}
        onRefreshThreads={onRefreshThreads}
        onSelectAgent={(aid) => openSubagentView(sessionId, "drawer", aid, null)}
        onClose={() => closeSubagentView(sessionId, { dismissAuto: true })}
      />
    </div>
  );
}
