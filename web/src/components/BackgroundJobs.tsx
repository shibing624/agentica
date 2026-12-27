import {
  useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState,
  type PointerEvent as ReactPointerEvent,
  type RefObject,
} from "react";
import { createPortal } from "react-dom";
import * as api from "../api";
import type { BackgroundJob, SubagentDetail, SupervisionTask } from "../api";
import { useStrings } from "../i18n";
import { IconChevronDown, IconChevronRight, IconClose, IconExternal, IconRefresh, IconSpinner, IconStop, IconTerminal, IconTime, IconSubagent } from "../icons";
import { CopyResultButton } from "./ToolResultCardView";
import { SupervisionCard } from "./SupervisionCard";
import { TaskCard } from "./TaskCard";
import { fmtDurationMs, fmtN } from "../lib/format";
import {
  type BackgroundPane, currentRequestStartMs, groupSubagents, groupSupervision, isLiveJob, isLiveSubagent, jobDuration, orderJobs, pickDefaultBackgroundPane, settledInRequest, stableSubagentLabel, subagentApproval, visibleJobBadgeCount,
} from "../lib/backgroundJobs";
import { normalizeMentionedPath } from "../lib/filePath";
import { taskModelLabel, updateSubagentRuns } from "../lib/workActivity";
import { bump, getState, openSubagentMain, requestOpenSubagentTab, sessionViews, setState, showToast, useAppState } from "../store";

const POLL_MS = 2000;
const OUTPUT_POLL_MS = 1500;
const STOP_ARM_MS = 3000;
const HOVER_OPEN_MS = 150;
const HOVER_CLOSE_MS = 140;

type MenuMode = "closed" | "hover" | "pinned";

// Keep event histories in memory only. The session view persists just the dismissed IDs.
const supervisionCache = new Map<string, SupervisionTask[]>();
const MAX_CACHED_SESSIONS = 20;

function useSessionFeed<T>(
  sessionId: string,
  fetchList: (id: string, signal: AbortSignal) => Promise<api.ApiResult<T>>,
  publish: (data: T) => void,
) {
  const [stale, setStale] = useState(false);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => {
    pending.current?.abort();
    pending.current = null;
  }, [sessionId]);
  const refresh = useCallback(async () => {
    if (pending.current || document.hidden) return;
    const controller = new AbortController();
    pending.current = controller;
    const { ok, data } = await fetchList(sessionId, controller.signal);
    if (controller.signal.aborted) return;
    pending.current = null;
    setStale(!ok || !data);
    if (ok && data) publish(data);
  }, [sessionId, fetchList, publish]);
  return { refresh, stale };
}

function publishSessionJobs(sessionId: string, list: BackgroundJob[]) {
  const st = getState();
  const prev = st.bgJobsBySession[sessionId];
  const sameLen = prev && prev.length === list.length;
  const unchanged = sameLen && prev.every((p, i) => (
    p.id === list[i].id
    && p.status === list[i].status
    && p.label === list[i].label
    && p.finished_at_ms === list[i].finished_at_ms
    && p.progress === list[i].progress
    && p.exit_code === list[i].exit_code
  ));
  const liveCount = list.filter(isLiveJob).length;
  const sess = st.sessions[sessionId];
  const countChanged = Boolean(sess && (sess.backgroundJobs || 0) !== liveCount);
  if (unchanged && !countChanged) return;
  st.bgJobsBySession = { ...st.bgJobsBySession, [sessionId]: list };
  if (sess) sess.backgroundJobs = liveCount;
  bump();
}

export function BackgroundJobItem({
  job,
  now,
  isOpen,
  cwd,
  armed,
  stopping,
  output,
  outputRef,
  rowRef,
  supervisionTask,
  onToggle,
  onPressStop,
  onOpenLog,
  onInspectSupervision,
  onOutputScroll,
}: {
  job: BackgroundJob;
  now: number;
  isOpen: boolean;
  cwd: string;
  armed: boolean;
  stopping: boolean;
  output: string;
  outputRef?: RefObject<HTMLPreElement | null>;
  rowRef?: RefObject<HTMLButtonElement | null>;
  supervisionTask?: SupervisionTask;
  onToggle: () => void;
  onPressStop: () => void;
  onOpenLog?: (path: string) => void;
  onInspectSupervision?: (taskId: string) => void;
  onOutputScroll?: (el: HTMLPreElement) => void;
}) {
  const S = useStrings();
  const liveRow = isLiveJob(job);
  const dur = jobDuration(job, now);
  const kindText = job.kind === "watch" ? S.chat.bgWatch : S.chat.bgCommand;
  const stopText = job.kind === "watch" ? S.chat.bgStopWatch : S.chat.bgStop;
  const statusDetail = job.exit_code != null && job.exit_code !== 0
    ? `${S.chat.bgStatus[job.status]} · ${S.chat.bgExitCode(job.exit_code)}`
    : S.chat.bgStatus[job.status];
  const command = job.command || "";
  // The job API uses the command as the label when there's no description.
  const label = isOpen && command === job.label ? job.id : job.label;
  const openableLog = job.log_path && onOpenLog
    ? normalizeMentionedPath(job.log_path, cwd || null)
    : null;

  return (
    <li className={"bg-item" + (liveRow ? " live" : " settled") + (isOpen ? " open" : "")}>
      <div className={"bg-line" + (liveRow ? " live" : "")}>
        <button
          type="button"
          className={"bg-row" + (liveRow ? " live" : " settled")}
          aria-expanded={isOpen}
          ref={rowRef}
          title={isOpen ? S.chat.bgCollapseRow : S.chat.bgExpandRow}
          onClick={onToggle}
        >
          <span className={"bg-dot " + job.status}>
            {liveRow && <IconSpinner />}
          </span>
          {liveRow ? (
            <span className="bg-main">
              <span className="bg-primary">
                <span className="bg-label" title={job.label}>{label}</span>
              </span>
              <span className="bg-secondary">
                <span className="bg-kind">{kindText}</span>
                {job.id && label !== job.id && <code className="bg-id">{job.id}</code>}
                {job.status !== "running" && (
                  <span className="bg-status unwatched">{S.chat.bgStatus[job.status]}</span>
                )}
                {job.progress ? (
                  <span className="bg-progress" title={job.progress}>{job.progress}</span>
                ) : null}
                <span className="bg-dur">{dur}</span>
              </span>
            </span>
          ) : (
            <>
              <span className="bg-kind">{kindText}</span>
              {job.id && label !== job.id && <code className="bg-id">{job.id}</code>}
              <span className="bg-label" title={job.label}>{label}</span>
              <span className={"bg-status " + job.status}>{statusDetail}</span>
              <span className="bg-dur">{dur}</span>
            </>
          )}
          <span className={"bg-chev-box" + (isOpen ? " open" : "")}>
            <IconChevronDown />
          </span>
        </button>
        {liveRow && (
          <button
            type="button"
            className={"bg-stop" + (armed ? " armed" : "")}
            disabled={stopping}
            title={stopText}
            aria-label={stopText}
            onClick={onPressStop}
          >
            <IconStop />
            {armed && <span className="bg-stop-label">{S.chat.bgStopConfirm}</span>}
          </button>
        )}
      </div>
      {isOpen && (
        <div className="bg-panel">
          <div className="bg-panel-head">
            <span>{job.id}{job.pid ? ` · PID ${job.pid}` : ""}</span>
            <span className="bg-panel-acts">
              {(supervisionTask || job.supervision_task_id) && onInspectSupervision && (
                <button
                  type="button"
                  className="bg-panel-btn"
                  title={supervisionTask ? `${S.chat.bgSupervision} · ${supervisionTask.name}` : S.chat.bgSupervision}
                  onClick={() => onInspectSupervision(supervisionTask?.id || job.supervision_task_id!)}
                >
                  <IconTime />
                  <span>{supervisionTask?.name || job.supervision_task_id}</span>
                </button>
              )}
              {openableLog && onOpenLog && (
                <button
                  type="button"
                  className="bg-panel-btn"
                  title={S.chat.bgOpenLogTip}
                  onClick={() => onOpenLog(openableLog)}
                >
                  <IconExternal />
                  <span>{S.chat.bgOpenLog}</span>
                </button>
              )}
              {!output && command && <CopyResultButton text={command} />}
            </span>
          </div>
          {command && <pre className="bg-panel-cmd" aria-label={S.chat.bgCommand}>{command}</pre>}
          <div className="bg-output-section">
            {output && <CopyResultButton text={output} />}
            <pre
              className="bg-output"
              aria-label={S.chat.autoOutput}
              ref={outputRef}
              onScroll={(e) => onOutputScroll?.(e.currentTarget)}
            >
              {output || S.chat.bgNoOutput}
            </pre>
          </div>
        </div>
      )}
    </li>
  );
}

/**
 * Session-header background jobs control (modeled after deepseek-harness `JobListAction`):
 * - Syncs across Web, Desktop, IM, and CLI via durable per-session job records + pulse.
 * - Hover previews after 150ms; click pins; portaled above the right workspace dock.
 * - Live rows render as filled cards with human `description`, live `progress` line,
 *   live clock, two-press stop pill, and an expandable terminal log panel.
 */
export function BackgroundJobs({
  sessionId,
  streaming,
  onOpenFile,
}: {
  sessionId: string;
  streaming: boolean;
  onOpenFile?: (path: string) => void;
}) {
  const S = useStrings();
  const appState = useAppState();
  const sess = appState.sessions[sessionId];
  const remoteRunning = Boolean(sess?.running);
  const pulseSeq = appState.pulseSeq;

  const [jobs, setJobs] = useState<BackgroundJob[]>(() => getState().bgJobsBySession[sessionId] || []);
  const cacheKey = JSON.stringify([appState.accountId, sessionId]);
  const [tasks, setTasks] = useState<SupervisionTask[]>(() => supervisionCache.get(cacheKey) ?? []);
  const [dismissed, setDismissed] = useState(() => new Set(sessionViews.get(sessionId)?.clearedSupervision));
  const dismissedSubs = useMemo(
    () => new Set(sessionViews.get(sessionId)?.clearedSubagents),
    [sessionId, appState.rev],
  );
  const [pane, setPane] = useState<BackgroundPane | null>(null);
  const [historyLimit, setHistoryLimit] = useState(3);
  const [mode, setMode] = useState<MenuMode>("closed");
  const [expanded, setExpanded] = useState<string | null>(null);
  const [expandedSub, setExpandedSub] = useState<SubagentDetail | null>(null);
  const [expandedSv, setExpandedSv] = useState<string | null>(null);
  const [output, setOutput] = useState("");
  const [cleared, setCleared] = useState<ReadonlySet<string>>(new Set());
  const [armed, setArmed] = useState<string | null>(null);
  const [stopping, setStopping] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [menuPos, setMenuPos] = useState<{ top: number; left: number }>({ top: 44, left: 16 });

  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const outputRef = useRef<HTMLPreElement>(null);
  const followRef = useRef(true);
  const alignOutput = useRef<string | null>(null);
  const hoverOpenTimer = useRef<number | null>(null);
  const hoverCloseTimer = useRef<number | null>(null);

  const open = mode !== "closed";

  const clearHoverTimers = useCallback(() => {
    if (hoverOpenTimer.current != null) window.clearTimeout(hoverOpenTimer.current);
    if (hoverCloseTimer.current != null) window.clearTimeout(hoverCloseTimer.current);
    hoverOpenTimer.current = null;
    hoverCloseTimer.current = null;
  }, []);

  useEffect(() => clearHoverTimers, [clearHoverTimers, sessionId]);

  const setMenuMode = useCallback((next: MenuMode) => {
    clearHoverTimers();
    if (next !== "closed") setNow(Date.now());
    else {
      setPane(null);
      setArmed(null);
      setExpandedSub(null);
      setExpanded(null);
      setExpandedSv(null);
      setOutput("");
      alignOutput.current = null;
    }
    setMode(next);
  }, [clearHoverTimers]);

  const publishJobs = useCallback(({ jobs, subagents }: { jobs: BackgroundJob[]; subagents: api.SubagentRun[] }) => {
    setJobs(jobs);
    publishSessionJobs(sessionId, jobs);
    const session = getState().sessions[sessionId];
    if (session && (subagents.length || session.subagents?.length)) {
      session.subagents = updateSubagentRuns(session.subagents, subagents, true);
      bump();
    }
  }, [sessionId]);
  const publishTasks = useCallback(({ tasks }: { tasks: SupervisionTask[] }) => {
    supervisionCache.delete(cacheKey);
    if (tasks.length) supervisionCache.set(cacheKey, tasks);
    if (supervisionCache.size > MAX_CACHED_SESSIONS) {
      supervisionCache.delete(supervisionCache.keys().next().value!);
    }
    setTasks(tasks);
  }, [cacheKey]);
  const { refresh: refreshJobs, stale: jobsStale } = useSessionFeed(sessionId, api.fetchBackgroundJobs, publishJobs);
  const { refresh: refreshTasks, stale: tasksStale } = useSessionFeed(sessionId, api.fetchSupervisionTasks, publishTasks);
  const stale = jobsStale || tasksStale;
  const refresh = useCallback(() => {
    void refreshJobs();
    void refreshTasks();
  }, [refreshJobs, refreshTasks]);

  const rows = useMemo(() => orderJobs(jobs), [jobs]);
  const live = useMemo(() => rows.filter(isLiveJob), [rows]);
  const requestStart = currentRequestStartMs(sess?.msgs ?? []);
  const settled = useMemo(
    () => settledInRequest(rows.filter(j => !isLiveJob(j)), requestStart, cleared, open ? expanded : null),
    [rows, cleared, requestStart, open, expanded],
  );
  const hasLive = live.length > 0;
  const { active, history } = useMemo(() => groupSupervision(tasks, dismissed), [tasks, dismissed]);
  // A resumed monitor can finish again. Its next result is not dismissed.
  useEffect(() => {
    if (!active.some(t => dismissed.has(t.id))) return;
    const next = new Set(dismissed);
    for (const t of active) next.delete(t.id);
    sessionViews.update(sessionId, { clearedSupervision: [...next] });
    setDismissed(next);
  }, [active, dismissed, sessionId]);
  const svCount = active.length || history.length;
  const subRuns = sess?.subagents ?? [];
  const inspect = appState.inspectBackground;
  const selectedRow = useRef<HTMLButtonElement>(null);
  // Only fetch a retired run on demand. A newer inspection or session switch supersedes it.
  useEffect(() => {
    if (inspect?.pane !== "subagents" || inspect.run || inspect.sessionId !== sessionId) return;
    const { agentId, runId } = inspect;
    const controller = new AbortController();
    void api.fetchSubagentHistory(sessionId, agentId, runId, controller.signal).then(({ ok, data }) => {
      if (controller.signal.aborted || getState().inspectBackground !== inspect) return;
      if (ok && data?.agent_id === agentId && data.run_id === runId) {
        setState({ inspectBackground: { sessionId, pane: "subagents", run: data } });
      } else {
        setState({ inspectBackground: null });
        showToast(S.chat.bgRunUnavailable);
      }
    });
    return () => controller.abort();
  }, [inspect, sessionId, S.chat.bgRunUnavailable]);
  useLayoutEffect(() => {
    if (!inspect) return;
    if (inspect.sessionId !== sessionId) {
      setState({ inspectBackground: null });
      return;
    }
    if (inspect.pane === "subagents" && !inspect.run) return;
    const selected = inspect.pane === "subagents"
      ? expandedSub === inspect.run
      : inspect.pane === "supervision"
        ? expandedSv === inspect.taskId
        : expanded === inspect.jobId;
    if (mode !== "pinned" || pane !== inspect.pane || !selected) {
      setPane(inspect.pane);
      if (inspect.pane === "subagents") setExpandedSub(inspect.run);
      else if (inspect.pane === "supervision") setExpandedSv(inspect.taskId);
      else {
        if (!selected) setOutput("");
        alignOutput.current = inspect.jobId;
        followRef.current = true;
        setExpanded(inspect.jobId);
      }
      setMenuMode("pinned");
      return;
    }
    selectedRow.current?.focus({ preventScroll: true });
    selectedRow.current?.scrollIntoView({ block: inspect.pane === "terminals" ? "start" : "nearest" });
    setState({ inspectBackground: null });
  }, [inspect, sessionId, mode, pane, expandedSub, expanded, expandedSv, setMenuMode]);
  const { live: liveSubs, settled: settledSubs } = useMemo(
    () => groupSubagents(subRuns, dismissedSubs, open ? expandedSub : null),
    [subRuns, dismissedSubs, open, expandedSub],
  );
  const subCount = liveSubs.length + settledSubs.length;
  const byId = useMemo(() => new Map(rows.map(job => [job.id, job])), [rows]);
  const svByMonitor = useMemo(() => {
    const map = new Map<string, SupervisionTask>();
    for (const t of tasks) {
      for (const m of t.monitors) map.set(m.id, t);
    }
    return map;
  }, [tasks]);
  const terminals = visibleJobBadgeCount(live.length, settled.length);
  const visibleCount = terminals + svCount + subCount;
  const defaultPane = pickDefaultBackgroundPane({
    activeSv: active.length, svCount, liveSub: liveSubs.length, subCount, hasLiveJob: hasLive, terminals,
  });
  const paneCounts: Record<BackgroundPane, number> = { supervision: svCount, subagents: subCount, terminals };
  const currentPane: BackgroundPane = pane && paneCounts[pane] > 0 ? pane : defaultPane;
  const showSupervision = currentPane === "supervision";
  const running = active.some(t => t.status === "running");

  // Keep the selected pane in place if the last active monitor finishes mid-inspection.
  useEffect(() => {
    if (open && (pane === null || paneCounts[pane] === 0)) setPane(defaultPane);
  }, [open, pane, defaultPane, svCount, subCount, terminals]);

  // Refresh immediately on mount, session switch, and whenever remote pulse / catalog lands.
  useEffect(() => {
    void refresh();
  }, [refresh, pulseSeq, sess?.backgroundJobs, sess?.sizeBytes]);

  // Idle supervision does not need the terminal's fast refresh cadence.
  const needsFastPoll = open || streaming || remoteRunning || live.some(j => j.kind !== "watch")
    || liveSubs.length > 0;
  const pollMs = needsFastPoll ? POLL_MS : hasLive || active.length || stale ? 30000 : 0;
  useEffect(() => { if (open) void refresh(); }, [open, refresh]);
  useEffect(() => {
    if (!pollMs) return;
    const timer = window.setInterval(() => void refresh(), pollMs);
    return () => window.clearInterval(timer);
  }, [refresh, pollMs]);

  // Refresh when returning to the window/tab.
  useEffect(() => {
    const onFocus = () => { if (!document.hidden) void refresh(); };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onFocus);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onFocus);
    };
  }, [refresh]);

  useEffect(() => {
    if (!open || (!hasLive && !running && !liveSubs.length)) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), showSupervision ? 30000 : 1000);
    return () => window.clearInterval(timer);
  }, [hasLive, running, liveSubs.length, open, showSupervision]);

  // Auto-expand the sole running job once per opening, for quick inspection.
  // Keyed on the opening, not on ``expanded === null``: that also holds right
  // after the user collapses the row, which re-expanded it at once and made a
  // running job's chevron unable to close its own panel.
  const autoExpandedRef = useRef(false);
  useEffect(() => {
    if (!open) {
      autoExpandedRef.current = false;
      return;
    }
    if (currentPane === "terminals" && expanded !== null) autoExpandedRef.current = true;
    if (currentPane === "terminals" && !autoExpandedRef.current && expanded === null && live.length === 1) {
      autoExpandedRef.current = true;
      followRef.current = true;
      setExpanded(live[0].id);
    }
  }, [open, expanded, live, currentPane]);

  useEffect(() => {
    if (!visibleCount && open) setMenuMode("closed");
  }, [visibleCount, open, setMenuMode]);

  // Position the portaled popover anchored to the trigger and bounded inside the viewport.
  const updatePosition = useCallback(() => {
    const btn = triggerRef.current;
    if (!btn) return;
    const rect = btn.getBoundingClientRect();
    const popW = Math.min(500, window.innerWidth - 24);
    const left = Math.max(12, Math.min(rect.right - popW, window.innerWidth - popW - 12));
    const top = Math.max(12, rect.bottom + 6);
    setMenuPos({ top, left });
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);
    return () => {
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
    };
  }, [open, updatePosition, expanded, rows.length]);

  // Outside pointer & Escape dismissal across trigger + portaled menu.
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (rootRef.current?.contains(target) || menuRef.current?.contains(target)) return;
      setMenuMode("closed");
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        setMenuMode("closed");
        triggerRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, setMenuMode]);

  // Output flows only while someone is looking at the expanded row.
  const expandedJob = open && currentPane === "terminals" && expanded ? byId.get(expanded) : undefined;
  const expandedStatus = expandedJob?.status;
  useEffect(() => {
    if (!expanded || !expandedStatus) return;
    let cancelled = false;
    const load = async () => {
      if (document.hidden) return;
      const { ok, data } = await api.fetchBackgroundJobOutput(sessionId, expanded);
      if (!cancelled && ok && data) setOutput(data.output);
    };
    void load();
    if (expandedStatus !== "running" && expandedStatus !== "unwatched" && expandedStatus !== "stop_unknown") return () => { cancelled = true; };
    const timer = window.setInterval(() => void load(), OUTPUT_POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [sessionId, expanded, expandedStatus]);

  useLayoutEffect(() => {
    const el = outputRef.current;
    if (el && followRef.current) el.scrollTop = el.scrollHeight;
    // The initial jump precedes the log fetch. Re-align once when the output
    // gains height, not on every poll while someone is reading the panel.
    if (el && output && alignOutput.current === expanded) {
      selectedRow.current?.scrollIntoView({ block: "start" });
      alignOutput.current = null;
    }
  }, [output, expanded, open]);

  useEffect(() => {
    if (!armed) return;
    const timer = window.setTimeout(() => setArmed(null), STOP_ARM_MS);
    return () => window.clearTimeout(timer);
  }, [armed]);

  const hoverEnter = (e: ReactPointerEvent<HTMLElement>) => {
    if (e.pointerType === "touch") return;
    clearHoverTimers();
    if (open) return;
    hoverOpenTimer.current = window.setTimeout(() => {
      hoverOpenTimer.current = null;
      setNow(Date.now());
      setMode("hover");
    }, HOVER_OPEN_MS);
  };

  const hoverLeave = (e: ReactPointerEvent<HTMLElement>) => {
    if (e.pointerType === "touch") return;
    clearHoverTimers();
    if (!open || mode === "pinned") return;
    hoverCloseTimer.current = window.setTimeout(() => {
      hoverCloseTimer.current = null;
      setMenuMode("closed");
    }, HOVER_CLOSE_MS);
  };

  const pressStop = async (job: BackgroundJob) => {
    setMenuMode("pinned");
    if (armed !== job.id) { setArmed(job.id); return; }
    setArmed(null);
    setStopping(job.id);
    const { ok, data } = await api.stopBackgroundJobApi(sessionId, job.id);
    setStopping(null);
    if (!ok) showToast((data as any)?.detail || S.chat.bgStopFailed, 3000);
    refresh();
  };

  const clearHistory = () => {
    const ids = new Set([...dismissed, ...history.map(t => t.id)]);
    sessionViews.update(sessionId, { clearedSupervision: [...ids] });
    sessionViews.flush();
    setDismissed(ids);
    setHistoryLimit(3);
    if (!active.length && !subCount && !terminals) setMenuMode("closed");
  };

  const dismissSubagents = (runIds: string[]) => {
    if (!runIds.length) return;
    const ids = new Set([...dismissedSubs, ...runIds]);
    sessionViews.update(sessionId, { clearedSubagents: [...ids] });
    sessionViews.flush();
    bump();
    if (expandedSub && ids.has(expandedSub.run_id)) setExpandedSub(null);
    if (!liveSubs.length && settledSubs.every(r => ids.has(r.run_id)) && !svCount && !terminals) {
      setMenuMode("closed");
    }
  };

  if (!visibleCount) return null;
  const triggerLabel = [
    svCount ? `${S.chat.bgSupervision} · ${active.length ? svCount : `${S.chat.svHistory} ${svCount}`}` : "",
    subCount ? `${S.chat.bgSubagents} · ${subCount}` : "",
    terminals ? S.chat.bgCount(terminals) : "",
  ].filter(Boolean).join(" · ");
  const activeTabCount = Number(svCount > 0) + Number(subCount > 0) + Number(terminals > 0);
  const cwd = sess?.dir || appState.serverDir || "";

  const renderItem = (job: BackgroundJob) => {
    const isOpen = expanded === job.id;
    const svTask = svByMonitor.get(job.id) || (job.supervision_task_id ? tasks.find(t => t.id === job.supervision_task_id) : undefined);
    return (
      <BackgroundJobItem
        key={job.id}
        job={job}
        now={now}
        isOpen={isOpen}
        cwd={cwd}
        armed={armed === job.id}
        stopping={stopping === job.id}
        output={isOpen ? output : ""}
        outputRef={isOpen ? outputRef : undefined}
        rowRef={currentPane === "terminals" && isOpen ? selectedRow : undefined}
        supervisionTask={svTask}
        onToggle={() => {
          setMenuMode("pinned");
          alignOutput.current = null;
          if (!isOpen) setOutput("");
          followRef.current = true;
          setExpanded(isOpen ? null : job.id);
        }}
        onPressStop={() => void pressStop(job)}
        onOpenLog={onOpenFile ? (target) => {
          onOpenFile(target);
          if (mode === "hover") setMenuMode("closed");
        } : undefined}
        onInspectSupervision={(taskId) => {
          setMenuMode("pinned");
          setPane("supervision");
          setExpandedSv(taskId);
        }}
        onOutputScroll={(el) => {
          followRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 12;
        }}
      />
    );
  };

  const renderSupervision = (task: SupervisionTask) => (
    <li key={task.id}>
      <SupervisionCard
        task={task}
        jobs={byId}
        subagents={subRuns}
        now={now}
        defaultOpen={expandedSv === task.id}
        rowRef={currentPane === "supervision" && expandedSv === task.id ? selectedRow : undefined}
        onLog={onOpenFile && ((path) => {
          const target = normalizeMentionedPath(path, cwd || null);
          if (target) { onOpenFile(target); setMenuMode("closed"); }
        })}
        onInspectTerminal={(jobId) => {
          setMenuMode("pinned");
          setPane("terminals");
          setOutput("");
          alignOutput.current = jobId;
          followRef.current = true;
          setExpanded(jobId);
        }}
        onInspectSubagent={(run) => {
          setMenuMode("pinned");
          setPane("subagents");
          setExpandedSub(run);
        }}
      />
    </li>
  );

  const subDotClass = (r: SubagentDetail) => {
    if (isLiveSubagent(r)) return "running";
    if (r.status === "completed") return "completed";
    if (r.status === "cancelled" || r.status === "timeout" || r.status === "max_turns" || r.status === "tool_call_limit" || r.status === "truncated") {
      return "stalled";
    }
    return "failed";
  };

  const subStatusClass = (r: SubagentDetail) => {
    if (r.status === "error") return "failed";
    if (r.status === "timeout" || r.status === "max_turns" || r.status === "tool_call_limit" || r.status === "truncated") {
      return "stalled";
    }
    return "";
  };

  const renderSubagent = (r: SubagentDetail) => {
    const liveRow = isLiveSubagent(r);
    const waiting = subagentApproval(r, appState.streams[sessionId]?.pendingApprovals);
    const model = taskModelLabel(r.model_id, r.model_tier, r.profile);
    const isOpen = expandedSub?.run_id === r.run_id && expandedSub.agent_id === r.agent_id;
    const svTask = svByMonitor.get(r.agent_id) || svByMonitor.get(r.run_id);
    const name = stableSubagentLabel(subRuns, r.agent_id, r.agent_name || r.agent_id);
    const role = r.subagent_type || r.agent_name;
    const last = r.activity?.at(-1);
    const summaryText = (r.response || (last ? [last.name, last.info].filter(Boolean).join(" · ") : r.message || r.info)
      || "").replace(/\s+/g, " ").trim();
    const metrics = [r.tool_count ? S.chat.taskMeta(r.tool_count) : "", r.total_tokens ? `${fmtN(r.total_tokens)} tok` : "",
      r.started_ms ? fmtDurationMs((r.ended_ms ?? now) - r.started_ms) : ""].filter(Boolean).join(" · ");

    return (
      <li key={r.run_id} className={"bg-item" + (liveRow ? " live" : " settled") + (isOpen ? " open" : "")}>
        <div className={"bg-line" + (liveRow ? " live" : "")}>
          <button
            type="button"
            className={"bg-row" + (liveRow ? " live" : " settled")}
            ref={currentPane === "subagents" && isOpen ? selectedRow : undefined}
            aria-expanded={isOpen}
            title={isOpen ? S.chat.bgCollapseRow : S.chat.bgExpandRow}
            onClick={() => {
              setMenuMode("pinned");
              setExpandedSub(isOpen ? null : r);
            }}
          >
            <span className={"bg-dot " + (waiting ? "stalled" : subDotClass(r))}>
              {liveRow && !waiting && <IconSpinner />}
            </span>
            <span className="bg-main bg-child">
              <span className="bg-primary">
                <span className="bg-label" title={name}>{name}</span>
                <span className={"bg-status " + (waiting ? "stalled" : subStatusClass(r))}>{waiting ? S.chat.approvalWaiting : S.chat.taskStatus(r.status)}</span>
              </span>
              <span className="bg-secondary">
                {role && name !== role && <span className="bg-kind">{role}</span>}
                {!isOpen && model && <span className="bg-kind bg-model" title={model}>{model}</span>}
                {waiting?.name && <span className="bg-kind">{waiting.name}</span>}
                {svTask && <span className="bg-kind" title={`${S.chat.bgSupervision} · ${svTask.name}`}>{svTask.id}</span>}
                {metrics && <span className="bg-dur">{metrics}</span>}
              </span>
              <span className="subagent-ids">{r.agent_id} · {r.run_id}</span>
              {!isOpen && !waiting && summaryText && <span className="bg-progress" title={summaryText}>{summaryText}</span>}
            </span>
            <span className={"bg-chev-box" + (isOpen ? " open" : "")}>
              <IconChevronDown />
            </span>
          </button>
          <button
            type="button"
            className="bg-open-aside"
            title={S.chat.subagentThreadOpen}
            aria-label={`${S.chat.subagentThreadOpen}: ${name}`}
            onClick={() => {
              setMenuMode("closed");
              requestOpenSubagentTab(sessionId, r.agent_id, { label: name, runId: r.run_id });
            }}
          >
            <IconChevronRight />
          </button>
          {!liveRow && (
            <button
              type="button"
              className="bg-dismiss"
              title={S.chat.bgDismiss}
              aria-label={`${S.chat.bgDismiss} ${name}`}
              onClick={() => dismissSubagents([r.run_id])}
            >
              <IconClose />
            </button>
          )}
        </div>
        {isOpen && (
          <div className="bg-panel bg-child-detail">
            <div className="bg-panel-head">
              {svTask ? (
                <>
                  <span>{S.chat.bgSupervision}</span>
                  <button type="button" className="bg-panel-btn"
                    onClick={() => { setMenuMode("pinned"); setPane("supervision"); setExpandedSv(svTask.id); }}>
                    <IconTime /><span>{svTask.name}</span>
                  </button>
                </>
              ) : <span />}
              <span className="bg-panel-acts">
                <button
                  type="button"
                  className="bg-panel-btn"
                  onClick={() => {
                    setMenuMode("closed");
                    openSubagentMain(sessionId, r.agent_id, { label: name, runId: r.run_id });
                  }}
                >
                  <IconSubagent /><span>{S.chat.subagentThreadOpenMain}</span>
                </button>
                <button
                  type="button"
                  className="bg-panel-btn"
                  onClick={() => {
                    setMenuMode("closed");
                    requestOpenSubagentTab(sessionId, r.agent_id, { label: name, runId: r.run_id });
                  }}
                >
                  <IconChevronRight /><span>{S.chat.subagentThreadOpen}</span>
                </button>
              </span>
            </div>
            <TaskCard brief={r.task || ""} result={null} run={r} sessionId={sessionId} inBackgroundPanel />
          </div>
        )}
      </li>
    );
  };

  return (
    <div
      className="bg-jobs"
      ref={rootRef}
      onPointerEnter={hoverEnter}
      onPointerLeave={hoverLeave}
    >
      <button
        ref={triggerRef}
        type="button"
        className={"bg-trigger" + (open ? " on" : "")}
        aria-label={triggerLabel}
        title={triggerLabel}
        aria-expanded={open}
        onClick={() => setMenuMode(!open || mode !== "pinned" ? "pinned" : "closed")}
      >
        {svCount > 0 && <span className={"bg-counter" + (active.some(t => t.status === "blocked") ? " alert" : running ? " live" : "")}>
          <IconTime />{activeTabCount === 1 && <span>{S.chat.bgSupervision}</span>}{svCount}
        </span>}
        {subCount > 0 && <span className={"bg-counter" + (liveSubs.length > 0 ? " live" : "")}>
          <IconSubagent />{activeTabCount === 1 && <span>{S.chat.bgSubagents}</span>}{subCount}
        </span>}
        {terminals > 0 && <span className={"bg-counter" + (hasLive ? " live" : "")}>
          <IconTerminal />{activeTabCount === 1 && <span>{S.chat.bgTerminals}</span>}{terminals}
        </span>}
      </button>
      {open && createPortal(
        <div
          ref={menuRef}
          className="bg-pop"
          style={{ top: menuPos.top, left: menuPos.left, maxHeight: `min(560px, calc(100dvh - ${menuPos.top + 12}px))` }}
          onPointerEnter={hoverEnter}
          onPointerLeave={hoverLeave}
          onPointerDownCapture={() => { if (mode === "hover") setMenuMode("pinned"); }}
        >
          {(activeTabCount > 1 || svCount > 0 || subCount > 0) && <div className="bg-switch">
            {activeTabCount > 1 ? <>
              {svCount > 0 && <button type="button" aria-pressed={currentPane === "supervision"} onClick={() => { setPane("supervision"); setArmed(null); }}>
                {S.chat.bgSupervision} <span>{svCount}</span>
              </button>}
              {subCount > 0 && <button type="button" aria-pressed={currentPane === "subagents"} onClick={() => { setPane("subagents"); setArmed(null); }}>
                {S.chat.bgSubagents} <span>{subCount}</span>
              </button>}
              {terminals > 0 && <button type="button" aria-pressed={currentPane === "terminals"} onClick={() => setPane("terminals")}>
                {S.chat.bgTerminals} <span>{terminals}</span>
              </button>}
            </> : <strong>{currentPane === "supervision" ? S.chat.bgSupervision : S.chat.bgSubagents}</strong>}
            <button type="button" className="bg-refresh" aria-label={S.common.refresh} title={S.common.refresh} onClick={() => void refresh()}><IconRefresh /></button>
          </div>}
          {stale && <p className="sv-stale" role="status">{S.chat.bgStale}</p>}
          {currentPane === "supervision" ? <ul className="bg-list" aria-label={S.chat.bgSupervision}>
            {active.map(renderSupervision)}
            {history.length > 0 && <li className="bg-section settled-head">
              <span className="bg-section-label">{S.chat.svHistory} ({history.length})</span>
              <button type="button" className="bg-clear" onClick={clearHistory}
                aria-label={`${S.chat.bgClear} ${S.chat.svHistory}`}>{S.chat.bgClear}</button>
            </li>}
            {history.slice(0, historyLimit).map(renderSupervision)}
            {history.length > historyLimit && <li><button className="sv-more" type="button" onClick={() => setHistoryLimit(n => n + 10)}>
              {S.chat.showMore(Math.min(history.length - historyLimit, 10))}
            </button></li>}
          </ul> : currentPane === "subagents" ? <ul className="bg-list" aria-label={S.chat.bgSubagents}>
            {liveSubs.length > 0 && <li className="bg-section">{S.chat.bgLive}</li>}
            {liveSubs.map(renderSubagent)}
            {settledSubs.length > 0 && (
              <li className="bg-section settled-head">
                <span className="bg-section-label">{S.chat.bgSettled(settledSubs.length)}</span>
                <button
                  type="button"
                  className="bg-clear"
                  onClick={() => dismissSubagents(settledSubs.map(r => r.run_id))}
                >
                  {S.chat.bgClear}
                </button>
              </li>
            )}
            {settledSubs.map(renderSubagent)}
          </ul> : <ul className="bg-list" aria-label={S.chat.bgCount(terminals)}>
            {hasLive && <li className="bg-section">{S.chat.bgLive}</li>}
            {live.map(renderItem)}
            {/* A plain label, not a fold toggle: a chevron on the section line
                read as belonging to the first row under it. Each row's own
                chevron is the only expand control. */}
            {settled.length > 0 && (
              <li className="bg-section settled-head">
                <span className="bg-section-label">{S.chat.bgSettled(settled.length)}</span>
                <button
                  type="button"
                  className="bg-clear"
                  onClick={() => {
                    const next = new Set(cleared);
                    for (const j of settled) next.add(j.id);
                    setCleared(next);
                    if (expanded && settled.some((j) => j.id === expanded)) setExpanded(null);
                  }}
                >
                  {S.chat.bgClear}
                </button>
              </li>
            )}
            {settled.map(renderItem)}
          </ul>}
        </div>,
        document.body,
      )}
    </div>
  );
}
