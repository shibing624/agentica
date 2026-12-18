import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { IconAlert, IconChevronDown, IconExternal, IconListCheck, IconSpinner, IconTick } from "../icons";
import { CopyResultButton } from "./ToolResultCardView";
import { fetchSubagentHistory, type SubagentDetail, type SubagentStep } from "../api";
import { useStrings } from "../i18n";
import { fmtDurationMs, fmtN } from "../lib/format";
import { isLiveSubagent, subagentApproval } from "../lib/backgroundJobs";
import { getState, setState } from "../store";
import { useStickyBody } from "../lib/stickyBody";
import { taskModelLabel, type TaskResult, type Todo } from "../lib/workActivity";

const ChatMarkdown = lazy(() => import("./ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));

function TaskSteps({ steps, active, omitted }: { steps: SubagentStep[]; active: boolean; omitted: number }) {
  const S = useStrings();
  const [open, setOpen] = useState(true);
  const body = useStickyBody(open, active);
  return (
    <details className="task-sec task-history" open={open} onToggle={e => setOpen(e.currentTarget.open)}>
      <summary>{S.chat.taskSteps}<span className="task-sec-n">{steps.length + omitted}</span></summary>
      <div className="task-steps" ref={body.bodyRef} {...body.handlers}>
        <div ref={body.contentRef}>
          {omitted > 0 && <div className="task-steps-more">{S.chat.taskStepsMore(omitted)}</div>}
          {steps.map(step => {
            const state = step.status === "running" && !active ? "interrupted" : step.status;
            const title = step.kind === "input" ? S.chat.subagentFollowupInput
              : step.kind === "message" ? S.chat.taskMessage : step.name;
            return (
              <div className="task-step" data-state={state} data-kind={step.kind} key={step.seq}>
                <span className="task-step-mark" title={state && S.chat.taskStatus(state)}>
                  {state === "running" ? <IconSpinner /> : state === "completed" ? <IconTick />
                    : state === "error" || state === "interrupted" ? <IconAlert /> : null}
                </span>
                <div className="task-step-body">
                  <span className="task-step-name">{title}</span>
                  <span className="task-step-info">{step.info}</span>
                </div>
                {step.elapsed_ms != null && <span className="task-num">{fmtDurationMs(step.elapsed_ms)}</span>}
              </div>
            );
          })}
        </div>
      </div>
    </details>
  );
}

export function SubagentRunLink({ sessionId, agentId, runId, detail, compact }: {
  sessionId: string; agentId: string; runId: string; detail?: SubagentDetail; compact?: boolean;
}) {
  const S = useStrings();
  const ids = `${agentId} · ${runId}`;
  const title = `${S.chat.bgSubagents} · ${ids}`;
  const inspect = () => {
    const run = detail ?? getState().sessions[sessionId]?.subagents?.find(r => r.agent_id === agentId && r.run_id === runId);
    setState({ inspectBackground: run ? { sessionId, pane: "subagents", run } : { sessionId, pane: "subagents", agentId, runId } });
  };
  return (
    <button type="button" className={compact ? "wr-job-link" : "task-run subagent-ids"} title={title} aria-label={title} onClick={inspect}>
      {compact ? <><span>{agentId}</span> · <span>{runId}</span></> : ids}<IconExternal />
    </button>
  );
}

/** A subagent run (`task` tool): status line, brief, the steps it took, its report.
 *  Chat rows and Trace entries render the same card. */
export function TaskCard({
  brief, subagentType, model: callModel, modelTier: callTier, result, running = false, elapsedMs, run, sessionId, inBackgroundPanel, linkRun,
}: {
  brief: string;
  inBackgroundPanel?: boolean;
  linkRun?: boolean;
  run?: SubagentDetail;
  sessionId?: string | null;
  subagentType?: string;
  model?: string;
  modelTier?: string;
  result: TaskResult | null;
  running?: boolean;
  elapsedMs?: number;
}) {
  const S = useStrings();
  const agentId = run?.agent_id ?? result?.agentId;
  const runId = run?.run_id ?? result?.runId;
  const [archive, setArchive] = useState<SubagentDetail | null>(null);
  const needsHistory = run ? !!run.ended_ms && (!!run.omitted || !!run.preview) : !!result?.background;
  useEffect(() => {
    if (!needsHistory || !sessionId || !agentId || !runId) return;
    const controller = new AbortController();
    void fetchSubagentHistory(sessionId, agentId, runId, controller.signal).then(({ ok, data }) => {
      if (!controller.signal.aborted && ok) setArchive(data);
    });
    return () => controller.abort();
  }, [sessionId, agentId, runId, needsHistory]);
  const saved = archive?.run_id === runId ? archive : null;
  const detail = run ?? saved;
  const active = detail ? isLiveSubagent(detail) : running;
  const waiting = detail && sessionId && subagentApproval(detail, getState().streams[sessionId]?.pendingApprovals);
  const submitted = result?.background && ["queued", "running"].includes(result.status);
  const status = detail?.status ?? (running ? "running" : result?.delivery || (submitted ? "submitted" : result?.status));
  const tone = waiting ? "warn" : active || status === "submitted" ? "run" : status === "error" ? "err"
    : status === "completed" || (!detail && result?.success) ? "ok" : "warn";
  const ms = detail?.started_ms ? (detail.ended_ms ?? Date.now()) - detail.started_ms : result?.executionMs ?? elapsedMs;
  const model = detail?.model_id || result?.model || callModel || "";
  const agent = detail?.subagent_type || detail?.agent_name || result?.subagentName || subagentType;
  const count = detail?.tool_count ?? result?.toolCount;
  const tokens = detail?.total_tokens ?? result?.totalTokens;
  const tier = detail?.model_tier || result?.modelTier || callTier;
  const profile = detail?.profile || result?.profile;
  const modelLabel = taskModelLabel(model, tier, profile);
  const timeout = detail?.timeout ?? result?.timeout;
  const maxTurns = detail?.max_turns ?? result?.maxTurns;
  const unavailable = detail?.unavailable_tools ?? result?.unavailableTools;
  const report = saved?.response || result?.result || (result?.error ? "" : detail?.response) || "";
  const [reportOpen, setReportOpen] = useState<boolean | null>(null);
  const showReport = reportOpen ?? report.length <= 2000;
  const reportPreview = useMemo(() => report.trim().replace(/\s+/g, " ").slice(0, 240), [report]);
  const reportTruncated = report.length > reportPreview.length;
  const inputPrompt = (brief || detail?.task || result?.task || "").trim();
  const steps: SubagentStep[] = detail?.activity ?? (result?.steps ?? []).map((s, seq) => ({ ...s, seq, kind: "tool" }));
  const earlier = run?.omitted && saved?.activity ? saved.activity.slice(0, Math.max(0,
    saved.activity.length - steps.filter(s => s.kind === "tool").length)) : [];
  const update = detail?.message || result?.latestReport;
  const briefPreview = useMemo(() => inputPrompt.replace(/\s+/g, " ").slice(0, 240), [inputPrompt]);
  const briefTruncated = inputPrompt.length > briefPreview.length;
  const [briefOpen, setBriefOpen] = useState(() => Boolean(inputPrompt && (!report || inputPrompt.length <= 400)));
  const briefToggledRef = useRef(false);
  useEffect(() => {
    if (!briefToggledRef.current && inputPrompt && (!report || inputPrompt.length <= 400)) {
      setBriefOpen(true);
    }
  }, [inputPrompt, report]);
  const copy = (value: string) => {
    if (navigator.clipboard?.writeText) void navigator.clipboard.writeText(value);
  };
  return (
    <div className="task-card">
      <div className="task-meta">
        {status && <span className={"task-status " + tone}>{waiting ? [S.chat.approvalWaiting, waiting.name].filter(Boolean).join(" · ") : S.chat.taskStatus(status)}</span>}
        {agent && <span className="task-agent">{agent}</span>}
        {modelLabel && (
          <span className={"task-model" + (!profile && tier === "main" ? " tier-main" : "")} title={modelLabel}>
            {modelLabel}
          </span>
        )}
        {ms != null && ms > 0 && <span className="task-num">{fmtDurationMs(ms)}</span>}
        {!!count && <span className="task-num">{S.chat.taskMeta(count)}</span>}
        {!!tokens && <span className="task-num">{fmtN(tokens)} tok</span>}
        {timeout != null && <span>{S.chat.taskTimeout(timeout > 0 ? fmtDurationMs(timeout * 1000) : "")}</span>}
        {maxTurns != null && <span>{S.chat.taskTurns(maxTurns)}</span>}
        {!inBackgroundPanel && runId && <details className="task-ids"><summary>{S.chat.taskRunId}</summary>
          {linkRun && sessionId && agentId
            ? <SubagentRunLink sessionId={sessionId} agentId={agentId} runId={runId} detail={detail ?? undefined} />
            : <span className="task-run">{agentId} · {runId}</span>}
        </details>}
        {result?.childSessionId && (
          <button type="button" className="task-link" title={result.childSessionId} onClick={() => copy(result.childSessionId!)}>
            {S.chat.taskChildSession}
          </button>
        )}
        {result?.transcriptPath && (
          <button type="button" className="task-link" title={result.transcriptPath} onClick={() => copy(result.transcriptPath!)}>
            {S.chat.taskTranscript}
          </button>
        )}
      </div>
      {!inBackgroundPanel && !!unavailable?.length && (
        <details className="task-sec task-unavailable">
          <summary>{S.chat.taskUnavailable}<span className="task-sec-n">{unavailable.length}</span></summary>
          <div className="task-brief">{unavailable.join(" · ")}</div>
        </details>
      )}
      {inputPrompt && (
        <details className="task-sec" open={briefOpen} onToggle={(e) => {
          briefToggledRef.current = true;
          setBriefOpen(e.currentTarget.open);
        }}>
          <summary>
            <span className="task-sec-label">{S.chat.subagentInput}</span>
            {!briefOpen && briefPreview && (
              <span className="task-report-preview">{briefPreview}{briefTruncated ? "…" : ""}</span>
            )}
          </summary>
          <div className="task-brief">{inputPrompt}</div>
        </details>
      )}
      {detail?.input_message && !steps.some(s => s.kind === "input") && (
        <div className="task-brief">{S.chat.subagentFollowupInput}: {detail.input_message}</div>
      )}
      {steps.length > 0 && <TaskSteps steps={[...earlier, ...steps]} active={active}
        omitted={Math.max(0, (detail?.omitted ?? result?.stepsTruncated ?? 0) - earlier.length)} />}
      {update && !steps.some(s => s.kind === "message") && <div className="task-brief">{S.chat.taskMessage}: {update}</div>}
      {result && !result.success && result.error && (
        <div className="task-error-box">
          <div className="task-sec-bar">
            <span className="task-error-label">{S.chat.toolFailed}</span>
            <CopyResultButton text={result.error} />
          </div>
          <div className="task-error">{result.error}</div>
        </div>
      )}
      {report && (
        <details className="task-sec task-report" open={showReport} onToggle={(e) => setReportOpen(e.currentTarget.open)}>
          <summary className="task-report-summary">
            <span className="task-summary-main">
              <span className="task-sec-label">{S.chat.taskReport}</span>
              {!showReport && reportPreview && <span className="task-report-preview">{reportPreview}{reportTruncated ? "…" : ""}</span>}
            </span>
            <CopyResultButton text={report} />
          </summary>
          <div className="task-report-body">
            <Suspense fallback={<pre className="markdown-fallback">{report}</pre>}>
              <ChatMarkdown text={report} streaming={false} />
            </Suspense>
          </div>
        </details>
      )}
    </div>
  );
}

/** `live`: this list is the plan the agent is working through right now, so
 *  its in-progress item spins. A `write_todos` row in the transcript is a
 *  snapshot from that moment; spinning there claims work that has long ended. */
export function TodoList({ todos, live = false }: { todos: Todo[]; live?: boolean }) {
  return (
    <ul className={"todo-list" + (live ? " live" : "")}>
      {todos.map((t, i) => (
        <li key={i} className={"todo-item " + t.status}>
          <span className={"state-dot " + t.status} aria-hidden />
          <span className="todo-text">{t.content}</span>
        </li>
      ))}
    </ul>
  );
}

/**
 * The plan above the composer: the newest `write_todos` list of this session,
 * folded to one line ("Tasks  2 done · 1 in progress · 3 pending — <current>").
 * Hidden once every item is done, so a finished plan does not sit there.
 */
export function TodoDock({ todos, live }: { todos: Todo[]; live: boolean }) {
  const S = useStrings();
  const [open, setOpen] = useState(false);
  if (!todos.length || todos.every((t) => t.status === "completed")) return null;
  const done = todos.filter((t) => t.status === "completed").length;
  const active = todos.filter((t) => t.status === "in_progress");
  const pending = todos.length - done - active.length;
  return (
    <div className={"todo-dock" + (open ? " open" : "")}>
      <button type="button" className="todo-dock-head" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        <span className="todo-dock-icon"><IconListCheck /></span>
        <span className="todo-dock-title">{S.chat.todoTitle}</span>
        <span className="todo-dock-counts">{S.chat.todoCounts(done, active.length, pending)}</span>
        {!open && active[0] && <span className="todo-dock-cur">{active[0].content}</span>}
        <span className="todo-dock-chev"><IconChevronDown /></span>
      </button>
      {open && <div className="todo-dock-body"><TodoList todos={todos} live={live} /></div>}
    </div>
  );
}
