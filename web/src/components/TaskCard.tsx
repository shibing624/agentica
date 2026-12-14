import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { IconChevronDown, IconCopy, IconListCheck } from "../icons";
import { useStrings } from "../i18n";
import { fmtDurationMs } from "../lib/format";
import type { TaskResult, Todo } from "../lib/workActivity";

const ChatMarkdown = lazy(() => import("./ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));

/** A subagent run (`task` tool): status line, brief, the steps it took, its report.
 *  Chat rows and Trace entries render the same card. */
export function TaskCard({
  brief, subagentType, model: callModel, modelTier: callTier, result, running = false, elapsedMs,
}: {
  brief: string;
  subagentType?: string;
  model?: string;
  modelTier?: string;
  result: TaskResult | null;
  running?: boolean;
  elapsedMs?: number;
}) {
  const S = useStrings();
  const active = result && ["queued", "running"].includes(result.status);
  const status = running ? "running" : result?.delivery || (active && result.background ? "submitted" : result?.status);
  const tone = running || active ? "run" : !result ? "" : result.success ? "ok" : result.status === "error" ? "err" : "warn";
  const ms = result?.executionMs ?? elapsedMs;
  const model = result?.model || callModel || "";
  const tier = result?.modelTier || callTier || "";
  const [reportOpen, setReportOpen] = useState(() => Boolean(result?.result && result.result.length <= 2000));
  const report = result?.result || "";
  const reportPreview = useMemo(() => report.trim().replace(/\s+/g, " ").slice(0, 240), [report]);
  const reportTruncated = report.length > reportPreview.length;
  const inputPrompt = (brief || result?.task || "").trim();
  const briefPreview = useMemo(() => inputPrompt.replace(/\s+/g, " ").slice(0, 240), [inputPrompt]);
  const briefTruncated = inputPrompt.length > briefPreview.length;
  const [briefOpen, setBriefOpen] = useState(() => Boolean(inputPrompt && (!report || inputPrompt.length <= 400)));
  const briefToggledRef = useRef(false);
  useEffect(() => {
    if (!briefToggledRef.current && inputPrompt && (!report || inputPrompt.length <= 400)) {
      setBriefOpen(true);
    }
  }, [inputPrompt, report]);
  const [copiedReport, setCopiedReport] = useState(false);
  const [copiedError, setCopiedError] = useState(false);
  const copy = (value: string) => {
    if (navigator.clipboard?.writeText) void navigator.clipboard.writeText(value);
  };
  const copyWithFeedback = (value: string, setter: (v: boolean) => void) => {
    if (!value || !navigator.clipboard?.writeText) return;
    void navigator.clipboard.writeText(value).then(() => {
      setter(true);
      window.setTimeout(() => setter(false), 1500);
    });
  };
  return (
    <div className="task-card">
      <div className="task-meta">
        {status && <span className={"task-status " + tone}>{S.chat.taskStatus(status)}</span>}
        {(result?.subagentName || subagentType) && (
          <span className="task-agent">{result?.subagentName || subagentType}</span>
        )}
        {(model || tier) && (
          <span className={"task-model" + (tier === "main" ? " tier-main" : "")} title={model || tier}>
            {tier && model ? `${tier === "main" ? "main" : "aux"} · ${model}` : (model || tier)}
          </span>
        )}
        {ms != null && ms > 0 && <span className="task-num">{fmtDurationMs(ms)}</span>}
        {!!result?.toolCount && <span className="task-num">{S.chat.taskMeta(result.toolCount)}</span>}
        {result?.agentId && <span className="task-run">{result.agentId}</span>}
        {result?.runId && <span className="task-run" title={S.chat.taskRunId}>{result.runId}</span>}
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
      {inputPrompt && (
        <details className="task-sec" open={briefOpen} onToggle={(e) => {
          briefToggledRef.current = true;
          setBriefOpen(e.currentTarget.open);
        }}>
          <summary>
            {S.chat.subagentInput}
            {!briefOpen && briefPreview && (
              <span className="task-report-preview">{briefPreview}{briefTruncated ? "…" : ""}</span>
            )}
          </summary>
          <div className="task-brief">{inputPrompt}</div>
        </details>
      )}
      {!!result?.steps.length && (
        <details className="task-sec">
          <summary>{S.chat.taskSteps}<span className="task-sec-n">{result.steps.length + (result.stepsTruncated || 0)}</span></summary>
          <ol className="task-steps">
            {result.steps.map((st, i) => (
              <li key={i}><span className="task-step-name">{st.name}</span><span className="task-step-info">{st.info}</span></li>
            ))}
            {!!result.stepsTruncated && <li className="task-steps-more">{S.chat.taskStepsMore(result.stepsTruncated)}</li>}
          </ol>
        </details>
      )}
      {result?.latestReport && <div className="task-brief">{S.chat.taskMessage}: {result.latestReport}</div>}
      {result && !result.success && result.error && (
        <div className="task-error-box">
          <div className="task-sec-bar">
            <span className="task-error-label">{S.chat.toolFailed}</span>
            <button
              type="button"
              className="task-copy-btn"
              aria-label={S.common.copy}
              onClick={() => copyWithFeedback(result.error, setCopiedError)}
            >
              <IconCopy />
              <span>{copiedError ? S.common.copied : S.common.copy}</span>
            </button>
          </div>
          <div className="task-error">{result.error}</div>
        </div>
      )}
      {report && (
        <details className="task-sec task-report" open={reportOpen} onToggle={(e) => setReportOpen(e.currentTarget.open)}>
          <summary className="task-report-summary">
            <span className="task-summary-main">
              {S.chat.taskReport}
              {!reportOpen && reportPreview && <span className="task-report-preview">{reportPreview}{reportTruncated ? "…" : ""}</span>}
            </span>
            <button
              type="button"
              className="task-copy-btn"
              aria-label={S.common.copy}
              onClick={(e) => {
                e.preventDefault();
                e.stopPropagation();
                copyWithFeedback(report, setCopiedReport);
              }}
            >
              <IconCopy />
              <span>{copiedReport ? S.common.copied : S.common.copy}</span>
            </button>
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
