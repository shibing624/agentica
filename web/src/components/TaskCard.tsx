import { lazy, Suspense, useMemo, useState } from "react";
import type { SubagentRun } from "../api";
import { IconChevronDown, IconListCheck, IconUsers } from "../icons";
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
  const copy = (value: string) => {
    if (navigator.clipboard?.writeText) void navigator.clipboard.writeText(value);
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
      {brief && (
        <details className="task-sec" open={!result && !running}>
          <summary>{S.chat.taskBrief}</summary>
          <div className="task-brief">{brief}</div>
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
      {result && !result.success && result.error && <div className="task-error">{result.error}</div>}
      {report && (
        <details className="task-sec task-report" open={reportOpen} onToggle={(e) => setReportOpen(e.currentTarget.open)}>
          <summary>
            {S.chat.taskReport}
            {!reportOpen && reportPreview && <span className="task-report-preview">{reportPreview}{reportTruncated ? "…" : ""}</span>}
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

/** Child activity belongs to the session: a run can outlive the parent's reply. */
export function SubagentDock({ runs }: { runs: SubagentRun[] }) {
  const S = useStrings().chat;
  const [open, setOpen] = useState(false);
  const latest = runs[0];
  const active = runs.filter(r => r.response == null).length;
  return (
    <div className={"todo-dock" + (open ? " open" : "")}>
      <button type="button" className="todo-dock-head" aria-expanded={open} onClick={() => setOpen(v => !v)}>
        <span className="todo-dock-icon"><IconUsers /></span>
        <span className="todo-dock-title">{S.turnUsageSubagents}</span>
        <span className="todo-dock-counts">{active ? `${active} · ` : ""}{S.taskStatus(latest.status)}</span>
        <span className="todo-dock-cur">{latest.response || latest.message || latest.tool_name || latest.agent_name || latest.agent_id}</span>
        <span className="todo-dock-chev"><IconChevronDown /></span>
      </button>
      {open && <div className="todo-dock-body">
        {runs.map(r => (
          <div key={r.run_id} className="task-card">
            <div className="task-meta">
              <span className="task-status">{S.taskStatus(r.status)}</span>
              <span className="task-agent">{r.agent_name}</span>
              <span className="task-run">{r.agent_id} · {r.run_id}</span>
              {r.model_id && <span className="task-model">{r.model_id}</span>}
              {r.delivery && <span>{S.taskStatus(r.delivery)}</span>}
            </div>
            {r.tool_name && <div className="task-report-preview">{S.taskMeta(r.tool_count)} · {r.tool_name} {r.info}</div>}
            {r.message && <div className="task-brief">{S.taskMessage}: {r.message}</div>}
            {r.response && <div className="task-brief">{S.taskReport}: {r.response}</div>}
          </div>
        ))}
      </div>}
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
