import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router";
import { fetchSubagentHistory, type BackgroundJob, type SubagentDetail } from "../api";
import { IconChevronDown, IconClock, IconExternal, IconTerminal, IconSubagent } from "../icons";
import { useStrings } from "../i18n";
import { setState, useAppState } from "../store";
import { terminalForReceipt } from "../lib/backgroundJobs";
import {
  extractSupervisionId, parseAutomatedReport, parseSubagentReport, type AutomatedJob, type SubagentNoticeReport,
} from "../lib/automatedReport";
import { ToolResultBox } from "./ToolResultCardView";

const STATUS_TONE: Record<string, string> = {
  finished: "ok",
  completed: "ok",
  report: "info",
  failed: "bad",
  error: "bad",
  stopped: "warn",
  cancelled: "warn",
  timeout: "warn",
  max_turns: "warn",
  tool_call_limit: "warn",
  truncated: "warn",
  "lost contact": "warn",
  stalled: "warn",
  "result unknown": "warn",
};

function batchSummaryStatus(jobs: AutomatedJob[]): string {
  if (jobs.some((j) => j.status === "failed")) return "failed";
  const nonOk = jobs.find((j) => j.status !== "finished");
  return nonOk ? nonOk.status : "finished";
}

function resolveJobDescription(job: AutomatedJob, linked?: BackgroundJob): string {
  const explicit = job.description.replace(/\s+/g, " ").trim();
  if (explicit) return explicit;
  const linkedLabel = (linked?.label ?? "").replace(/\s+/g, " ").trim();
  if (linkedLabel) return linkedLabel;
  return "";
}

function TerminalReportId({ job, sessionId, linked, compact }: {
  job: AutomatedJob; sessionId?: string | null; linked?: BackgroundJob; compact?: boolean;
}) {
  const S = useStrings();
  const label = compact ? job.id : `#${job.num} · ${job.id}`;
  if (!sessionId || !linked) return <span className="auto-job-name">{label}</span>;
  return (
    <button type="button" className="auto-job-name" title={`${S.chat.bgTerminals} · ${job.id}`}
            onClick={() => setState({ inspectBackground: { sessionId, pane: "terminals", jobId: job.id } })}>
      {label}<IconExternal />
    </button>
  );
}

export function AutomatedJobDetail({
  job,
  sessionId,
  showHeader,
  onOpenFile,
}: {
  job: AutomatedJob;
  sessionId?: string | null;
  showHeader: boolean;
  onOpenFile?: (path: string) => void;
}) {
  const S = useStrings();
  const bgJobs = useAppState().bgJobsBySession[sessionId ?? ""];
  const linked = useMemo(() => terminalForReceipt(bgJobs, job.id, Number(job.num), job.log), [bgJobs, job]);
  const description = resolveJobDescription(job, linked);
  const svTaskId = extractSupervisionId(job.supervision) || linked?.supervision_task_id || null;
  return (
    <div className="auto-report-job">
      {showHeader && (
        <div className="auto-report-subhead">
          <span className={`auto-job-status ${STATUS_TONE[job.status] ?? "warn"}`}>
            {S.chat.autoStatus[job.status] ?? job.status}
          </span>
          <TerminalReportId job={job} sessionId={sessionId} linked={linked} />
          <span className="auto-job-detail">{job.detail} · {job.elapsed}</span>
          {description && <span className="auto-job-desc">{description}</span>}
        </div>
      )}
      <div className="auto-report-grid">
        {job.command && (
          <>
            <span className="auto-report-key">{S.chat.autoCommand}</span>
            <pre className="step-tool-call auto-report-code">{job.command}</pre>
          </>
        )}
        {job.log && (
          <>
            <span className="auto-report-key">{S.chat.autoLog}</span>
            {onOpenFile ? (
              <button type="button" className="auto-report-link" onClick={() => onOpenFile(job.log)}>
                {job.log}
              </button>
            ) : (
              <code className="auto-report-path">{job.log}</code>
            )}
          </>
        )}
        {(job.supervision || svTaskId) && (
          <>
            <span className="auto-report-key">{S.chat.bgSupervision}</span>
            {sessionId && svTaskId ? (
              <button
                type="button"
                className="auto-report-link"
                title={`${S.chat.bgSupervision} · ${svTaskId}`}
                onClick={() => setState({ inspectBackground: { sessionId, pane: "supervision", taskId: svTaskId } })}
              >
                {job.supervision || svTaskId}
              </button>
            ) : (
              <code className="auto-report-path">{job.supervision || svTaskId}</code>
            )}
          </>
        )}
        {job.tail && (
          <>
            <span className="auto-report-key">{S.chat.autoOutput}</span>
            <ToolResultBox text={job.tail}>
              <pre className="step-pre out">{job.tail}</pre>
            </ToolResultBox>
          </>
        )}
      </div>
    </div>
  );
}

export function SubagentReportCard({ report, ts, updates = [], input: prompt, label, sessionId }: {
  report: SubagentNoticeReport;
  ts?: number;
  input?: string;
  label?: string;
  updates?: { body: string; ts: number }[];
  sessionId?: string | null;
}) {
  const S = useStrings();
  const s = useAppState();
  const [open, setOpen] = useState(false);
  const [archive, setArchive] = useState<SubagentDetail | null>(null);
  const { agentId, runId, status, body } = report;
  const run = sessionId ? s.sessions[sessionId]?.subagents?.find(r => r.agent_id === agentId && r.run_id === runId) : null;
  const saved = archive?.agent_id === agentId && archive.run_id === runId ? archive : null;
  const needsArchive = !saved && (!run || !!run.preview);
  useEffect(() => {
    if (!open || !sessionId || !needsArchive) return;
    const controller = new AbortController();
    void fetchSubagentHistory(sessionId, agentId, runId, controller.signal).then(({ ok, data }) => {
      if (ok && !controller.signal.aborted) setArchive(data);
    });
    return () => controller.abort();
  }, [open, needsArchive, sessionId, agentId, runId]);
  const detail = run ?? saved;
  const input = prompt || detail?.task;
  const output = status === "report" ? body : saved?.response || (!run?.preview && run?.response) || body;
  const preview = (run?.label || label || input || output).slice(0, 180).replace(/\s+/g, " ").trim();
  const ids = `${agentId} · ${runId}`;
  return (
    <div className={"auto-report-card subagent-report" + (open ? " open" : "")}>
      <button type="button" className="auto-report-head" aria-expanded={open} onClick={() => setOpen(v => !v)}>
        <span className="auto-report-title"><span className="auto-report-icon"><IconSubagent /></span>{S.chat.subagentReportLabel}</span>
        <span className={`auto-job-status ${STATUS_TONE[status] ?? "warn"}`}>{S.chat.taskStatus(status)}</span>
        <span className="auto-job-detail preview" title={preview}>{preview}</span>
        {ts != null && <span className="auto-report-ts">{S.chat.msgStamp(ts)}</span>}
        <span className="auto-report-chev"><IconChevronDown /></span>
      </button>
      {detail && sessionId ? (
        <button type="button" className="subagent-ids" title={`${S.chat.bgSubagents} · ${ids}`}
                onClick={() => setState({ inspectBackground: { sessionId, pane: "subagents", run: detail } })}>
          {ids}<IconExternal />
        </button>
      ) : <div className="subagent-ids">{ids}</div>}
      {open && (
        <div className="auto-report-body">
          <div className="auto-report-grid">
            {detail && <>
              <span className="auto-report-key">{S.chat.subagentAgent}</span>
              <code className="auto-report-path">{[detail.subagent_type || detail.agent_name, detail.model_id].filter(Boolean).join(" · ")}</code>
            </>}
            {input && <>
              <span className="auto-report-key">{S.chat.subagentInput}</span>
              <pre className="step-tool-call auto-report-code">{input}</pre>
            </>}
            {updates.length > 0 && <>
              <span className="auto-report-key">{S.chat.taskMessage}</span>
              <details className="subagent-updates">
                <summary>{updates.length} · {S.chat.msgStamp(updates[0].ts)}</summary>
                {updates.map((u, i) => <pre className="step-pre out" key={i}>{u.body}</pre>)}
              </details>
            </>}
            {output && <>
              <span className="auto-report-key">{S.chat.autoOutput}</span>
              <ToolResultBox text={output}><pre className="step-pre out">{output}</pre></ToolResultBox>
            </>}
          </div>
        </div>
      )}
    </div>
  );
}

/** A turn no person wrote — a background command's report, another session's
 *  message — drawn as a quiet system notice on the assistant's side, never as
 *  the user's bubble. The user's queries are the one thing a reader scans for;
 *  a report the agent got is context for the reply under it.
 *
 *  A background report renders inside a single collapsible card: its header
 *  combines label, timestamp, status pill, job id, exit status, and elapsed
 *  time; expanding reveals the full untruncated command, log path, note, and
 *  output tail while dropping the model-only `<automatic_report>` guidance.
 */
export function AutomatedNotice({
  text,
  ts,
  sessionId,
  onOpenFile,
}: {
  text: string;
  ts?: number;
  sessionId?: string | null;
  onOpenFile?: (path: string) => void;
}) {
  const S = useStrings();
  const bgJobs = useAppState().bgJobsBySession[sessionId ?? ""];
  const [open, setOpen] = useState(false);
  const report = useMemo(() => parseAutomatedReport(text), [text]);
  const subagent = useMemo(() => (report ? null : parseSubagentReport(text)), [report, text]);
  if (report) {
    const single = report.jobs.length === 1 ? report.jobs[0] : null;
    const headStatus = single ? single.status : batchSummaryStatus(report.jobs);
    const linkedJobs = report.jobs.map((job) => terminalForReceipt(bgJobs, job.id, Number(job.num), job.log));
    const descriptions = report.jobs.map((job, idx) => resolveJobDescription(job, linkedJobs[idx]));
    const singleDesc = single ? descriptions[0] : "";
    const hasBatchDesc = !single && descriptions.some(Boolean);
    return (
      <div className={"auto-report-card" + (open ? " open" : "")}>
        <div className="auto-report-head terminal-report-head">
          <button type="button" className="auto-report-title" aria-expanded={open}
                  title={singleDesc || undefined}
                  onClick={() => setOpen((v) => !v)}>
            <span className="auto-report-icon"><IconTerminal /></span>
            <span>{S.chat.autoReportLabel}</span>
          </button>
          {ts != null && <span className="auto-report-ts">{S.chat.msgStamp(ts)}</span>}
          <span className={`auto-job-status ${STATUS_TONE[headStatus] ?? "warn"}`}>
            {S.chat.autoStatus[headStatus] ?? headStatus}
          </span>
          {single ? (
            <>
              <TerminalReportId job={single} sessionId={sessionId} linked={linkedJobs[0]} />
              <span className="auto-job-detail">{single.detail} · {single.elapsed}</span>
            </>
          ) : (
            <span className="auto-job-detail">{S.chat.autoJobCount(report.jobs.length)}</span>
          )}
          <span className="auto-report-chev"><IconChevronDown /></span>
          {single && singleDesc && (
            <span className="auto-job-desc" title={singleDesc}>{singleDesc}</span>
          )}
          {!single && !open && <div className={"terminal-report-ids" + (hasBatchDesc ? " with-desc" : "")}>
            {report.jobs.map((job, idx) => {
              const desc = descriptions[idx];
              const idEl = <TerminalReportId key={`${job.id}-${job.num}-${idx}`} job={job} sessionId={sessionId} linked={linkedJobs[idx]} compact />;
              return hasBatchDesc ? (
                <div className="terminal-report-item" key={`${job.id}-${job.num}-${idx}`}>
                  {idEl}
                  {desc && <span className="terminal-report-item-desc" title={desc}>{desc}</span>}
                </div>
              ) : idEl;
            })}
          </div>}
        </div>
        {open && (
          <div className="auto-report-body">
            {report.jobs.map((job, idx) => (
              <AutomatedJobDetail
                key={`${job.id}-${job.num}-${idx}`}
                job={job}
                sessionId={sessionId}
                showHeader={!single}
                onOpenFile={onOpenFile}
              />
            ))}
          </div>
        )}
      </div>
    );
  }
  if (subagent) {
    return <SubagentReportCard key={subagent.runId} report={subagent} ts={ts} sessionId={sessionId} />;
  }
  const nl = text.indexOf("\n");
  const head = (nl < 0 ? text : text.slice(0, nl)).replace(/^\[|\]$/g, "").trim();
  const body = nl < 0 ? "" : text.slice(nl + 1).trim();
  return (
    <div className={"auto-notice" + (open ? " open" : "")}>
      <button type="button" className="auto-notice-head" aria-expanded={open} disabled={!body}
              onClick={() => setOpen((v) => !v)}>
        <span className="auto-notice-icon"><IconTerminal /></span>
        <span className="auto-notice-label">{S.chat.automatedLabel}</span>
        <span className="auto-notice-title" title={head}>{head}</span>
        {ts != null && <span className="auto-notice-ts">{S.chat.msgStamp(ts)}</span>}
        {body && <span className="auto-notice-chev"><IconChevronDown /></span>}
      </button>
      {open && body && <pre className="auto-notice-body">{body}</pre>}
    </div>
  );
}

/**
 * A turn an automation delivered: the job's name and when, with a way to its
 * detail page. The instruction is the job's own (from the catalog); the raw
 * delivered message, which also carries the run's standing guidance for the
 * model, is what folds open when the job is gone.
 */
export function ScheduledRunCard({ job, text, ts }: { job: { id: string; name: string }; text: string; ts?: number }) {
  const S = useStrings();
  const A = S.automation;
  const nav = useNavigate();
  const s = useAppState();
  const [open, setOpen] = useState(false);
  const live = s.cronJobs.find((j) => j.id === job.id);
  const body = live ? live.prompt : text;
  return (
    <div className={"sched-card" + (open ? " open" : "")}>
      <div className="sched-card-head">
        <span className="sched-card-icon"><IconClock /></span>
        <span className="sched-card-label">{A.scheduledRun}</span>
        <span className="sched-card-name" title={job.name}>{live?.name || job.name}</span>
        {ts != null && <span className="sched-card-ts">{S.chat.msgStamp(ts)}</span>}
        {live ? (
          <button type="button" className="sched-card-link" onClick={() => nav(`/automations?task=${encodeURIComponent(job.id)}`)}>
            {A.openAutomation}
          </button>
        ) : (
          <span className="sched-card-gone">{A.automationGone}</span>
        )}
      </div>
      <button type="button" className={"sched-card-body" + (open ? " open" : "")} aria-expanded={open}
              onClick={() => setOpen((v) => !v)}>
        <span>{body}</span>
        <span className="sched-card-chev"><IconChevronDown /></span>
      </button>
    </div>
  );
}
