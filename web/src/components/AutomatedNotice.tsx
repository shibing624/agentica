import { useMemo, useState } from "react";
import { useNavigate } from "react-router";
import { IconChevronDown, IconClock, IconTerminal } from "../icons";
import { useStrings } from "../i18n";
import { useAppState } from "../store";
import { parseAutomatedReport, type AutomatedJob } from "../lib/automatedReport";

const STATUS_TONE: Record<string, string> = {
  finished: "ok",
  failed: "bad",
  stopped: "warn",
  "lost contact": "warn",
  stalled: "warn",
  "result unknown": "warn",
};

function batchSummaryStatus(jobs: AutomatedJob[]): string {
  if (jobs.some((j) => j.status === "failed")) return "failed";
  const nonOk = jobs.find((j) => j.status !== "finished");
  return nonOk ? nonOk.status : "finished";
}

function AutomatedJobDetail({
  job,
  showHeader,
  onOpenFile,
}: {
  job: AutomatedJob;
  showHeader: boolean;
  onOpenFile?: (path: string) => void;
}) {
  const S = useStrings();
  return (
    <div className="auto-report-job">
      {showHeader && (
        <div className="auto-report-subhead">
          <span className={`auto-job-status ${STATUS_TONE[job.status] ?? "warn"}`}>
            {S.chat.autoStatus[job.status] ?? job.status}
          </span>
          <span className="auto-job-name">#{job.num} · {job.id}</span>
          <span className="auto-job-detail">{job.detail} · {job.elapsed}</span>
        </div>
      )}
      <div className="auto-report-grid">
        {job.command && (
          <>
            <span className="auto-report-key">{S.chat.autoCommand}</span>
            <pre className="auto-report-code">{job.command}</pre>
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
        {job.note && (
          <>
            <span className="auto-report-key">{S.chat.autoNote}</span>
            <div className="auto-report-note">{job.note}</div>
          </>
        )}
        {job.tail && (
          <>
            <span className="auto-report-key">{S.chat.autoOutput}</span>
            <pre className="auto-report-output">{job.tail}</pre>
          </>
        )}
      </div>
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
  onOpenFile,
}: {
  text: string;
  ts?: number;
  onOpenFile?: (path: string) => void;
}) {
  const S = useStrings();
  const [open, setOpen] = useState(false);
  const report = useMemo(() => parseAutomatedReport(text), [text]);
  if (report) {
    const single = report.jobs.length === 1 ? report.jobs[0] : null;
    const headStatus = single ? single.status : batchSummaryStatus(report.jobs);
    return (
      <div className={"auto-report-card" + (open ? " open" : "")}>
        <button type="button" className="auto-report-head" aria-expanded={open}
                onClick={() => setOpen((v) => !v)}>
          <span className="auto-report-title">
            <span className="auto-report-icon"><IconTerminal /></span>
            <span>{S.chat.autoReportLabel}</span>
          </span>
          {ts != null && <span className="auto-report-ts">{S.chat.msgStamp(ts)}</span>}
          <span className={`auto-job-status ${STATUS_TONE[headStatus] ?? "warn"}`}>
            {S.chat.autoStatus[headStatus] ?? headStatus}
          </span>
          {single ? (
            <>
              <span className="auto-job-name">#{single.num} · {single.id}</span>
              <span className="auto-job-detail">{single.detail} · {single.elapsed}</span>
            </>
          ) : (
            <span className="auto-job-detail">{S.chat.autoJobCount(report.jobs.length)}</span>
          )}
          <span className="auto-report-chev"><IconChevronDown /></span>
        </button>
        {open && (
          <div className="auto-report-body">
            {report.jobs.map((job, idx) => (
              <AutomatedJobDetail
                key={`${job.id}-${job.num}-${idx}`}
                job={job}
                showHeader={!single}
                onOpenFile={onOpenFile}
              />
            ))}
          </div>
        )}
      </div>
    );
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
