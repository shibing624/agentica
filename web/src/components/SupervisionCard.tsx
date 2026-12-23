import { useEffect, useMemo, useState, type RefObject } from "react";
import type { BackgroundJob, SubagentDetail, SubagentRun, SupervisionTask } from "../api";
import { useStrings } from "../i18n";
import { IconChevronDown, IconExternal } from "../icons";
import {
  type MonitorRow, monitorRows, partitionMonitorRows, pickSupervisionAlert, supervisionEvents,
} from "../lib/backgroundJobs";
import { fmtRunDuration } from "../lib/format";

const emptyJobs = new Map<string, BackgroundJob>();
const SETTLED_PREVIEW = 3;

/** With no jobs or clock this is a read-only snapshot from a past tool call. */
export function SupervisionCard({
  task,
  jobs = emptyJobs,
  subagents,
  now,
  defaultOpen = false,
  rowRef,
  onLog,
  onInspectTerminal,
  onInspectSubagent,
}: {
  task: SupervisionTask;
  jobs?: ReadonlyMap<string, BackgroundJob>;
  subagents?: ReadonlyArray<SubagentRun>;
  now?: number;
  defaultOpen?: boolean;
  rowRef?: RefObject<HTMLButtonElement | null>;
  onLog?: (path: string) => void;
  onInspectTerminal?: (jobId: string) => void;
  onInspectSubagent?: (run: SubagentDetail) => void;
}) {
  const { chat: t } = useStrings();
  const [open, setOpen] = useState(defaultOpen);
  const [allSettled, setAllSettled] = useState(false);
  const [allEvents, setAllEvents] = useState(false);
  useEffect(() => {
    if (defaultOpen) setOpen(true);
  }, [defaultOpen]);
  const events = useMemo(() => supervisionEvents(task), [task]);
  const rows = useMemo(() => monitorRows(task, jobs, subagents), [task, jobs, subagents]);
  const { active: activeRows, settled: settledRows } = useMemo(() => partitionMonitorRows(rows), [rows]);
  const done = rows.filter(r => r.status === "completed").length;
  const problem = useMemo(() => pickSupervisionAlert(rows, task.status), [rows, task.status]);
  const latest = events[0];
  const review = task.status === "running" && task.next_review_at_ms > 0 ? task.next_review_at_ms : 0;
  const due = review && now && now >= review;
  const stamp = (ms: number) => new Date(ms).toLocaleString(document.documentElement.lang || undefined, {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false,
  });
  const statusText = (s?: string) => (s ? (t.bgStatus[s as keyof typeof t.bgStatus] || t.taskStatus(s)) : t.svUnavailable);
  const renderMonitorRow = ({ monitor, job, subagent, status }: MonitorRow) => {
    const sample = job?.telemetry;
    const subLabel = subagent?.label || subagent?.task?.split("\n", 1)[0] || subagent?.agent_name;
    const label = monitor.label || job?.label || subLabel || monitor.id;
    const description = job?.label !== label && job?.label !== job?.command ? job?.label : null;
    const total = sample?.total;
    const count = sample?.completed;
    const canJumpTerminal = Boolean(job && onInspectTerminal);
    const canJumpSubagent = Boolean(subagent && onInspectSubagent);
    const idBadge = canJumpTerminal ? (
      <button type="button" className="sv-link-chip" title={`${t.bgTerminals} · ${monitor.id}`}
        onClick={() => onInspectTerminal!(job!.id)}>
        <code>{monitor.id}</code><IconExternal />
      </button>
    ) : canJumpSubagent ? (
      <button type="button" className="sv-link-chip" title={`${t.bgSubagents} · ${monitor.id}`}
        onClick={() => onInspectSubagent!(subagent!)}>
        <code>{monitor.id}</code><IconExternal />
      </button>
    ) : label !== monitor.id ? <code>{monitor.id}</code> : null;
    return (
      <div key={monitor.id} className="sv-monitor">
        <div className="sv-heading">
          <span className="sv-title" title={label}>{label}</span>
          <span className={"bg-status " + (status || "")}>{statusText(status)}</span>
          {onLog && job?.log_path && <button type="button" className="bg-panel-btn"
            aria-label={`${t.bgOpenLog} ${monitor.id}`} title={t.bgOpenLogTip} onClick={() => onLog(job.log_path!)}>
            <IconExternal />{t.bgOpenLog}
          </button>}
        </div>
        {description && <p className="sv-goal">{description}</p>}
        <div className="sv-facts">
          {idBadge}
          {monitor.kind === "subagent" && <span className="bg-kind">{t.bgSubagents}</span>}
          {job?.exit_code != null && job.exit_code !== 0 && <code>{t.bgExitCode(job.exit_code)}</code>}
          {count != null && <span>{count}{total != null && total > 0 ? ` / ${total}` : ""}</span>}
          {status === "running" && sample?.eta_seconds != null && sample.eta_seconds > 0 && (
            <span>{t.svEta(fmtRunDuration(sample.eta_seconds * 1000, t.runDurationUnits))}</span>
          )}
          {sample?.heartbeat ? <span>{t.svSample} {stamp(sample.heartbeat * 1000)}</span> : null}
        </div>
        {total != null && total > 0 && count != null && (
          <progress aria-label={label} value={count} max={total} />
        )}
        {!sample && job?.progress && <div className="bg-progress" title={job.progress}>{job.progress}</div>}
      </div>
    );
  };
  const totalEventsCount = Math.max(task.total_events ?? 0, task.events.length);
  return (
    <div className="sv-item">
      <button className="sv-row" type="button" ref={rowRef} aria-expanded={open} onClick={() => setOpen(v => !v)}>
        <span className={"sv-dot " + task.status} aria-hidden />
        <span className="sv-main">
          <span className="sv-heading">
            <span className="sv-title" title={task.name}>{task.name}</span>
            <span className={"sv-state " + task.status}>{t.svStatus[task.status]}</span>
          </span>
          <span className="sv-meta">
            <span>{t.svProgress(done, rows.length)}</span>
            {problem?.status && <span className="sv-alert">{problem.monitor.id} · {statusText(problem.status)}</span>}
            {!problem && due ? <span className="sv-alert">{t.svDue}</span> : null}
            {!problem && !due && latest && <span>{t.svEvent[latest.kind] || latest.kind}</span>}
          </span>
        </span>
        <span className={"bg-chev-box" + (open ? " open" : "")}><IconChevronDown /></span>
      </button>
      {open && <div className="sv-detail">
        <p className="sv-goal">{task.goal}</p>
        <div className="sv-facts">
          <span>{t.svNotify[task.notify] || task.notify}</span>
          {review > 0 && <span className={due ? "sv-alert" : ""}>{t.svReview} {stamp(review)}</span>}
          <code>{task.id}</code>
        </div>
        {activeRows.length > 0 && <>
          {settledRows.length > 0 && <div className="sv-events-title">{t.svActiveMonitors(activeRows.length)}</div>}
          {activeRows.map(renderMonitorRow)}
        </>}
        {settledRows.length > 0 && <>
          <div className="sv-events-title">{t.svSettledMonitors(settledRows.length)}</div>
          {settledRows.slice(0, allSettled ? settledRows.length : SETTLED_PREVIEW).map(renderMonitorRow)}
          {settledRows.length > SETTLED_PREVIEW && <button className="sv-more" type="button" onClick={() => setAllSettled(!allSettled)}>
            {allSettled ? t.showLessSessions : t.showMore(settledRows.length - SETTLED_PREVIEW)}
          </button>}
        </>}
        {events.length > 0 && <>
          <div className="sv-events-title">
            {t.svEvents}{totalEventsCount > task.events.length ? ` (${totalEventsCount})` : ""}
          </div>
          <ol className="sv-events">
            {events.slice(0, allEvents ? events.length : 4).map(e => (
              <li key={e.id}>
                <time>{stamp(e.at_ms)}</time>
                <div>{t.svEvent[e.kind] || e.kind}{e.monitor_id && <code> · {e.monitor_id}</code>}
                  {e.summary && <p>{e.summary}</p>}
                </div>
              </li>
            ))}
          </ol>
          {events.length > 4 && <button className="sv-more" type="button" onClick={() => setAllEvents(!allEvents)}>
            {allEvents ? t.showLessSessions : t.showMore(events.length - 4)}
          </button>}
        </>}
      </div>}
    </div>
  );
}
