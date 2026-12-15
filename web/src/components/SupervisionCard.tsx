import { useMemo, useState } from "react";
import type { BackgroundJob, SupervisionTask } from "../api";
import { useStrings } from "../i18n";
import { IconChevronDown, IconExternal } from "../icons";
import { monitorRows, supervisionEvents } from "../lib/backgroundJobs";
import { fmtRunDuration } from "../lib/format";

const emptyJobs = new Map<string, BackgroundJob>();

/** With no jobs or clock this is a read-only snapshot from a past tool call. */
export function SupervisionCard({ task, jobs = emptyJobs, now, onLog }: {
  task: SupervisionTask;
  jobs?: ReadonlyMap<string, BackgroundJob>;
  now?: number;
  onLog?: (path: string) => void;
}) {
  const { chat: t } = useStrings();
  const [open, setOpen] = useState(false);
  const [allEvents, setAllEvents] = useState(false);
  const events = useMemo(() => supervisionEvents(task), [task]);
  const rows = monitorRows(task, jobs);
  const monitorIds = task.monitors.map(m => m.id).filter(Boolean);
  const done = rows.filter(r => r.status === "completed").length;
  const problem = rows.find(r => r.status && ["failed", "killed", "lost", "stalled", "unknown", "stop_unknown", "unwatched"].includes(r.status));
  const latest = events[0];
  const review = task.status === "running" && task.next_review_at_ms > 0 ? task.next_review_at_ms : 0;
  const due = review && now && now >= review;
  const stamp = (ms: number) => new Date(ms).toLocaleString(document.documentElement.lang || undefined, {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false,
  });
  return (
    <div className="sv-item">
      <button className="sv-row" type="button" aria-expanded={open} onClick={() => setOpen(v => !v)}>
        <span className={"sv-dot " + task.status} aria-hidden />
        <span className="sv-main">
          <span className="sv-heading">
            <span className="sv-title" title={task.name}>{task.name}</span>
            <span className={"sv-state " + task.status}>{t.svStatus[task.status]}</span>
          </span>
          <span className="sv-meta">
            <span>{t.svProgress(done, rows.length)}</span>
            {monitorIds.length > 0 && (
              <code className="sv-ids" title={monitorIds.join(", ")}>{monitorIds.join(" · ")}</code>
            )}
            {problem?.status && (
              <span className="sv-alert">
                {monitorIds.length > 1 ? `${problem.monitor.id} · ${t.bgStatus[problem.status]}` : t.bgStatus[problem.status]}
              </span>
            )}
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
        {rows.map(({ monitor, job, status }) => {
          const sample = job?.telemetry;
          const label = monitor.label || job?.label || monitor.id;
          const description = job?.label !== label && job?.label !== job?.command ? job?.label : null;
          const total = sample?.total;
          const count = sample?.completed;
          return (
            <div key={monitor.id} className="sv-monitor">
              <div className="sv-heading">
                <span className="sv-title" title={label}>{label}</span>
                <span className={"bg-status " + status}>{status ? t.bgStatus[status] : t.svUnavailable}</span>
                {onLog && job?.log_path && <button type="button" className="bg-panel-btn"
                  aria-label={`${t.bgOpenLog} ${monitor.id}`} title={t.bgOpenLogTip} onClick={() => onLog(job.log_path!)}>
                  <IconExternal />{t.bgOpenLog}
                </button>}
              </div>
              {description && <p className="sv-goal">{description}</p>}
              <div className="sv-facts">
                {label !== monitor.id && <code>{monitor.id}</code>}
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
        })}
        {events.length > 0 && <>
          <div className="sv-events-title">{t.svEvents}</div>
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
