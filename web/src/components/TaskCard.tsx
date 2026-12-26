import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  IconAlert, IconChevronDown, IconChevronRight, IconClose, IconCopy,
  IconExternal, IconFoldVertical, IconListCheck, IconSpinner, IconSubagent, IconTick, IconUnfoldVertical,
} from "../icons";
import { CopyResultButton, SubagentToolDetailView } from "./ToolResultCardView";
import {
  fetchSubagentHistory, fetchSubagentTrace,
  type SubagentDetail, type SubagentStep, type SubagentTrace, type SubagentTraceItem,
} from "../api";
import { useStrings } from "../i18n";
import { fmtDurationMs, fmtN } from "../lib/format";
import { isLiveSubagent, subagentApproval } from "../lib/backgroundJobs";
import { getState, openSubagentMain, requestOpenSubagentTab, setState, showToast } from "../store";
import { useStickyBody } from "../lib/stickyBody";
import { formatSubagentToolSummary, parseToolArgs } from "../lib/toolDisplay";
import { taskModelLabel, type TaskResult, type Todo } from "../lib/workActivity";

const ChatMarkdown = lazy(() => import("./ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));

type ToolTraceItem = Extract<SubagentTraceItem, { kind: "tool" }>;

function matchTraceTool(
  trace: SubagentTrace | null,
  step: SubagentStep,
  toolOrdinal: number,
): ToolTraceItem | null {
  if (!trace) return null;
  const tools = trace.items.filter((it): it is ToolTraceItem => it.kind === "tool");
  if (step.call_id) {
    const byId = tools.find((t) => t.call_id === step.call_id);
    if (byId) return byId;
  }
  const at = tools[toolOrdinal];
  if (at && at.name === step.name) return at;
  return tools.find((t, idx) => idx >= toolOrdinal && t.name === step.name) ?? null;
}

function SubagentTraceModal({
  title,
  statusLabel,
  tone,
  agent,
  modelLabel,
  agentId,
  runId,
  childSessionId,
  trace,
  loading,
  fallbackInput,
  fallbackReport,
  onOpenThread,
  onClose,
}: {
  title: string;
  statusLabel?: string;
  tone: string;
  agent?: string;
  modelLabel?: string;
  agentId?: string;
  runId?: string;
  childSessionId?: string;
  trace: SubagentTrace | null;
  loading: boolean;
  fallbackInput: string;
  fallbackReport: string;
  onOpenThread?: () => void;
  onClose: () => void;
}) {
  const S = useStrings();
  const [expanded, setExpanded] = useState<Record<number, boolean>>({});
  const items = trace?.items ?? [];
  const toolIndices = useMemo(
    () => items.map((it, idx) => (it.kind === "tool" ? idx : -1)).filter((idx) => idx >= 0),
    [items],
  );
  const allExpanded = toolIndices.length > 0 && toolIndices.every((idx) => expanded[idx] !== false);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [onClose]);

  const toggleAll = () => {
    const next: Record<number, boolean> = {};
    const target = !allExpanded;
    for (const idx of toolIndices) next[idx] = target;
    setExpanded(next);
  };

  const taskText = trace?.task || fallbackInput;
  const finalReport = trace?.response || fallbackReport;
  const resolvedChild = trace?.child_session_id || childSessionId;

  return createPortal(
    <div className="sa-trace-backdrop" role="dialog" aria-modal="true" aria-label={title} onMouseDown={(e) => {
      if (e.target === e.currentTarget) onClose();
    }}>
      <div className="sa-trace-modal">
        <div className="sa-trace-head">
          <div className="sa-trace-head-main">
            <div className="sa-trace-title-row">
              {statusLabel && <span className={"task-status " + tone}>{statusLabel}</span>}
              {agent && <span className="task-agent">{agent}</span>}
              {modelLabel && <span className="task-model">{modelLabel}</span>}
              <span className="sa-trace-title">{title}</span>
            </div>
            <div className="sa-trace-sub">
              {agentId && runId && <span className="task-tag mono">{agentId} · {runId}</span>}
              {resolvedChild && <span className="task-tag mono">{S.chat.taskChildSession}: {resolvedChild}</span>}
            </div>
          </div>
          <div className="sa-trace-head-acts">
            {onOpenThread && (
              <button type="button" className="sa-trace-act-btn" onClick={onOpenThread}>
                <IconSubagent />
                <span>{S.chat.subagentThreadOpen}</span>
              </button>
            )}
            {toolIndices.length > 0 && (
              <button type="button" className="sa-trace-act-btn" onClick={toggleAll}>
                {allExpanded ? <IconFoldVertical /> : <IconUnfoldVertical />}
                <span>{allExpanded ? S.chat.taskCollapseAll : S.chat.taskExpandAll}</span>
              </button>
            )}
            <button type="button" className="ib" aria-label={S.common.close} onClick={onClose}>
              <IconClose />
            </button>
          </div>
        </div>
        <div className="sa-trace-body">
          {taskText && (
            <details className="task-sec sa-trace-sec">
              <summary><span className="task-sec-label">{S.chat.subagentInput}</span></summary>
              <div className="task-brief">{taskText}</div>
            </details>
          )}
          {loading && !trace && <div className="sa-trace-empty">{S.common.loading}</div>}
          {!loading && items.length === 0 && <div className="sa-trace-empty">{S.chat.taskTraceEmpty}</div>}
          {items.length > 0 && (
            <div className="sa-trace-list">
              {items.map((item, idx) => {
                if (item.kind === "thinking") {
                  return (
                    <details key={idx} className="sa-trace-thought">
                      <summary>{S.chat.thinking}</summary>
                      <pre className="sa-trace-pre">{item.text}</pre>
                    </details>
                  );
                }
                if (item.kind === "input") {
                  return (
                    <div key={idx} className="sa-th-user-msg is-followup">
                      <div className="sa-th-msg-label">{S.chat.subagentFollowupInput}</div>
                      <div className="sa-th-user-bubble">{item.text}</div>
                    </div>
                  );
                }
                if (item.kind === "assistant") {
                  return (
                    <div key={idx} className="sa-trace-msg">
                      <Suspense fallback={<pre className="sa-trace-pre">{item.text}</pre>}>
                        <ChatMarkdown text={item.text} streaming={false} />
                      </Suspense>
                    </div>
                  );
                }
                const isOpen = expanded[idx] !== false;
                const st = item.status;
                const parsedArgs = parseToolArgs(item.args);
                const itemSummary = formatSubagentToolSummary(item.name, parsedArgs, "");
                return (
                  <div key={idx} className="sa-trace-tool" data-state={st}>
                    <button
                      type="button"
                      className="sa-trace-tool-head"
                      aria-expanded={isOpen}
                      title={itemSummary ? `${item.name} ${itemSummary}` : item.name}
                      onClick={() => setExpanded((prev) => ({ ...prev, [idx]: !isOpen }))}
                    >
                      <span className="sa-trace-chev">{isOpen ? <IconChevronDown /> : <IconChevronRight />}</span>
                      <span className="task-step-mark">
                        {st === "running" ? <IconSpinner /> : st === "error" ? <IconAlert /> : <IconTick />}
                      </span>
                      <span className="task-step-name">{item.name}</span>
                      {itemSummary && <span className="sa-trace-tool-sum">{itemSummary}</span>}
                      {item.exit_code != null && item.exit_code !== 0 && (
                        <span className="task-tag">exit {item.exit_code}</span>
                      )}
                      {item.elapsed_ms != null && <span className="task-num">{fmtDurationMs(item.elapsed_ms)}</span>}
                    </button>
                    {isOpen && (
                      <div className="sa-trace-tool-body">
                        <SubagentToolDetailView
                          name={item.name}
                          argsStr={item.args}
                          result={item.result}
                          diff={item.diff}
                          isError={item.status === "error"}
                          running={st === "running"}
                          exitCode={item.exit_code}
                          headerSummary={itemSummary}
                        />
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
          {finalReport && (
            <details className="task-sec task-report sa-trace-sec" open>
              <summary className="task-report-summary">
                <span className="task-summary-main">
                  <span className="task-sec-label">{S.chat.taskReport}</span>
                </span>
                <CopyResultButton text={finalReport} />
              </summary>
              <div className="task-report-body">
                <Suspense fallback={<pre className="markdown-fallback">{finalReport}</pre>}>
                  <ChatMarkdown text={finalReport} streaming={false} />
                </Suspense>
              </div>
            </details>
          )}
        </div>
      </div>
    </div>,
    document.body,
  );
}

function TaskSteps({
  steps,
  active,
  omitted,
  canLoadTrace,
  trace,
  traceLoading,
  onEnsureTrace,
  onOpenFullTrace,
}: {
  steps: SubagentStep[];
  active: boolean;
  omitted: number;
  canLoadTrace: boolean;
  trace: SubagentTrace | null;
  traceLoading: boolean;
  onEnsureTrace: () => void;
  onOpenFullTrace?: () => void;
}) {
  const S = useStrings();
  const [open, setOpen] = useState(true);
  const [expandedSeqs, setExpandedSeqs] = useState<Record<number, boolean>>({});
  const body = useStickyBody(open, active);

  const toggleStep = (seq: number) => {
    setExpandedSeqs((prev) => {
      const next = !prev[seq];
      if (next && canLoadTrace && !trace && !traceLoading) onEnsureTrace();
      return { ...prev, [seq]: next };
    });
  };

  let toolIdx = -1;
  return (
    <details className="task-sec task-history" open={open} onToggle={e => setOpen(e.currentTarget.open)}>
      <summary className="task-sec-summary-row">
        <span className="task-summary-main">
          <span className="task-sec-label">{S.chat.taskSteps}</span>
          <span className="task-sec-n">{steps.length + omitted}</span>
        </span>
        {onOpenFullTrace && (
          <button
            type="button"
            className="task-sec-action"
            onClick={(e) => {
              e.preventDefault();
              e.stopPropagation();
              onOpenFullTrace();
            }}
          >
            <span>{S.chat.taskFullProcess}</span>
            <IconExternal />
          </button>
        )}
      </summary>
      <div className="task-steps" ref={body.bodyRef} {...body.handlers}>
        <div ref={body.contentRef}>
          {omitted > 0 && <div className="task-steps-more">{S.chat.taskStepsMore(omitted)}</div>}
          {steps.map(step => {
            const state = step.status === "running" && !active ? "interrupted" : step.status;
            const title = step.kind === "input" ? S.chat.subagentFollowupInput
              : step.kind === "message" ? S.chat.taskMessage : step.name;
            const isTool = step.kind === "tool";
            if (isTool) toolIdx += 1;
            const matched = isTool ? matchTraceTool(trace, step, toolIdx) : null;
            const isExpanded = isTool && !!expandedSeqs[step.seq];
            const displayInfo = matched && step.name
              ? formatSubagentToolSummary(step.name, parseToolArgs(matched.args), step.info)
              : step.info;
            return (
              <div className={"task-step" + (isExpanded ? " expanded" : "")} data-state={state} data-kind={step.kind} key={step.seq}>
                <div className="task-step-row">
                  <span className="task-step-mark" title={state && S.chat.taskStatus(state)}>
                    {state === "running" ? <IconSpinner /> : state === "completed" ? <IconTick />
                      : state === "error" || state === "interrupted" ? <IconAlert /> : null}
                  </span>
                  {isTool ? (
                    <button
                      type="button"
                      className="task-step-btn"
                      aria-expanded={isExpanded}
                      title={displayInfo}
                      onClick={() => toggleStep(step.seq)}
                    >
                      <span className="task-step-name">{title}</span>
                      <span className="task-step-info">{displayInfo}</span>
                    </button>
                  ) : (
                    <div className="task-step-body">
                      <span className="task-step-name">{title}</span>
                      <span className="task-step-info">{step.info}</span>
                    </div>
                  )}
                  {step.elapsed_ms != null && <span className="task-num">{fmtDurationMs(step.elapsed_ms)}</span>}
                </div>
                {isExpanded && (
                  <div className="task-step-detail">
                    {traceLoading && !matched ? (
                      <div className="task-step-detail-muted">{S.common.loading}</div>
                    ) : matched ? (
                      <SubagentToolDetailView
                        name={matched.name}
                        argsStr={matched.args}
                        result={matched.result}
                        diff={matched.diff}
                        isError={matched.status === "error"}
                        running={state === "running"}
                        exitCode={matched.exit_code}
                        headerSummary={displayInfo}
                      />
                    ) : (
                      <div className="task-step-block">
                        <div className="task-step-block-head">
                          <span>{title}</span>
                          {step.info && <CopyResultButton text={step.info} />}
                        </div>
                        <pre className="task-step-pre">{step.info || S.chat.taskStepNoDetails}</pre>
                      </div>
                    )}
                  </div>
                )}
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
  const report = saved?.response || result?.result || (result?.error ? "" : detail?.response) || "";
  const [trace, setTrace] = useState<SubagentTrace | null>(null);
  const [traceLoading, setTraceLoading] = useState(false);
  const [traceModalOpen, setTraceModalOpen] = useState(false);
  const traceReqRef = useRef<AbortController | null>(null);
  const canLoadTrace = Boolean(sessionId && agentId && runId);

  useEffect(() => {
    setTrace(null);
    setTraceLoading(false);
    traceReqRef.current?.abort();
    traceReqRef.current = null;
    return () => {
      traceReqRef.current?.abort();
    };
  }, [sessionId, agentId, runId]);

  const ensureTrace = (force = false) => {
    if (!sessionId || !agentId || !runId) return;
    if (!force && (trace || traceLoading)) return;
    traceReqRef.current?.abort();
    const controller = new AbortController();
    traceReqRef.current = controller;
    setTraceLoading(true);
    void fetchSubagentTrace(sessionId, agentId, runId, controller.signal)
      .then(({ ok, data }) => {
        if (!controller.signal.aborted && ok && data) setTrace(data);
      })
      .finally(() => {
        if (!controller.signal.aborted) setTraceLoading(false);
      });
  };

  const openFullTrace = () => {
    setTraceModalOpen(true);
    ensureTrace(active);
  };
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
    if (navigator.clipboard?.writeText) {
      void navigator.clipboard.writeText(value).then(() => showToast(S.common.copied)).catch(() => {});
    }
  };
  const idsPreview = agentId && runId ? `${agentId} · ${runId}` : (runId || "");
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
      </div>
      {!inBackgroundPanel && runId && (
        <details className="task-sec task-ids">
          <summary>
            <span className="task-sec-label">{S.chat.taskRunId}</span>
            {idsPreview && <span className="task-report-preview mono">{idsPreview}</span>}
          </summary>
          <div className="task-id-body">
            {linkRun && sessionId && agentId
              ? <SubagentRunLink sessionId={sessionId} agentId={agentId} runId={runId} detail={detail ?? undefined} />
              : <span className="task-run">{idsPreview}</span>}
            {result?.childSessionId && (
              <span className="task-tag" title={result.childSessionId}>
                <span>{S.chat.taskChildSession}</span>
                <code className="task-tag-code">{result.childSessionId}</code>
                <button type="button" className="task-tag-copy" aria-label={S.common.copy} onClick={() => copy(result.childSessionId!)}>
                  <IconCopy />
                </button>
              </span>
            )}
            {sessionId && agentId && (
              <>
                <button
                  type="button"
                  className="task-sec-action"
                  onClick={() => openSubagentMain(sessionId, agentId, {
                    label: detail?.label || inputPrompt.split("\n", 1)[0] || agent || agentId,
                    runId: runId ?? null,
                  })}
                >
                  <IconSubagent />
                  <span>{S.chat.subagentThreadOpenMain}</span>
                </button>
                <button
                  type="button"
                  className="task-sec-action"
                  onClick={() => requestOpenSubagentTab(sessionId, agentId, {
                    label: detail?.label || inputPrompt.split("\n", 1)[0] || agent || agentId,
                    runId: runId ?? null,
                  })}
                >
                  <span>{S.chat.subagentThreadOpen}</span>
                </button>
              </>
            )}
            {canLoadTrace && (
              <button type="button" className="task-sec-action" onClick={openFullTrace}>
                <span>{S.chat.taskFullProcess}</span>
                <IconExternal />
              </button>
            )}
          </div>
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
      {steps.length > 0 && (
        <TaskSteps
          steps={[...earlier, ...steps]}
          active={active}
          omitted={Math.max(0, (detail?.omitted ?? result?.stepsTruncated ?? 0) - earlier.length)}
          canLoadTrace={canLoadTrace}
          trace={trace}
          traceLoading={traceLoading}
          onEnsureTrace={() => ensureTrace(false)}
          onOpenFullTrace={canLoadTrace ? openFullTrace : undefined}
        />
      )}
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
      {traceModalOpen && (
        <SubagentTraceModal
          title={S.chat.taskTraceTitle}
          statusLabel={status ? (waiting ? [S.chat.approvalWaiting, waiting.name].filter(Boolean).join(" · ") : S.chat.taskStatus(status)) : undefined}
          tone={tone}
          agent={agent}
          modelLabel={modelLabel}
          agentId={agentId}
          runId={runId}
          childSessionId={result?.childSessionId}
          trace={trace}
          loading={traceLoading}
          fallbackInput={inputPrompt}
          fallbackReport={report}
          onOpenThread={sessionId && agentId ? () => {
            setTraceModalOpen(false);
            requestOpenSubagentTab(sessionId, agentId, {
              label: detail?.label || inputPrompt.split("\n", 1)[0] || agent || agentId,
              runId: runId ?? null,
            });
          } : undefined}
          onClose={() => setTraceModalOpen(false)}
        />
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
