import { lazy, Suspense, useEffect, useMemo, useRef, useState, type JSX } from "react";
import { useNavigate } from "react-router";
import { fmtDurationMs } from "../lib/format";
import { isLiveJob, isLiveSubagent, jobDuration, parseBackgroundStart, subagentApproval, supervisionSnapshots, terminalForReceipt } from "../lib/backgroundJobs";
import { SupervisionCard } from "./SupervisionCard";
import { normalizeMentionedPath } from "../lib/filePath";
import { workSummary, type MsgPart } from "../lib/msgParts";
import * as api from "../api";
import { splitExternalTarget } from "../lib/filePath";
import { formatToolDisplay, layoutToolDisplay, parseToolArgs, toolImageSources } from "../lib/toolDisplay";
import {
  analyzingDetail, diffStats, doneTitle, firstLine, groupCategories, latestCompletedParagraphFirstLine, parseShellOutput,
  parseTaskResult, parseTodos, runningTool, taskRunFor, type TaskResult,
  todoProgress, toolCategory, toolResultPreview, toolResultTone, type Category,
} from "../lib/workActivity";
import { cardCounts, parseToolResultCard, type ToolResultCard } from "../lib/toolResultCards";
import { CopyResultButton, TerminalCard, ToolDiff, ToolResultBox, ToolResultCardView } from "./ToolResultCardView";
import { CopyIconButton } from "./CopyButton";
import {
  IconBook, IconBrain, IconChevronDown, IconFile, IconGlobe, IconListCheck, IconPencil, IconSearch,
  IconExternal, IconSpinner, IconTerminal, IconTime, IconUser, IconSubagent,
} from "../icons";
import { getState, setState, type ApprovalDecision, type ApprovalRequest } from "../store";
import { useStrings } from "../i18n";
import { extractSupervisionId } from "../lib/automatedReport";
import { ImageGalleryProvider, PreviewableImage } from "./ImageLightbox";
import { parseSkillTurn } from "../lib/skillInvocation";
import type { ChatFileContext } from "./ChatFileLink";
import type { InlineFileMentionResolver } from "../lib/messageFiles";
import { SkillTurn } from "./MessageExtras";
import { invocableSkills } from "./SlashMenu";
import { SubagentRunLink, TaskCard, TodoList } from "./TaskCard";
import { useStickyBody } from "../lib/stickyBody";

const ChatMarkdown = lazy(() => import("./ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));

function thinkLabel(
  streaming: boolean,
  S: { chat: { thinking: string; thinkingNow: string; stopping: string; reconnecting: string; preparingAttachments: string } },
  idle: string = S.chat.thinkingNow,
): string {
  if (!streaming) return S.chat.thinking;
  const st = getState();
  const live = st.streams[st.curSess || ""];
  if (live?.cancelling) return S.chat.stopping;
  if (live?.reconnecting) return S.chat.reconnecting;
  if (live?.preparing) return S.chat.preparingAttachments;
  return idle;
}

const CATEGORY_ICON: Record<Category, () => JSX.Element> = {
  thinking: IconBrain, read: IconFile, search: IconSearch, edit: IconPencil, write: IconPencil,
  commands: IconTerminal, webSearch: IconGlobe, webFetch: IconGlobe, subagents: IconSubagent,
  plan: IconListCheck, questions: IconUser, tools: IconBook,
};

function CategoryIcon({ cat }: { cat: Category }) {
  const I = CATEGORY_ICON[cat];
  return <I />;
}

function sessionCwd(): string {
  const st = getState();
  const cur = st.curSess ? st.sessions[st.curSess] : null;
  return (cur && cur.dir) || st.serverDir || "";
}

function isErrorResult(text: string): boolean {
  return text.startsWith("Error: ");
}

/** One-line description of a call: what it touched, not its JSON. */
function toolSummary(part: Extract<MsgPart, { kind: "tool" }>, S: ReturnType<typeof useStrings>): string {
  const args = parseToolArgs(part.argsStr);
  if (part.name === "supervise") {
    const action = String(args.action ?? "");
    const detail = action === "event" ? S.chat.svEvent[String(args.kind)]
      : action === "update" ? S.chat.svStatus[args.status as api.SupervisionTask["status"]] : "";
    return [
      S.chat.svAction[action] || action,
      args.name || args.task_id,
      args.monitor_id,
      detail,
      args.label || args.summary || args.search,
    ].filter(Boolean).join(" · ");
  }
  if (part.name === "task") return firstLine(String(args.description || args.prompt || ""));
  if (part.name === "write_todos") {
    const p = todoProgress(parseTodos(args));
    if (!p.total) return "";
    return S.chat.todoProgress(p.done, p.total) + (p.active ? " · " + p.active.content : "");
  }
  if (part.name === "execute" || part.name === "bash" || part.name === "shell") {
    const desc = firstLine(String(args.description ?? ""));
    if (desc) return desc;
  }
  const display = formatToolDisplay(part.name, args, sessionCwd());
  if (part.name === "execute") return display.replace(/\s+/g, " ").trim();
  return firstLine(layoutToolDisplay(part.name, display).header || display);
}

/**
 * A run of thinking and tool calls between two pieces of answer text
 * (deepseek-harness `detailed` style): one folded line naming what the run did
 * — the current step while it runs, the top three categories once settled —
 * that opens to the full rows. An open body scrolls on its own and follows its
 * tail while the run is still producing rows.
 */
export function WorkGroup({
  items,
  isLast,
  live = false,
  pendingToolCallId,
  onOpenFile,
  fileContext,
  fileMentions,
}: {
  items: MsgPart[];
  isLast: boolean;
  live?: boolean;
  pendingToolCallId?: string;
  onOpenFile?: (path: string) => void;
  fileContext?: ChatFileContext;
  fileMentions?: InlineFileMentionResolver;
}) {
  const S = useStrings();
  const { running: unfinished } = workSummary(items, Date.now(), live);
  // The tail group of a live turn stays "running" between tool batches too:
  // the turn is waiting on the next LLM step, which reads as analysing.
  const running = live && (unfinished || isLast);
  const containsPending = !!pendingToolCallId && items.some(
    (p) => p.kind === "tool" && p.toolCallId === pendingToolCallId,
  );
  // Second level of the process (dsh): folded to one line until clicked,
  // except while one of its tools waits on approval.
  const [open, setOpen] = useState(containsPending);
  const userToggled = useRef(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const [, tick] = useState(0);
  const body = useStickyBody(open, running);

  useEffect(() => {
    if (!userToggled.current && containsPending) setOpen(true);
  }, [containsPending]);

  useEffect(() => {
    if (!live) return;
    const id = window.setInterval(() => tick((n) => n + 1), 250);
    return () => window.clearInterval(id);
  }, [live]);

  const rows = items.map((p, i) => {
    if (p.kind === "think") {
      const streamingThink = p.ms == null && running;
      if (!streamingThink && !p.text.trim()) return null;
      return (
        <ThinkRow
          key={i}
          part={p}
          streaming={streamingThink}
          onOpenFile={onOpenFile}
          fileContext={fileContext}
          fileMentions={fileMentions}
        />
      );
    }
    if (p.kind === "tool") {
      return (
        <ToolRow
          key={p.toolCallId || i}
          part={p}
          live={live}
          awaitingApproval={!!pendingToolCallId && p.toolCallId === pendingToolCallId}
          onOpenFile={onOpenFile}
        />
      );
    }
    return null;
  });

  // Keep the background link visible without a second disclosure for a lone step.
  if (items.length === 1 && items[0].kind === "tool") {
    const { name, argsStr } = items[0];
    if (toolCategory(name) === "subagents" || name === "wait" || (name === "execute" && parseToolArgs(argsStr).background === true)) return rows[0];
  }

  // dsh standard mode: a live group is one folded line — the current step's
  // category plus its detail (tool argument or latest thought) — and opens
  // to the full rows on click.
  let title: string;
  let summary = "";
  let icon: JSX.Element;
  if (running) {
    const tool = unfinished ? runningTool(items) : undefined;
    if (tool) {
      const cat = toolCategory(tool.name);
      title = tool.name === "supervise" ? S.chat.bgSupervision : S.chat.actRunning[cat];
      summary = toolSummary(tool, S);
      icon = tool.name === "supervise" ? <IconTime /> : <CategoryIcon cat={cat} />;
    } else {
      title = thinkLabel(true, S, S.chat.analyzingNow);
      summary = analyzingDetail(items, (t) => toolSummary(t, S));
      icon = <IconBrain />;
    }
  } else if (items.length === 1 && items[0].kind === "tool" && items[0].name === "supervise") {
    title = S.chat.bgSupervision;
    summary = toolSummary(items[0], S);
    icon = <IconTime />;
  } else {
    title = doneTitle(items, S.chat);
    icon = <CategoryIcon cat={groupCategories(items)[0] || "thinking"} />;
  }

  const groupImages = !open ? collectGroupImages(items) : [];

  return (
    <div ref={rootRef} className={"wg" + (running ? " running" : "") + (open ? " open" : "")}>
      <button
        type="button"
        className="wg-head"
        aria-expanded={open}
        onClick={() => {
          const willClose = open;
          userToggled.current = true;
          setOpen((v) => !v);
          if (willClose) requestAnimationFrame(() => rootRef.current?.scrollIntoView({ block: "nearest" }));
        }}
      >
        <span className="wg-icon">{icon}<span className="wg-chev"><IconChevronDown /></span></span>
        <span className={"wg-title" + (running ? " shimmer" : "")}>{title}</span>
        {!open && summary && <><span className="wr-dot" /><span className="wg-sum">{summary}</span></>}
      </button>
      {!open && groupImages.length > 0 && (
        <div className="wg-thumbs">
          <ImageGalleryProvider items={groupImages.map(({ source, url, fallbackUrl }) => ({ src: url, fallbackSrc: fallbackUrl, alt: source }))}>
            {groupImages.map(({ source, url, fallbackUrl }, i) => (
              <PreviewableImage key={url} className="wg-thumb" src={url} fallbackSrc={fallbackUrl} alt={source} galleryIndex={i} loading="lazy" />
            ))}
          </ImageGalleryProvider>
        </div>
      )}
      {open && (
        <div
          ref={body.bodyRef}
          className={"wg-body"
            + (body.edges.up ? " fade-top" : "")
            + (body.edges.down ? " fade-bottom" : "")}
          {...body.handlers}
        >
          <div ref={body.contentRef} className="wg-content">{rows}</div>
        </div>
      )}
    </div>
  );
}

function ThinkRow({ part, streaming, onOpenFile, fileContext, fileMentions }: {
  part: Extract<MsgPart, { kind: "think" }>;
  streaming: boolean;
  onOpenFile?: (path: string) => void;
  fileContext?: ChatFileContext;
  fileMentions?: InlineFileMentionResolver;
}) {
  const S = useStrings();
  const [open, setOpen] = useState(false);
  // Streaming advances one completed paragraph at a time (dsh `ReasoningRow`),
  // so the preview never shows a half-written line; settled rows take line one.
  const preview = streaming ? latestCompletedParagraphFirstLine(part.text) : firstLine(part.text);
  return (
    <div className={"wr" + (streaming ? " running" : "") + (open ? " open" : "")}>
      <div className="wr-line">
        <button type="button" className="wr-head" aria-expanded={open} disabled={!part.text}
                onClick={() => setOpen((v) => !v)}>
          <span className="wr-icon">{streaming ? <IconSpinner /> : <IconBrain />}<span className="wr-chev"><IconChevronDown /></span></span>
          <span className={"wr-title" + (streaming ? " shimmer" : "")}>{thinkLabel(streaming, S)}</span>
          {!open && preview && (
            <>
              <span className="wr-dot" />
              <span className={"wr-sum" + (streaming ? " streaming" : "")}>{preview}</span>
            </>
          )}
        </button>
      </div>
      {open && part.text ? (
        <div className="wr-body think-text">
          <Suspense fallback={<span className="markdown-fallback">{part.text}</span>}>
            <ChatMarkdown text={part.text} streaming={streaming} onOpenFile={onOpenFile} fileContext={fileContext} fileMentions={fileMentions} />
          </Suspense>
        </div>
      ) : null}
    </div>
  );
}


const OPEN_FILE_TOOLS = new Set(["read_file", "write_file", "edit_file", "multi_edit"]);

/** The one-line result a settled read / grep / glob row shows after its arrow. */
function cardPreview(card: ToolResultCard, S: ReturnType<typeof useStrings>): string {
  const counts = cardCounts(card);
  if (card.kind === "read") return S.chat.cardLines(counts.lines);
  if (card.kind === "glob") return S.chat.cardPaths(counts.paths);
  if (card.kind === "fetch") return S.chat.cardLines(counts.lines);
  if (card.kind === "sessionSearch") {
    return counts.questions
      ? `${S.chat.cardHits(counts.hits)} · ${S.chat.cardQuestions(counts.questions)}`
      : S.chat.cardHits(counts.hits);
  }
  return card.total ? S.chat.cardMatches(counts.matches, counts.files) : S.chat.cardNoMatches;
}

function ToolRow({
  part,
  live,
  awaitingApproval,
  onOpenFile,
}: {
  part: Extract<MsgPart, { kind: "tool" }>;
  live: boolean;
  awaitingApproval: boolean;
  onOpenFile?: (path: string) => void;
}) {
  const S = useStrings();
  const nav = useNavigate();
  const running = live && part.result == null;
  const resultText = part.result != null ? String(part.result) : "";
  const isError = part.isError ?? isErrorResult(resultText);
  const cat = toolCategory(part.name);
  const args = parseToolArgs(part.argsStr);
  const diff = part.diff || "";
  const stats = !isError ? diffStats(diff) : null;
  const [open, setOpen] = useState(awaitingApproval);
  const userToggled = useRef(false);
  useEffect(() => {
    if (!userToggled.current && awaitingApproval) setOpen(true);
  }, [awaitingApproval]);
  const duration = part.ms != null
    ? part.ms
    : (running && part.t0 != null ? Date.now() - part.t0 : 0);
  const sessionId = getState().curSess;
  const receipt = useMemo(() => cat === "subagents" ? parseTaskResult(resultText) : null, [cat, resultText]);
  const child = sessionId && (part.name === "task" || (part.name === "send_input" && (running || receipt?.delivery === "resumed")))
    ? taskRunFor(getState().sessions[sessionId]?.subagents, running ? part.toolCallId : undefined, receipt)
    : undefined;
  const pendingRun = running && sessionId && (part.name === "get_task_result" || part.name === "stop_task")
    ? getState().sessions[sessionId]?.subagents?.find(r => r.agent_id === args.agent_id && r.run_id === args.run_id)
    : undefined;
  const agentId = child?.agent_id ?? receipt?.agentId ?? pendingRun?.agent_id;
  const runId = child?.run_id ?? receipt?.runId ?? pendingRun?.run_id;
  const childLive = child && isLiveSubagent(child);
  const childWaiting = child && sessionId && subagentApproval(child, getState().streams[sessionId]?.pendingApprovals);
  const cwd = sessionCwd();
  const isShell = part.name === "execute" || part.name === "bash" || part.name === "shell";
  const bgStart = isShell && args.background === true && !isError ? parseBackgroundStart(resultText) : null;
  const jobs = sessionId ? getState().bgJobsBySession[sessionId] : undefined;
  const bgJob = bgStart ? terminalForReceipt(jobs, bgStart.id, bgStart.num, bgStart.logPath) : undefined;
  const terminal = part.name === "wait" && !isError ? jobs?.find(j => j.id === args.id) : bgJob;
  const bgRunning = bgJob ? isLiveJob(bgJob) : false;
  const shellParsed = isShell && !running && part.result != null ? parseShellOutput(resultText, isError, part.exitCode) : null;
  const tone = toolResultTone(isError, shellParsed?.exitCode ?? null);
  const shellExitCode = shellParsed && shellParsed.exitCode !== null && shellParsed.exitCode !== 0
    ? shellParsed.exitCode
    : null;
  const rowFailed = isError || bgJob?.status === "failed";
  const card = !running && !rowFailed && resultText ? parseToolResultCard(part.name, resultText) : null;
  const hasExplicitDesc = isShell && Boolean(firstLine(String(args.description ?? "")));
  // Align with dsh: only `isError` marks a tool row as failed; a foreground
  // command's non-zero exit code is result data shown as a neutral badge.
  const action = agentId && runId && part.name !== "task" ? S.chat.subagentAction[part.name] : "";
  const waited = part.name === "wait" && terminal;
  const summary = action || (waited ? terminal.label || terminal.command || S.chat.bgTerminals : toolSummary(part, S));
  const statusBadge = bgJob || running
    ? ""
    : shellExitCode != null
      ? S.chat.bgExitCode(shellExitCode)
      : isError ? S.chat.toolFailed : "";
  const cmdPreview = hasExplicitDesc ? formatToolDisplay("execute", args, cwd).replace(/\s+/g, " ").trim() : "";
  const summaryTip = action || waited ? toolSummary(part, S) : hasExplicitDesc && cmdPreview ? `${summary}\n$ ${cmdPreview}` : summary;
  const showSummary = Boolean(summary) && (!open || !isShell || hasExplicitDesc);
  const resultPreview = !open && childWaiting ? childWaiting.name
    : !open && childLive && child.tool_name ? `${child.tool_name} ${child.info || ""}`
    : !open && !running && !rowFailed && part.name !== "supervise"
    ? (action && receipt ? S.chat.taskStatus(receipt.delivery || receipt.status)
      : waited ? ""
      : card
      ? cardPreview(card, S)
      : bgStart
      ? (bgRunning ? (bgJob?.progress || "") : "")
      : toolResultPreview(part.name, resultText, Boolean(stats), part.exitCode))
    : "";
  const bgBadge = bgJob
    ? (bgJob.status === "running"
      ? S.chat.bgInChatRunning(jobDuration(bgJob, Date.now()))
      : bgJob.status === "completed"
        ? S.chat.bgInChatDone(jobDuration(bgJob, Date.now()))
        : bgJob.status === "stopped"
          ? S.chat.bgInChatStopped
          : bgJob.status === "failed"
            ? S.chat.bgInChatFailed(bgJob.exit_code)
            : S.chat.bgStatus[bgJob.status])
    : "";
  const rawFilePath = OPEN_FILE_TOOLS.has(part.name) ? String(args.file_path ?? args.path ?? "").trim() : "";
  const openablePath = !running && !rowFailed && onOpenFile && rawFilePath
    ? normalizeMentionedPath(rawFilePath, cwd || null)
    : null;
  const title = part.name === "supervise" ? S.chat.bgSupervision : waited ? S.chat.bgWait : S.chat.toolTitle[cat] || part.name;

  return (
    <div
      className={"wr wr-tool" + ((running || bgRunning) ? " running" : "") + (open ? " open" : "")
        + (awaitingApproval ? " awaiting-approval" : "")}
      data-tool-call-id={part.toolCallId || undefined}
    >
      <div className="wr-line">
        <button type="button" className="wr-head" aria-expanded={open}
                onClick={() => { userToggled.current = true; setOpen((v) => !v); }}>
          <span className="wr-icon">
            {childWaiting ? <IconTime /> : (running || bgRunning || childLive) ? <IconSpinner /> : part.name === "supervise" ? <IconTime /> : <CategoryIcon cat={cat} />}
            <span className="wr-chev"><IconChevronDown /></span>
          </span>
          <span className={"wr-title" + (running ? " shimmer" : "")} title={part.name}>{title}</span>
          {showSummary && (
            <>
              <span className="wr-dot" />
              {resultPreview ? (
                <span className="wr-sum has-result" title={`${summaryTip} → ${resultPreview}`}>
                  <span className="wr-call-req">{summary}</span>
                  <span className="wr-call-res">
                    <span className="wr-call-arr">{" → "}</span>
                    <span className="wr-call-res-text">{resultPreview}</span>
                  </span>
                </span>
              ) : openablePath && onOpenFile ? (
                <span
                  role="link"
                  tabIndex={0}
                  className="wr-sum wr-file-link"
                  title={summaryTip}
                  onClick={(e) => { e.stopPropagation(); onOpenFile(openablePath); }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      e.stopPropagation();
                      onOpenFile(openablePath);
                    }
                  }}
                >
                  {summary}
                </span>
              ) : (
                <span className={"wr-sum" + (running ? " shimmer" : "")} title={summaryTip}>{summary}</span>
              )}
            </>
          )}
          {bgBadge && bgJob && (
            <span className={"wr-bg-pill " + bgJob.status}>{bgBadge}</span>
          )}
          {child && !open && <span className={"wr-bg-pill wr-child-pill " + (childWaiting ? "stalled" : childLive ? "running" : child.status === "completed" ? "completed" : child.status === "error" ? "failed" : "stalled")}>
            {childWaiting ? S.chat.approvalWaiting : S.chat.taskStatus(child.status)}{!!child.tool_count && <span> · {S.chat.taskMeta(child.tool_count)}</span>}
          </span>}
          {statusBadge && (
            <span className="wr-exit" data-tone={tone}>
              {tone === "error" && <span className="wr-exit-dot" aria-hidden />}
              {statusBadge}
            </span>
          )}
          {awaitingApproval && !childWaiting && <span className="work-awaiting">{S.chat.approvalWaiting}</span>}
          {stats && (
            <span className="wr-diff"><span className="add">+{stats.added}</span> <span className="del">-{stats.removed}</span></span>
          )}
        </button>
        {sessionId && agentId && runId && (
          <SubagentRunLink sessionId={sessionId} agentId={agentId} runId={runId} detail={child} compact />
        )}
        {sessionId && terminal && (
          <button type="button" className="wr-job-link" title={`${S.chat.bgTerminals} · ${terminal.id}`}
                  onClick={() => setState({ inspectBackground: { sessionId, pane: "terminals", jobId: terminal.id } })}>
            <span>{terminal.id}</span><IconExternal />
          </button>
        )}
        {sessionId && part.toolCallId && !running && (
          <button type="button" className="wr-trace" title={S.chat.viewInTraceTip}
                  onClick={() => nav(`/traces?sessionId=${encodeURIComponent(sessionId)}&call=${encodeURIComponent(part.toolCallId!)}`)}>
            <IconExternal />{S.chat.viewInTrace}
          </button>
        )}
      </div>
      {open && (
        <ToolDetail
          part={part}
          args={args}
          receipt={receipt}
          child={child}
          running={running || bgRunning}
          resultText={resultText}
          isError={isError}
          duration={duration}
          bgLogPath={bgJob?.log_path || bgStart?.logPath}
          onOpenFile={onOpenFile}
        />
      )}
    </div>
  );
}

function ToolDetail({
  part, args, running, resultText, isError, duration, bgLogPath, onOpenFile, receipt, child,
}: {
  part: Extract<MsgPart, { kind: "tool" }>;
  receipt: TaskResult | null;
  child?: api.SubagentRun;
  args: Record<string, unknown>;
  running: boolean;
  resultText: string;
  isError: boolean;
  duration: number;
  bgLogPath?: string;
  onOpenFile?: (path: string) => void;
}) {
  const S = useStrings();
  const card = !running && !isError && resultText ? parseToolResultCard(part.name, resultText) : null;
  if (card) {
    return (
      <div className="wr-body">
        <ToolResultBox text={resultText}>
          <ToolResultCardView
            card={card}
            labels={{
              showAll: S.chat.cardShowAll,
              showHidden: S.chat.cardShowHidden,
              collapse: S.chat.cardCollapse,
              noMatches: S.chat.cardNoMatches,
              truncated: S.chat.cardTruncated,
              questionsTitle: S.chat.cardQuestionsTitle,
              savedTo: S.chat.cardSavedTo,
            }}
            onOpenFile={onOpenFile ? (path) => {
              const normalized = normalizeMentionedPath(path, sessionCwd() || null);
              if (normalized) onOpenFile(normalized);
            } : undefined}
          />
        </ToolResultBox>
      </div>
    );
  }
  if (part.name === "supervise" && !running && !isError) {
    const snapshots = supervisionSnapshots(resultText);
    if (snapshots) return (
      <div className="wr-body sv-snapshots">
        {snapshots.map(task => <SupervisionCard key={task.id} task={task} />)}
        {!snapshots.length && S.chat.cardNoMatches}
        <details className="task-sec task-raw">
          <summary className="task-report-summary">
            <span className="task-summary-main">{S.chat.taskRawResult}</span>
            <CopyResultButton text={resultText} />
          </summary>
          <pre className="step-pre out">{resultText}</pre>
        </details>
      </div>
    );
    const svAction = String(args.action ?? "").trim().toLowerCase();
    const svId = extractSupervisionId(String(args.task_id ?? ""))
      || (svAction === "list" ? "" : extractSupervisionId(resultText));
    const sessionId = getState().curSess;
    return (
      <div className="wr-body sv-snapshots">
        {svId && sessionId && (
          <div className="sv-facts">
            <button
              type="button"
              className="sv-link-chip"
              title={`${S.chat.bgSupervision} · ${svId}`}
              onClick={() => setState({ inspectBackground: { sessionId, pane: "supervision", taskId: svId } })}
            >
              <IconTime /><code>{svId}</code><IconExternal />
            </button>
          </div>
        )}
        <ToolResultBox text={resultText}>
          <pre className="step-pre out">{resultText}</pre>
        </ToolResultBox>
      </div>
    );
  }
  if (toolCategory(part.name) === "subagents") {
    const result = receipt;
    return (
      <div className="wr-body">
        <TaskCard brief={String(args.prompt ?? args.message ?? args.description ?? "")} subagentType={String(args.subagent_type ?? "")}
                  run={child} sessionId={getState().curSess} linkRun
                  model={args.model ? String(args.model) : undefined}
                  modelTier={args.model_tier ? String(args.model_tier) : undefined}
                  result={result} running={running} elapsedMs={duration} />
        {(!result || part.name !== "task") && resultText && !running && (
          <details className="task-sec task-raw">
            <summary className="task-report-summary">
              <span className="task-summary-main">{S.chat.taskRawResult}</span>
              <CopyResultButton text={resultText} />
            </summary>
            <pre className="step-pre out">{resultText}</pre>
          </details>
        )}
      </div>
    );
  }
  if (part.name === "write_todos" && !isError) {
    return <div className="wr-body"><TodoList todos={parseTodos(args)} /></div>;
  }
  if (part.name === "execute" || part.name === "bash" || part.name === "shell") {
    return (
      <div className="wr-body">
        <TerminalCard
          command={String(args.command ?? "")}
          workDir={String(args.work_dir ?? "") || sessionCwd()}
          resultText={resultText}
          running={running}
          isError={isError}
          recordedExitCode={part.exitCode}
          bgLogPath={bgLogPath}
          onOpenFile={onOpenFile}
        />
      </div>
    );
  }
  const display = formatToolDisplay(part.name, args, sessionCwd());
  const layout = layoutToolDisplay(part.name, display);
  const diff = !isError && part.diff;
  // The call itself: full command / every argument, since the row only had room for one line.
  const call = layout.body.trim() ? layout.body : (layout.header.length > 60 || part.name === "execute" ? display : "");
  const imageItems = toolImageSources(part.name, args)
    .map((source) => ({
      source,
      url: toolImageUrl(source),
      fallbackUrl: part.cachedImages?.[source],
    }))
    .filter((item): item is { source: string; url: string | null; fallbackUrl: string | undefined } => Boolean(item.url || item.fallbackUrl));
  return (
    <div className="wr-body">
      {imageItems.length > 0 && (
        <div className="tool-thumbs">
          <ImageGalleryProvider items={imageItems.map(({ source, url, fallbackUrl }) => ({ src: url || fallbackUrl!, fallbackSrc: url ? fallbackUrl : undefined, alt: source }))}>
            {imageItems.map(({ source, url, fallbackUrl }, i) => (
              <PreviewableImage key={`${source}:${url || fallbackUrl}`} className="tool-thumb" src={url || fallbackUrl} fallbackSrc={url ? fallbackUrl : undefined} alt={source} galleryIndex={i} loading="lazy" />
            ))}
          </ImageGalleryProvider>
        </div>
      )}
      {call && !diff && <pre className={layout.bodyKind === "call" ? "step-tool-call" : "step-pre"}>{call}</pre>}
      {(diff || resultText) && (
        <ToolResultBox text={diff || resultText}>
          {diff ? <ToolDiff diff={diff} /> : <pre className={"step-pre out" + (isError ? " err" : "")}>{resultText}</pre>}
        </ToolResultBox>
      )}
      {!call && !diff && !resultText && !running && (
        <pre className="step-pre">{display && OPEN_FILE_TOOLS.has(part.name) ? display : (part.argsStr || "{}")}</pre>
      )}
    </div>
  );
}

/** Collect deduped image thumbnails across all vision tool calls in one WorkGroup. */
function collectGroupImages(items: MsgPart[]): Array<{ source: string; url: string; fallbackUrl?: string }> {
  const seen = new Set<string>();
  const out: Array<{ source: string; url: string; fallbackUrl?: string }> = [];
  for (const p of items) {
    if (p.kind !== "tool") continue;
    const args = parseToolArgs(p.argsStr);
    for (const source of toolImageSources(p.name, args)) {
      const primary = toolImageUrl(source);
      const fallbackUrl = p.cachedImages?.[source];
      const url = primary || fallbackUrl;
      if (!url) continue;
      if (seen.has(url)) {
        const existing = out.find((item) => item.url === url);
        if (existing && !existing.fallbackUrl && fallbackUrl && primary) {
          existing.fallbackUrl = fallbackUrl;
        }
        continue;
      }
      seen.add(url);
      out.push({ source, url, fallbackUrl: primary ? fallbackUrl : undefined });
    }
  }
  return out;
}

/** Where the browser can load a tool's image from: a URL as is, a file through the workspace content route. */
function toolImageUrl(source: string | null): string | null {
  if (!source) return null;
  if (/^https?:\/\//i.test(source)) return source;
  const cwd = sessionCwd();
  if (!cwd && !source.startsWith("/") && !source.startsWith("~")) return null;
  const { targetRoot, targetRel } = splitExternalTarget(source, cwd);
  return api.workspaceContentUrl(targetRoot, targetRel);
}

export function ApprovalCard({
  req,
  queueIndex,
  queueTotal,
  busy,
  onDecide,
}: {
  req: ApprovalRequest;
  queueIndex: number;
  queueTotal: number;
  busy: boolean;
  onDecide: (decision: ApprovalDecision) => void;
}) {
  const S = useStrings();
  const [similarOpen, setSimilarOpen] = useState(false);
  const [denyOpen, setDenyOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);
  const allowPrefix = req.options.includes("allow_prefix");
  const denyPrefix = req.options.includes("deny_prefix");

  useEffect(() => {
    if (!similarOpen && !denyOpen) return;
    const onDown = (e: MouseEvent) => {
      if (!wrapRef.current?.contains(e.target as Node)) {
        setSimilarOpen(false);
        setDenyOpen(false);
      }
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [similarOpen, denyOpen]);

  return (
    <div className="approval-card" ref={wrapRef} role="dialog" aria-label={req.question || req.name}>
      {req.subagent && (
        <details className="approval-child">
          <summary>{[req.subagent.role, req.subagent.label, req.name].filter(Boolean).join(" · ")}</summary>
          <span className="task-run">{req.subagent.agent_id} · {req.subagent.run_id}</span>
        </details>
      )}
      <div className="approval-card-head">
        <div className="approval-card-q">{req.question || S.chat.approvalWaiting}</div>
        {queueTotal > 1 && (
          <div className="approval-card-n">{S.chat.approvalQueue(queueIndex + 1, queueTotal)}</div>
        )}
      </div>
      {req.preview ? <pre className="approval-card-preview">{req.preview}</pre> : null}
      <div className="approval-card-acts">
        <div className={"approval-deny-split" + (denyPrefix ? "" : " solo")}>
          <button
            type="button"
            className="approval-deny"
            disabled={busy}
            onClick={() => onDecide("deny")}
          >
            {S.chat.approvalDeny} <kbd>Esc</kbd>
          </button>
          {denyPrefix && (
            <>
              <button
                type="button"
                className="approval-deny-more"
                disabled={busy}
                aria-label={S.chat.approvalDenySimilar(req.name, req.similarLabel)}
                aria-expanded={denyOpen}
                onClick={() => {
                  setDenyOpen((v) => !v);
                  setSimilarOpen(false);
                }}
              >
                <IconChevronDown />
              </button>
              {denyOpen && (
                <div className="approval-similar-dd left">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      setDenyOpen(false);
                      onDecide("deny_prefix");
                    }}
                  >
                    {S.chat.approvalDenySimilar(req.name, req.similarLabel)}
                  </button>
                </div>
              )}
            </>
          )}
        </div>
        <div className={"approval-allow-split" + (allowPrefix ? "" : " solo")}>
          <button
            type="button"
            className="approval-allow"
            disabled={busy}
            onClick={() => onDecide("allow")}
          >
            {S.chat.approvalAllowOnce} <kbd>⏎</kbd>
          </button>
          {allowPrefix && (
            <>
              <button
                type="button"
                className="approval-allow-more"
                disabled={busy}
                aria-label={S.chat.approvalAllowSimilar(req.name, req.similarLabel)}
                aria-expanded={similarOpen}
                onClick={() => {
                  setSimilarOpen((v) => !v);
                  setDenyOpen(false);
                }}
              >
                <IconChevronDown />
              </button>
              {similarOpen && (
                <div className="approval-similar-dd">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      setSimilarOpen(false);
                      onDecide("allow_prefix");
                    }}
                  >
                    {S.chat.approvalAllowSimilar(req.name, req.similarLabel)}
                  </button>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

export function SteerChip({ text, ts, previews = [], onOpenSkill }: {
  text: string; ts?: number; previews?: string[]; onOpenSkill: (name: string) => void;
}) {
  const S = useStrings();
  const skill = parseSkillTurn(text, invocableSkills(getState().pluginsData.skills || []));
  return (
    <div className="steer-chip">
      <div className="steer-chip-box">
        <div className="steer-chip-row">
          <IconUser />
          <p className="steer-chip-text">
            <span className="steer-chip-label">{S.chat.userSteering}</span>
            {skill ? <SkillTurn name={skill.name} args={skill.args} source={text} onOpen={onOpenSkill} /> : text}
          </p>
        </div>
        {previews.length > 0 && (
          <div className="steer-chip-previews">
            <ImageGalleryProvider items={previews.map((src) => ({ src, alt: "" }))}>
              {previews.map((src, i) => <PreviewableImage key={i} src={src} galleryIndex={i} alt="" />)}
            </ImageGalleryProvider>
          </div>
        )}
      </div>
      <div className="steer-chip-footer">
        {text && (
          <CopyIconButton className="msg-act" text={text} />
        )}
        {ts != null && (
          <span className="steer-chip-meta">{S.chat.msgStamp(ts)}</span>
        )}
      </div>
    </div>
  );
}
