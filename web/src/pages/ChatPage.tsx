import { Fragment, lazy, Suspense, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type RefObject } from "react";
import { Link } from "react-router";
import * as api from "../api";
import { ChatNav } from "../components/ChatNav";
import { ComposerDir } from "../components/ComposerDir";
import { CopyIconButton } from "../components/CopyButton";
import { ProjectBadge } from "../components/ProjectBadge";
import { SessionActionMenu } from "../components/SessionActionMenu";
import { SessionDetailsPopover } from "../components/SessionDetailsPopover";
import { CuaFloatLayer } from "../components/CuaFloatLayer";
import { interruptedMarkerFor, isInterruptedBannerVisible } from "../lib/cuaFloat";
import { gitChangesSignature, shouldAutoOpenSessionDetails } from "../lib/sessionDetailsAutoOpen";
import { TerminalDrawer } from "../components/TerminalDrawer";
import { SubagentBreadcrumbTitle, SubagentThreadPane } from "../components/SubagentThreadView";
import { ForkTimelineDivider, ModelSwitchDivider, TimelineSystemDivider } from "../components/TimelineDivider";
import { SteerChip, WorkGroup, ApprovalCard } from "../components/WorkGroup";
import { QuestionComposer } from "../components/QuestionComposer";
import { RenameInput } from "../components/SessionTree";
import { CommandMenu, ComposerPicker, invocableSkills, type PickerGroup } from "../components/SlashMenu";
import { flatItems, plusMenuGroups, slashMenuGroups, type MenuItem } from "../lib/composerCommands";
import { detectSlashTrigger, insertSkillToken, spliceOutSpan, type SlashTriggerHit } from "../lib/slashTrigger";
import { CollapsibleUserText, FeedbackDialog, SkillTurn } from "../components/MessageExtras";
import { TurnUsagePanel } from "../components/TurnUsagePanel";
import { normalizeSubagentUsage } from "../lib/turnUsage";
import type { ChatFileContext } from "../components/ChatFileLink";
import { TodoDock } from "../components/TaskCard";
import { AutomatedNotice, ScheduledRunCard, SubagentReportCard } from "../components/AutomatedNotice";
import { parseSubagentReport } from "../lib/automatedReport";
import { dockTodos, updateSubagentRuns } from "../lib/workActivity";
import { approvalRowId } from "../lib/backgroundJobs";
import { findSkillTokens, parseSkillTurn } from "../lib/skillInvocation";
import { getStrings, useStrings } from "../i18n";
import {
  fmtDurationMs, fmtN, fmtRunDuration, formatErrorStamp, parseTokenBudget,
  uid, UNLIMITED_TOKEN_BUDGET, updateQueuedMessageText,
} from "../lib/format";
import { primeSettings } from "../lib/settingsModal";
import { applyFlushedModelSwitch, applyPendingModel, cachedSessionModel, cancelPendingSessionModel, loadSessionModel, pickSessionEffort, pickSessionModel, sessionModelKnown } from "../sessionModel";
import { formatModelSwitchEndpoint } from "../lib/projectBadge";
import { awaitSessionHydration, chatApprovalMode, createSession, forkAt, hydrateSession, jumpToLatest, jumpToTurn, loadNewerMessages, loadOlderMessages, markSessionRead, newChatInDir, pushPendingName, rateMessage, renameSession, sessionHydrating, setChatApprovalMode as setApprovalMode, switchTo, syncSessionRoundStats, unarchiveSession } from "../sessions";
import { titleForFirstMessage } from "../lib/sessionTitle";
import { loadCronJobs } from "../data";
import {
  Logo, IconPlus, IconClose, IconBook, IconAsk, IconAuto, IconSidebarRight,
  IconAllowAll, IconSend, IconStop, IconArrowDown, IconPencil,
  IconChevronDown, IconThumbUp, IconThumbDown, IconFork, IconSpinner,
  IconCheck, IconTrash, IconQueue, IconSearch, IconCompact, IconSessionDetails, IconPanelBottom, IconShare,
} from "../icons";
import {
  applyCuaActivity, bump, clearInterruptedState, closeSubagentMain, dequeueApproval, dequeueQuestion,
  dismissInterruptedBanner, enqueueApproval, enqueueQuestion, getState,
  isStreamResuming, markStreamResuming, normDir, openShareDialog, openSubagentMain, projectNameForDir, requestOpenSubagentTab, saveSessions,
  sessionViews, setShareSelection, setState, toggleShareTurn, updateTerminalDrawer,
  showToast, useAppState, type ApprovalDecision, type ApprovalRequest, type ChatMsg, type QueuedMessage,
} from "../store";
import { applySessionUsage, ContextUsageTip, prefetchSessionUsage, sessionRingPercent, syncSessionUsage } from "../components/ContextUsageTip";
import {
  consumeMatchingPendingSteer, forgetClientSteer, reconcileLiveTurnMsgs,
  rememberSteersFromMsgs, removeUndeliveredSteers, shouldAppendPendingSteer,
} from "../lib/hydrateMessages";
import {
  appendSteerPart, appendSubagentReport, appendText, appendThink, appendTool, applyCompactStep, assistantCopyText, ensureTrailingFinalAnswer,
  finalAnswerOf, finishTool, groupParts, isFoldedReply, isProcessSegment, partsOf, removeSteerPart, settleWork,
  unfinishedToolCallId, workSummary,
} from "../lib/msgParts";
import { approvalKeyAction } from "../lib/approvalKeys";
import {
  createStreamFollow, restoreScrollFromBottom, shouldFollowNewStream, stickToBottom,
} from "../lib/streamFollow";
import { canResumeQueuedMessages, resolveSubmitMode, type SubmitGesture } from "../lib/composerSubmission";
import { applyChatSearchHighlights } from "../lib/sessionRows";
import { extractShareTurns, shareTurnKey } from "../lib/shareExport";
import { BackgroundJobs } from "../components/BackgroundJobs";
import { ImageGalleryProvider, PreviewableImage } from "../components/ImageLightbox";
import { FilesPanel } from "../workspace/FilesPanel";
import { MessageFilesCard } from "../workspace/MessageFilesCard";
import { createInlineFileMentionResolver, mentionedFileCandidates, messageEdits } from "../lib/messageFiles";
import { cachedExisting, statWorkspaceFilesBatched } from "../lib/workspaceStat";
import { insertIntoTextarea, pasteTextFromHtml } from "../lib/pasteMath";
import { WorktreePanel } from "../components/WorktreePanel";
import type { FileEdits } from "../lib/fileDiff";
import { useFilesPanel } from "../workspace/useFilesPanel";
import { isImeKey } from "../lib/ime";
import { isDraftSession } from "../lib/sessionDrafts";
import { parseQuestionRequest, type QuestionAnswer } from "../lib/questionComposer";
import { browserNavigationUrl } from "../lib/browserUrl";

const ChatMarkdown = lazy(() => import("../components/ChatMarkdown").then((m) => ({ default: m.ChatMarkdown })));
/** Start fetching the previous page this far before the reader reaches the top. */
const OLDER_PREFETCH_PX = 800;
/** How long a spliced-in page may keep growing before the reader's position is let go. */
const PAGING_HOLD_MS = 1500;
/** How long a restored non-stick position holds across initial lazy layout settle. */
const RESTORE_HOLD_MS = 400;
/** Progressive window for long transcripts in DOM: keep recent messages fast. */
const MSG_WINDOW_SIZE = 40;
const MSG_WINDOW_STEP = 40;
const msgKeys = new WeakMap<ChatMsg, string | number>();
let nextMsgKey = 1;
function keyOfMsg(m: ChatMsg): string | number {
  let k = msgKeys.get(m);
  if (!k) {
    k = m.uuid || nextMsgKey++;
    msgKeys.set(m, k);
  }
  return k;
}

function permIcon(mode: string) {
  if (mode === "read-only") return <IconAsk />;
  if (mode === "allow-all") return <IconAllowAll />;
  return <IconAuto />;
}

export function ChatPage() {
  const s = useAppState();
  const S = useStrings();
  const taRef = useRef<HTMLTextAreaElement>(null);
  const goalBudgetRef = useRef<HTMLInputElement>(null);
  const hadGoalCompose = useRef(false);
  const goalBudgetSnapshot = useRef("");
  const msgsRef = useRef<HTMLDivElement>(null);
  const msgsInnerRef = useRef<HTMLDivElement>(null);
  const chatWrapRef = useRef<HTMLDivElement>(null);
  const inputAreaRef = useRef<HTMLDivElement>(null);
  const followRef = useRef(createStreamFollow());
  const activeSessRef = useRef<{ id: string | null; hasMsgs: boolean }>({ id: null, hasMsgs: false });
  const prevStreamingRef = useRef(false);
  const pagingAnchorRef = useRef<{ node: HTMLElement; top: number; head: ChatMsg | undefined } | null>(null);
  // After a page is spliced in above the viewport its messages keep growing for a
  // moment (lazy markdown, round stats). `.chat` has overflow-anchor:none, so hold
  // the reader's message in place until that settles or they scroll themselves.
  const pagingHoldRef = useRef<{ node: HTMLElement; top: number; until: number } | null>(null);
  // Same settle guard for restoring a non-stick scroll position across session
  // switches (lazy markdown, per-session tail expansion, async scroll events).
  const restoreTargetRef = useRef<{ id: string; fromBottom: number; until: number } | null>(null);
  const programmaticScrollRef = useRef<{ id: string; top: number } | null>(null);
  const olderFailedRef = useRef(new Set<string>());
  const newerFailedRef = useRef(new Set<string>());
  const sessionTailsRef = useRef(new Map<string, number>());
  const [showJump, setShowJump] = useState(false);
  const [tailState, setTailState] = useState<{ id: string | null; count: number }>({
    id: null, count: MSG_WINDOW_SIZE,
  });
  const visibleTail = (s.curSess && tailState.id === s.curSess)
    ? tailState.count
    : ((s.curSess && sessionTailsRef.current.get(s.curSess)) || MSG_WINDOW_SIZE);
  const setVisibleTailFor = (id: string | null, next: number | ((prev: number) => number)) => {
    if (!id) return;
    const prevCount = sessionTailsRef.current.get(id) ?? MSG_WINDOW_SIZE;
    const resolved = typeof next === "function" ? next(prevCount) : next;
    sessionTailsRef.current.set(id, resolved);
    setTailState({ id, count: resolved });
  };
  const [slashActive, setSlashActive] = useState(0);
  const [caret, setCaret] = useState(0);
  const [dismissedSlashStart, setDismissedSlashStart] = useState<number | null>(null);
  const savedSelRef = useRef<{ start: number; end: number }>({ start: 0, end: 0 });
  const [plusOpen, setPlusOpen] = useState(false);
  const [plusActive, setPlusActive] = useState(0);
  const plusWrapRef = useRef<HTMLDivElement>(null);
  const plusMenuRef = useRef<HTMLDivElement>(null);
  const [ctxOpen, setCtxOpen] = useState(false);
  const [titleEditing, setTitleEditing] = useState(false);
  const [headerMenu, setHeaderMenu] = useState<{ anchor: DOMRect } | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const detailsOpenRef = useRef(detailsOpen);
  detailsOpenRef.current = detailsOpen;
  const [prefetchedGitStatus, setPrefetchedGitStatus] = useState<api.GitStatus | null>(null);
  const handledDetailsSigRef = useRef<string | null>(null);
  const detailsScopeRef = useRef<string>("");
  const prevBusyForDetailsRef = useRef<boolean>(false);
  const terminalDrawer = s.curSess ? sessionViews.get(s.curSess)?.terminalDrawer : undefined;
  const [goalBudgetOpen, setGoalBudgetOpen] = useState(false);
  const modelWrapRef = useRef<HTMLDivElement>(null);
  const approvalWrapRef = useRef<HTMLDivElement>(null);
  const ctxWrapRef = useRef<HTMLDivElement>(null);
  const detailsBtnRef = useRef<HTMLButtonElement>(null);
  const skillHlRef = useRef<HTMLDivElement>(null);
  const pickerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (s.goalCompose && !hadGoalCompose.current) {
      requestAnimationFrame(() => taRef.current?.focus());
    }
    if (!s.goalCompose) setGoalBudgetOpen(false);
    hadGoalCompose.current = !!s.goalCompose;
  }, [s.goalCompose]);

  useEffect(() => {
    if (goalBudgetOpen) {
      goalBudgetRef.current?.focus();
      goalBudgetRef.current?.select();
    }
  }, [goalBudgetOpen]);

  const liveStream = s.curSess ? s.streams[s.curSess] : undefined;
  const streaming = !!liveStream;
  const goalRun = s.curSess ? s.goalRuns[s.curSess] : undefined;
  const compacting = !!(s.curSess && s.commandRuns[s.curSess]);
  const busy = streaming || !!goalRun || compacting;
  // dsh: a draft turns stop back into send (queue/steer); empty Enter stops,
  // so the button shows stop only when there is nothing to send.
  const hasDraft = !!s.inputText.trim() || s.pendingFiles.length > 0;
  const showStop = busy && !compacting && !hasDraft;
  // dsh labels the send button with what Enter will actually do, so the
  // queue/steer choice is visible without opening Settings.
  const enterMode = resolveSubmitMode(
    s.busyEnter, busy, "enter",
    !!s.curSess && steerable(s.curSess, s.pendingFiles, s.inputText.trim()),
  );
  const queued = s.messageQueue.filter((q) => q.sessionId === s.curSess);
  const cur = s.curSess ? s.sessions[s.curSess] : null;
  const focusedSubagent = s.activeSubagent && s.activeSubagent.sessionId === s.curSess ? s.activeSubagent : null;
  const totalMsgs = cur ? cur.msgs.length : 0;
  useEffect(() => {
    if (totalMsgs <= visibleTail) return;
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "f") {
        const cap = Math.min(totalMsgs, Math.max(visibleTail, 200));
        if (cap > visibleTail) setVisibleTailFor(s.curSess, cap);
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [s.curSess, totalMsgs, visibleTail]);
  const sliceStart = cur && cur.msgs.length > visibleTail ? Math.max(0, cur.msgs.length - visibleTail) : 0;
  const visibleMsgs = cur ? (sliceStart > 0 ? cur.msgs.slice(sliceStart) : cur.msgs) : [];
  const pendingImages = s.pendingFiles.filter((f) => f.type.startsWith("image/"));
  const pendingApprovals = s.curSess ? (s.streams[s.curSess]?.pendingApprovals || []) : [];
  const questionSessionId = s.curSess;
  const questionStream = questionSessionId ? s.streams[questionSessionId] : undefined;
  const pendingQuestion = questionStream?.pendingQuestions?.[0];
  // An open approval or question owns the composer until it is answered.
  const pendingReq = pendingApprovals[0];
  const composerLocked = !!pendingReq || !!pendingQuestion;
  const effectiveCaret = Math.min(caret, s.inputText.length);
  const rawSlashHit = !composerLocked ? detectSlashTrigger(s.inputText, effectiveCaret) : null;
  const slashHit = rawSlashHit && rawSlashHit.start !== dismissedSlashStart ? rawSlashHit : null;
  const slashGroups = slashHit ? slashMenuGroups("/" + slashHit.query, s.pluginsData.skills || [], S.chat, slashHit.position) : [];
  const slashItems = flatItems(slashGroups);
  const plusGroups = plusMenuGroups(S.chat);
  const plusItems = flatItems(plusGroups);
  const slashOpen = slashHit != null && (slashHit.position === "leading" || slashHit.query === "" || slashItems.length > 0);
  const slashCursor = Math.min(slashActive, Math.max(0, slashItems.length - 1));
  const applyComposerEdit = (nextText: string, nextCaret: number, focus = true) => {
    savedSelRef.current = { start: nextCaret, end: nextCaret };
    setCaret(nextCaret);
    setDismissedSlashStart(null);
    setState({ inputText: nextText });
    if (focus) {
      requestAnimationFrame(() => {
        const ta = taRef.current;
        if (!ta) return;
        ta.focus();
        ta.setSelectionRange(nextCaret, nextCaret);
      });
    }
  };
  const syncTextareaSel = (ta: HTMLTextAreaElement) => {
    const start = ta.selectionStart ?? ta.value.length;
    const end = ta.selectionEnd ?? start;
    savedSelRef.current = { start, end };
    setCaret(start);
  };
  const pendingToolCallId = approvalRowId(pendingReq, cur?.subagents);
  const decidingApproval = !!(s.curSess && s.streams[s.curSess]?.decidingApproval);
  const goalBudgetText = s.goalCompose?.budgetText ?? "";
  const goalBudgetParsed = parseTokenBudget(goalBudgetText);
  const goalBudgetInvalid = goalBudgetParsed === null;
  const goalBudgetSummary =
    goalBudgetParsed === null || goalBudgetParsed === UNLIMITED_TOKEN_BUDGET
      ? S.chat.goalBudgetUnlimited
      : S.chat.goalBudgetValue(/[kmb]$/i.test(goalBudgetText.trim()) ? goalBudgetText.trim() : fmtN(goalBudgetParsed));
  const openGoalBudget = () => {
    goalBudgetSnapshot.current = goalBudgetText;
    setGoalBudgetOpen(true);
  };
  const saveGoalBudget = () => {
    if (goalBudgetInvalid) return;
    setGoalBudgetOpen(false);
    requestAnimationFrame(() => taRef.current?.focus());
  };
  const cancelGoalBudget = () => {
    if (s.goalCompose) setState({ goalCompose: { budgetText: goalBudgetSnapshot.current } });
    setGoalBudgetOpen(false);
    requestAnimationFrame(() => taRef.current?.focus());
  };

  useEffect(() => {
    if (slashOpen) setPlusOpen(false);
    if (pendingReq) {
      setPlusOpen(false);
      setState({ approvalMenuOpen: false, composerPicker: null });
    }
  }, [slashOpen, pendingReq?.toolCallId]);
  useEffect(() => {
    if (!rawSlashHit || rawSlashHit.start !== dismissedSlashStart) setDismissedSlashStart(null);
  }, [rawSlashHit?.start, dismissedSlashStart]);
  useEffect(() => {
    setSlashActive(0);
  }, [slashHit?.start, slashHit?.query]);
  useEffect(() => {
    const len = getState().inputText.length;
    savedSelRef.current = { start: len, end: len };
    setCaret(len);
    setDismissedSlashStart(null);
  }, [s.curSess]);
  useEffect(() => {
    if (!s.modelDDOpen && !s.approvalMenuOpen && !ctxOpen && !plusOpen && !s.composerPicker) return;
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node;
      const patch: { modelDDOpen?: false; approvalMenuOpen?: false } = {};
      if (!modelWrapRef.current?.contains(t)) patch.modelDDOpen = false;
      if (!approvalWrapRef.current?.contains(t)) patch.approvalMenuOpen = false;
      if (patch.modelDDOpen !== undefined || patch.approvalMenuOpen !== undefined) setState(patch);
      if (!ctxWrapRef.current?.contains(t)) setCtxOpen(false);
      if (!plusWrapRef.current?.contains(t)) setPlusOpen(false);
      if (getState().composerPicker && !pickerRef.current?.contains(t)) setState({ composerPicker: null });
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      // A layer that owns focus handles its own Escape first (the model
      // search clears its query before closing); this only closes the rest.
      if (e.defaultPrevented) return;
      e.preventDefault();
      if (plusOpen || getState().composerPicker) requestAnimationFrame(() => taRef.current?.focus());
      setCtxOpen(false);
      setPlusOpen(false);
      setState({ modelDDOpen: false, approvalMenuOpen: false, composerPicker: null });
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [s.modelDDOpen, s.approvalMenuOpen, ctxOpen, plusOpen, s.composerPicker]);
  useEffect(() => {
    if (!plusOpen) return;
    setPlusActive(0);
    requestAnimationFrame(() => plusMenuRef.current?.focus());
  }, [plusOpen]);
  const pick = (it: MenuItem, span: SlashTriggerHit | null = null) => {
    setPlusOpen(false);
    runCommand(it, taRef, span, applyComposerEdit);
  };
  useEffect(() => {
    if (!pendingReq) return;
    const onKey = (e: KeyboardEvent) => {
      if (s.modelDDOpen || s.approvalMenuOpen || s.composerPicker || plusOpen || ctxOpen) return;
      if (isImeKey(e)) return;
      // Typing somewhere else on the page (sidebar search, a dialog field)
      // must not decide a tool call; the composer itself is disabled here.
      const t = e.target as HTMLElement | null;
      if (t && t !== document.body && t.closest("input, textarea, select, [contenteditable='true'], .dlg-overlay, .settings-overlay")) return;
      const action = approvalKeyAction(e.key, { shiftKey: e.shiftKey });
      if (!action) return;
      e.preventDefault();
      e.stopPropagation();
      void decideCurrentApproval(action);
    };
    document.addEventListener("keydown", onKey, true);
    return () => document.removeEventListener("keydown", onKey, true);
  }, [pendingReq?.toolCallId, s.modelDDOpen, s.approvalMenuOpen, s.composerPicker, plusOpen, ctxOpen]);
  useEffect(() => {
    const onHide = () => { pageUnloading = true; };
    const onShow = () => { pageUnloading = false; };
    window.addEventListener("pagehide", onHide);
    window.addEventListener("pageshow", onShow);
    return () => {
      window.removeEventListener("pagehide", onHide);
      window.removeEventListener("pageshow", onShow);
    };
  }, []);
  useEffect(() => {
    const id = s.pendingResume;
    if (!id) return;
    setState({ pendingResume: null });
    void resumeLiveStream(id);
  }, [s.pendingResume]);
  useEffect(() => {
    if (!s.curSess || streaming || !cur?.running) return;
    void resumeLiveStream(s.curSess);
  }, [s.curSess, cur?.running, streaming]);
  useEffect(() => {
    if (!s.curSess) return;
    if (!sessionHydrating(cur)) void syncSessionRoundStats(s.curSess);
    void syncSessionUsage(s.curSess);
    if (streaming || cur?.running) return;
    const sess = s.sessions[s.curSess];
    if (sess) {
      let healed = false;
      for (const m of sess.msgs) {
        if (settleWork(m)) healed = true;
      }
      if (healed) saveSessions();
    }
  }, [s.curSess, cur?.running, streaming]);

  const saveCurrentSessionScroll = () => {
    const el = msgsRef.current;
    const active = activeSessRef.current;
    if (!el || !active.id || !active.hasMsgs) return;
    sessionViews.update(active.id, {
      chat: {
        fromBottom: Math.max(0, el.scrollHeight - el.clientHeight - el.scrollTop),
        stick: followRef.current.stick,
      },
    });
  };

  const syncJump = () => {
    const el = msgsRef.current;
    const follow = followRef.current;
    const id = activeSessRef.current.id;
    const sess = id ? getState().sessions[id] : cur;
    setShowJump(
      Boolean(sess?.hasNewer) || (
        !follow.stick &&
        !!el &&
        el.scrollHeight - el.scrollTop - el.clientHeight > 1 &&
        !!(sess && sess.msgs.length)
      ),
    );
  };

  /** Reading near the top pulls the previous page in, no button. A reader at the
   *  bottom (or a transcript too short to scroll) keeps the bottom pinned while it
   *  grows; one scrolled up keeps the first visible message where it was. */
  const maybeLoadOlder = (fromScroll = false) => {
    const el = msgsRef.current;
    const id = activeSessRef.current.id;
    const sess = id ? getState().sessions[id] : undefined;
    if (!el || !id || !sess || !sess.msgs.length) return;
    if (sess.msgs.length > visibleTail && el.scrollTop <= OLDER_PREFETCH_PX) {
      if (!followRef.current.stick && !pagingAnchorRef.current) {
        const first = el.querySelector<HTMLElement>(".m");
        if (first) {
          pagingAnchorRef.current = {
            node: first,
            top: first.getBoundingClientRect().top - el.getBoundingClientRect().top,
            head: visibleMsgs[0],
          };
        }
      }
      setVisibleTailFor(id, (n) => Math.max(n, Math.min(sess.msgs.length, n + MSG_WINDOW_STEP)));
      return;
    }
    if (!sess.hasOlder || sess.loadingOlder) return;
    // A failed page is retried only when the reader scrolls again, not on every render.
    if (fromScroll) olderFailedRef.current.delete(id);
    else if (olderFailedRef.current.has(id)) return;
    if (pagingAnchorRef.current || el.scrollTop > OLDER_PREFETCH_PX) return;
    if (!followRef.current.stick) {
      const first = el.querySelector<HTMLElement>(".m");
      if (first) {
        pagingAnchorRef.current = {
          node: first,
          top: first.getBoundingClientRect().top - el.getBoundingClientRect().top,
          head: visibleMsgs[0],
        };
      }
    }
    void loadOlderMessages(id).then((loaded) => {
      if (loaded) return;
      pagingAnchorRef.current = null;
      if (getState().sessions[id]?.hasOlder) olderFailedRef.current.add(id);
    });
  };

  /** Reading near the bottom of an earlier window pulls the next newer page in. */
  const maybeLoadNewer = (fromScroll = false) => {
    const el = msgsRef.current;
    const id = activeSessRef.current.id;
    const sess = id ? getState().sessions[id] : undefined;
    if (!el || !id || !sess || !sess.msgs.length) return;
    if (!sess.hasNewer || sess.loadingNewer) return;
    if (fromScroll) newerFailedRef.current.delete(id);
    else if (newerFailedRef.current.has(id)) return;
    const distBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distBottom > OLDER_PREFETCH_PX) return;
    void loadNewerMessages(id).then((loaded) => {
      if (loaded) {
        // Keep the top of the current historical window mounted so appending newer
        // turns below does not shift `sliceStart` upward and yank the viewport.
        const total = getState().sessions[id]?.msgs.length || 0;
        setVisibleTailFor(id, (n) => Math.max(n, total));
        return;
      }
      if (getState().sessions[id]?.hasNewer) newerFailedRef.current.add(id);
    });
  };

  useLayoutEffect(() => {
    const el = msgsRef.current;
    const hasMsgs = !!(cur && cur.msgs.length);
    const prev = activeSessRef.current;
    const switched = prev.id !== s.curSess;
    const justHydrated = !switched && !prev.hasMsgs && hasMsgs;
    const startedStreaming = shouldFollowNewStream(
      switched, prevStreamingRef.current, streaming, !!liveStream?.attached,
    );
    activeSessRef.current = { id: s.curSess, hasMsgs };
    prevStreamingRef.current = streaming;

    if (switched) {
      pagingAnchorRef.current = null;
      pagingHoldRef.current = null;
      restoreTargetRef.current = null;
      programmaticScrollRef.current = null;
    }
    if (startedStreaming) {
      restoreTargetRef.current = null;
      programmaticScrollRef.current = null;
      followRef.current.resume();
    }

    if (switched || justHydrated) {
      const saved = s.curSess ? sessionViews.get(s.curSess)?.chat : undefined;
      if ((!saved || saved.stick) && !cur?.hasNewer) {
        restoreTargetRef.current = null;
        programmaticScrollRef.current = null;
        followRef.current.resume();
        if (el) stickToBottom(el, followRef.current);
        if (hasMsgs) saveCurrentSessionScroll();
        syncJump();
        queueMicrotask(maybeLoadOlder);
        return;
      }
      if (saved && el && hasMsgs && s.curSess) {
        const landed = restoreScrollFromBottom(el, followRef.current, saved.fromBottom);
        programmaticScrollRef.current = { id: s.curSess, top: landed };
        restoreTargetRef.current = {
          id: s.curSess, fromBottom: saved.fromBottom, until: Date.now() + RESTORE_HOLD_MS,
        };
      } else {
        followRef.current.leave();
      }
      syncJump();
      queueMicrotask(maybeLoadOlder);
      return;
    }

    const anchor = pagingAnchorRef.current;
    if (anchor && el && el.contains(anchor.node) && visibleMsgs[0] !== anchor.head) {
      pagingAnchorRef.current = null;
      const nowTop = anchor.node.getBoundingClientRect().top - el.getBoundingClientRect().top;
      el.scrollTop += nowTop - anchor.top;
      pagingHoldRef.current = { node: anchor.node, top: anchor.top, until: Date.now() + PAGING_HOLD_MS };
      saveCurrentSessionScroll();
      syncJump();
      queueMicrotask(maybeLoadOlder);
      return;
    }
    const restore = restoreTargetRef.current;
    if (restore && restore.id === s.curSess && !followRef.current.stick) {
      if (Date.now() < restore.until && el && hasMsgs) {
        const landed = restoreScrollFromBottom(el, followRef.current, restore.fromBottom);
        programmaticScrollRef.current = { id: s.curSess, top: landed };
        syncJump();
        queueMicrotask(maybeLoadOlder);
        return;
      }
      restoreTargetRef.current = null;
    }
    if (!el || !followRef.current.stick || cur?.hasNewer) {
      if (cur?.hasNewer) followRef.current.leave();
      syncJump();
      queueMicrotask(maybeLoadOlder);
      queueMicrotask(maybeLoadNewer);
      return;
    }
    stickToBottom(el, followRef.current);
    if (hasMsgs) saveCurrentSessionScroll();
    syncJump();
    queueMicrotask(maybeLoadOlder);
  });

  useEffect(() => {
    const inner = msgsInnerRef.current;
    const el = msgsRef.current;
    if (!inner || !el) return;
    const ro = new ResizeObserver(() => {
      const hold = pagingHoldRef.current;
      if (hold) {
        if (Date.now() < hold.until && el.contains(hold.node)) {
          const nowTop = hold.node.getBoundingClientRect().top - el.getBoundingClientRect().top;
          if (nowTop !== hold.top) el.scrollTop += nowTop - hold.top;
          return;
        }
        pagingHoldRef.current = null;
      }
      const restore = restoreTargetRef.current;
      if (restore && restore.id === activeSessRef.current.id && !followRef.current.stick) {
        if (Date.now() < restore.until) {
          const landed = restoreScrollFromBottom(el, followRef.current, restore.fromBottom);
          programmaticScrollRef.current = { id: restore.id, top: landed };
          syncJump();
          return;
        }
        restoreTargetRef.current = null;
      }
      if (pagingAnchorRef.current || !followRef.current.stick) return;
      stickToBottom(el, followRef.current);
      saveCurrentSessionScroll();
      syncJump();
    });
    ro.observe(inner);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useLayoutEffect(() => {
    const ta = taRef.current;
    if (!ta || (!pendingReq && pendingQuestion)) return;
    const area = inputAreaRef.current;
    const el = msgsRef.current;
    const wasStick = followRef.current.stick;
    // Hold `.input-area` height during the `"auto"` probe so `.chat` never
    // briefly expands, clamps `scrollTop` down, and fires a false upward-scroll.
    const prevAreaHeight = area ? area.offsetHeight : 0;
    if (area && prevAreaHeight > 0) area.style.minHeight = `${prevAreaHeight}px`;
    ta.style.height = "auto";
    ta.style.height = Math.min(ta.scrollHeight, 220) + "px";
    if (area) area.style.minHeight = "";
    if (skillHlRef.current) skillHlRef.current.scrollTop = ta.scrollTop;
    if (el && wasStick && !pagingAnchorRef.current && !restoreTargetRef.current) {
      stickToBottom(el, followRef.current);
      saveCurrentSessionScroll();
      syncJump();
    }
  }, [s.inputText, !!pendingReq, !!pendingQuestion]);

  useEffect(() => { setSlashActive(0); }, [s.inputText]);

  useEffect(() => {
    const area = inputAreaRef.current;
    const wrap = chatWrapRef.current;
    if (!area || !wrap) return;
    const measure = () => wrap.style.setProperty("--composer-height", `${area.offsetHeight}px`);
    const observer = new ResizeObserver(measure);
    observer.observe(area);
    measure();
    return () => observer.disconnect();
  }, []);

  const ctxPct = sessionRingPercent(s.curSess, cur);
  const workspace = cur?.dir || s.pendingNewChatDir || s.serverDir || "";
  const projectDir = cur ? (cur.projectDir || cur.dir || workspace) : workspace;
  const projectName = useMemo(() => {
    if (!projectDir) return "";
    const target = normDir(projectDir);
    const matched = (s.workspaces || []).find((w) => normDir(w.dir) === target);
    return matched?.name || projectNameForDir(projectDir);
  }, [projectDir, s.workspaces]);
  const forkSource = cur?.forkedFrom ? s.sessions[cur.forkedFrom] : null;
  const forkAfterIdx = useMemo(() => {
    if (!cur?.forkedFrom || !cur.forkedAtUuid) return -1;
    return cur.msgs.findIndex((m) => m.uuid === cur.forkedAtUuid);
  }, [cur?.forkedFrom, cur?.forkedAtUuid, cur?.msgs]);
  // In-chat turn picking for a whole-session share: every turn that starts a
  // shareable Q&A gets a checkbox in front of it (WorkBuddy style).
  const shareSelect = s.shareSelect && s.shareSelect.sessionId === s.curSess ? s.shareSelect : null;
  const shareSelectOn = !!shareSelect;
  /** Loaded-window index -> identity of the user message that starts a turn. */
  const shareTurnStarts = useMemo(() => {
    if (!shareSelectOn) return null;
    const msgs = cur?.msgs ?? [];
    const starts = new Map<number, string>();
    for (const t of extractShareTurns(msgs, workspace)) {
      if (t.userMsgIdx != null) starts.set(t.userMsgIdx, shareTurnKey(msgs[t.userMsgIdx]));
    }
    return starts;
  }, [shareSelectOn, cur?.msgs, workspace]);
  const knownShareKeys = useRef<Set<string>>(new Set());
  useEffect(() => {
    if (!shareSelectOn) knownShareKeys.current = new Set();
  }, [shareSelectOn]);
  useEffect(() => {
    const sel = getState().shareSelect;
    if (!sel || sel.sessionId !== s.curSess || sel.selected !== null) return;
    let cancelled = false;
    void awaitSessionHydration(sel.sessionId).then(() => {
      if (cancelled) return;
      const now = getState().shareSelect;
      if (!now || now.sessionId !== sel.sessionId || now.selected !== null) return;
      const sess = getState().sessions[sel.sessionId];
      if (!sess) return;
      const keys = extractShareTurns(sess.msgs, sess.dir || "")
        .map((t) => (t.userMsgIdx != null ? shareTurnKey(sess.msgs[t.userMsgIdx]) : ""))
        .filter((k) => !!k);
      knownShareKeys.current = new Set(keys);
      setShareSelection(sel.sessionId, keys);
    });
    return () => { cancelled = true; };
  }, [s.shareSelect, s.curSess]);
  // Turns that page in or hydrate after the pre-selection were never seen, so
  // tick them too; a turn the user unchecked stays unchecked because its key
  // is already known.
  useEffect(() => {
    if (!shareSelect || shareSelect.selected === null || !shareTurnStarts) return;
    const fresh = [...new Set(shareTurnStarts.values())].filter((k) => !knownShareKeys.current.has(k));
    if (!fresh.length) return;
    fresh.forEach((k) => knownShareKeys.current.add(k));
    setShareSelection(shareSelect.sessionId, [...shareSelect.selected, ...fresh]);
  }, [shareSelect, shareTurnStarts]);
  const files = useFilesPanel(s.curSess, workspace);
  const fileContext = useMemo<ChatFileContext | undefined>(() => s.curSess ? {
    sessionId: s.curSess, workspace, canOpenHost: true, scope: files.scope,
  } : undefined, [s.curSess, workspace, files.scope]);
  const detailsScopeKey = JSON.stringify([s.accountId, s.curSess ?? "", workspace]);
  useEffect(() => {
    setCtxOpen(false);
    setTitleEditing(false);
    setHeaderMenu(null);
    setDetailsOpen(false);
  }, [s.curSess]);
  useEffect(() => {
    if (detailsScopeRef.current !== detailsScopeKey) {
      detailsScopeRef.current = detailsScopeKey;
      handledDetailsSigRef.current = null;
      prevBusyForDetailsRef.current = false;
      setPrefetchedGitStatus(null);
      setDetailsOpen(false);
    }
    if (!workspace || s.booting) return;
    const wasBusy = prevBusyForDetailsRef.current;
    prevBusyForDetailsRef.current = busy;
    const initialVisit = handledDetailsSigRef.current === null;
    if (busy && !initialVisit) return;
    let cancelled = false;
    const scopeAtStart = detailsScopeKey;
    const checkGitChanges = async () => {
      const res = await api.gitStatusApi(workspace, []);
      if (cancelled || detailsScopeRef.current !== scopeAtStart) return;
      if (!res.ok || !res.data) {
        setPrefetchedGitStatus(null);
        handledDetailsSigRef.current = "";
        return;
      }
      setPrefetchedGitStatus(res.data);
      const decision = shouldAutoOpenSessionDetails({
        status: res.data,
        handledSignature: handledDetailsSigRef.current,
        detailsOpen: detailsOpenRef.current,
      });
      handledDetailsSigRef.current = decision.nextHandledSignature;
      if (decision.open) setDetailsOpen(true);
    };
    if (initialVisit || wasBusy || !busy) {
      void checkGitChanges();
    }
    const onWake = () => {
      if (document.visibilityState === "hidden" || busy) return;
      void checkGitChanges();
    };
    window.addEventListener("focus", onWake);
    document.addEventListener("visibilitychange", onWake);
    return () => {
      cancelled = true;
      window.removeEventListener("focus", onWake);
      document.removeEventListener("visibilitychange", onWake);
    };
  }, [detailsScopeKey, workspace, s.booting, busy, cur?.sizeBytes]);
  // This page is where the session was left; reopening it comes back here.
  useEffect(() => {
    if (s.curSess && !s.booting) sessionViews.update(s.curSess, { page: "chat" });
  }, [s.curSess, s.booting]);
  // Neither the catalog nor this transcript has arrived yet: a placeholder,
  // not the new-chat screen, or opening a chat flashes "Agentica / welcome".
  const loadingChat = s.booting || sessionHydrating(cur);
  // Each chat runs on its own model; a new-chat screen shows the project's
  // default (or the one picked there) until the chat exists.
  useEffect(() => { void loadSessionModel(s.curSess); }, [s.curSess]);
  // A chat opened before shows its own model at once; one never asked about
  // keeps the slot empty until it is known rather than flashing the default.
  const chatModel = s.curSess && s.sessionModel?.id === s.curSess ? s.sessionModel : cachedSessionModel(s.curSess);
  const modelPending = !chatModel && !sessionModelKnown(s.curSess);
  const approvalMode = chatApprovalMode(s.curSess);
  const pendingProfile = !s.curSess && s.pendingModel
    ? (s.profilesData.profiles || []).find((p: any) => p.name === s.pendingModel)
    : null;
  const shownProfile = pendingProfile?.name || chatModel?.profile || s.serverProfile || s.profilesData.active || "default";
  const shownProvider = pendingProfile?.model_provider || chatModel?.provider || s.serverProvider;
  const shownModel = pendingProfile?.model_name || chatModel?.model || s.serverModelName || s.serverModel;
  const shownEffort = pendingProfile ? pendingProfile.reasoning_effort : chatModel ? chatModel.effort : s.serverReasoningEffort;
  const pendingModelSwitch = chatModel?.pendingSwitch ?? null;
  const pendingFromEp = pendingModelSwitch ? formatModelSwitchEndpoint(pendingModelSwitch.from) : null;
  const pendingToEp = pendingModelSwitch ? formatModelSwitchEndpoint(pendingModelSwitch.to) : null;
  const modelBtnHint = s.modelDDOpen
    ? undefined
    : (pendingFromEp && pendingToEp
      ? S.chat.modelSwitchPendingHint(pendingFromEp.label, pendingToEp.label)
      : S.chat.switchProfile);
  const shownSupportsImages = pendingProfile
    ? (pendingProfile.supports_images !== undefined ? Boolean(pendingProfile.supports_images) : s.serverSupportsImages)
    : chatModel
      ? (chatModel.supportsImages !== undefined ? chatModel.supportsImages : s.serverSupportsImages)
      : (modelPending ? true : s.serverSupportsImages);
  const modelSaving = s.curSess !== null && s.sessionModelSaving === s.curSess;
  const canResumeQueue = canResumeQueuedMessages({
    showStop,
    hasDraft,
    queuedCount: queued.length,
    modelSaving,
    compacting,
  });
  // The label only speaks about delivery while there is a turn to deliver to;
  // an idle Enter simply sends (or resumes parked queue items when the draft is empty).
  const sendLabel = !busy
    ? (canResumeQueue ? S.chat.sendResumeQueue : S.chat.send)
    : enterMode === "steer" ? S.chat.sendSteer : S.chat.sendQueue;
  const skillTokens = findSkillTokens(s.inputText, invocableSkills(s.pluginsData.skills || []));
  // Tokens are drawn in an overlay under the textarea; hit-test their boxes so
  // a click on any skill name opens the skill while a click elsewhere edits.
  const hitSkillToken = (x: number, y: number): string | null => {
    const hl = skillHlRef.current;
    if (!skillTokens.length || !hl) return null;
    for (const mark of Array.from(hl.querySelectorAll<HTMLElement>("mark.skill-ref-hl"))) {
      const hit = Array.from(mark.getClientRects()).some((r) => x >= r.left && x <= r.right && y >= r.top && y <= r.bottom);
      if (hit) return mark.dataset.skill || null;
    }
    return null;
  };

  return (
    <>
      <div className={"main" + ((!cur || !cur.msgs.length) && !loadingChat ? " chat-empty" : "")}>
        <div className="topbar chat-topbar">
          <div className="topbar-row">
            <div className="tb-l">
              <nav className="tb-breadcrumb" aria-label={S.chat.breadcrumbAria}>
                {projectDir && (
                  <>
                    <button
                      type="button"
                      className="tb-project-btn has-hint hint-start hint-below"
                      data-hint={S.chat.newInNamedProject(projectName)}
                      aria-label={S.chat.newInNamedProject(projectName)}
                      onClick={() => {
                        setHeaderMenu(null);
                        newChatInDir(projectDir);
                      }}
                    >
                      <ProjectBadge name={projectName} />
                      <span className="tb-project-name">{projectName}</span>
                    </button>
                    <span className="tb-breadcrumb-sep" aria-hidden="true">/</span>
                  </>
                )}
                <div className="tb-title-slot">
                  {titleEditing && s.curSess && cur ? (
                    <RenameInput className="tb-chat-rename-input" initial={cur.title}
                                 onDone={(name) => {
                                   setTitleEditing(false);
                                   if (name !== null && s.curSess) void renameSession(s.curSess, name);
                                 }} />
                  ) : cur && s.curSess && focusedSubagent ? (
                    <div className="tb-crumb-lineage">
                      <button
                        type="button"
                        className="tb-crumb-parent"
                        title={S.chat.subagentBackToParent}
                        onClick={closeSubagentMain}
                      >
                        <span className="tb-chat-title">{cur.title}</span>
                      </button>
                      <span className="tb-crumb-sep" aria-hidden="true">/</span>
                      <SubagentBreadcrumbTitle
                        sessionId={s.curSess}
                        agentId={focusedSubagent.agentId}
                        label={focusedSubagent.label}
                        onSelectMain={(aid, lbl) => openSubagentMain(s.curSess!, aid, { label: lbl })}
                        onOpenAside={(aid, lbl) => {
                          closeSubagentMain();
                          requestOpenSubagentTab(s.curSess!, aid, { label: lbl });
                        }}
                      />
                    </div>
                  ) : cur && s.curSess ? (
                    <button
                      type="button"
                      className={"tb-title-btn" + (headerMenu ? " open" : "")}
                      aria-haspopup="menu"
                      aria-expanded={!!headerMenu}
                      aria-label={S.chat.sessionActionsFor(cur.title)}
                      title={cur.title}
                      onClick={(e) => {
                        if (e.detail >= 2) return;
                        const anchor = e.currentTarget.getBoundingClientRect();
                        setHeaderMenu((prev) => (prev ? null : { anchor }));
                      }}
                      onDoubleClick={(e) => {
                        if ((e.target as HTMLElement).closest(".tb-title-chev")) return;
                        setHeaderMenu(null);
                        setTitleEditing(true);
                      }}
                      onContextMenu={(e) => {
                        e.preventDefault();
                        setHeaderMenu({ anchor: new DOMRect(e.clientX, e.clientY, 0, 0) });
                      }}
                    >
                      <span className="tb-chat-title">{cur.title}</span>
                      <span className="tb-title-chev" aria-hidden="true"><IconChevronDown /></span>
                    </button>
                  ) : (
                    <span className="tb-chat-title tb-chat-title-idle">
                      {loadingChat ? "" : S.chat.newConversation}
                    </span>
                  )}
                </div>
              </nav>
              {headerMenu && s.curSess && cur && (
                <SessionActionMenu
                  id={s.curSess}
                  anchor={headerMenu.anchor}
                  pinned={!!cur.pinned}
                  isDraft={isDraftSession(cur)}
                  gitBranch={cur.gitBranch}
                  dir={cur.projectDir || cur.dir}
                  onClose={() => setHeaderMenu(null)}
                  onRename={() => setTitleEditing(true)}
                />
              )}
            </div>
            <div className="tb-r">
              {s.curSess && (
                <BackgroundJobs
                  key={JSON.stringify([s.accountId, s.curSess])}
                  sessionId={s.curSess}
                  streaming={streaming}
                  onOpenFile={files.browsePath}
                />
              )}
              <div className="tb-controls-group">
                <div className="tb-details-wrap">
                  <button
                    ref={detailsBtnRef}
                    type="button"
                    className={"ib has-hint hint-end hint-below" + (detailsOpen ? " on" : "")}
                    aria-pressed={detailsOpen}
                    aria-expanded={detailsOpen}
                    data-hint={detailsOpen ? undefined : S.chat.toggleDetails}
                    aria-label={S.chat.toggleDetails}
                    onClick={() => setDetailsOpen((v) => !v)}
                  >
                    <IconSessionDetails />
                  </button>
                  {detailsOpen && (
                    <SessionDetailsPopover
                      anchorRef={detailsBtnRef}
                      sessionId={s.curSess}
                      workspace={workspace}
                      initialGitStatus={prefetchedGitStatus}
                      onGitStatus={(st) => {
                        setPrefetchedGitStatus(st);
                        if (detailsOpenRef.current) {
                          handledDetailsSigRef.current = gitChangesSignature(st);
                        }
                      }}
                      onClose={() => setDetailsOpen(false)}
                      onOpenDiff={(diffFiles, focusPath) => {
                        if (!s.curSess && workspace) createSession(workspace);
                        files.openReview(0, diffFiles, focusPath);
                      }}
                      onOpenFiles={() => {
                        if (!s.curSess && workspace) createSession(workspace);
                        files.setOpen(true);
                        files.activate("files");
                      }}
                    />
                  )}
                </div>
                <button
                  type="button"
                  className={"ib has-hint hint-end hint-below" + (terminalDrawer?.open ? " on" : "")}
                  aria-pressed={terminalDrawer?.open ?? false}
                  data-hint={S.chat.toggleTerminalDrawer}
                  aria-label={S.chat.toggleTerminalDrawer}
                  disabled={!workspace}
                  onClick={() => {
                    const id = s.curSess || createSession(workspace);
                    updateTerminalDrawer(id, d => ({ ...d, open: !d.open }));
                  }}
                >
                  <IconPanelBottom />
                </button>
                <button
                  type="button"
                  className={"ib has-hint hint-end hint-below" + (files.open ? " on" : "")}
                  aria-pressed={files.open}
                  data-hint={S.chat.toggleRightPanel}
                  aria-label={S.chat.toggleRightPanel}
                  onClick={() => {
                    if (!s.curSess && workspace) createSession(workspace);
                    files.setOpen(!files.open);
                  }}
                >
                  <IconSidebarRight />
                </button>
              </div>
            </div>
          </div>
          <div className="topbar-tabs" role="tablist">
            <span className="tb-tab active" role="tab" aria-selected="true">{S.chat.chatTab}</span>
            {s.curSess && (
              <Link className="tb-tab trace-link" to={`/traces?sessionId=${s.curSess}`}>
                {S.chat.viewTrace}
              </Link>
            )}
          </div>
        </div>
        <div className={"chat-wrap" + (focusedSubagent ? " sa-main-open" : "")} ref={chatWrapRef}>
          {!focusedSubagent && (
          <SearchJump
            sessionId={s.curSess}
            msgCount={cur?.msgs.length || 0}
            areaRef={msgsRef}
            onLeaveFollow={() => { restoreTargetRef.current = null; programmaticScrollRef.current = null; followRef.current.leave(); saveCurrentSessionScroll(); }}
          />
          )}
          <div className="chat" id="chatArea" ref={msgsRef} hidden={Boolean(focusedSubagent)}
            onWheel={(e) => { pagingHoldRef.current = null; restoreTargetRef.current = null; programmaticScrollRef.current = null; followRef.current.wheel(e.deltaY); saveCurrentSessionScroll(); syncJump(); }}
            onTouchStart={(e) => { pagingHoldRef.current = null; restoreTargetRef.current = null; programmaticScrollRef.current = null; followRef.current.touchStart(e.touches[0]?.clientY ?? 0); }}
            onMouseDown={() => { restoreTargetRef.current = null; }}
            onKeyDown={() => { restoreTargetRef.current = null; }}
            onTouchMove={(e) => { followRef.current.touchMove(e.touches[0]?.clientY ?? 0); saveCurrentSessionScroll(); syncJump(); }}
            onTouchEnd={() => followRef.current.touchEnd()}
            onScroll={() => {
              const el = msgsRef.current;
              if (!el || activeSessRef.current.id !== s.curSess) return;
              const prog = programmaticScrollRef.current;
              if (prog && prog.id === s.curSess && Math.abs(el.scrollTop - prog.top) <= 2) {
                programmaticScrollRef.current = null;
                followRef.current.leave();
                syncJump();
                maybeLoadOlder(true);
                return;
              }
              programmaticScrollRef.current = null;
              restoreTargetRef.current = null;
              if (cur?.hasNewer) {
                followRef.current.leave();
              } else {
                followRef.current.scrolled({
                  scrollTop: el.scrollTop,
                  scrollHeight: el.scrollHeight,
                  clientHeight: el.clientHeight,
                });
              }
              if (
                followRef.current.stick
                && s.curSess
                && visibleTail > MSG_WINDOW_SIZE * 2
                && totalMsgs > MSG_WINDOW_SIZE
              ) {
                setVisibleTailFor(s.curSess, MSG_WINDOW_SIZE);
              }
              saveCurrentSessionScroll();
              syncJump();
              maybeLoadOlder(true);
              maybeLoadNewer(true);
            }}>
            <div className="msgs" ref={msgsInnerRef}>
              {(!cur || !cur.msgs.length) && loadingChat ? (
                <div className="chat-loading" aria-live="polite"><IconSpinner /><span>{S.common.loading}</span></div>
              ) : !cur || !cur.msgs.length ? (
                <div className="welcome welcome-new">
                  <Logo className="w-icon-img" />
                  <h2>Agentica</h2>
                  <p>{S.chat.welcome}</p>
                </div>
              ) : (
                <>
                  {cur.hasOlder && (
                    <div className="chat-older" aria-live="polite">
                      {cur.loadingOlder && <><IconSpinner /><span>{S.common.loading}</span></>}
                    </div>
                  )}
                  {sliceStart > 0 && (
                    <div className="chat-older">
                      <button type="button" className="chat-older-btn" onClick={() => setVisibleTailFor(s.curSess, (n) => n + MSG_WINDOW_STEP)}>
                        {S.chat.showMore(sliceStart)}
                      </button>
                    </div>
                  )}
                  {cur.forkedFrom && forkAfterIdx < 0 && !cur.hasOlder && sliceStart === 0 && (
                    <div className="m m-divider">
                      <ForkTimelineDivider
                        sourceTitle={forkSource?.title}
                        onOpenSource={forkSource ? () => switchTo(cur.forkedFrom!) : undefined}
                      />
                    </div>
                  )}
                  {visibleMsgs.map((m, i) => {
                    const idx = sliceStart + i;
                    const isLiveMsg = Boolean(
                      s.curSess && (
                        s.streams[s.curSess]?.aiMsg === m
                        || (!s.streams[s.curSess] && cur.running && idx === cur.msgs.length - 1 && m.role === "assistant" && !m.compact && !m.modelSwitch && m.inFlight)
                      ),
                    );
                    return (
                      <Fragment key={keyOfMsg(m)}>
                        <MessageView idx={idx} m={m} sessionId={s.curSess} workspace={workspace}
                          turn={(cur.olderTurns || 0) + turnOf(cur.msgs, idx)}
                          onOpenFile={files.browsePath} onOpenReview={files.openReview} onOpenSkill={files.openSkill}
                          fileContext={fileContext}
                          live={isLiveMsg}
                          pendingToolCallId={isLiveMsg ? pendingToolCallId : undefined}
                          sharePick={shareTurnStarts?.has(idx) ? {
                            checked: shareSelect?.selected?.includes(shareTurnStarts.get(idx)!) ?? false,
                            onToggle: () => { if (s.curSess) toggleShareTurn(s.curSess, shareTurnStarts.get(idx)!); },
                          } : undefined} />
                        {cur.forkedFrom && idx === forkAfterIdx && (
                          <div className="m m-divider">
                            <ForkTimelineDivider
                              sourceTitle={forkSource?.title}
                              onOpenSource={forkSource ? () => switchTo(cur.forkedFrom!) : undefined}
                            />
                          </div>
                        )}
                      </Fragment>
                    );
                  })}
                  {cur.hasNewer && (
                    <div className="chat-older" aria-live="polite">
                      {cur.loadingNewer && <><IconSpinner /><span>{S.common.loading}</span></>}
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
          <ChatNav
            sessionId={s.curSess}
            msgs={cur?.msgs || []}
            olderTurns={cur?.olderTurns || 0}
            hasOlder={!!cur?.hasOlder}
            hasNewer={!!cur?.hasNewer}
            outline={cur?.turnOutline}
            areaRef={msgsRef}
            onLeaveFollow={() => {
              pagingAnchorRef.current = null;
              pagingHoldRef.current = null;
              restoreTargetRef.current = null;
              programmaticScrollRef.current = null;
              followRef.current.leave();
              saveCurrentSessionScroll();
            }}
            onRevealIdx={(idx) => {
              const need = totalMsgs - idx;
              if (need > visibleTail) setVisibleTailFor(s.curSess, need);
            }}
            onLoadTurn={(turn) => (s.curSess ? jumpToTurn(s.curSess, turn) : Promise.resolve(false))}
          />
          {showJump && !focusedSubagent && (
            <button type="button" className="scroll-bottom-btn visible has-hint hint-end" data-hint={S.chat.jumpLatest} aria-label={S.chat.jumpLatest}
                    onClick={() => {
                      const sid = s.curSess;
                      const el = msgsRef.current;
                      restoreTargetRef.current = null;
                      programmaticScrollRef.current = null;
                      pagingAnchorRef.current = null;
                      pagingHoldRef.current = null;
                      if (sid && getState().sessions[sid]?.hasNewer) {
                        void jumpToLatest(sid).then((ok) => {
                          if (!ok || activeSessRef.current.id !== sid) return;
                          const area = msgsRef.current;
                          followRef.current.resume();
                          if (area) stickToBottom(area, followRef.current);
                          setVisibleTailFor(sid, MSG_WINDOW_SIZE);
                          saveCurrentSessionScroll();
                          setShowJump(false);
                        });
                        return;
                      }
                      followRef.current.resume();
                      if (el) stickToBottom(el, followRef.current);
                      if (sid && visibleTail > MSG_WINDOW_SIZE * 2) {
                        setVisibleTailFor(sid, MSG_WINDOW_SIZE);
                      }
                      saveCurrentSessionScroll();
                      setShowJump(false);
                    }}>
              <IconChevronDown />
            </button>
          )}
          {s.curSess && focusedSubagent && (
            <SubagentThreadPane
              sessionId={s.curSess}
              agentId={focusedSubagent.agentId}
              targetRunId={focusedSubagent.runId}
              visible
              mode="main"
              onLabel={(lbl) => {
                if (lbl && lbl !== focusedSubagent.label) {
                  openSubagentMain(s.curSess!, focusedSubagent.agentId, { label: lbl, runId: focusedSubagent.runId });
                }
              }}
              onOpenSubagent={(aid, lbl) => openSubagentMain(s.curSess!, aid, { label: lbl })}
              onOpenInSidebar={(aid, lbl) => {
                closeSubagentMain();
                requestOpenSubagentTab(s.curSess!, aid, { label: lbl, runId: focusedSubagent.runId });
              }}
              onOpenFile={files.browsePath}
            />
          )}
          <div className="input-area" ref={inputAreaRef} hidden={Boolean(focusedSubagent) && !pendingReq}>
          {pendingReq && (
            <ApprovalCard
              key={pendingReq.toolCallId}
              req={pendingReq}
              queueIndex={0}
              queueTotal={pendingApprovals.length}
              busy={decidingApproval}
              onDecide={(d) => void decideCurrentApproval(d)}
            />
          )}
          {!pendingReq && pendingQuestion && questionSessionId && (
            <QuestionComposer
              key={pendingQuestion.questionId}
              q={pendingQuestion}
              busy={!!questionStream?.answeringQuestion}
              stopping={!!questionStream?.cancelling}
              onAnswer={(a) => void answerCurrentQuestion(questionSessionId, pendingQuestion.questionId, a)}
              onEngage={async () => (await api.engageSessionQuestion(questionSessionId, pendingQuestion.questionId)).ok}
              onStop={() => void stopGen()}
            />
          )}
          {cur && <TodoDock todos={dockTodos(cur.msgs, busy)} live={streaming} />}
          {goalRun && (
            <div className="goal-bar" title={goalRun.progress}>
              <span className="goal-bar-status">{S.chat.goalBar(goalRun.status, goalRun.objective)}</span>
              {goalRun.progress && <span className="goal-bar-progress">{goalRun.progress}</span>}
            </div>
          )}
          {!!queued.length && (
            <QueueDock queued={queued} streaming={streaming} />
          )}
          {s.curSess && pendingModelSwitch && pendingFromEp && pendingToEp && (
            <div className="pending-model-banner" role="status">
              <span className="pending-model-banner-dot" aria-hidden="true" />
              <span className="pending-model-banner-text">
                <span>{S.chat.modelSwitchPendingLabel}</span>
                {" · "}
                <span className="pending-model-ep">{pendingFromEp.label}</span>
                {" → "}
                <span className="pending-model-ep strong">{pendingToEp.label}</span>
              </span>
              <button
                type="button"
                className="pending-model-banner-undo"
                disabled={modelSaving}
                onClick={() => { if (s.curSess) void cancelPendingSessionModel(s.curSess); }}
              >
                {S.chat.modelSwitchPendingUndo}
              </button>
            </div>
          )}
          {s.curSess && isInterruptedBannerVisible({
            session: cur,
            busy,
            loadingChat,
            hasPendingApproval: !!pendingReq,
            hasPendingQuestion: !!pendingQuestion,
            dismissedMarker: s.dismissedInterrupted[s.curSess],
          }) && (
            <div className="interrupted-banner" role="status">
              <span className="interrupted-banner-dot" aria-hidden="true" />
              <span className="interrupted-banner-text">{S.chat.interruptedTitle}</span>
              <div className="interrupted-banner-actions">
                <button
                  type="button"
                  className="interrupted-banner-btn"
                  onClick={() => {
                    const sid = s.curSess;
                    if (!sid) return;
                    clearInterruptedState(sid);
                    void sendMessage(sid, S.chat.interruptedResumePrompt, []);
                  }}
                >
                  {S.chat.interruptedResumeBtn}
                </button>
                <button
                  type="button"
                  className="interrupted-banner-close"
                  title={S.chat.interruptedDismiss}
                  aria-label={S.chat.interruptedDismiss}
                  onClick={() => dismissInterruptedBanner(s.curSess!, interruptedMarkerFor(cur))}
                >
                  <IconClose />
                </button>
              </div>
            </div>
          )}
          <div hidden={!pendingReq && !!pendingQuestion} className={"input-box" + (composerLocked ? " approval-locked" : "")} onPaste={(e) => {
            if (composerLocked) return;
            const files = imageFilesFromClipboard(e.clipboardData);
            if (files.length) {
              e.preventDefault();
              setState({ pendingFiles: [...getState().pendingFiles, ...files] });
              return;
            }
            if (e.target !== taRef.current || !taRef.current) return;
            const html = e.clipboardData?.getData("text/html");
            const converted = html ? pasteTextFromHtml(html) : null;
            if (converted == null) return;
            e.preventDefault();
            insertIntoTextarea(taRef.current, converted, (inputText) => setState({ inputText }));
          }} onDragOver={(e) => {
            if (composerLocked) return;
            e.preventDefault();
            e.currentTarget.classList.add("dragover");
          }}
             onDragLeave={(e) => e.currentTarget.classList.remove("dragover")}
             onDrop={(e) => {
               e.preventDefault();
               e.currentTarget.classList.remove("dragover");
               if (composerLocked) return;
               const files = Array.from(e.dataTransfer.files || []);
               if (files.length) setState({ pendingFiles: [...getState().pendingFiles, ...files] });
             }}>
            {slashOpen && (
              <CommandMenu groups={slashGroups} active={slashCursor} onPick={(it) => pick(it, slashHit)} onHover={setSlashActive}
                           className="slash-menu" emptyText={S.chat.slashEmpty} />
            )}
            {s.composerPicker && !slashOpen && !composerLocked && (
              <ComposerPicker
                key={s.composerPicker}
                menuRef={pickerRef}
                groups={s.composerPicker === "model" ? modelPickerGroups() : s.composerPicker === "skill" ? skillPickerGroups() : permissionPickerGroups()}
                searchPlaceholder={s.composerPicker === "model" ? S.chat.pickerSearchModel : s.composerPicker === "skill" ? S.chat.skillSearch : undefined}
                emptyText={
                  s.composerPicker === "model" && !(s.profilesData.profiles || []).length
                    ? S.chat.noProfiles
                    : s.composerPicker === "skill" && !invocableSkills(s.pluginsData.skills || []).length
                      ? S.chat.skillNone
                      : S.chat.pickerNoMatch
                }
                footer={s.composerPicker === "model"
                  ? { label: S.chat.manageProfiles, onClick: () => { setState({ composerPicker: null }); void primeSettings("profiles"); } }
                  : undefined}
                onClose={() => {
                  setState({ composerPicker: null });
                  requestAnimationFrame(() => taRef.current?.focus());
                }}
                onPick={(key) => {
                  const kind = getState().composerPicker;
                  setState({ composerPicker: null });
                  if (kind === "model") void pickSessionModel(key);
                  else if (kind === "skill") {
                    const text = getState().inputText;
                    const sel = savedSelRef.current;
                    const next = insertSkillToken(text, sel.start, sel.end, key);
                    applyComposerEdit(next.text, next.caret);
                    return;
                  }
                  else setApprovalMode(key as "read-only" | "auto" | "allow-all");
                  requestAnimationFrame(() => taRef.current?.focus());
                }}
              />
            )}
            {s.goalCompose && (
              <div className="goal-chip-row" inert={composerLocked ? true : undefined}>
                <span className="goal-chip">
                  <span className="goal-chip-label">{S.chat.goalMode}</span>
                  <span className="goal-chip-sep" aria-hidden />
                  {goalBudgetOpen ? (
                    <label className="goal-chip-budget">
                      <span>{S.chat.goalBudgetLabel}</span>
                      <input
                        ref={goalBudgetRef}
                        value={s.goalCompose.budgetText}
                        placeholder={S.chat.goalBudgetPlaceholder}
                        title={goalBudgetInvalid ? S.chat.goalBudgetInvalid : S.chat.goalBudgetHint}
                        className={goalBudgetInvalid ? "invalid" : undefined}
                        aria-invalid={goalBudgetInvalid}
                        onChange={(e) => setState({ goalCompose: { budgetText: e.target.value } })}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            e.stopPropagation();
                            saveGoalBudget();
                          } else if (e.key === "Escape") {
                            e.preventDefault();
                            e.stopPropagation();
                            cancelGoalBudget();
                          }
                        }}
                      />
                      <button
                        type="button"
                        className="goal-chip-budget-save has-hint hint-end"
                        data-hint={S.chat.goalBudgetSave}
                        aria-label={S.chat.goalBudgetSave}
                        disabled={goalBudgetInvalid}
                        onClick={saveGoalBudget}
                      >
                        <svg viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" aria-hidden>
                          <path d="M3.5 8.5l3 3 6-6" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                        </svg>
                      </button>
                    </label>
                  ) : (
                    <button
                      type="button"
                      className="goal-chip-budget-btn has-hint"
                      aria-label={goalBudgetSummary}
                      aria-expanded={false}
                      data-hint={S.chat.goalBudgetHint}
                      onClick={openGoalBudget}
                    >
                      <span>{goalBudgetSummary}</span>
                      <IconChevronDown />
                    </button>
                  )}
                  <button type="button" className="goal-chip-close has-hint hint-end" data-hint={S.chat.goalRemove} aria-label={S.chat.goalRemove} onClick={() => {
                    setState({ goalCompose: null });
                    taRef.current?.focus();
                  }}>
                    <IconClose />
                  </button>
                </span>
              </div>
            )}
            {s.pendingFiles.length > 0 && (
              <div className="file-list" inert={composerLocked ? true : undefined}>
                {s.pendingFiles.map((f, i) => (
                  <PendingFileChip key={i} file={f} onRemove={() => setState({ pendingFiles: s.pendingFiles.filter((_, j) => j !== i) })} />
                ))}
              </div>
            )}
            {pendingImages.length > 0 && !shownSupportsImages && (
              <div className="vision-note">{S.chat.visionFallback(s.serverMediaModel, s.serverConfigPath)}</div>
            )}
            <div className="input-ta-wrap">
            {skillTokens.length > 0 && (
              <div className="input-ta-hl" ref={skillHlRef} aria-hidden>
                {skillTokens.map((tok, i) => {
                  const prevEnd = i === 0 ? 0 : skillTokens[i - 1]!.end;
                  return (
                    <span key={`${tok.start}-${tok.name}`}>
                      {s.inputText.slice(prevEnd, tok.start)}
                      <mark className="skill-ref-hl" data-skill={tok.name}>{s.inputText.slice(tok.start, tok.end)}</mark>
                    </span>
                  );
                })}
                {s.inputText.slice(skillTokens[skillTokens.length - 1]!.end)}{"\n"}
              </div>
            )}
            <textarea
              ref={taRef}
              className="input-ta"
              rows={1}
              disabled={composerLocked}
              placeholder={compacting ? S.chat.placeholderCompacting : s.goalCompose ? S.chat.placeholderGoal : pendingReq ? S.chat.placeholderApproval : busy ? S.chat.placeholderStreaming : S.chat.placeholder}
              value={s.inputText}
              onChange={(e) => {
                setState({ inputText: e.target.value });
                syncTextareaSel(e.target);
              }}
              onSelect={(e) => syncTextareaSel(e.currentTarget)}
              onKeyUp={(e) => syncTextareaSel(e.currentTarget)}
              onBlur={(e) => {
                const ta = e.currentTarget;
                const start = ta.selectionStart ?? ta.value.length;
                const end = ta.selectionEnd ?? start;
                savedSelRef.current = { start, end };
              }}
              onScroll={(e) => { if (skillHlRef.current) skillHlRef.current.scrollTop = e.currentTarget.scrollTop; }}
              onMouseMove={(e) => {
                const over = !!hitSkillToken(e.clientX, e.clientY);
                e.currentTarget.style.cursor = over ? "pointer" : "";
                e.currentTarget.title = over ? S.chat.skillChipTip : "";
              }}
              onClick={(e) => {
                const ta = e.currentTarget;
                syncTextareaSel(ta);
                if (!skillTokens.length || e.detail !== 1 || ta.selectionStart !== ta.selectionEnd) return;
                const hit = hitSkillToken(e.clientX, e.clientY);
                if (hit) files.openSkill(hit);
              }}
              onKeyDown={(e) => {
                if (isImeKey(e.nativeEvent)) return;
                if (slashOpen && !compacting) {
                  if (e.key === "Escape") {
                    e.preventDefault();
                    if (slashHit) setDismissedSlashStart(slashHit.start);
                    return;
                  }
                  if (slashItems.length) {
                    if (e.key === "ArrowDown") {
                      e.preventDefault();
                      setSlashActive((n) => (n + 1) % slashItems.length);
                      return;
                    }
                    if (e.key === "ArrowUp") {
                      e.preventDefault();
                      setSlashActive((n) => (n - 1 + slashItems.length) % slashItems.length);
                      return;
                    }
                    if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) {
                      e.preventDefault();
                      pick(slashItems[slashCursor] || slashItems[0], slashHit);
                      return;
                    }
                  }
                }
                if (e.key === "Escape" && busy && !compacting) {
                  e.preventDefault();
                  void stopGen();
                  return;
                }
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  if (compacting) {
                    showToast(S.chat.compactWait);
                    return;
                  }
                  if (canResumeQueue && s.curSess) {
                    void drainQueue(s.curSess);
                    return;
                  }
                  // Cmd/Ctrl+Enter is the opposite of what plain Enter does
                  // (dsh `keymap.ts`: exactly Ctrl or Meta takes the
                  // accelerated path). Shift+Enter still breaks the line.
                  void submit(e.metaKey || e.ctrlKey ? "chord" : "enter");
                }
              }}
            />
            </div>
            <div className="input-foot">
              <div className="input-foot-l">
                <input type="file" multiple style={{ display: "none" }} id="fileInput" onChange={(e) => {
                  const files = Array.from(e.target.files || []);
                  if (files.length) setState({ pendingFiles: [...getState().pendingFiles, ...files] });
                  e.currentTarget.value = "";
                }} />
                <div className="plus-wrap" ref={plusWrapRef} inert={composerLocked ? true : undefined}>
                  <button type="button" className={"foot-btn plus-btn has-hint hint-start" + (plusOpen ? " on" : "")}
                          data-hint={plusOpen ? undefined : S.chat.plusMenu} aria-label={S.chat.plusMenu}
                          aria-haspopup="menu" aria-expanded={plusOpen}
                          onClick={() => {
                            setState({ approvalMenuOpen: false, modelDDOpen: false, composerPicker: null });
                            setPlusOpen(!plusOpen);
                          }}>
                    <IconPlus />
                  </button>
                  {plusOpen && (
                    <CommandMenu groups={plusGroups} active={plusActive} onPick={pick} onHover={setPlusActive}
                                 className="plus-menu" menuRef={plusMenuRef}
                                 onKeyDown={(e) => {
                                   if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                                     e.preventDefault();
                                     const d = e.key === "ArrowDown" ? 1 : -1;
                                     setPlusActive((n) => (n + d + plusItems.length) % plusItems.length);
                                   } else if (e.key === "Enter" || e.key === " ") {
                                     e.preventDefault();
                                     pick(plusItems[plusActive]);
                                   }
                                 }} />
                  )}
                </div>
                <ComposerDir />
                <div className="approval-wrap" ref={approvalWrapRef}>
                  <button className="foot-btn approval-btn has-hint hint-start"
                          data-hint={s.approvalMenuOpen ? undefined : S.chat.permHint(approvalMode)}
                          aria-label={S.chat.permLabel(approvalMode)}
                          onClick={() => {
                            setState({ approvalMenuOpen: !s.approvalMenuOpen, modelDDOpen: false, composerPicker: null });
                          }}>
                    <span className="quick-icon">{permIcon(approvalMode)}</span>
                    <span className="approval-label">{S.chat.permLabel(approvalMode)}</span>
                    <span className="arr"><IconChevronDown /></span>
                  </button>
                  {s.approvalMenuOpen && (
                    <div className="approval-dd open">
                      {(["read-only", "auto", "allow-all"] as const).map((mode) => (
                        <button key={mode} className={"quick-item" + (approvalMode === mode ? " active" : "")}
                                onClick={() => setApprovalMode(mode)}>
                          <span className="quick-icon">{permIcon(mode)}</span>
                          <span className="approval-label">{S.chat.permLabel(mode)}</span>
                          {approvalMode === mode && <span className="quick-check">✓</span>}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>
              <div className="input-foot-r">
                <div className="ctx-wrap" ref={ctxWrapRef}>
                  <button type="button" className={"foot-btn input-ctx has-hint" + (ctxOpen ? " on" : "")}
                          style={ctxPct === null ? { visibility: "hidden" } : undefined}
                          data-hint={ctxOpen ? undefined : S.chat.ctxUsage} aria-label={S.chat.ctxUsage}
                          aria-haspopup="dialog" aria-expanded={ctxOpen}
                          onPointerEnter={() => prefetchSessionUsage(s.curSess)}
                          onFocus={() => prefetchSessionUsage(s.curSess)}
                          onClick={() => setCtxOpen((v) => !v)}>
                    <span className="ctx-ring" style={{ ["--pct" as any]: (ctxPct ?? 0) + "%" }} />
                    {ctxPct ?? 0}%
                  </button>
                  {ctxOpen && (
                    <ContextUsageTip sessionId={s.curSess} fallback={cur} />
                  )}
                </div>
                <div className="input-model-wrap" ref={modelWrapRef}>
                  <button className={"foot-btn model-sel has-hint hint-end" + (pendingModelSwitch ? " is-pending" : "")}
                          style={modelPending ? { visibility: "hidden" } : undefined}
                          data-hint={modelBtnHint}
                          aria-label={modelBtnHint ?? S.chat.switchProfile}
                          onClick={() => {
                            const open = !s.modelDDOpen;
                            setState({ modelDDOpen: open, approvalMenuOpen: false, composerPicker: null });
                            if (open && s.curSess) void loadSessionModel(s.curSess);
                          }}>
                    {pendingModelSwitch && <span className="model-sel-pending-dot" aria-hidden="true" />}
                    {shownModel}
                  </button>
                  {s.modelDDOpen && (
                    <ModelDropdown
                      profiles={s.profilesData.profiles || []}
                      shownProfile={shownProfile}
                      shownProvider={shownProvider}
                      shownModel={shownModel}
                      shownEffort={shownEffort}
                      chatModel={chatModel}
                      saving={modelSaving}
                    />
                  )}
                </div>
                <button className={"act-btn has-hint hint-end " + (showStop ? "stop" : "send")}
                        // dsh: an empty draft dims the send button unless parked queue items can resume.
                        disabled={compacting || (!showStop && (modelSaving || (!hasDraft && !canResumeQueue)))}
                        data-hint={showStop ? S.chat.stop : sendLabel}
                        aria-label={showStop ? S.chat.stop : sendLabel}
                        onClick={(e) => showStop
                          ? stopGen()
                          : canResumeQueue && s.curSess
                            ? void drainQueue(s.curSess)
                            : void submit(e.metaKey || e.ctrlKey ? "chord" : "enter")}>
                  {showStop ? <IconStop /> : <IconSend />}
                </button>
              </div>
            </div>
          </div>
        </div>
        </div>
        {s.curSess && terminalDrawer && (
          <TerminalDrawer key={JSON.stringify([s.accountId, s.curSess])}
                          drawer={terminalDrawer} workspace={workspace} sessionId={s.curSess} />
        )}
      </div>
      <FilesPanel
        root={workspace}
        panel={files}
        onInsertReview={(text) => {
          const cur = getState().inputText;
          const next = cur.trim() ? `${cur.trimEnd()}\n\n${text}` : text;
          setState({ inputText: next });
          requestAnimationFrame(() => taRef.current?.focus());
        }}
        onSendReview={(text) => {
          if (composerLocked) {
            const cur = getState().inputText;
            const next = cur.trim() ? `${cur.trimEnd()}\n\n${text}` : text;
            setState({ inputText: next });
            return false;
          }
          const sessId = ensureSession();
          if (!sessId) return false;
          if (isCompacting(sessId)) {
            showToast(S.chat.compactWait);
            return false;
          }
          if (isBusy(sessId)) {
            enqueueMessage(sessId, text, []);
          } else {
            void sendMessage(sessId, text, []);
          }
          return true;
        }}
      />
      <WorktreePanel />
      <CuaFloatLayer
        sessionId={s.curSess}
        turnBusy={busy}
        hasPendingApproval={Boolean(pendingReq)}
        hasPendingQuestion={Boolean(pendingQuestion)}
      />
    </>
  );
}

function ModelDropdown({ profiles, shownProfile, shownProvider, shownModel, shownEffort, chatModel, saving }: {
  profiles: any[]; shownProfile: string; shownProvider: string; shownModel: string; shownEffort: string;
  chatModel: ReturnType<typeof cachedSessionModel>; saving: boolean;
}) {
  const S = useStrings();
  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState(0);
  const q = query.trim().toLowerCase();
  const filtered = useMemo(() => {
    if (!q) return profiles;
    return profiles.filter((p) =>
      `${p.name || ""} ${p.model_provider || ""} ${p.model_name || ""}`.toLowerCase().includes(q));
  }, [profiles, q]);
  useEffect(() => {
    const idx = filtered.findIndex((p: any) => p.name === shownProfile);
    setCursor(idx >= 0 ? idx : 0);
  }, [q, shownProfile, filtered.length]);
  const effortHint = chatModel?.source !== "session" ? S.chat.effortPinsProfile
    : chatModel.effortOverride ? S.chat.effortResetKeepsProfile : "";
  const effortHintId = useId();
  return (
    <div className="model-dd open">
      <div className="dd-config-card">
        <div className="dd-config-row"><span>Profile</span><strong>{shownProfile}</strong></div>
        <div className="dd-config-row"><span>{S.chat.model}</span><strong>{shownProvider}/{shownModel}</strong></div>
        {chatModel?.effortOptions?.length ? (
          <>
            <label className="dd-config-row dd-effort-row">
              <span>{S.chat.reasoningEffort}</span>
              <select value={chatModel.effortOverride ?? ""} disabled={saving} aria-busy={saving}
                      aria-describedby={effortHint ? effortHintId : undefined}
                      onChange={(e) => void pickSessionEffort(chatModel.id, chatModel.profile, e.currentTarget.value || null)}>
                <option value="">{chatModel.effortOverride ? S.chat.defaultEffort : S.chat.defaultEffortWithValue(shownEffort || S.chat.endpointDefaultEffort)}</option>
                {chatModel.effortOptions.map((effort) => <option key={effort} value={effort}>{effort}</option>)}
              </select>
            </label>
            {effortHint && <div id={effortHintId} className="dd-effort-note">{effortHint}</div>}
          </>
        ) : (
          <div className="dd-config-row dd-effort-row">
            <span>{S.chat.reasoningEffort}</span><strong>{shownEffort || S.chat.endpointDefaultEffort}</strong>
          </div>
        )}
      </div>
      <div className="dd-section">{S.chat.switchProfile}</div>
      {profiles.length > 0 && (
        <label className="dd-search">
          <IconSearch />
          <input type="search" autoFocus value={query} placeholder={S.chat.pickerSearchModel}
                 onChange={(e) => setQuery(e.target.value)}
                 onKeyDown={(e) => {
                   if (e.key === "ArrowDown" && filtered.length) {
                     e.preventDefault();
                     setCursor((c) => (c + 1) % filtered.length);
                   } else if (e.key === "ArrowUp" && filtered.length) {
                     e.preventDefault();
                     setCursor((c) => (c - 1 + filtered.length) % filtered.length);
                   } else if (e.key === "Enter" && filtered[cursor]) {
                     e.preventDefault();
                     void pickSessionModel(filtered[cursor].name);
                   } else if (e.key === "Escape") {
                     e.preventDefault();
                     if (query) setQuery(""); else setState({ modelDDOpen: false });
                   }
                 }} />
        </label>
      )}
      <div className="dd-profile-list">
        {!profiles.length && <div className="dd-empty">{S.chat.noProfiles}</div>}
        {profiles.length > 0 && !filtered.length && <div className="dd-empty">{S.chat.pickerNoMatch}</div>}
        {filtered.map((p: any, i: number) => (
          <button key={p.name}
                  disabled={saving}
                  className={"dd-profile" + (p.name === shownProfile ? " active" : "") + (i === cursor ? " kb-focus" : "")}
                  onMouseEnter={() => setCursor(i)}
                  onClick={() => void pickSessionModel(p.name)}>
            <div className="dd-p-name">{p.name}{p.name === shownProfile ? <span className="dd-active"> ●</span> : null}</div>
            <div className="dd-p-model">{p.model_provider}/{p.model_name}</div>
          </button>
        ))}
      </div>
      <button className="dd-manage" onClick={() => { setState({ modelDDOpen: false }); void primeSettings("profiles"); }}>{S.chat.manageProfiles}</button>
    </div>
  );
}

/** Scrolls the chat to the turn a sidebar search hit points at. It draws
 *  nothing: finding text is the workspace search box's job now, and this is
 *  only the half that has to live next to the message list. */
function SearchJump({ sessionId, msgCount, areaRef, onLeaveFollow }: {
  sessionId: string | null;
  msgCount: number;
  areaRef: RefObject<HTMLDivElement | null>;
  onLeaveFollow: () => void;
}) {
  const s = useAppState();
  const target = s.chatSearchTarget?.sessionId === sessionId ? s.chatSearchTarget : null;
  const activeQuery = s.sidebarSearch.trim() || (target?.query.trim() ?? "");
  const lastScrolledSeq = useRef<number>(0);

  useEffect(() => {
    const root = areaRef.current;
    if (!root) return;
    let obs: MutationObserver | null = null;
    let frame = 0;
    const observe = () => obs?.observe(root, { childList: true, subtree: true });
    const run = (shouldScroll: boolean) => {
      // Highlighting rewrites text nodes under the very list it watches. A flag
      // set around the rewrite does not help: observer callbacks run as a
      // microtask, after the flag is already cleared, so each rewrite looked
      // like a fresh change and queued the next, forever. Stop watching while
      // we write and drop what the write itself queued.
      obs?.disconnect();
      try {
        const mark = applyChatSearchHighlights(root, activeQuery, target?.turn, target?.role);
        if (shouldScroll && target) {
          onLeaveFollow();
          const sel = target.role
            ? `.m[data-turn="${target.turn}"][data-role="${target.role}"]`
            : `.m[data-turn="${target.turn}"]`;
          const msgEl = root.querySelector<HTMLElement>(sel)
            || root.querySelector<HTMLElement>(`.m[data-turn="${target.turn}"]`);
          const scrollTarget = (mark && msgEl?.contains(mark)) ? mark : msgEl;
          if (scrollTarget) {
            // Smooth only for a short hop. Across a long transcript the animation
            // is cancelled by the first layout change on the way (late Markdown,
            // images), stranding the view at the bottom, far from the hit.
            const area = root.getBoundingClientRect();
            const far = Math.abs(scrollTarget.getBoundingClientRect().top - area.top) > area.height * 3;
            scrollTarget.scrollIntoView({ behavior: far ? "auto" : "smooth", block: "center" });
            if (mark && msgEl?.contains(mark)) lastScrolledSeq.current = target.seq;
          }
        }
      } finally {
        obs?.takeRecords();
        observe();
      }
    };
    const needScroll = Boolean(target && target.seq !== lastScrolledSeq.current);
    run(needScroll);
    if (!activeQuery) return;
    obs = new MutationObserver(() => {
      // Messages arrived or were paged in: highlight them, once per frame however
      // many mutations a render produced.
      if (frame) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        run(Boolean(target && target.seq !== lastScrolledSeq.current));
      });
    });
    observe();
    return () => {
      obs?.disconnect();
      if (frame) cancelAnimationFrame(frame);
    };
  }, [activeQuery, target?.seq, target?.turn, target?.role, msgCount, sessionId]);
  return null;
}

/** Centered context compaction divider; clicking opens the rendered session notes drawer. */
function CompactCard({ c, onOpenFile, fileContext }: { c: NonNullable<ChatMsg["compact"]>; onOpenFile?: (path: string) => void; fileContext?: ChatFileContext }) {
  const S = useStrings();
  const [open, setOpen] = useState(false);
  if (c.pending) {
    return (
      <TimelineSystemDivider
        icon={<IconSpinner />}
        label={S.chat.compactRunning}
      />
    );
  }
  const summaryDetail = c.before != null
    ? S.chat.compactDone(c.before, c.after ?? 0)
    : c.auto
      ? S.chat.compactDoneAuto
      : S.chat.compactDoneHistory;
  return (
    <div className={"compact-wrap" + (open ? " open" : "")}>
      <TimelineSystemDivider
        icon={<IconCompact />}
        label={summaryDetail}
        expanded={open}
        actionLabel={open ? S.chat.compactHideNotes : S.chat.compactShowNotes}
        onAction={() => setOpen(!open)}
      />
      {open && (
        <div className="compact-card open compact-drawer">
          {c.notesPath && (
            <div className="compact-head">
              <span className="compact-path-wrap">
                <button
                  type="button"
                  className="compact-path"
                  title={c.notesPath}
                  onClick={() => (onOpenFile ? onOpenFile(c.notesPath!) : setOpen(!open))}
                >
                  {c.notesPath.includes("/") ? (
                    <>
                      <span className="compact-path-dir">{c.notesPath.slice(0, c.notesPath.lastIndexOf("/") + 1)}</span>
                      <span className="compact-path-name">{c.notesPath.slice(c.notesPath.lastIndexOf("/") + 1)}</span>
                    </>
                  ) : (
                    <span className="compact-path-name">{c.notesPath}</span>
                  )}
                </button>
                <CopyIconButton
                  className="compact-path-copy"
                  title={S.files.copyPath}
                  text={() => c.notesPath || ""}
                />
              </span>
            </div>
          )}
          {c.notes?.trim() ? (
            <div className="compact-body">
              <Suspense fallback={<pre className="markdown-fallback">{c.notes}</pre>}>
                <ChatMarkdown text={c.notes} streaming={false} onOpenFile={onOpenFile} fileContext={fileContext} />
              </Suspense>
            </div>
          ) : (
            <div className="compact-empty">{S.chat.compactNoNotes}</div>
          )}
        </div>
      )}
    </div>
  );
}

/** Round number of message `idx`: real questions up to it (steer chips and
 *  automated reports are not rounds), the same count the chat nav shows. */
function turnOf(msgs: ChatMsg[], idx: number): number {
  let n = 0;
  for (let i = 0; i <= idx && i < msgs.length; i++) {
    const m = msgs[i];
    if (m.role === "user" && !m.steer && !m.automated) n++;
  }
  return Math.max(1, n);
}

function MessageView({ idx, m, sessionId, workspace, turn, onOpenFile, onOpenReview, onOpenSkill, live, pendingToolCallId, fileContext, sharePick }: {
  idx: number; m: ChatMsg; sessionId: string | null; workspace: string; turn: number; onOpenFile: (path: string) => void;
  onOpenReview: (turn: number, files: FileEdits[], path: string) => void;
  onOpenSkill: (name: string) => void; live?: boolean; pendingToolCallId?: string;
  fileContext?: ChatFileContext;
  sharePick?: { checked: boolean; onToggle: () => void };
}) {
  const S = useStrings();
  const skill = m.role === "user"
    ? (m.skill || parseSkillTurn(m.content, invocableSkills(getState().pluginsData.skills || [])))
    : null;
  if (m.role === "user" && m.automated) {
    return (
      <div id={"msg-" + idx} className="m m-a m-auto">
        {m.cronJob
          ? <ScheduledRunCard job={m.cronJob} text={m.content} ts={m.ts} />
          : <AutomatedNotice text={m.content} ts={m.ts} sessionId={sessionId} onOpenFile={onOpenFile} />}
      </div>
    );
  }
  if (m.role === "user" && m.steer) {
    return (
      <div id={"msg-" + idx} className="m m-steer-wrap">
        <SteerChip text={m.content} ts={m.ts} previews={m.previews} onOpenSkill={onOpenSkill} />
      </div>
    );
  }
  if (m.modelSwitch) {
    return (
      <div id={"msg-" + idx} className="m m-divider">
        <ModelSwitchDivider from={m.modelSwitch.from} to={m.modelSwitch.to} />
      </div>
    );
  }
  if (m.role === "assistant" && m.compact) {
    return (
      <div id={"msg-" + idx} className="m m-divider">
        <div className="msg-stack"><CompactCard c={m.compact} onOpenFile={onOpenFile} fileContext={fileContext} /></div>
      </div>
    );
  }
  if (!live) settleWork(m);
  // dsh structure: reasoning and tool calls join the step run, a reply stands on
  // its own between groups. Only the process folds; a reply is content.
  const segs = m.role === "assistant" ? groupParts(partsOf(m)) : null;
  const foldedReplies = getState().foldedReplies;
  const workSegCount = segs ? segs.filter((seg) => seg.type === "work").length : 0;
  const hasWork = workSegCount > 0;
  const hasSteer = Boolean(segs?.some((seg) => seg.type === "single" && seg.part.kind === "steer"));
  const hasPendingApproval = Boolean(
    pendingToolCallId && segs?.some(
      (seg) => seg.type === "work" && seg.items.some((p) => p.kind === "tool" && p.toolCallId === pendingToolCallId),
    ),
  );
  const st = getState();
  const searchFocused = !!(
    st.chatSearchTarget
    && st.chatSearchTarget.sessionId === sessionId
    && st.chatSearchTarget.turn === turn
    && (!st.chatSearchTarget.role || st.chatSearchTarget.role === m.role)
  );
  const [processOpen, setProcessOpen] = useState(() => Boolean(m.aborted || m.error || hasSteer || searchFocused));
  useEffect(() => {
    if (m.aborted || m.error || hasSteer || searchFocused) setProcessOpen(true);
  }, [m.aborted, m.error, hasSteer, searchFocused]);
  const effectiveProcessOpen = processOpen || hasPendingApproval;
  // While streaming the process shows unless the reader folds it; settled
  // turns keep their own default (folded) above.
  const [liveFolded, setLiveFolded] = useState(false);
  const liveNow = useLiveClock(!!live && m.role === "assistant");
  const rawDur = m.durationMs ?? ((m.durationSec || 0) * 1000);
  const workDur = segs
    ? segs.reduce((acc, seg) => (seg.type === "work" ? acc + workSummary(seg.items, Date.now(), false).ms : acc), 0)
    : 0;
  const turnDurationMs = rawDur > 0 ? rawDur : workDur;
  const showLiveProcess = !!live && m.role === "assistant";
  const showTurnProcess = !live && hasWork;
  const processOpenNow = showLiveProcess ? (!liveFolded || hasPendingApproval) : effectiveProcessOpen;
  const turnProcessLabel = showLiveProcess
    ? S.chat.turnProcessRunningFor(fmtRunDuration(liveNow - (m.ts || liveNow), S.chat.runDurationUnits))
    : m.aborted
    ? S.chat.turnProcessStopped
    : m.error
      ? S.chat.turnProcessFailed
      : turnDurationMs > 0
        ? `${S.chat.turnProcessTook}${fmtRunDuration(turnDurationMs, S.chat.runDurationUnits)}`
        : S.chat.turnProcessWorked;
  const finalAnswer = m.role === "assistant" ? finalAnswerOf(m) : "";
  const filesCardText = m.role === "assistant" ? finalAnswer : (m.content || "");
  const edits = useMemo(
    () => (live || !workspace ? [] : messageEdits(m.steps, workspace)),
    [live, m.steps, workspace],
  );
  const candidates = useMemo(
    () => (live || !workspace ? [] : mentionedFileCandidates({ content: filesCardText, steps: m.steps, files: m.files }, workspace, edits)),
    [live, workspace, filesCardText, m.steps, m.files, edits],
  );
  const candidateSig = JSON.stringify([sessionId, workspace, candidates]);
  const [verifiedMentions, setVerifiedMentions] = useState<{ sig: string; found: string[] } | null>(null);
  useEffect(() => {
    if (live || !workspace || !candidates.length) return;
    if (m.mentionedFiles && m.mentionedFiles.length > 0) return;
    const cached = cachedExisting(fileContext?.scope ?? workspace, candidates);
    if (cached !== null) {
      setVerifiedMentions({ sig: candidateSig, found: cached });
      return;
    }
    let cancelled = false;
    void (sessionId ? api.fetchWorkspaceScope(sessionId) : Promise.resolve(null)).then((result) => {
      if (cancelled) return [];
      const scope = result?.ok && result.data ? result.data : undefined;
      return statWorkspaceFilesBatched(workspace, candidates, scope);
    }).then((found) => {
      if (!cancelled) setVerifiedMentions({ sig: candidateSig, found });
    });
    return () => { cancelled = true; };
  }, [live, workspace, sessionId, candidateSig, candidates, m.mentionedFiles, fileContext?.scope]);
  const resolvedMentions = m.mentionedFiles && m.mentionedFiles.length > 0
    ? m.mentionedFiles
    : (verifiedMentions?.sig === candidateSig ? verifiedMentions.found : []);
  const fileMentions = useMemo(
    () => (live || !workspace ? undefined : createInlineFileMentionResolver({
      edits, steps: m.steps, mentioned: resolvedMentions, workspace,
    })),
    [live, workspace, edits, m.steps, resolvedMentions],
  );
  const errorText = m.error ? `${S.chat.error(m.error)} - ${formatErrorStamp(m.errorTs ?? m.ts)}` : "";
  // Copy what is on screen: with replies folded away that is the answer alone,
  // otherwise the whole turn (copying must never silently drop a visible line),
  // plus any visible run error.
  const copyText = m.role === "assistant"
    ? assistantCopyText(m, { errorText, foldedReplies, effectiveProcessOpen, finalAnswer })
    : [m.content, ...(m.voiceTranscripts || [])].filter(Boolean).join("\n\n");
  return (
    <div id={"msg-" + idx} data-turn={turn} data-role={m.role}
         className={"m " + (m.role === "user" ? "m-u" : "m-a") + (live ? " streaming" : "") + (searchFocused ? " search-focus" : "")
           + (sharePick ? (sharePick.checked ? " share-sel on" : " share-sel") : "")}>
      {sharePick && (
        <label className="share-pick">
          <input type="checkbox" checked={sharePick.checked} onChange={sharePick.onToggle} aria-label={S.chat.sharePickAria} />
          <span className="share-pick-box" aria-hidden="true" />
        </label>
      )}
      <div className="msg-stack">
        {(showTurnProcess || showLiveProcess) && (
          <button
            type="button"
            className={"turn-process" + (processOpenNow ? " open" : "") + (showLiveProcess ? " live" : "")}
            aria-expanded={processOpenNow}
            onClick={() => (showLiveProcess ? setLiveFolded((v) => !v) : setProcessOpen((v) => !v))}
          >
            <span className={"turn-process-label" + (showLiveProcess ? " shimmer" : "")}>{turnProcessLabel}</span>
            <span className="turn-process-chev"><IconChevronDown /></span>
          </button>
        )}
        {segs ? segs.map((seg, i) => {
          const isLast = !!live && i === segs.length - 1;
          if (
            (showTurnProcess || showLiveProcess)
            && !processOpenNow
            && (isProcessSegment(segs, i) || isFoldedReply(segs, i, foldedReplies))
          ) {
            return null;
          }
          if (seg.type === "work") {
            return (
              <WorkGroup
                key={i}
                items={seg.items}
                isLast={isLast}
                live={!!live}
                pendingToolCallId={pendingToolCallId}
                onOpenFile={onOpenFile}
                fileContext={fileContext}
                fileMentions={fileMentions}
              />
            );
          }
          if (seg.part.kind === "subagentReport") {
            const { agentId, runId } = seg.part.report;
            return <SubagentReportCard key={`${agentId}:${runId}`} {...seg.part} sessionId={sessionId} />;
          }
          if (seg.part.kind === "steer") {
            return (
              <SteerChip key={i} text={seg.part.text} ts={seg.part.ts}
                         previews={seg.part.previews} onOpenSkill={onOpenSkill} />
            );
          }
          if (seg.part.kind === "compact") {
            return <CompactCard key={i} c={seg.part.card} onOpenFile={onOpenFile} fileContext={fileContext} />;
          }
          const text = seg.part.kind === "text" ? seg.part.text : "";
          if (!text) return null;
          return (
            <div className={"bub" + (live && isLast ? " streaming-bub" : "")} key={i}>
              <Suspense fallback={<span className="markdown-fallback">{text}</span>}>
                <ChatMarkdown text={text} streaming={!!live && isLast} onOpenFile={onOpenFile} fileContext={fileContext} fileMentions={fileMentions} />
              </Suspense>
            </div>
          );
        }) : (
          (m.content || m.previews?.length || m.audios?.length || m.voiceTranscripts?.length || !m.error) && (
            <div className="bub">
              {!!m.previews?.length && (
                <div className="msg-previews">
                  <ImageGalleryProvider items={m.previews.map((src) => ({ src, alt: "" }))}>
                    {m.previews.map((src, i) => <PreviewableImage key={i} src={src} galleryIndex={i} alt="" />)}
                  </ImageGalleryProvider>
                </div>
              )}
              {!!m.audios?.length && (
                <div className="msg-audios">
                  {m.audios.map((src, i) => (
                    <VoiceAudioPlayer key={i} src={src} />
                  ))}
                </div>
              )}
              {m.content && (
                skill
                  ? <SkillTurn name={skill.name} args={skill.args} source={m.content} onOpen={onOpenSkill} />
                  : m.role === "user"
                    ? <CollapsibleUserText forceOpen={searchFocused}>{m.content}</CollapsibleUserText>
                    : m.content
              )}
              {!!m.voiceTranscripts?.length && (
                <div className="msg-transcripts">
                  {m.voiceTranscripts.map((t, i) => (
                    <div key={i} className="msg-transcript">
                      {!m.audios?.length && <span className="msg-transcript-tag">{S.chat.voiceTranscript}</span>}
                      <CollapsibleUserText forceOpen={searchFocused}>{t}</CollapsibleUserText>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )
        )}
        <MessageFilesCard
          steps={m.steps}
          workspace={workspace || null}
          onOpenFile={onOpenFile}
          onOpenDiff={(files, path) => onOpenReview(turn, files, path)}
          live={!!live}
        />
        {m.aborted && <div className="msg-note">{S.chat.aborted}</div>}
        {errorText && <div className="msg-error">{errorText}</div>}
        <MessageFooter m={m} live={!!live} sessionId={sessionId} idx={idx} copyText={copyText} />
      </div>
    </div>
  );
}

/** Wall clock that ticks once a second while `active`, for the live `已处理 …` header. */
function useLiveClock(active: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    setNow(Date.now());
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [active]);
  return now;
}

function fmtAudioTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const whole = Math.floor(sec);
  const m = Math.floor(whole / 60);
  const s = whole % 60;
  return `${m}:${s < 10 ? "0" : ""}${s}`;
}

function VoiceAudioPlayer({ src }: { src: string }) {
  const S = useStrings();
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [current, setCurrent] = useState(0);

  const toggle = () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      void el.play().catch(() => {});
    } else {
      el.pause();
    }
  };

  const seek = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = audioRef.current;
    if (!el || !Number.isFinite(el.duration) || el.duration <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    el.currentTime = ratio * el.duration;
    setCurrent(el.currentTime);
  };

  const pct = duration > 0 ? Math.min(100, (current / duration) * 100) : 0;

  return (
    <div className="msg-audio-player">
      <audio
        ref={audioRef}
        className="msg-audio"
        preload="metadata"
        src={src}
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
        onDurationChange={(e) => setDuration(e.currentTarget.duration || 0)}
        onTimeUpdate={(e) => setCurrent(e.currentTarget.currentTime || 0)}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => {
          setPlaying(false);
          setCurrent(0);
        }}
      />
      <button
        type="button"
        className="msg-audio-btn"
        onClick={toggle}
        aria-label={playing ? S.chat.pauseVoice : S.chat.playVoice}
      >
        {playing ? (
          <svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">
            <rect x="2" y="1.5" width="3" height="9" rx="1" />
            <rect x="7" y="1.5" width="3" height="9" rx="1" />
          </svg>
        ) : (
          <svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">
            <path d="M3 1.8a.6.6 0 0 1 .9-.52l6.6 4.2a.6.6 0 0 1 0 1.04l-6.6 4.2A.6.6 0 0 1 3 10.2V1.8z" />
          </svg>
        )}
      </button>
      <div className="msg-audio-track" onClick={seek} role="slider" aria-valuemin={0} aria-valuemax={Math.round(duration)} aria-valuenow={Math.round(current)}>
        <div className="msg-audio-fill" style={{ width: `${pct}%` }} />
      </div>
      <span className="msg-audio-time">
        {playing || current > 0 ? `${fmtAudioTime(current)} / ${fmtAudioTime(duration)}` : fmtAudioTime(duration)}
      </span>
    </div>
  );
}

function MessageFooter({ m, live, sessionId, idx, copyText }: {
  m: ChatMsg; live?: boolean; sessionId: string | null; idx: number; copyText?: string;
}) {
  const S = useStrings();
  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const [usageOpen, setUsageOpen] = useState(false);
  if (live || m.command) return null;
  const copyBtn = (
    // Always the original message for user turns (a rendered skill chip is a view,
    // not the text the user sent). For assistant turns, copy the visible final
    // answer when collapsed, or paragraph-joined text when expanded, plus any error.
    <CopyIconButton className="msg-act" text={() => copyText ?? m.content ?? ""} />
  );
  if (m.role === "user") {
    return (
      <div className="msg-footer user">
        <span title={S.chat.msgTimeTip}>{S.chat.msgStamp(m.ts || Date.now())}</span>
        {copyBtn}
      </div>
    );
  }
  const durationMs = m.durationMs ?? ((m.durationSec || 0) * 1000);
  const hasStats = m.tokIn != null || (m.subagentUsage?.length ?? 0) > 0;
  const rating = m.feedback?.rating || null;
  const canAct = !!sessionId;
  const rate = (next: "up" | "down" | null, comment = "", tags: string[] = []) => {
    if (!sessionId) return;
    void rateMessage(sessionId, idx, next, comment, tags).then((ok) => {
      if (ok && next) showToast(S.chat.feedbackSaved);
    });
  };
  return (
    // Pinned while the usage panel is open: the footer otherwise fades out as
    // soon as the pointer leaves the reply for the panel.
    <div className={"msg-footer" + (usageOpen ? " pinned" : "")}>
      {copyBtn}
      {canAct && (
        <>
          <button type="button" className={"msg-act" + (rating === "up" ? " on" : "")} title={S.chat.like}
                  aria-pressed={rating === "up"}
                  onClick={() => rate(rating === "up" ? null : "up")}>
            <IconThumbUp />
          </button>
          <button type="button" className={"msg-act" + (rating === "down" ? " on" : "")} title={S.chat.dislike}
                  aria-pressed={rating === "down"}
                  onClick={() => (rating === "down" ? rate(null) : setFeedbackOpen(true))}>
            <IconThumbDown />
          </button>
          <button type="button" className="msg-act" title={S.chat.fork}
                  onClick={() => void forkAt(sessionId!, idx)}>
            <IconFork />
          </button>
          <button type="button" className="msg-act" title={S.chat.shareTurn} aria-label={S.chat.shareTurn}
                  onClick={() => openShareDialog({ sessionId: sessionId!, msgKey: shareTurnKey(m) })}>
            <IconShare />
          </button>
        </>
      )}
      {hasStats && <TurnUsagePanel m={m} onOpenChange={setUsageOpen} />}
      {!!durationMs && <span title={S.chat.durationTip}>{fmtDurationMs(durationMs)}</span>}
      <span title={S.chat.msgTimeTip}>{S.chat.msgStamp(m.ts || Date.now())}</span>
      {feedbackOpen && (
        <FeedbackDialog
          initial={m.feedback?.comment || ""}
          initialTags={m.feedback?.rating === "down" ? (m.feedback.tags || []) : []}
          onClose={() => setFeedbackOpen(false)}
          onSubmit={(comment, tags) => { setFeedbackOpen(false); rate("down", comment.trim(), tags); }}
        />
      )}
    </div>
  );
}

function parseApprovalRequest(data: any): ApprovalRequest | null {
  const toolCallId = String(data?.tool_call_id || "");
  if (!toolCallId) return null;
  const rawOpts = Array.isArray(data.options) ? data.options : ["allow", "allow_prefix", "deny", "deny_prefix"];
  const options = rawOpts.filter(
    (x: unknown): x is ApprovalDecision =>
      x === "allow" || x === "allow_prefix" || x === "deny" || x === "deny_prefix",
  );
  const args = (data.args && typeof data.args === "object" && !Array.isArray(data.args))
    ? data.args
    : ((data.arguments && typeof data.arguments === "object" && !Array.isArray(data.arguments))
      ? data.arguments
      : {});
  return {
    toolCallId,
    subagent: data.subagent,
    name: String(data.name || ""),
    args,
    question: String(data.question || ""),
    preview: String(data.preview || ""),
    similarLabel: String(data.similar_label || ""),
    options: options.length ? options : ["allow", "allow_prefix", "deny", "deny_prefix"],
  };
}

async function decideCurrentApproval(decision: ApprovalDecision) {
  const st = getState();
  const sessId = st.curSess || "";
  const live = st.streams[sessId];
  const req = live?.pendingApprovals?.[0];
  if (!sessId || !live || !req || live.decidingApproval) return;
  live.decidingApproval = true;
  bump();
  const res = await api.postSessionApproval(sessId, req.toolCallId, decision);
  const again = getState().streams[sessId];
  if (again) again.decidingApproval = false;
  if (res.ok || res.status === 404) {
    dequeueApproval(sessId, req.toolCallId);
  } else {
    bump();
    showToast(getStrings().chat.approvalFailed);
  }
}

async function answerCurrentQuestion(sessId: string, questionId: string, answer: QuestionAnswer) {
  const live = getState().streams[sessId];
  if (!live || live.pendingQuestions?.[0]?.questionId !== questionId || live.answeringQuestion) return;
  live.answeringQuestion = true;
  bump();
  const res = await api.postSessionAnswer(sessId, questionId, answer);
  const again = getState().streams[sessId];
  if (again) again.answeringQuestion = false;
  if (res.ok || res.status === 404) {
    dequeueQuestion(sessId, questionId);
  } else {
    bump();
    showToast(getStrings().chat.questionFailed);
  }
}

async function stopGen() {
  const st = getState();
  const sessId = st.curSess || "";
  const stream = st.streams[sessId];
  if (!stream || stream.cancelling) return;
  stream.userStopped = true;
  stream.cancelling = true;
  bump();
  try {
    if (stream.runId) await api.cancelRunApi(stream.runId);
    else await api.cancelChatApi(sessId);
  } finally {
    stream.abortCtrl.abort();
  }
}

/** Coalesce stream paints: rAF, but never denser than 120ms so a fast
 *  answer does not reparse growing markdown every token (that is the
 *  flash). Structural events (tool start/end) call flushStream and paint now. */
const BUMP_MIN_INTERVAL_MS = 120;
let pageUnloading = false;
let streamRaf = 0;
let streamThrottle = 0;
let lastBumpAt = 0;
function bumpStream() {
  if (streamRaf || streamThrottle) return;
  const commit = () => {
    streamRaf = 0;
    streamThrottle = 0;
    lastBumpAt = Date.now();
    bump();
  };
  const wait = lastBumpAt + BUMP_MIN_INTERVAL_MS - Date.now();
  if (wait > 0) {
    streamThrottle = window.setTimeout(commit, wait);
    return;
  }
  streamRaf = requestAnimationFrame(commit);
}
function flushStream() {
  if (streamRaf) {
    cancelAnimationFrame(streamRaf);
    streamRaf = 0;
  }
  if (streamThrottle) {
    window.clearTimeout(streamThrottle);
    streamThrottle = 0;
  }
  lastBumpAt = Date.now();
  bump();
}

/** Enter always accepts input: while a turn or /goal is running, plain text
 *  steers the current run; attachments and slash commands queue until it ends.
 *  ``/compact`` holds the same session lock as a chat turn, so a second send
 *  409s. While it runs we block rather than queue. */
function isCompacting(sessId: string) {
  return !!getState().commandRuns[sessId];
}

function isBusy(sessId: string) {
  const st = getState();
  return !!st.streams[sessId] || !!st.goalRuns[sessId] || !!st.commandRuns[sessId];
}

function enqueueMessage(sessId: string, text: string, files: File[], opts?: { atFront?: boolean; silent?: boolean }) {
  const item = { id: uid(), sessionId: sessId, text, files, ts: Date.now() };
  const rest = getState().messageQueue;
  setState({ messageQueue: opts?.atFront ? [item, ...rest] : [...rest, item] });
  if (!opts?.silent && !opts?.atFront) showToast(getStrings().chat.queuedToast);
}

async function requeueLateSteer(sessId: string, aiMsg?: ChatMsg) {
  const parked = await api.takeSteerApi(sessId);
  const late = (parked.ok && parked.data?.messages) ? parked.data.messages : [];
  if (late.length && aiMsg) {
    removeUndeliveredSteers(sessId, aiMsg, late);
    bump();
  }
  for (let i = late.length - 1; i >= 0; i--) {
    enqueueMessage(sessId, late[i], [], { atFront: true, silent: true });
  }
}

/**
 * dsh `QueueDock`: queued messages stay in a list above the composer and edit
 * in place so queue order (`1, 2, 3…`) is preserved and the main composer's
 * draft is never overwritten.
 */
function QueueDock({ queued, streaming }: { queued: QueuedMessage[]; streaming: boolean }) {
  const S = useStrings();
  const [editing, setEditing] = useState<{ id: string; text: string } | null>(null);
  const [collapsed, setCollapsed] = useState(false);

  useEffect(() => {
    if (editing && !queued.some((q) => q.id === editing.id)) setEditing(null);
  }, [editing, queued]);

  const expanded = queued.length === 1 || !collapsed || editing !== null;
  const saveEdit = (qItem: QueuedMessage) => {
    if (!editing || editing.id !== qItem.id) return;
    const trimmed = editing.text.trim();
    if (!trimmed && !qItem.files.length) return;
    setState({
      messageQueue: updateQueuedMessageText(getState().messageQueue, qItem.id, editing.text),
    });
    setEditing(null);
  };
  const removeQueued = (id: string) => {
    setState({ messageQueue: getState().messageQueue.filter((x) => x.id !== id) });
  };
  const steerNow = async (qItem: QueuedMessage) => {
    // Only a picture can ride a steer; a queued document still needs its turn.
    if (!streaming || !qItem.files.every(isImageFile) || !qItem.text.trim()) return;
    removeQueued(qItem.id);
    await applySteer(qItem.sessionId, qItem.text.trim(), qItem.files);
  };

  return (
    <div className="queue-dock" data-queue-dock="">
      <div className="queue-dock-panel">
        {queued.length > 1 && (
          <button
            type="button"
            className="queue-dock-head"
            aria-expanded={expanded}
            disabled={editing !== null}
            onClick={() => setCollapsed((v) => !v)}
          >
            <span className="queue-dock-lead" aria-hidden="true"><IconQueue /></span>
            <span className="queue-dock-count">{S.chat.queuedCount(queued.length)}</span>
            <span className={"queue-dock-chev" + (expanded ? " open" : "")} aria-hidden="true">
              <IconChevronDown />
            </span>
          </button>
        )}
        {expanded && (
          <ul className="queue-dock-list">
            {queued.map((qItem, idx) => {
              const isEditing = editing?.id === qItem.id;
              return (
                <li key={qItem.id} className="queue-row">
                  {queued.length === 1 ? (
                    <span className="queue-dock-lead" aria-hidden="true"><IconQueue /></span>
                  ) : (
                    <span className="queue-idx">{idx + 1}</span>
                  )}
                  {isEditing ? (
                    <QueueInlineEditor
                      value={editing.text}
                      label={S.chat.editQueued}
                      onChange={(text) => setEditing({ id: qItem.id, text })}
                      onSave={() => saveEdit(qItem)}
                      onCancel={() => setEditing(null)}
                    />
                  ) : (
                    <>
                      {qItem.files.length > 0 && (
                        <span className="queue-files">
                          {qItem.files.map((f, fi) => (
                            <span key={fi} className="queue-file-tag" title={f.name}>{f.name}</span>
                          ))}
                        </span>
                      )}
                      <span
                        className="queue-preview"
                        title={qItem.text}
                        onDoubleClick={() => setEditing({ id: qItem.id, text: qItem.text })}
                      >
                        {qItem.text || S.chat.attachmentOnly}
                      </span>
                    </>
                  )}
                  <div className="queue-actions">
                    {isEditing ? (
                      <>
                        <button
                          type="button"
                          className="queue-act has-hint hint-end"
                          data-hint={S.chat.saveQueued}
                          aria-label={S.chat.saveQueued}
                          disabled={!editing.text.trim() && !qItem.files.length}
                          onClick={() => saveEdit(qItem)}
                        >
                          <IconCheck />
                        </button>
                        <button
                          type="button"
                          className="queue-act has-hint hint-end"
                          data-hint={S.chat.cancelEditQueued}
                          aria-label={S.chat.cancelEditQueued}
                          onClick={() => setEditing(null)}
                        >
                          <IconClose />
                        </button>
                      </>
                    ) : (
                      <>
                        <button
                          type="button"
                          className="queue-act has-hint hint-end"
                          data-hint={S.chat.editQueued}
                          aria-label={S.chat.editQueued}
                          onClick={() => setEditing({ id: qItem.id, text: qItem.text })}
                        >
                          <IconPencil />
                        </button>
                        <button
                          type="button"
                          className="queue-act has-hint hint-end"
                          data-hint={S.chat.removeQueued}
                          aria-label={S.chat.removeQueued}
                          onClick={() => removeQueued(qItem.id)}
                        >
                          <IconTrash />
                        </button>
                        {streaming && qItem.files.every(isImageFile) && (
                          <button
                            type="button"
                            className="queue-act has-hint hint-end"
                            data-hint={S.chat.steerQueued}
                            aria-label={S.chat.steerQueued}
                            onClick={() => void steerNow(qItem)}
                          >
                            <IconSend />
                          </button>
                        )}
                      </>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}

function QueueInlineEditor({
  value, label, onChange, onSave, onCancel,
}: {
  value: string;
  label: string;
  onChange: (value: string) => void;
  onSave: () => void;
  onCancel: () => void;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    node.style.height = "auto";
    node.style.height = `${Math.min(120, node.scrollHeight + node.offsetHeight - node.clientHeight)}px`;
  }, [value]);
  return (
    <textarea
      ref={ref}
      autoFocus
      rows={1}
      className="queue-edit-ta"
      aria-label={label}
      value={value}
      onChange={(e) => onChange(e.currentTarget.value)}
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          e.preventDefault();
          onCancel();
          return;
        }
        if (isImeKey(e.nativeEvent)) return;
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          onSave();
        }
      }}
    />
  );
}

/** A mid-run steer joins the turn as a chip; pictures it carried come back on
 *  the server-rendered record as `[图片: …]` markers, so the chip only needs
 *  the text plus the object URL that makes the preview show up immediately. */
function appendSteerBubble(sessId: string, text: string, files: File[] = [], steerId = "") {
  const previews = files.filter(isImageFile).map((f) => URL.createObjectURL(f));
  const live = getState().streams[sessId]?.aiMsg;
  const sess = getState().sessions[sessId];
  if (live) {
    // Local echo: the chip shows at once and the server's SSE `steer` event
    // confirms this same chip instead of adding a second one.
    appendSteerPart(live, text, Date.now(), previews, steerId, true);
    // Deliberately NOT saved: this chip is unconfirmed until the server echoes
    // it, so persisting it now would record a steer that may still be refused
    // (and then also queued as a fresh turn). The SSE `steer` handler persists
    // once the echo arrives.
    bump();
    return;
  }
  if (!sess) return;
  sess.msgs.push({
    role: "user", content: text, ts: Date.now(), steer: true, previews,
    ...(steerId ? { steerId } : {}),
  });
  saveSessions();
  bump();
}

/** Undo the optimistic chip of a steer the server refused. */
function removeSteerChip(sessId: string, steerId: string) {
  // The chip was also written to the client steer cache (which re-attaches
  // steers the gateway did not log); leaving it there would resurrect this
  // steer on the next reload.
  forgetClientSteer(sessId, steerId);
  const live = getState().streams[sessId]?.aiMsg;
  if (live) {
    removeSteerPart(live, steerId);
    saveSessions();
    bump();
    return;
  }
  const sess = getState().sessions[sessId];
  if (!sess) return;
  const at = sess.msgs.findIndex(
    (m) => m.role === "user" && m.steer && m.steerId === steerId,
  );
  if (at >= 0) {
    sess.msgs.splice(at, 1);
    saveSessions();
    bump();
  }
}

async function applySteer(sessId: string, text: string, files: File[] = []): Promise<boolean> {
  const S = getStrings();
  const imageFiles = files.filter(isImageFile);
  const images = await Promise.all(imageFiles.map(fileToImagePayload));
  // Generated here so the local echo and the server's SSE event name the same
  // steer; matching them by text breaks for pictures and swallows a repeat.
  const steerId = uid();
  // Draw the chip BEFORE the request. The server publishes its SSE echo while
  // handling this same request, so it can arrive before the HTTP response —
  // appending the local chip afterwards would then be a second one.
  appendSteerBubble(sessId, text, files, steerId);
  const { ok, data } = await api.steerChatApi(sessId, text, images, steerId);
  if (ok && data?.accepted) {
    showToast(S.chat.interruptToast);
    return true;
  }
  // Refused (the run ended between the UI check and the call): the chip we drew
  // never happened, so take it back and queue the text as a fresh turn.
  removeSteerChip(sessId, steerId);
  enqueueMessage(sessId, text, files, { silent: true });
  showToast(ok ? S.chat.interruptQueued : S.chat.interruptFailed);
  return false;
}

function setGoalRun(sessId: string, patch: { status: string; objective: string; progress: string }) {
  setState({ goalRuns: { ...getState().goalRuns, [sessId]: patch } });
}

function clearGoalRun(sessId: string) {
  const next = { ...getState().goalRuns };
  delete next[sessId];
  setState({ goalRuns: next });
}

function ensureSession(): string | null {
  const st = getState();
  if (!st.curSess) {
    const dir = st.pendingNewChatDir || st.serverDir;
    if (!dir) { setState({ dirModal: { open: true, forNewSession: true, value: "" } }); return null; }
    createSession(dir);
  }
  return getState().curSess;
}

/** When the composer last handed text off. Empty Enter stops a running turn,
 *  so a key-repeat or double press right after sending must not land as
 *  "stop" on the turn it just started. */
let lastSubmitAt = 0;
const STOP_GRACE_MS = 600;

/** Whether the draft in front of us could be steered, which is what decides
 *  if the busy-Enter preference applies at all. A slash command or a document
 *  needs a turn of its own; so does a turn that is already stopping. */
function steerable(sessId: string, files: File[], text: string): boolean {
  const live = getState().streams[sessId];
  if (live?.cancelling || live?.userStopped) return false;
  return !parseWebCommand(text) && files.every(isImageFile);
}

async function submit(gesture: SubmitGesture = "enter") {
  const st = getState();
  const lockLive = st.curSess ? st.streams[st.curSess] : undefined;
  if (lockLive?.pendingApprovals?.[0] || lockLive?.pendingQuestions?.[0]) return;
  const text = st.inputText.trim();
  const files = st.pendingFiles.slice();
  if (st.curSess && st.sessionModelSaving === st.curSess && (text || files.length)) return;
  const S = getStrings();
  if (text || files.length) lastSubmitAt = Date.now();

  if (st.goalCompose) {
    const budget = parseTokenBudget(st.goalCompose.budgetText);
    if (budget === null) {
      showToast(S.chat.goalBudgetInvalid);
      return;
    }
    if (!text) {
      showToast(S.chat.goalNeedObjective);
      return;
    }
    const sessId = ensureSession();
    if (!sessId) return;
    if (isCompacting(sessId)) {
      showToast(S.chat.compactWait);
      return;
    }
    setState({ inputText: "", pendingFiles: [], goalCompose: null });
    if (isBusy(sessId)) {
      enqueueMessage(sessId, `/goal ${text}`, files);
      return;
    }
    await runGoalCmd(sessId, text, budget);
    return;
  }

  if (!text && !files.length) {
    const sessId = st.curSess;
    if (sessId && isBusy(sessId) && !isCompacting(sessId) && Date.now() - lastSubmitAt > STOP_GRACE_MS) {
      await stopGen();
    }
    return;
  }
  const cmd = parseWebCommand(text);
  if (cmd?.kind === "goal") {
    setState({ inputText: cmd.arg, pendingFiles: [], goalCompose: { budgetText: "" } });
    return;
  }
  if (cmd?.kind === "queue") {
    if (!cmd.arg && !files.length) {
      showToast(S.chat.queueNeedPrompt);
      setState({ inputText: "/queue " });
      return;
    }
    const sessId = ensureSession();
    if (!sessId) return;
    setState({ inputText: "", pendingFiles: [] });
    if (isBusy(sessId)) {
      enqueueMessage(sessId, cmd.arg, files);
      return;
    }
    await sendMessage(sessId, cmd.arg, files);
    return;
  }
  const sessId = ensureSession();
  if (!sessId) return;
  if (isCompacting(sessId)) {
    showToast(S.chat.compactWait);
    return;
  }
  setState({ inputText: "", pendingFiles: [] });
  if (isBusy(sessId)) {
    // dsh `resolveSubmitMode`: the busy-Enter preference decides what Enter
    // means, the chord delivers the opposite, and anything unsteerable (a
    // command, a document, a turn already stopping) falls back to the queue
    // rather than being refused after the fact.
    const mode = resolveSubmitMode(
      st.busyEnter, true, gesture, steerable(sessId, files, text),
    );
    if (mode === "steer") {
      await applySteer(sessId, text, files);
      return;
    }
    enqueueMessage(sessId, text, files);
    return;
  }
  if (cmd) {
    await runCompact(sessId, cmd.arg);
    return;
  }
  await sendMessage(sessId, text, files);
}

async function drainQueue(sessId: string) {
  if (isBusy(sessId)) return;
  const next = getState().messageQueue.find((q) => q.sessionId === sessId);
  if (!next) return;
  setState({ messageQueue: getState().messageQueue.filter((q) => q.id !== next.id) });
  const cmd = parseWebCommand(next.text);
  if (cmd) {
    if (cmd.kind === "compact") await runCompact(sessId, cmd.arg);
    else if (cmd.kind === "goal") await runGoalCmd(sessId, cmd.arg);
    else await sendMessage(sessId, cmd.arg, next.files);
    return;
  }
  await sendMessage(sessId, next.text, next.files);
}

function markChatError(m: ChatMsg, text: string): void {
  m.error = text;
  m.errorTs = Date.now();
}

function applyLiveSseEvent(aiMsg: ChatMsg, evt: any, sessId?: string): boolean {
  if (evt.event === "subagent_report") {
    const report = parseSubagentReport(evt.data.text);
    if (report) appendSubagentReport(aiMsg, report, Date.parse(evt.data.timestamp));
    flushStream();
    return true;
  }
  if (evt.event === "subagent" && sessId) {
    const session = getState().sessions[sessId];
    if (session) {
      session.subagents = updateSubagentRuns(session.subagents, [evt.data]);
      bumpStream();
    }
    return true;
  }
  if (evt.event === "browser_navigate") {
    // Only stage the address: the panel displays it and waits for an explicit
    // "Open here" before the user's browser loads anything.
    const url = browserNavigationUrl(evt.data?.url, window.location.origin);
    if (sessId && url) {
      setState({ pendingBrowserUrls: new Map(getState().pendingBrowserUrls).set(sessId, url) });
    }
    return true;
  }
  if (evt.event === "cua_activity" && sessId && evt.data) {
    applyCuaActivity(sessId, evt.data, true);
    return true;
  }
  if (evt.event === "thinking") {
    appendThink(aiMsg, evt.data);
    bumpStream();
    return true;
  }
  if (evt.event === "tool_call") {
    appendTool(aiMsg, evt.data.name, JSON.stringify(evt.data.args || {}), evt.data.tool_call_id);
    flushStream();
    return true;
  }
  if (evt.event === "tool_result") {
    // The agent changed the user's automations: the header chip and sidebar follow.
    if (evt.data?.name === "cronjob") void loadCronJobs();
    const callId = unfinishedToolCallId(aiMsg, evt.data.tool_call_id);
    // `task`: keep the subagent's JSON payload (the card reads it, as it
    // does from the session log after a refresh) rather than the text recap.
    const result = evt.data.task && typeof evt.data.task === "object" ? JSON.stringify(evt.data.task) : evt.data.result;
    finishTool(aiMsg, result, evt.data.diff, evt.data.tool_call_id, evt.data);
    if (sessId) {
      if (callId) dequeueApproval(sessId, callId);
      const pending = getState().streams[sessId]?.pendingSteers;
      const resolvedId = evt.data?.tool_call_id || callId;
      if (pending?.length && resolvedId) {
        for (let i = 0; i < pending.length;) {
          if (pending[i].afterToolCallId === resolvedId) {
            const st = pending.splice(i, 1)[0];
            if (shouldAppendPendingSteer(aiMsg, st)) {
              appendSteerPart(aiMsg, st.text, st.ts, [], st.steerId || "");
            }
          } else {
            i += 1;
          }
        }
      }
    }
    flushStream();
    return true;
  }
  if (evt.event === "steer") {
    const text = String(evt.data?.text || "").trim();
    if (text) {
      const ts = typeof evt.data?.ts === "number" ? evt.data.ts : Date.now();
      const steerId = typeof evt.data?.steer_id === "string" ? evt.data.steer_id : "";
      // Confirms the optimistic chip of this same steer (if we drew one) rather
      // than appending a second copy of it.
      appendSteerPart(aiMsg, text, ts, [], steerId);
      const pending = sessId ? getState().streams[sessId]?.pendingSteers : undefined;
      if (pending?.length) {
        consumeMatchingPendingSteer(pending, text, steerId);
      }
      // The echo is the server's confirmation that this steer was accepted, so
      // this is the first moment it may be written down. The optimistic chip in
      // `appendSteerBubble` is memory-only for exactly this reason.
      if (sessId) {
        const sess = getState().sessions[sessId];
        if (sess) {
          rememberSteersFromMsgs(sessId, sess.msgs, sess.olderTurns || 0);
          saveSessions();
        }
      }
      flushStream();
    }
    return true;
  }
  if (evt.event === "question_request" && sessId) {
    const question = parseQuestionRequest(evt.data);
    if (question) enqueueQuestion(sessId, question);
    flushStream();
    return true;
  }
  if (evt.event === "question_resolved" && sessId) {
    const qid = String(evt.data?.question_id || "");
    if (evt.data?.by === "timeout" && sessId === getState().curSess &&
        getState().streams[sessId]?.pendingQuestions?.some((q) => q.questionId === qid)) {
      showToast(getStrings().chat.questionTimedOut, 6000);
    }
    if (qid) dequeueQuestion(sessId, qid);
    flushStream();
    return true;
  }
  if (evt.event === "approval_request" && sessId) {
    const req = parseApprovalRequest(evt.data);
    if (req) enqueueApproval(sessId, req);
    flushStream();
    return true;
  }
  if (evt.event === "approval_resolved" && sessId) {
    const id = String(evt.data?.tool_call_id || "");
    if (id) dequeueApproval(sessId, id);
    // Nobody was there: say so, since the card vanishing is otherwise silent.
    if (evt.data?.by === "timeout" && sessId === getState().curSess) showToast(getStrings().chat.approvalTimedOut, 6000);
    flushStream();
    return true;
  }
  if (evt.event === "content") {
    appendText(aiMsg, evt.data);
    bumpStream();
    return true;
  }
  if (evt.event === "compact") {
    applyCompactStep(aiMsg, evt.data || {});
    flushStream();
    return true;
  }
  if (evt.event === "error") {
    settleWork(aiMsg, Date.now());
    markChatError(aiMsg, String(evt.data));
    flushStream();
    return true;
  }
  if (evt.event === "aborted") {
    settleWork(aiMsg, Date.now());
    aiMsg.aborted = true;
    flushStream();
    return true;
  }
  return false;
}

function isDisconnectErr(e: any): boolean {
  if (!e) return false;
  if (e.name === "AbortError") return true;
  const msg = String(e.message || e).toLowerCase();
  return msg.includes("network") || msg.includes("failed to fetch") || msg.includes("load failed");
}

async function consumeSse(
  resp: Response,
  sessId: string,
  sess: any,
  aiMsg: ChatMsg,
  t0: number,
  onStatus?: (d: any) => void,
  afterSeq = 0,
): Promise<{ lastSeq: number; terminal: boolean }> {
  const reader = resp.body!.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let lastSeq = afterSeq;
  let terminal = false;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() || "";
    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const raw = line.slice(6);
      if (raw === "[DONE]") {
        terminal = true;
        continue;
      }
      let evt: any;
      try { evt = JSON.parse(raw); } catch { continue; }
      if (typeof evt.seq === "number") {
        if (evt.seq <= lastSeq) continue;
        lastSeq = evt.seq;
        const live = getState().streams[sessId];
        if (live) live.lastSeq = lastSeq;
      }
      if (evt.event === "done" || evt.event === "error" || evt.event === "aborted") {
        terminal = true;
        if (getState().sessionModel?.id === sessId && getState().sessionModel?.pendingSwitch) {
          void loadSessionModel(sessId);
        }
      }
      if (evt.event === "tool_completed") {
        void syncSessionUsage(sessId);
      }
      if (evt.event === "model_switch" && evt.data) {
        applyFlushedModelSwitch(sessId, evt.data);
        continue;
      }
      if (applyLiveSseEvent(aiMsg, evt, sessId)) continue;
      if (evt.event === "status" && evt.data && onStatus) onStatus(evt.data);
      if (evt.event === "done" && evt.data) {
        const prevCost = sess.costUsd || 0;
        const turn = evt.data.turn_usage || {};
        aiMsg.durationSec = (typeof evt.data.duration_ms === "number")
          ? evt.data.duration_ms / 1000
          : (evt.data.response_time || (performance.now() - t0) / 1000);
        if (typeof evt.data.duration_ms === "number") aiMsg.durationMs = evt.data.duration_ms;
        if (typeof evt.data.llm_ms === "number") aiMsg.llmMs = evt.data.llm_ms;
        if (turn.input_tokens != null || evt.data.input_tokens != null) {
          aiMsg.tokIn = (turn.input_tokens ?? evt.data.input_tokens) || 0;
          aiMsg.tokOut = (turn.output_tokens ?? evt.data.output_tokens) || 0;
          aiMsg.cacheRead = turn.cache_read_tokens ?? evt.data.cache_read_tokens ?? 0;
          aiMsg.cacheHitPercent = turn.cache_hit_percent ?? evt.data.cache_hit_percent ?? null;
          if (turn.cache_write_tokens != null) aiMsg.cacheWrite = turn.cache_write_tokens;
          aiMsg.requests = turn.api_calls ?? evt.data.requests ?? aiMsg.requests;
          if (Array.isArray(turn.models) && turn.models.length) aiMsg.model = turn.models.join(", ");
          sess.tokIn += evt.data.input_tokens || 0;
          sess.tokOut += evt.data.output_tokens || 0;
          sess.tokTotal += evt.data.total_tokens || 0;
          sess.requests += evt.data.requests || 1;
          sess.totalTime += evt.data.response_time || 0;
          sess.lastInputTokens = evt.data.input_tokens || sess.lastInputTokens;
        }
        const subUsage = normalizeSubagentUsage(turn.subagent_usage);
        if (subUsage) aiMsg.subagentUsage = subUsage;
        if (evt.data.context_window) setState({ serverContextWindow: evt.data.context_window });
        if (evt.data.usage) applySessionUsage(sessId, evt.data.usage);
        const nextCost = getState().sessions[sessId]?.costUsd ?? sess.costUsd;
        if (typeof turn.cost_usd === "number") aiMsg.costUsd = turn.cost_usd;
        else if (typeof nextCost === "number") aiMsg.costUsd = Math.max(0, (nextCost || 0) - prevCost);
        if (evt.data.media_notes?.length) {
          aiMsg.content = (evt.data.media_notes as string[]).join("\n") + (aiMsg.content ? "\n\n" + aiMsg.content : "");
        }
        if (evt.data.content) ensureTrailingFinalAnswer(aiMsg, String(evt.data.content));
        if (!aiMsg.error && (evt.data.error || (!aiMsg.content && evt.data.break_message))) {
          markChatError(aiMsg, String(evt.data.error || evt.data.break_message));
        }
      }
    }
  }
  return { lastSeq, terminal };
}

async function finishLive(sessId: string, aiMsg: ChatMsg, t0: number, disconnected: boolean) {
  const leftoverSteers = getState().streams[sessId]?.pendingSteers;
  if (leftoverSteers?.length) {
    for (const st of leftoverSteers) {
      if (!shouldAppendPendingSteer(aiMsg, st)) continue;
      appendSteerPart(aiMsg, st.text, st.ts, [], st.steerId || "");
    }
  }
  flushStream();
  settleWork(aiMsg, Date.now());
  if (!aiMsg.durationSec) aiMsg.durationSec = (performance.now() - t0) / 1000;
  if (disconnected) aiMsg.inFlight = true;
  else delete aiMsg.inFlight;
  delete getState().streams[sessId];
  const sess = getState().sessions[sessId];
  if (sess) {
    sess.running = false;
    rememberSteersFromMsgs(sessId, sess.msgs, sess.olderTurns || 0);
  }
  if (getState().curSess !== sessId) {
    if (sess) sess.unread = true;
  } else {
    markSessionRead(sessId);
  }
  saveSessions();
  bump();
  if (disconnected || pageUnloading) return;
  await requeueLateSteer(sessId, aiMsg);
  await drainQueue(sessId);
}

async function watchRun(
  sessId: string,
  sess: any,
  aiMsg: ChatMsg,
  t0: number,
  runId: string,
  abortCtrl: AbortController,
  onStatus?: (d: any) => void,
): Promise<boolean> {
  let lastSeq = getState().streams[sessId]?.lastSeq || 0;
  for (let attempt = 0; attempt < 20; attempt++) {
    const live = getState().streams[sessId];
    if (live) live.reconnecting = attempt > 0;
    if (attempt > 0) bump();
    try {
      const afterTool = lastSeq === 0 ? (live?.afterTool || "") : "";
      const resp = await api.runEvents(runId, lastSeq, abortCtrl.signal, afterTool);
      if (!resp.ok || !resp.body) {
        if (resp.status === 404) return false;
        let detail = `HTTP ${resp.status}`;
        try {
          const j = await resp.json();
          if (j?.detail) detail = String(j.detail);
        } catch { /* not json */ }
        markChatError(aiMsg, detail);
        return false;
      }
      if (live) live.reconnecting = false;
      const got = await consumeSse(resp, sessId, sess, aiMsg, t0, onStatus, lastSeq);
      lastSeq = got.lastSeq;
      if (got.terminal) return false;
      if (getState().streams[sessId]?.userStopped || abortCtrl.signal.aborted) {
        aiMsg.aborted = !!getState().streams[sessId]?.userStopped;
        return false;
      }
      if (pageUnloading) return true;
      await new Promise((r) => setTimeout(r, Math.min(4000, 300 * (attempt + 1))));
    } catch (e: any) {
      const stopped = getState().streams[sessId]?.userStopped;
      if (stopped) {
        aiMsg.aborted = true;
        return false;
      }
      if (pageUnloading) return true;
      if (!isDisconnectErr(e)) {
        markChatError(aiMsg, String(e?.message || e));
        return false;
      }
      await new Promise((r) => setTimeout(r, Math.min(4000, 300 * (attempt + 1))));
    }
  }
  return true;
}

/** Sessions a resume is already attaching to. switchTo and syncFromServer
 *  can both ask for one; without this both pass the `streams` check before
 *  either has awaited the active run, and the turn gets two streams. */
async function resumeLiveStream(sessId: string) {
  if (getState().streams[sessId] || isStreamResuming(sessId)) return;
  markStreamResuming(sessId, true);
  try {
    await attachLiveStream(sessId);
  } finally {
    markStreamResuming(sessId, false);
  }
}

async function attachLiveStream(sessId: string) {
  let sess = getState().sessions[sessId];
  if (!sess) return;
  const wasRunning = Boolean(sess.running);
  if ((!sess.msgs.length && sess.sizeBytes) || (sess.sizeBytes && sess.hydratedSize !== sess.sizeBytes) || sess.hasNewer) {
    await hydrateSession(sessId, true, true);
    sess = getState().sessions[sessId];
    if (!sess) return;
  }
  const { ok, data } = await api.fetchActiveRun(sessId);
  if (getState().streams[sessId]) return;
  const run = (ok && data?.run) ? data.run : null;
  if (!run) {
    sess.running = false;
    const tail = sess.msgs[sess.msgs.length - 1];
    if (wasRunning || tail?.inFlight || looksDisconnectedMsg(tail)) {
      await hydrateSession(sessId, true, true);
      const refreshed = getState().sessions[sessId];
      const refreshedTail = refreshed?.msgs[refreshed.msgs.length - 1];
      if (refreshedTail) delete refreshedTail.inFlight;
    }
    if (getState().curSess === sessId) markSessionRead(sessId);
    else saveSessions();
    bump();
    return;
  }
  if (run.cron_job && (!sess.title || sess.title === "Chat") && run.cron_job.name?.trim()) {
    sess.title = run.cron_job.name.trim();
  }
  const { aiMsg, afterTool, pendingSteers } = reconcileLiveTurnMsgs(
    sessId, sess.msgs, run, sess.olderTurns || 0,
  );
  const abortCtrl = new AbortController();
  getState().streams[sessId] = {
    abortCtrl,
    aiMsg,
    attached: true,
    runId: run.run_id,
    lastSeq: 0,
    ...(afterTool ? { afterTool } : {}),
    ...(pendingSteers.length ? { pendingSteers } : {}),
  };
  sess.running = true;
  bump();
  const t0 = performance.now();
  const disconnected = await watchRun(sessId, sess, aiMsg, t0, run.run_id, abortCtrl);
  await finishLive(sessId, aiMsg, t0, disconnected);
}

function looksDisconnectedMsg(m: ChatMsg | undefined): boolean {
  if (!m || m.role !== "assistant" || !m.error) return false;
  const err = m.error.toLowerCase();
  return err.includes("network") || err.includes("failed to fetch") || err.includes("load failed");
}

async function sendMessage(sessId: string, text: string, files: File[]) {
  const st = getState();
  let sess = st.sessions[sessId];
  if (!sess) return;
  if (sess.hasNewer) {
    await jumpToLatest(sessId);
    sess = getState().sessions[sessId];
    if (!sess) return;
  }
  if (sess.archived) unarchiveSession(sessId);
  const S = getStrings();
  clearInterruptedState(sessId);

  const userMsg: ChatMsg = { role: "user", content: text, ts: Date.now(), files: [], previews: [] };
  const abortCtrl = new AbortController();
  const aiMsg: ChatMsg = {
    role: "assistant", content: "", steps: [], parts: [], ts: Date.now(), durationSec: 0, inFlight: true,
  };
  appendThink(aiMsg, "");
  sess.msgs.push(userMsg);
  sess.msgs.push(aiMsg);
  st.streams[sessId] = { abortCtrl, aiMsg, preparing: files.length > 0 };
  if (sess.msgs.filter((m) => m.role === "user" && !m.automated).length === 1) {
    sess.title = titleForFirstMessage(sess, text);
  }
  saveSessions();
  bump();

  const t0 = performance.now();
  let disconnected = false;
  try {
    let message = text;
    const uploaded: string[] = [];
    const imageFiles = files.filter((f) => f.type.startsWith("image/"));
    const otherFiles = files.filter((f) => !f.type.startsWith("image/"));
    const previews: string[] = [];
    for (const f of imageFiles) {
      previews.push(await fileToDataUrl(f));
    }
    const images = await Promise.all(imageFiles.map(fileToImagePayload));
    for (const f of otherFiles) {
      const up = await api.uploadFileApi(f, sess.dir || st.serverDir);
      if (up.ok && up.data?.path) uploaded.push(up.data.path);
      else showToast(S.chat.uploadFailed(f.name, up.data?.detail), 5000);
    }
    if (uploaded.length) {
      const list = uploaded.join(", ");
      if (!message) message = S.chat.uploadedFiles(list);
      else message += "\n\n" + S.chat.attachmentTag(list);
    }
    userMsg.content = text || message;
    userMsg.files = uploaded;
    userMsg.previews = previews;
    if (!message && !images.length) {
      markChatError(aiMsg, S.chat.uploadFailed(files[0]?.name || "file"));
      return;
    }
    const live = getState().streams[sessId];
    if (live) live.preparing = false;
    bump();
    if (abortCtrl.signal.aborted) {
      aiMsg.aborted = true;
      return;
    }

    // A model picked on the new-chat screen must be on the chat before its
    // first run builds the agent.
    await applyPendingModel(sessId);
    // The run records this tier on the chat; keep it there so another chat's
    // pick (which moves the new-chat default) does not relabel this one.
    sess.approvalMode = chatApprovalMode(sessId);
    const created = await api.createChatRunApi({
      message,
      session_id: sessId,
      work_dir: sess.dir || st.serverDir || "",
      approval_mode: chatApprovalMode(sessId),
      images,
    });
    if (!created.ok || !created.data?.run_id) {
      const detail = (created.data && (created.data as any).detail) || `HTTP ${created.status}`;
      markChatError(aiMsg, String(detail));
      return;
    }
    if (live) live.runId = created.data.run_id;
    markSessionRead(sessId);
    pushPendingName(sessId);
    if (getState().streams[sessId]?.userStopped || abortCtrl.signal.aborted) {
      await api.cancelRunApi(created.data.run_id);
      aiMsg.aborted = true;
      return;
    }
    disconnected = await watchRun(sessId, sess, aiMsg, t0, created.data.run_id, abortCtrl);
  } catch (e: any) {
    const stopped = getState().streams[sessId]?.userStopped;
    if (stopped) aiMsg.aborted = true;
    else if (isDisconnectErr(e) || pageUnloading) disconnected = true;
    else markChatError(aiMsg, String(e?.message || e));
  } finally {
    await finishLive(sessId, aiMsg, t0, disconnected);
  }
}

function parseWebCommand(text: string): { kind: "compact" | "goal" | "queue"; arg: string } | null {
  if (text === "/compact" || text.startsWith("/compact ")) {
    return { kind: "compact", arg: text.slice("/compact".length).trim() };
  }
  if (text === "/goal" || text.startsWith("/goal ")) {
    return { kind: "goal", arg: text.slice("/goal".length).trim() };
  }
  if (text === "/queue" || text.startsWith("/queue ")) {
    return { kind: "queue", arg: text.slice("/queue".length).trim() };
  }
  if (text === "/q" || text.startsWith("/q ")) {
    return { kind: "queue", arg: text.slice("/q".length).trim() };
  }
  return null;
}

/** Run a `+` / `/` menu item. Built-ins act directly without discarding
 *  surrounding draft text; a skill splices its `/trigger` at the active span. */
function runCommand(
  it: MenuItem,
  taRef: { current: HTMLTextAreaElement | null },
  span: SlashTriggerHit | null,
  applyEdit: (nextText: string, nextCaret: number, focus?: boolean) => void,
) {
  const focus = () => requestAnimationFrame(() => taRef.current?.focus());
  const consumeSpan = (refocus = false) => {
    if (!span) return;
    const next = spliceOutSpan(getState().inputText, span.start, span.end);
    applyEdit(next.text, next.caret, refocus);
  };
  switch (it.id) {
    case "file":
      document.getElementById("fileInput")?.click();
      return;
    case "goal": {
      if (span) {
        const next = spliceOutSpan(getState().inputText, span.start, span.end);
        setState({ goalCompose: { budgetText: "" } });
        applyEdit(next.text, next.caret, true);
      } else {
        setState({ goalCompose: { budgetText: "" } });
        focus();
      }
      return;
    }
    case "skill":
    case "permission":
    case "model":
      // The `/permission` text the user typed is not a message. Open on the
      // next tick: a pick fires on mousedown, and the document's outside-click
      // handler runs after it and would close a dropdown opened right now.
      consumeSpan(false);
      setTimeout(() => setState({ composerPicker: it.id as "model" | "permission" | "skill", modelDDOpen: false, approvalMenuOpen: false }), 0);
      return;
    case "export": {
      consumeSpan(false);
      const id = getState().curSess;
      if (!id || !getState().sessions[id]?.msgs.length) {
        showToast(getStrings().chat.exportNothing);
        return;
      }
      void exportSessionLog(id);
      return;
    }
    case "compact": {
      const st = getState();
      if (st.curSess && isCompacting(st.curSess)) {
        showToast(getStrings().chat.compactWait);
        return;
      }
      consumeSpan(false);
      setState({ goalCompose: null });
      void (async () => {
        const stNow = getState();
        if (!stNow.curSess) {
          const dir = stNow.pendingNewChatDir || stNow.serverDir;
          if (!dir) { setState({ dirModal: { open: true, forNewSession: true, value: "" } }); return; }
          createSession(dir);
        }
        const sessId = getState().curSess!;
        if (isBusy(sessId)) {
          enqueueMessage(sessId, "/compact", []);
          return;
        }
        await runCompact(sessId, "");
      })();
      return;
    }
    default:
      // `/queue` and skills: splice at the active `/` span (or end) without wiping draft text.
      {
        const text = getState().inputText;
        const start = span ? span.start : text.length;
        const end = span ? span.end : text.length;
        const next = insertSkillToken(text, start, end, it.cmd);
        applyEdit(next.text, next.caret, true);
      }
  }
}

/** Model picker rows: profiles grouped by provider, model name first. */
function modelPickerGroups(): PickerGroup[] {
  const st = getState();
  const chat = st.curSess && st.sessionModel?.id === st.curSess ? st.sessionModel.profile : "";
  const active = (!st.curSess && st.pendingModel) || chat || st.serverProfile || st.profilesData.active;
  const byProvider = new Map<string, PickerGroup>();
  for (const p of st.profilesData.profiles || []) {
    const provider = String(p.model_provider || "");
    let g = byProvider.get(provider);
    if (!g) byProvider.set(provider, g = { title: provider || "—", options: [] });
    const model = String(p.model_name || p.name);
    g.options.push({ key: p.name, label: model, sub: p.name !== model ? p.name : undefined, selected: p.name === active });
  }
  return [...byProvider.values()];
}

function permissionPickerGroups(): PickerGroup[] {
  const S = getStrings();
  const cur = chatApprovalMode(getState().curSess);
  return [{
    title: S.chat.pickerPermTitle,
    options: (["read-only", "auto", "allow-all"] as const).map((mode) => ({
      key: mode, label: S.chat.permLabel(mode), sub: S.chat.permHint(mode), icon: permIcon(mode), selected: cur === mode,
    })),
  }];
}

function skillPickerGroups(): PickerGroup[] {
  const S = getStrings();
  const items = invocableSkills(getState().pluginsData.skills || []);
  if (!items.length) return [];
  return [{
    title: S.chat.cmdGroupSkills,
    options: items.map((it) => ({
      key: it.cmd, label: it.name, sub: it.desc || undefined, icon: <IconBook />,
    })),
  }];
}

/**
 * Download the session JSONL. Fetch first so a failure reaches the page (a
 * bare `<a download>` to a 401/404 only gets the browser's "couldn't get the
 * file"), then let the user choose where to save it when the browser can.
 */
async function exportSessionLog(sessId: string) {
  const S = getStrings();
  const name = `${sessId}.jsonl`;
  let r: Response;
  try {
    r = await fetch(`/api/sessions/${encodeURIComponent(sessId)}/export`);
  } catch (e: any) {
    showToast(S.chat.exportFailed(String(e?.message || e)), 4000);
    return;
  }
  if (!r.ok) {
    let detail = `HTTP ${r.status}`;
    try { const j = await r.json(); if (j?.detail) detail = String(j.detail); } catch { /* not json */ }
    // An unknown route 404s with FastAPI's bare "Not Found": a gateway started
    // before this endpoint existed.
    showToast(r.status === 404 && detail === "Not Found" ? S.chat.exportNoRoute : S.chat.exportFailed(detail), 4000);
    return;
  }
  const picker = (window as any).showSaveFilePicker as undefined | ((o: any) => Promise<any>);
  if (picker) {
    try {
      const handle = await picker({
        suggestedName: name,
        types: [{ description: "JSONL", accept: { "application/x-ndjson": [".jsonl"] } }],
      });
      const out = await handle.createWritable();
      if (r.body) await r.body.pipeTo(out);
      else { await out.write(await r.blob()); await out.close(); }
      showToast(S.chat.exportSaved(handle.name || name));
      return;
    } catch (e: any) {
      if (e?.name === "AbortError") { void r.body?.cancel(); return; }
      if (r.bodyUsed) { showToast(S.chat.exportFailed(String(e?.message || e)), 4000); return; }
      // No picker allowed here (lost user activation, embedder policy):
      // fall through to the browser's own download.
    }
  }
  const url = URL.createObjectURL(await r.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

function beginCommand(sessId: string, userText: string) {
  const sess = getState().sessions[sessId];
  if (!sess) return null;
  sess.msgs.push({ role: "user", content: userText, ts: Date.now(), command: true });
  setState({ commandRuns: { ...getState().commandRuns, [sessId]: { kind: "compact" } } });
  saveSessions();
  markSessionRead(sessId);
  return sess;
}

function endCommand(sessId: string) {
  const next = { ...getState().commandRuns };
  delete next[sessId];
  const sess = getState().sessions[sessId];
  if (sess) sess.running = false;
  if (getState().curSess !== sessId) {
    if (sess) sess.unread = true;
  } else {
    markSessionRead(sessId);
  }
  saveSessions();
  setState({ commandRuns: next });
}

async function runCompact(sessId: string, instructions: string) {
  const S = getStrings();
  if (isCompacting(sessId)) return;
  if (getState().sessions[sessId]?.hasNewer) {
    await jumpToLatest(sessId);
  }
  const userText = instructions ? `/compact ${instructions}` : "/compact";
  const sess = beginCommand(sessId, userText);
  if (!sess) return;
  // In the transcript from the start, so progress shows where the result will
  // land rather than in a bar under the composer.
  const aiMsg: ChatMsg = { role: "assistant", content: "", ts: Date.now(), durationSec: 0, compact: { pending: true } };
  sess.msgs.push(aiMsg);
  bump();
  try {
    const { ok, data, status } = await api.compactSessionApi(sessId, instructions);
    if (!ok) {
      const detail = (data && (data.detail || data.error)) || `HTTP ${status}`;
      delete aiMsg.compact;
      markChatError(aiMsg, S.chat.compactFailed(String(detail)));
    } else {
      aiMsg.content = S.chat.compactOk(data.messages_before, data.messages_after);
      aiMsg.compact = {
        before: data.messages_before,
        after: data.messages_after,
        notes: data.notes || "",
        notesPath: data.notes_path || "",
      };
      if (data.usage) applySessionUsage(sessId, data.usage);
    }
  } catch (e: any) {
    delete aiMsg.compact;
    markChatError(aiMsg, S.chat.compactFailed(String(e?.message || e)));
  } finally {
    endCommand(sessId);
    await drainQueue(sessId);
  }
}

async function runGoalCmd(sessId: string, objective: string, tokenBudget = UNLIMITED_TOKEN_BUDGET) {
  const S = getStrings();
  if (!objective || objective === "status") {
    showToast(S.chat.goalNeedObjective);
    setState({ inputText: "", goalCompose: { budgetText: "" } });
    await drainQueue(sessId);
    return;
  }
  let sess = getState().sessions[sessId];
  if (!sess) return;
  if (sess.hasNewer) {
    await jumpToLatest(sessId);
    sess = getState().sessions[sessId];
    if (!sess) return;
  }
  sess.msgs.push({ role: "user", content: `/goal ${objective}`, ts: Date.now() });
  const abortCtrl = new AbortController();
  const aiMsg: ChatMsg = {
    role: "assistant", content: "", steps: [], parts: [], ts: Date.now(), durationSec: 0, inFlight: true,
  };
  appendThink(aiMsg, "");
  getState().streams[sessId] = { abortCtrl, aiMsg };
  sess.msgs.push(aiMsg);
  saveSessions();
  setGoalRun(sessId, { status: "active", objective, progress: "" });
  markSessionRead(sessId);
  bump();
  const t0 = performance.now();
  let disconnected = false;
  try {
    await applyPendingModel(sessId);
    sess.approvalMode = chatApprovalMode(sessId);
    const resp = await api.streamGoal({
      objective,
      session_id: sessId,
      token_budget: tokenBudget,
      approval_mode: chatApprovalMode(sessId),
    }, abortCtrl.signal);
    if (!resp.ok || !resp.body) {
      let detail = `HTTP ${resp.status}`;
      try {
        const j = await resp.json();
        if (j?.detail) detail = String(j.detail);
      } catch { /* not json */ }
      markChatError(aiMsg, detail);
      return;
    }
    const found = await api.fetchActiveRun(sessId);
    const live = getState().streams[sessId];
    if (live && found.ok && found.data?.run) live.runId = found.data.run.run_id;
    if (getState().streams[sessId]?.userStopped || abortCtrl.signal.aborted) {
      const runId = getState().streams[sessId]?.runId;
      if (runId) await api.cancelRunApi(runId);
      else await api.cancelChatApi(sessId);
      aiMsg.aborted = true;
      return;
    }
    const onStatus = (d: any) => {
      setGoalRun(sessId, {
        status: d.status || "active",
        objective: d.objective || objective,
        progress: d.progress || "",
      });
    };
    const got = await consumeSse(resp, sessId, sess, aiMsg, t0, onStatus);
    if (!got.terminal) {
      const runId = getState().streams[sessId]?.runId;
      if (runId) {
        disconnected = await watchRun(sessId, sess, aiMsg, t0, runId, abortCtrl, onStatus);
      }
    }
  } catch (e: any) {
    const stopped = getState().streams[sessId]?.userStopped;
    if (stopped) {
      aiMsg.aborted = true;
      const runId = getState().streams[sessId]?.runId;
      if (runId) await api.cancelRunApi(runId);
      else await api.cancelChatApi(sessId);
    }
    else if (pageUnloading) disconnected = true;
    else if (isDisconnectErr(e)) {
      const runId = getState().streams[sessId]?.runId;
      if (runId) {
        disconnected = await watchRun(sessId, sess, aiMsg, t0, runId, abortCtrl, (d) => {
          setGoalRun(sessId, {
            status: d.status || "active",
            objective: d.objective || objective,
            progress: d.progress || "",
          });
        });
      } else {
        disconnected = true;
      }
    } else markChatError(aiMsg, String(e?.message || e));
  } finally {
    clearGoalRun(sessId);
    await finishLive(sessId, aiMsg, t0, disconnected);
  }
}

function imageFilesFromClipboard(data: DataTransfer | null): File[] {
  if (!data) return [];
  const out: File[] = [];
  for (const item of Array.from(data.items || [])) {
    if (item.kind === "file" && item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) out.push(f);
    }
  }
  return out;
}

/** An attachment a steer can carry: the model sees it as vision, so only
 *  pictures qualify. A document has to be opened by a turn of its own. */
function isImageFile(file: File): boolean {
  return file.type.startsWith("image/");
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

async function fileToImagePayload(file: File): Promise<{ mime: string; data: string }> {
  const url = await fileToDataUrl(file);
  const comma = url.indexOf(",");
  return { mime: file.type || "image/png", data: comma >= 0 ? url.slice(comma + 1) : url };
}

function PendingFileChip({ file, onRemove }: { file: File; onRemove: () => void }) {
  const [src, setSrc] = useState("");
  useEffect(() => {
    if (!file.type.startsWith("image/")) return;
    const url = URL.createObjectURL(file);
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  return (
    <div className={"file-chip" + (src ? " img" : "")}>
      {src ? <PreviewableImage src={src} alt={file.name} /> : <span>{file.name}</span>}
      <span className="fx" onClick={onRemove}><IconClose /></span>
    </div>
  );
}

