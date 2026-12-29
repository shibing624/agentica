import { useSyncExternalStore } from "react";
import * as api from "./api";
import type { Automation, WorktreeState } from "./api";
import { sessionStatsCache, type SessionStats } from "./lib/sessionCache";
import { createViewStore } from "./lib/sessionView";
import { createEmptyDrawerState, type TerminalDrawerState } from "./lib/terminalDrawer";
import { readBusyEnter, type BusyEnterBehavior } from "./lib/composerSubmission";
import {
  FONT_SIZE_SPECS, applyFontSizesToRoot, normalizeFontSize, readStoredFontSizes, stepFontSizes, type FontRole,
} from "./lib/fontSize";
import { normalizeApprovalMode } from "./lib/approvalMode";
import type { QuestionRequest } from "./lib/questionComposer";
import type { SubagentNoticeReport } from "./lib/automatedReport";
import { hasDraftContent, readArchiveFilter, type ArchiveFilter, type TriageFilter } from "./lib/sessionTriage";

/** Ordered stream of one assistant turn (text interleaves with tool groups). */
export type MsgPart =
  | { kind: "think"; text: string; t0?: number; ms?: number }
  | { kind: "tool"; name: string; argsStr: string; result?: string; diff?: string; t0?: number; ms?: number; toolCallId?: string; isError?: boolean; exitCode?: number | null; cachedImages?: Record<string, string> }
  | { kind: "text"; text: string }
  | { kind: "subagentReport"; report: SubagentNoticeReport; ts: number; updates: { body: string; ts: number }[];
      input?: string; label?: string }
  /** The context window rolled over between two requests of this turn. */
  | { kind: "compact"; card: NonNullable<ChatMsg["compact"]> }
  | {
    kind: "steer";
    text: string;
    ts?: number;
    previews?: string[];
    /** Client-generated identity, echoed by the server's SSE event. It is what
     *  lets the local echo be confirmed instead of duplicated. */
    steerId?: string;
    /** True until that confirmation arrives (or the turn ends without one). */
    pending?: boolean;
  };

export type ApprovalDecision = "allow" | "allow_prefix" | "deny" | "deny_prefix";

/** SSE `approval_request` payload, keyed by the matching tool row. */
export type ApprovalRequest = {
  subagent?: { role: string; agent_id: string; run_id: string; label?: string };
  toolCallId: string;
  name: string;
  args: Record<string, unknown>;
  question: string;
  preview: string;
  similarLabel?: string;
  options: ApprovalDecision[];
};

export type SubagentTurnUsage = {
  model: string;
  apiCalls: number;
  inputTokens: number;
  freshInputTokens?: number;
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
  outputTokens: number;
  cacheHitPercent?: number | null;
  costUsd?: number;
};

export type ModelSwitchEndpoint = {
  profile: string;
  provider: string;
  model: string;
  effort?: string;
};

export type ChatMsg = {
  role: "user" | "assistant";
  content: string;
  ts?: number;
  files?: string[];
  /** Verified file mentions for a hydrated transcript; [] means no cards in this paint. */
  mentionedFiles?: string[];
  steps?: Array<Record<string, any>>;
  parts?: MsgPart[];
  durationSec?: number;
  durationMs?: number;
  llmMs?: number;
  tokIn?: number;
  tokOut?: number;
  costUsd?: number;
  cacheRead?: number;
  /** Prompt tokens written to the provider cache this turn (Anthropic-style). */
  cacheWrite?: number;
  cacheHitPercent?: number | null;
  /** Model API calls this turn took (tool loops make it more than one). */
  requests?: number;
  /** Model ids this turn called, e.g. "deepseek-v4" or "a, b" after a fallback. */
  model?: string;
  /** Per-model subagent usage kept separate from main model stats. */
  subagentUsage?: SubagentTurnUsage[];
  previews?: string[];
  audios?: string[];
  voiceTranscripts?: string[];
  aborted?: boolean;
  /** True when this assistant turn was sealed by ``seal_incomplete_turn``. */
  interrupted?: boolean;
  error?: string;
  /** Wall clock when a blocking run error was set; used for the on-screen stamp. */
  errorTs?: number;
  /** Mid-run interrupt (CLI steer), not a new turn. */
  steer?: boolean;
  /** Turn number from the start of the log (server ``row.turn``); unset until logged. */
  turn?: number;
  /** Identity of the steer this row echoes, so a refused one can be withdrawn. */
  steerId?: string;
  /** A turn no person wrote: a background command's
   *  report, another session's message. The log marks the row `automated`;
   *  it renders as a notice, not as the user's query. */
  automated?: boolean;
  /** A client command the user typed (`/compact`), not a question to the model. */
  command?: boolean;
  /** The automation that delivered this automated turn (log `cron_job`). */
  cronJob?: { id: string; name: string };
  /** SessionLog row this message ends at (assistant: its last row). Set when
   *  the message comes from the server log; fork and feedback address it. */
  uuid?: string;
  /** True while this assistant turn has not reached a terminal row yet. */
  inFlight?: boolean;
  /** Thumbs up/down left on this reply. `tags` is the dislike categories. */
  feedback?: { rating: "up" | "down" | null; comment?: string; tags?: string[] };
  /** A `/skill args` turn: the log holds the expanded SKILL.md prompt; the
   *  bubble shows this chip instead. */
  skill?: { name: string; args: string };
  /** A Web `/compact` result. `pending` while the request runs; `notes` is the
   *  `<session>.notes.md` the new window starts from (rendered as markdown). */
  compact?: { pending?: boolean; before?: number; after?: number; notes?: string; notesPath?: string; auto?: boolean };
  /** A mid-session model or reasoning-effort switch rendered as a centered divider. */
  modelSwitch?: { from: ModelSwitchEndpoint; to: ModelSwitchEndpoint };
};

export type Session = {
  title: string;
  msgs: ChatMsg[];
  /** First request time. Project group order uses this, not last activity. */
  ts: number;
  /** Last query (or last log event if the transcript is not hydrated). */
  lastTs: number;
  tokIn: number;
  tokOut: number;
  tokTotal: number;
  requests: number;
  totalTime: number;
  lastInputTokens: number;
  contextTokens: number;
  /** Working budget this session was last measured against. 0 until then. */
  contextWindow: number;
  costUsd: number;
  dir: string;
  /** The user picked this title; the first message must not replace it. */
  named?: boolean;
  projectId?: string;
  projectDir?: string;
  archived?: boolean;
  /** Kept at the top of its project in the sidebar (sidecar `pinned`). */
  pinned?: boolean;
  unread?: boolean;
  /** Manually marked unread (sidecar `marked_unread`). */
  markedUnread?: boolean;
  /** Settled timestamp ISO UTC when marked done for now (sidecar `settled_at`). */
  settledAt?: string;
  /** Snooze deadline ISO UTC (sidecar `snoozed_until`). */
  snoozedUntil?: string;
  /** Git branch recorded on the session transcript, if any. */
  gitBranch?: string;
  /** Source session id if this session was forked from another. */
  forkedFrom?: string;
  /** Entry uuid in the source transcript where the fork diverged. */
  forkedAtUuid?: string;
  /** Server says a run is in flight (refresh can reattach). */
  running?: boolean;
  /** A live CLI peer is mid-turn on this session (server `cli_busy`): rows keep
   *  arriving from another process, so the row reads as working, not unread. */
  cliBusy?: boolean;
  /** Child subagent runs that started and have not ended (server
   *  `subagents_running`); a background subagent keeps its parent working. */
  subagentsRunning?: number;
  /** True when the session's tail was sealed after an unexpected interruption. */
  interrupted?: boolean;
  /** Pending tool approval name (cross-session "Needs you"). */
  pendingApproval?: string;
  /** Pending ask_user_question prompt preview (cross-session "Needs you"). */
  pendingQuestion?: string;
  /** Number of running background jobs (`execute(background=True)`). */
  backgroundJobs?: number;
  /** Active supervision tasks (session catalog count). */
  activeSupervision?: number;
  /** Live gateway snapshots, keyed by execution rather than child session. */
  subagents?: api.SubagentRun[];
  source?: string;
  /** Where the session was started; `source` is where the latest turn came in. */
  origin?: string;
  preview?: string;
  userCount?: number;
  sizeBytes?: number;
  hydratedSize?: number;
  /** This chat's own approval tier (sidecar `approval_mode`). Unset until the
   *  chat has one; the composer then shows the account default. */
  approvalMode?: string;
  /** True when earlier turns exist before `msgs` (not loaded yet). */
  hasOlder?: boolean;
  /** Entry cursor passed as `before` when loading the next older page. */
  olderCursor?: number;
  /** Number of user turns before `msgs`, so turn numbers stay exact. */
  olderTurns?: number;
  /** True while an older page request is in flight. */
  loadingOlder?: boolean;
  /** True when newer turns exist after `msgs` (viewer jumped into an earlier window). */
  hasNewer?: boolean;
  /** Entry cursor passed as `after` when loading the next newer page. */
  newerCursor?: number;
  /** True while a newer page request is in flight. */
  loadingNewer?: boolean;
  /** Global outline of all user turns in the session (independent of loaded page). */
  turnOutline?: api.TurnOutlineItem[];
  /** Session file size (bytes) when `turnOutline` was fetched. */
  outlineSize?: number;
};

export type QueuedMessage = { id: string; sessionId: string; text: string; files: File[]; ts: number };

export type CuaSessionState = {
  status: "idle" | "running" | "done" | "error";
  appName: string;
  step: string;
  frameUrl: string;
  ts: number;
  count: number;
  apps: api.CuaAppEntry[];
  floatOpen: boolean;
  pinned: boolean;
  closedForTurn: boolean;
};

/**
 * When a turn's process line (`已完成，用时 …`) is collapsed, which assistant
 * replies stay visible. `all` is the default and what dsh does: reasoning and
 * tool calls fold, content is a reply and stays readable. `final` folds the
 * intermediate ones too, leaving only the answer — the "quiet transcript"
 * preference. A rendering choice, so it is per browser, not per account.
 */
export type FoldedReplies = "all" | "final";

export type ShareTarget = {
  sessionId: string;
  /** Identity (`shareTurnKey`) of the assistant message whose turn is shared.
   *  Not an index: the loaded window is prepended / replaced while the dock is
   *  open, and an index would then name a different turn. */
  msgKey: string;
  /** Subagent threads are not in `sessions`; share uses this transcript instead. */
  msgs?: ChatMsg[];
  title?: string;
};

/** In-chat turn picking: `selected` holds the keys of the user messages that
 *  start each shareable turn, `null` until the session finished hydrating and
 *  every loaded turn was pre-selected. */
export type ShareSelectState = { sessionId: string; selected: string[] | null };

export type ProfileForm = {
  name: string;
  editing: boolean;
  model_provider: string;
  model_name: string;
  base_url: string;
  api_key: string;
  reasoning_effort: string;
  reasoning_effort_options: string;
  max_tokens: string;
  context_window: string;
  compact_token_limit: string;
  supports_images: "" | "true" | "false";
  temperature: string;
  top_p: string;
  enable_cache_control: boolean;
  cache_control_session_header: string;
  aux_provider: string;
  aux_model: string;
  aux_base_url: string;
  aux_api_key: string;
  aux_reasoning_effort: string;
  envRows: { key: string; value: string }[];
};

export type SkillForm = {
  name: string;
  editing: boolean;
  description: string;
  content: string;
  sourcePath?: string;
  /** `in_place` | `copy_in_place` | `copy_to_home` — where a save lands. */
  writeMode?: string;
};

export type McpForm = {
  name: string;
  editing: boolean;
  kind: "stdio" | "sse";
  command: string;
  args: string;
  url: string;
  timeout: string;
  deferLoading: boolean;
  envRows: { key: string; value: string }[];
  existingEnvKeys: string[];
};

export type PendingSubagentOpen = {
  sessionId: string;
  agentId: string;
  label?: string;
  runId?: string | null;
  nonce: number;
};

export type ActiveSubagentView = {
  sessionId: string;
  agentId: string;
  label?: string;
  runId?: string | null;
};

export type AppState = {
  /** Bumped on every change. This store is a mutable singleton — `state` and
   *  every object inside it keep their identity forever — so a `useMemo` over
   *  store data can only be keyed on this. Keying on `state.sessions` looks
   *  right and never recomputes. */
  rev: number;
  curSess: string | null;
  /** Until the first session catalog lands, the last open chat is unknown:
   *  showing the new-chat screen then would flash before it is restored. */
  booting: boolean;
  sessions: Record<string, Session>;
  /** An agent-proposed URL per chat, awaiting explicit user confirmation. */
  pendingBrowserUrls: Map<string, string>;
  /** Per-session CUA activity + floating preview state (Zero Token side-channel). */
  cuaBySession: Record<string, CuaSessionState>;
  /** Interrupted banners explicitly dismissed by the user (keyed by sessionId -> sizeBytes). */
  dismissedInterrupted: Record<string, string>;
  streams: Record<string, {
    abortCtrl: AbortController;
    aiMsg: ChatMsg;
    userStopped?: boolean;
    preparing?: boolean;
    cancelling?: boolean;
    reconnecting?: boolean;
    /** True when attached to an already-running turn (session switch / reload)
     *  rather than started by the user here; must not hijack a non-stick scroll. */
    attached?: boolean;
    runId?: string;
    lastSeq?: number;
    afterTool?: string;
    pendingSteers?: Array<{ text: string; ts: number; afterToolCallId?: string; steerId?: string }>;
    pendingApprovals?: ApprovalRequest[];
    decidingApproval?: boolean;
    pendingQuestions?: QuestionRequest[];
    answeringQuestion?: boolean;
  }>;
  goalRuns: Record<string, { status: string; objective: string; progress: string }>;
  /** Blocking slash commands (``/compact``) that hold the session lock. */
  commandRuns: Record<string, { kind: "compact" }>;
  pendingFiles: File[];
  messageQueue: QueuedMessage[];
  /** After reload, ChatPage reattaches to this in-flight session. */
  pendingResume: string | null;
  inspectBackground:
    | { sessionId: string; pane: "subagents"; run: api.SubagentDetail }
    | { sessionId: string; pane: "subagents"; agentId: string; runId: string; run?: never }
    | { sessionId: string; pane: "terminals"; jobId: string }
    | { sessionId: string; pane: "supervision"; taskId: string }
    | null;
  pendingSubagentOpen: PendingSubagentOpen | null;
  activeSubagent: ActiveSubagentView | null;
  /** Composer is in /goal mode: type the objective; click the chip to set a token budget. */
  goalCompose: { budgetText: string } | null;
  serverModel: string;
  serverDir: string;
  serverHome: string;
  serverPlatform: string;
  serverProvider: string;
  serverModelName: string;
  serverVersion: string;
  latestVersion: string;
  updateAvailable: boolean;
  updateBusy: "idle" | "checking" | "updating";
  serverConfigPath: string;
  serverReasoningEffort: string;
  serverContextWindow: number;
  serverProfile: string;
  /** The model the open chat runs on; null until the gateway answers. */
  sessionModel: {
    id: string; profile: string; source: string; provider: string; model: string; effort: string;
    effortOverride: string | null; effortOptions: string[];
    supportsImages?: boolean;
    appliesOn?: "immediate" | "next_turn";
    pendingSwitch?: { from: ModelSwitchEndpoint; to: ModelSwitchEndpoint } | null;
  } | null;
  sessionModelSaving: string | null;
  /** A model picked on the new-chat screen, applied when the chat is created. */
  pendingModel: string;
    serverSupportsImages: boolean;
    serverMediaModel: string;
  profilesData: { active: string; profiles: any[] };
  providers: string[];
  inputText: string;
  modelDDOpen: boolean;
  /** Upward picker over the composer, opened from the `+` / `/` menus. */
  composerPicker: "model" | "permission" | "skill" | null;
  approvalMenuOpen: boolean;
  chatMenuOpen: boolean;
  selectedApprovalMode: string;
  sidebarCollapsed: boolean;
  /** Expanded sidebar width in px; dragged by the handle, remembered per browser. */
  sidebarWidth: number;
  /** Folders the user added, renamed, or pinned. A workspace is a directory;
   *  sessions group under it by work dir, so this carries what sessions cannot:
   *  an empty folder, a display name, and pin state. Mirrors `prefs.workspaces`. */
  workspaces: Array<{ dir: string; name?: string; pinned?: boolean }>;
  workspaceAdd: { open: boolean; value: string };
  theme: string;
  /** UI language. Lives here rather than in i18n.ts so a component reading
   *  strings re-renders through the same `rev` bump as everything else. */
  lang: "en" | "zh";
  fontSize: number;
  codeFontSize: number;
  terminalFontSize: number;
  /** Which replies survive collapsing a turn's process line (see `FoldedReplies`). */
  foldedReplies: FoldedReplies;
  /** What plain Enter means while a turn is running (see `composerSubmission`). */
  busyEnter: BusyEnterBehavior;
  toast: { show: boolean; msg: string; action?: { label: string; onClick: () => void } };
  confirm: { open: boolean; title: string; msg: string; okLabel: string; onOk: (() => void) | null };
  shareTarget: ShareTarget | null;
  shareSelect: ShareSelectState | null;
  dirModal: { open: boolean; forNewSession: boolean; value: string };
  dirHistory: string[];
  dirBrowse: { open: boolean; path: string; parent: string | null; dirs: { name: string; path: string }[] };
  pendingNewChatDir: string;
  accountPanelOpen: boolean;
  pluginsTab: string;
  pluginsSearch: string;
  pluginsData: { tools: any[]; skills: any[]; mcpServers: any[]; cliTools: any[] };
  skillForm: SkillForm | null;
  mcpForm: McpForm | null;
  settingsTab: string;
  settingsModal: { open: boolean };
  worktreePanel: {
    open: boolean;
    loading: boolean;
    busy: boolean;
    error: string;
    output: string;
    name: string;
    base: string;
    state: WorktreeState | null;
  };
  profileForm: ProfileForm | null;
  /** This account's automations, for the sidebar badge and the chat links. */
  cronJobs: Automation[];
  sidebarSearch: string;
  /** Sidebar triage filter; `"active"` is the default unfiltered view. */
  triageFilter: TriageFilter;
  /** Sidebar archive visibility (`"hide"` | `"all"` | `"only"`). */
  archiveFilter: ArchiveFilter;
  /** Jump target inside the open chat when the user clicks a search match or steps prev/next. */
  chatSearchTarget: { sessionId: string; query: string; turn: number; role?: "user" | "assistant"; seq: number } | null;
  /** List CLI/SDK sessions too (account pref; off keeps web history separate). */
  showCliSessions: boolean;
  /** Show USD cost figures in turn/session usage panels (default off). */
  showCost: boolean;
  sessionsLoading: boolean;
  sessionsError: string;
  /** Monotonic counter incremented when remote pulse / session catalog lands. */
  pulseSeq: number;
  /** Cached background jobs per session id for chat rows and header badge. */
  bgJobsBySession: Record<string, api.BackgroundJob[]>;
  /** Whether a web password exists. Decides what the access-control block
   *  offers ("set" vs "change") and whether logging out is a thing. */
  passwordSet: boolean;
  /** Still the password the gateway generated on first start. */
  passwordIsInitial: boolean;
  /** The signed-in account. Also names the ``users/<id>/`` partition its
   *  conversations and memory live in, so it is what the sidebar shows. */
  accountId: string;
  /** The seeded host owner account. Its initial password is printed at first start. */
  defaultAccountId: string;
  /** How the current session was issued: "password" | "token" | "desktop". */
  sessionVia: string;
  minPasswordLength: number;
  /** Change-password overlay. `userId` is whose password; current password
   *  typed in the form is always the person at the keyboard's. */
  passwordDialog: { open: boolean; userId: string };
};

export function emptyProfileForm(): ProfileForm {
  return {
    name: "", editing: false, model_provider: "", model_name: "", base_url: "", api_key: "",
    reasoning_effort: "", reasoning_effort_options: "", max_tokens: "", context_window: "", compact_token_limit: "", supports_images: "", temperature: "", top_p: "",
    enable_cache_control: false, cache_control_session_header: "",
    aux_provider: "", aux_model: "", aux_base_url: "", aux_api_key: "", aux_reasoning_effort: "",
    envRows: [],
  };
}

export function emptySkillForm(): SkillForm {
  return { name: "", editing: false, description: "", content: "" };
}

export function emptyMcpForm(): McpForm {
  return {
    name: "", editing: false, kind: "stdio", command: "", args: "", url: "", timeout: "",
    deferLoading: false, envRows: [], existingEnvKeys: [],
  };
}

export const SIDEBAR_MIN = 220;
export const SIDEBAR_MAX = 480;
export const SIDEBAR_DEFAULT = 280;

export function clampSidebarWidth(w: number) {
  if (!Number.isFinite(w)) return SIDEBAR_DEFAULT;
  return Math.min(SIDEBAR_MAX, Math.max(SIDEBAR_MIN, Math.round(w)));
}

/** A drag that keeps narrowing past the minimum folds the sidebar away: the
 *  pinned width would otherwise sit there with no feedback under the pointer. */
export function resolveSidebarDrag(rawWidth: number): { width: number; collapse: boolean } {
  if (!Number.isFinite(rawWidth)) return { width: SIDEBAR_DEFAULT, collapse: false };
  if (rawWidth < SIDEBAR_MIN) {
    return { width: SIDEBAR_MIN, collapse: true };
  }
  return { width: clampSidebarWidth(rawWidth), collapse: false };
}

function readSidebarWidth() {
  const raw = Number(localStorage.getItem("ag_sidebar_w"));
  return raw ? clampSidebarWidth(raw) : SIDEBAR_DEFAULT;
}

const listeners = new Set<() => void>();

/** Stored tier validated against the current names. A pre-rename `ask` is the
 *  same tier as `read-only`, so it migrates instead of loosening to `auto`. */
function readApprovalMode(): string {
  const stored = localStorage.getItem("ag_approval");
  const mode = normalizeApprovalMode(stored);
  if (stored !== null && stored !== mode) {
    // Migrate in place so later reads (and other tabs) see the tier the user
    // actually chose, not the retired name.
    try {
      localStorage.setItem("ag_approval", mode);
    } catch {
      // Storage disabled/full: the in-memory value is still correct.
    }
  }
  return mode;
}

const initialFontSizes = readStoredFontSizes();
const state: AppState = {
  rev: 0,
  curSess: null,
  booting: true,
  sessions: {},
  pendingBrowserUrls: new Map(),
  cuaBySession: {},
  dismissedInterrupted: {},
  streams: {},
  goalRuns: {},
  commandRuns: {},
  pendingFiles: [],
  messageQueue: [],
  pendingResume: null,
  inspectBackground: null,
  pendingSubagentOpen: null,
  activeSubagent: null,
  goalCompose: null,
  serverModel: "-",
  serverDir: "",
  serverHome: "",
  serverPlatform: "",
  serverProvider: "",
  serverModelName: "",
  serverVersion: "",
  latestVersion: "",
  updateAvailable: false,
  updateBusy: "idle",
  serverConfigPath: "",
  serverReasoningEffort: "",
  serverContextWindow: 128000,
  serverProfile: "",
  sessionModel: null,
  sessionModelSaving: null,
  pendingModel: "",
    serverSupportsImages: false,
    serverMediaModel: "",
  profilesData: { active: "", profiles: [] },
  providers: [],
  inputText: "",
  modelDDOpen: false,
  composerPicker: null,
  approvalMenuOpen: false,
  chatMenuOpen: false,
  selectedApprovalMode: readApprovalMode(),
  sidebarCollapsed: false,
  sidebarWidth: readSidebarWidth(),
  workspaces: [],
  workspaceAdd: { open: false, value: "" },
  theme: localStorage.getItem("ag_theme") || "auto",
  lang: localStorage.getItem("ag_lang") === "zh" ? "zh" : "en",
  fontSize: initialFontSizes.text,
  codeFontSize: initialFontSizes.code,
  terminalFontSize: initialFontSizes.terminal,
  foldedReplies: localStorage.getItem("ag_folded_replies") === "final" ? "final" : "all",
  busyEnter: readBusyEnter(localStorage.getItem("ag_busy_enter")),
  toast: { show: false, msg: "" },
  confirm: { open: false, title: "", msg: "", okLabel: "", onOk: null },
  shareTarget: null,
  shareSelect: null,
  dirModal: { open: false, forNewSession: false, value: "" },
  dirHistory: [],
  dirBrowse: { open: false, path: "", parent: null, dirs: [] },
  pendingNewChatDir: "",
  accountPanelOpen: false,
  pluginsTab: "skills",
  pluginsSearch: "",
  pluginsData: { tools: [], skills: [], mcpServers: [], cliTools: [] },
  skillForm: null,
  mcpForm: null,
  settingsTab: "settings",
  settingsModal: { open: false },
  worktreePanel: {
    open: false,
    loading: false,
    busy: false,
    error: "",
    output: "",
    name: "",
    base: "",
    state: null,
  },
  profileForm: null,
  cronJobs: [],
  sidebarSearch: "",
  triageFilter: "active",
  archiveFilter: readArchiveFilter(localStorage.getItem("ag_archive_filter")),
  chatSearchTarget: null,
  showCliSessions: true,
  showCost: localStorage.getItem("ag_show_cost") === "1",
  sessionsLoading: false,
  sessionsError: "",
  pulseSeq: 0,
  bgJobsBySession: {},
  passwordSet: false,
  passwordIsInitial: false,
  accountId: "default",
  defaultAccountId: "default",
  sessionVia: "",
  minPasswordLength: 6,
  passwordDialog: { open: false, userId: "" },
};

export function getState() { return state; }

/**
 * Each conversation owns its unsent composer text and attachments. The
 * composer reads the global `inputText` / `pendingFiles`; whenever the current
 * conversation changes, the outgoing one's draft is parked and the incoming
 * one's restored. Hooked into `bump` so every `curSess` assignment is covered.
 */
const NO_SESSION = "";
const composerDrafts = new Map<string, { text: string; files: File[] }>();
let composerOwner: string = NO_SESSION;

function swapComposerDraft() {
  const next = state.curSess || NO_SESSION;
  if (next === composerOwner) return;
  const prev = composerOwner;
  composerOwner = next;
  // Sending from the new-chat screen creates the session mid-submit: the
  // text typed there belongs to that new session, not to the next blank screen.
  if (prev === NO_SESSION && !composerDrafts.has(next) && !state.sessions[next]?.msgs.length) {
    return;
  }
  if (state.inputText || state.pendingFiles.length) {
    composerDrafts.set(prev, { text: state.inputText, files: state.pendingFiles });
  } else {
    composerDrafts.delete(prev);
  }
  const incoming = composerDrafts.get(next);
  composerDrafts.delete(next);
  state.inputText = incoming?.text ?? "";
  state.pendingFiles = incoming?.files ?? [];
}

/** True when a session has unsent query text or attached files in the composer. */
export function sessionHasComposerDraft(sessionId: string): boolean {
  if (!sessionId) return false;
  if (state.curSess === sessionId) {
    return hasDraftContent(state.inputText, state.pendingFiles.length);
  }
  const parked = composerDrafts.get(sessionId);
  return !!parked && hasDraftContent(parked.text, parked.files.length);
}

export function bump() {
  swapComposerDraft();
  state.rev += 1;
  listeners.forEach((l) => l());
}

export function setState(patch: Partial<AppState>) {
  Object.assign(state, patch);
  bump();
}

export function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function useAppState(): AppState {
  useSyncExternalStore(subscribe, () => state.rev, () => state.rev);
  return state;
}

let toastTimer: number | null = null;

export function hideToast() {
  if (toastTimer !== null) {
    window.clearTimeout(toastTimer);
    toastTimer = null;
  }
  if (state.toast.show) {
    state.toast = { show: false, msg: "" };
    bump();
  }
}

export function showToast(msg: string, ms = 1800, action?: { label: string; onClick: () => void }) {
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  state.toast = { show: true, msg, action };
  bump();
  toastTimer = window.setTimeout(() => {
    toastTimer = null;
    state.toast = { show: false, msg: "" };
    bump();
  }, ms);
}

/** Ask before something irreversible. The dialog is rendered by <ConfirmDialog />.
 *  An omitted `okLabel` is filled in there with the translated "Delete" — this
 *  module must not import the string table, since the table reads the store. */
export function askConfirm(opts: { title: string; msg: string; okLabel?: string; onOk: () => void }) {
  setState({
    confirm: {
      open: true, title: opts.title, msg: opts.msg,
      okLabel: opts.okLabel || "", onOk: opts.onOk,
    },
  });
}

export function closeConfirm() {
  setState({ confirm: { open: false, title: "", msg: "", okLabel: "", onOk: null } });
}

export function openShareDialog(target: ShareTarget) {
  setState({ shareTarget: target, shareSelect: null });
}

export function closeShareDialog() {
  setState({ shareTarget: null });
}

export function closeShareSelect() {
  setState({ shareSelect: null });
}

export function setShareSelection(sessionId: string, selected: string[] | null) {
  setState({ shareSelect: { sessionId, selected } });
}

export function toggleShareTurn(sessionId: string, key: string) {
  const cur = state.shareSelect;
  if (!cur || cur.sessionId !== sessionId) return;
  const base = cur.selected ?? [];
  const next = base.includes(key) ? base.filter((k) => k !== key) : [...base, key];
  setState({ shareSelect: { sessionId, selected: next } });
}

/** Cache is per account: the same browser logging in as `kk` must not
 *  resurrect `default`'s sidebar from a leftover `ag_s`. */
function accountCachePrefix() {
  return state.accountId || "default";
}

export function saveSessions() {
  const key = "ag_s:" + accountCachePrefix();
  try {
    localStorage.setItem(key, JSON.stringify(sessionStatsCache(state.sessions)));
  } catch (e) {
    // The cache is optional (the server log is the record); a full or
    // disabled storage must not abort the send that triggered this save.
    console.warn("session cache not saved:", e);
    localStorage.removeItem(key);
  }
}

export function readSessionCache(): Record<string, Partial<SessionStats>> {
  const namespaced = localStorage.getItem("ag_s:" + accountCachePrefix());
  const raw = namespaced || localStorage.getItem("ag_s") || "{}";
  return JSON.parse(raw);
}

export function readLastSessionId(): string | null {
  return localStorage.getItem("ag_a:" + accountCachePrefix()) || localStorage.getItem("ag_a");
}

/** Last page and position per session, so reopening one returns there. */
export const sessionViews = createViewStore(localStorage, () => "ag_view:" + accountCachePrefix());

/** Async terminal events belong to the originating chat, even after navigation. */
export function updateTerminalDrawer(id: string, update: (drawer: TerminalDrawerState) => TerminalDrawerState) {
  const prev = sessionViews.get(id)?.terminalDrawer ?? createEmptyDrawerState();
  const next = update(prev);
  if (prev === next) return;
  sessionViews.update(id, { terminalDrawer: next });
  if (state.curSess === id) bump();
}

let nextSubagentOpenNonce = 1;

export function requestOpenSubagentTab(
  sessionId: string,
  agentId: string,
  opts?: { label?: string; runId?: string | null },
) {
  setState({
    pendingSubagentOpen: {
      sessionId,
      agentId,
      label: opts?.label,
      runId: opts?.runId ?? null,
      nonce: nextSubagentOpenNonce++,
    },
  });
}

export function clearPendingSubagentOpen(nonce: number) {
  if (state.pendingSubagentOpen?.nonce === nonce) {
    setState({ pendingSubagentOpen: null });
  }
}

export function openSubagentMain(
  sessionId: string,
  agentId: string,
  opts?: { label?: string; runId?: string | null },
) {
  setState({
    activeSubagent: {
      sessionId,
      agentId,
      label: opts?.label,
      runId: opts?.runId ?? null,
    },
  });
}

export function closeSubagentMain() {
  if (state.activeSubagent !== null) {
    setState({ activeSubagent: null });
  }
}

export function writeLastSessionId(id: string | null, persist = true) {
  const key = "ag_a:" + accountCachePrefix();
  if (id) localStorage.setItem(key, id);
  else localStorage.removeItem(key);
  if (persist) pushPrefs();
}

export function pushPrefs() {
  void api.savePrefsApi({
    theme: state.theme,
    lang: state.lang,
    approval_mode: state.selectedApprovalMode,
    last_session_id: state.curSess,
    font_size: state.fontSize,
    code_font_size: state.codeFontSize,
    terminal_font_size: state.terminalFontSize,
    show_cost: state.showCost,
  });
}

export function resolvedTheme(raw: string) {
  if (raw === "dark" || raw === "light") return raw;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

/** Theme is applied on <html> so it covers every route, not just the chat page. */
export function applyTheme(raw: string) {
  document.documentElement.dataset.theme = resolvedTheme(raw);
  document.documentElement.dataset.themeMode = raw;
}

export function setTheme(raw: string) {
  localStorage.setItem("ag_theme", raw);
  applyTheme(raw);
  setState({ theme: raw });
  pushPrefs();
}

export function applyFontSizes() {
  applyFontSizesToRoot(document.documentElement, {
    text: state.fontSize,
    code: state.codeFontSize,
    terminal: state.terminalFontSize,
  });
}

export function setFontSize(role: FontRole, raw: number) {
  const spec = FONT_SIZE_SPECS[role];
  const px = normalizeFontSize(role, raw);
  localStorage.setItem(spec.storageKey, String(px));
  const patch =
    role === "text" ? { fontSize: px }
      : role === "code" ? { codeFontSize: px }
        : { terminalFontSize: px };
  setState(patch);
  applyFontSizes();
  pushPrefs();
}

export function stepContentFontSizes(delta: 1 | -1 | 0) {
  const current = {
    text: state.fontSize,
    code: state.codeFontSize,
    terminal: state.terminalFontSize,
  };
  const next = stepFontSizes(current, delta);
  if (next.text === current.text && next.code === current.code && next.terminal === current.terminal) return;
  localStorage.setItem(FONT_SIZE_SPECS.text.storageKey, String(next.text));
  localStorage.setItem(FONT_SIZE_SPECS.code.storageKey, String(next.code));
  localStorage.setItem(FONT_SIZE_SPECS.terminal.storageKey, String(next.terminal));
  setState({ fontSize: next.text, codeFontSize: next.code, terminalFontSize: next.terminal });
  applyFontSizes();
  pushPrefs();
}

/** Remembers the fold preference for this browser; no server round-trip needed. */
export function setFoldedReplies(v: FoldedReplies) {
  localStorage.setItem("ag_folded_replies", v);
  setState({ foldedReplies: v });
}

/** Remembers what plain Enter does mid-run (dsh `busyEnter`); browser-local,
 *  like the fold preference — it is a reading habit, not an account setting. */
export function setBusyEnter(v: BusyEnterBehavior) {
  localStorage.setItem("ag_busy_enter", v);
  setState({ busyEnter: v });
}

export function setShowCost(v: boolean) {
  localStorage.setItem("ag_show_cost", v ? "1" : "0");
  setState({ showCost: v });
  pushPrefs();
}

export function setArchiveFilter(v: ArchiveFilter) {
  localStorage.setItem("ag_archive_filter", v);
  setState(v === "hide" ? { archiveFilter: v } : { archiveFilter: v, triageFilter: "active" });
}

export function setTriageFilter(v: TriageFilter) {
  if (v !== "active" && state.archiveFilter !== "hide") {
    localStorage.setItem("ag_archive_filter", "hide");
    setState({ triageFilter: v, archiveFilter: "hide" });
    return;
  }
  setState({ triageFilter: v });
}

export const UNFILED_PROJECT_ID = "unfiled";

export function projectIdForDir(dir: string) {
  const d = (dir || "").trim();
  if (!d) return UNFILED_PROJECT_ID;
  return "dir:" + encodeURIComponent(d.replace(/\/+$/, ""));
}

export function projectNameForDir(dir: string) {
  const d = (dir || "").replace(/\/+$/, "");
  if (!d) return "Unfiled";
  const parts = d.split("/").filter(Boolean);
  return parts[parts.length - 1] || d;
}

/** Display name of a workspace: the user's label if they gave one, else the folder name. */
export function workspaceName(dir: string) {
  const key = normDir(dir);
  return state.workspaces.find((w) => normDir(w.dir) === key)?.name || projectNameForDir(dir);
}

export function normDir(dir: string) {
  const d = (dir || "").trim();
  return d.replace(/[/\\]+$/, "") || d;
}

export function enqueueApproval(sessId: string, req: ApprovalRequest) {
  const live = state.streams[sessId];
  if (!live) return;
  const list = live.pendingApprovals || (live.pendingApprovals = []);
  const i = list.findIndex((x) => x.toolCallId === req.toolCallId);
  if (i >= 0) list[i] = req;
  else list.push(req);
  bump();
}

export function dequeueApproval(sessId: string, toolCallId: string) {
  const live = state.streams[sessId];
  if (!live?.pendingApprovals) return;
  live.pendingApprovals = live.pendingApprovals.filter((x) => x.toolCallId !== toolCallId);
  bump();
}

export function enqueueQuestion(sessId: string, q: QuestionRequest) {
  const live = state.streams[sessId];
  if (!live) return;
  const list = live.pendingQuestions || (live.pendingQuestions = []);
  const i = list.findIndex((x) => x.questionId === q.questionId);
  if (i >= 0) list[i] = q;
  else list.push(q);
  bump();
}

export function dequeueQuestion(sessId: string, questionId: string) {
  const live = state.streams[sessId];
  if (!live?.pendingQuestions) return;
  live.pendingQuestions = live.pendingQuestions.filter((x) => x.questionId !== questionId);
  bump();
}

const resumingStreams = new Set<string>();

export function markStreamResuming(sessId: string, active: boolean) {
  if (active) resumingStreams.add(sessId);
  else resumingStreams.delete(sessId);
}

export function isStreamResuming(sessId: string): boolean {
  return resumingStreams.has(sessId);
}

function emptyCuaState(): CuaSessionState {
  return {
    status: "idle",
    appName: "",
    step: "",
    frameUrl: "",
    ts: 0,
    count: 0,
    apps: [],
    floatOpen: false,
    pinned: false,
    closedForTurn: false,
  };
}

export function applyCuaActivity(sessId: string, raw: Partial<api.CuaActivity>, fromLiveSse = false) {
  if (!sessId) return;
  const prev = state.cuaBySession[sessId] ?? emptyCuaState();
  const nextStatus = (raw.status || prev.status || "idle") as CuaSessionState["status"];
  const isStartingRun = fromLiveSse && nextStatus === "running" && prev.status !== "running";
  const closedForTurn = isStartingRun ? false : prev.closedForTurn;
  const shouldOpen = fromLiveSse && nextStatus === "running" && !closedForTurn
    ? true
    : prev.floatOpen;
  state.cuaBySession = {
    ...state.cuaBySession,
    [sessId]: {
      status: nextStatus,
      appName: raw.app_name ?? prev.appName,
      step: raw.step ?? prev.step,
      frameUrl: raw.frame_url ?? prev.frameUrl,
      ts: typeof raw.ts === "number" ? raw.ts : prev.ts,
      count: typeof raw.count === "number" ? raw.count : prev.count,
      apps: Array.isArray(raw.apps) ? raw.apps : prev.apps,
      floatOpen: shouldOpen,
      pinned: prev.pinned,
      closedForTurn,
    },
  };
  bump();
}

export function openCuaFloat(sessId: string) {
  if (!sessId) return;
  const prev = state.cuaBySession[sessId] ?? emptyCuaState();
  state.cuaBySession = {
    ...state.cuaBySession,
    [sessId]: { ...prev, floatOpen: true, closedForTurn: false },
  };
  bump();
}

export function closeCuaFloat(sessId: string, opts?: { auto?: boolean }) {
  if (!sessId) return;
  const prev = state.cuaBySession[sessId];
  if (!prev) return;
  state.cuaBySession = {
    ...state.cuaBySession,
    [sessId]: {
      ...prev,
      floatOpen: false,
      pinned: opts?.auto ? prev.pinned : false,
      closedForTurn: opts?.auto ? prev.closedForTurn : true,
    },
  };
  bump();
}

export function toggleCuaFloatPin(sessId: string) {
  if (!sessId) return;
  const prev = state.cuaBySession[sessId] ?? emptyCuaState();
  state.cuaBySession = {
    ...state.cuaBySession,
    [sessId]: { ...prev, floatOpen: true, pinned: !prev.pinned },
  };
  bump();
}

export function dismissInterruptedBanner(sessId: string, marker: string) {
  if (!sessId) return;
  state.dismissedInterrupted = {
    ...state.dismissedInterrupted,
    [sessId]: marker,
  };
  bump();
}

export function clearInterruptedState(sessId: string) {
  if (!sessId) return;
  const sess = state.sessions[sessId];
  if (sess) {
    sess.interrupted = false;
    const tailUuid = sess.msgs.at(-1)?.uuid || `${sess.msgs.length}:${sess.sizeBytes ?? 0}`;
    state.dismissedInterrupted = {
      ...state.dismissedInterrupted,
      [sessId]: tailUuid,
    };
    bump();
  }
}
