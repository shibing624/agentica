import * as api from "./api";
import { loadCronJobs } from "./data";
import { getStrings } from "./i18n";
import { uid, lastQueryTs } from "./lib/format";
import {
  eventsToChatMsgs, mergeClientSteers,
  rememberSteersFromMsgs,
} from "./lib/hydrateMessages";
import { emptyChatIds, localOnlySessionIds } from "./lib/sessionDrafts";
import { shouldApplyDisplayTitle } from "./lib/sessionTitle";
import { mentionedFileCandidates } from "./lib/messageFiles";
import { finalAnswerOf } from "./lib/msgParts";
import { cachedExisting, statWorkspaceFilesBatched } from "./lib/workspaceStat";
import { searchMsgsConversation, type SessionContentHit } from "./lib/sessionRows";
import { normalizeApprovalMode, resolveChatTier } from "./lib/approvalMode";
import { normalizeSubagentUsage } from "./lib/turnUsage";
import { syncSessionUsage } from "./components/ContextUsageTip";
import {
  applyCuaActivity, askConfirm, bump, getState, isStreamResuming, projectIdForDir, pushPrefs, readLastSessionId, readSessionCache,
  saveSessions, sessionViews, setState, showToast, writeLastSessionId,
  type ChatMsg, type Session,
} from "./store";

/** Session list state, shared by the sidebar and the settings modal's archive
 *  tab so restoring a session there updates the tree without a reload. */

let catalogGeneration = 0;
let catalogFlight: Promise<boolean> | null = null;
let catalogAbort: AbortController | null = null;
const hydrateGenerations: Record<string, number> = {};
const hydrateFlights = new Map<string, { turns: number; allowResuming: boolean; promise: Promise<void> }>();
const prefetchedTurnPages = new Map<string, { turns: number; promise: ReturnType<typeof api.fetchTraceTurnPage> }>();
const roundStatsFlights = new Map<string, Promise<void>>();
const outlineGenerations: Record<string, number> = {};
const outlineFlights = new Map<string, { sizeBytes: number; promise: Promise<void> }>();
const olderLoadFlights = new Map<string, Promise<boolean>>();
const newerLoadFlights = new Map<string, Promise<boolean>>();
/** Names the user typed that the server has not confirmed yet: a catalog
 *  response already in flight would otherwise put the old title back. */
const pendingNames: Record<string, string> = {};
/** Default user turns loaded on session open and per "Load earlier" click (dsh style). */
export const CHAT_PAGE_TURNS = 6;
/** Minimum interval between passive focus/visibility catalog syncs. */
const FOCUS_SYNC_COOLDOWN_MS = 5000;
let lastCatalogLoadAt = 0;
/** Sessions the user deleted or (un)archived here. A catalog request already
 *  in flight when that happened answers with the old row, which must not put
 *  a deleted chat back or undo an archive. Entries expire once a catalog
 *  that started after the change has landed. */
type LocalEdit = {
  at: number;
  deleted?: boolean;
  archived?: boolean;
  settledAt?: string;
  snoozedUntil?: string;
  markedUnread?: boolean;
  unread?: boolean;
};
const localEdits = new Map<string, LocalEdit>();
/** Tiers picked here that the server has not confirmed yet, so a catalog
 *  already in flight does not put the old one back. */
const pendingApprovalModes: Record<string, string> = {};

function noteLocalEdit(id: string, edit: Omit<LocalEdit, "at">) {
  const prev = localEdits.get(id);
  localEdits.set(id, { ...prev, ...edit, at: Date.now() });
}

export function loadSessions(
  opts: { restoreLast?: boolean } = {},
): Promise<boolean> {
  const restoreLast = opts.restoreLast !== false;
  if (catalogFlight) return catalogFlight;
  catalogAbort?.abort();
  const controller = new AbortController();
  catalogAbort = controller;
  const generation = ++catalogGeneration;
  const startedAt = Date.now();
  const promise = (async () => {
    const cur = getState();
    const showSpinner = Object.keys(cur.sessions).length === 0;
    if (showSpinner) setState({ sessionsLoading: true, sessionsError: "" });
    const { ok, data, error } = await api.fetchSessions(controller.signal);
    if (generation !== catalogGeneration) return false;
    if (!ok || !Array.isArray(data?.sessions)) {
      setState({
        sessionsLoading: false,
        sessionsError: error instanceof Error ? error.message : "Could not load sessions",
      });
      return false;
    }
    lastCatalogLoadAt = Date.now();
    const local = readSessionCache();
    const merged: Record<string, Session> = {};
    const st = getState();
    for (const sv of data.sessions) {
      const id = sv.session_id;
      const edit = localEdits.get(id);
      if (edit?.deleted) continue;
      const lc = local[id] || {};
      const mem = st.sessions[id];
      const dir = sv.work_dir || st.serverDir || "";
      const firstTs = Date.parse(sv.first_timestamp) || Date.now();
      const serverLast = Date.parse(sv.last_timestamp) || 0;
      const next: Session = {
        title: pendingNames[id] || (shouldApplyDisplayTitle(mem || {}, sv.name || "") ? sv.name : (mem?.title || sv.name || "Chat")),
        msgs: mem?.msgs || [],
        ts: firstTs,
        lastTs: Math.max(serverLast, mem ? lastQueryTs(mem) : 0, firstTs),
        tokIn: lc.tokIn || 0, tokOut: lc.tokOut || 0, tokTotal: lc.tokTotal || 0,
        requests: mem?.requests || lc.requests || 0, totalTime: mem?.totalTime || lc.totalTime || 0,
        lastInputTokens: mem?.lastInputTokens || lc.lastInputTokens || 0,
        contextTokens: mem?.contextTokens || lc.contextTokens || 0,
        contextWindow: mem?.contextWindow || lc.contextWindow || 0,
        costUsd: mem?.costUsd || lc.costUsd || 0,
        dir,
        projectDir: sv.project_dir || dir,
        projectId: projectIdForDir(sv.project_dir || dir),
        archived: edit && edit.archived !== undefined ? edit.archived : !!sv.archived,
        pinned: !!sv.pinned,
        settledAt: edit && edit.settledAt !== undefined ? edit.settledAt : (sv.settled_at || ""),
        snoozedUntil: edit && edit.snoozedUntil !== undefined ? edit.snoozedUntil : (sv.snoozed_until || ""),
        markedUnread: edit && edit.markedUnread !== undefined ? edit.markedUnread : !!sv.marked_unread,
        gitBranch: sv.git_branch || mem?.gitBranch || "",
        forkedFrom: sv.forked_from || mem?.forkedFrom || "",
        forkedAtUuid: sv.forked_at_uuid || mem?.forkedAtUuid || "",
        running: sessionIsLive(id) || !!sv.running,
        cliBusy: !!sv.cli_busy,
        subagentsRunning: Number(sv.subagents_running) || 0,
        interrupted: !sessionIsLive(id) && !sv.running && !!sv.interrupted,
        pendingApproval: sv.pending_approval || "",
        pendingQuestion: sv.pending_question || "",
        backgroundJobs: Number(sv.background_jobs) || 0,
        activeSupervision: Number(sv.active_supervision) || 0,
        unread: edit && edit.unread !== undefined ? edit.unread : !!sv.unread,
        source: sv.source || "legacy",
        origin: sv.origin || "",
        preview: sv.preview || "",
        userCount: sv.user_count || 0,
        sizeBytes: Number(sv.size_bytes) || 0,
        approvalMode: pendingApprovalModes[id] || sv.approval_mode || mem?.approvalMode,
        hydratedSize: mem?.hydratedSize,
        hasOlder: mem?.hasOlder,
        olderCursor: mem?.olderCursor,
        olderTurns: mem?.olderTurns,
        loadingOlder: mem?.loadingOlder,
        hasNewer: mem?.hasNewer,
        newerCursor: mem?.newerCursor,
        loadingNewer: mem?.loadingNewer,
        turnOutline: mem?.turnOutline,
        outlineSize: mem?.outlineSize,
      };
      merged[id] = mem ? Object.assign(mem, next) : next;
    }
    // The write itself is fire-and-forget, so give it a few seconds to reach
    // the server before trusting a catalog over the local edit.
    for (const [id, edit] of localEdits) {
      if (startedAt - edit.at > 3000) localEdits.delete(id);
    }
    // Chats that have no server log yet (an unsent New Chat, a first turn just
    // started) are not in the catalog, but are not gone either.
    const catalogIds = new Set(Object.keys(merged));
    const deletedIds = new Set([...localEdits].filter(([, e]) => e.deleted).map(([id]) => id));
    for (const id of localOnlySessionIds(st.sessions, catalogIds, deletedIds)) merged[id] = st.sessions[id];
    if (st.curSess && !merged[st.curSess] && st.sessions[st.curSess] && !localEdits.get(st.curSess)?.deleted) {
      merged[st.curSess] = st.sessions[st.curSess];
    }
    setState({
      sessions: merged,
      sessionsLoading: false,
      sessionsError: "",
      pulseSeq: getState().pulseSeq + 1,
    });
    saveSessions();
    const last = readLastSessionId();
    // Restore the last open chat on start-up only: on a later refresh this
    // key may hold what another tab opened since.
    if (restoreLast && last && merged[last] && !getState().curSess) switchTo(last);
    return true;
  })().finally(() => {
    if (catalogFlight === promise) catalogFlight = null;
    if (catalogAbort === controller) catalogAbort = null;
  });
  catalogFlight = promise;
  return promise;
}

export function switchTo(id: string) {
  const st = getState();
  st.curSess = id;
  const sess = st.sessions[id];
  if (sess) {
    for (const msg of sess.msgs) {
      const cached = verifiedMentions.get(msg);
      if (cached?.workspace === sess.dir && cached.account === st.accountId) {
        msg.mentionedFiles = cached.paths;
      } else if (cached) {
        msg.mentionedFiles = [];
      }
    }
    sess.unread = false;
    sess.markedUnread = false;
    if (sess.sizeBytes || sess.msgs.length || sess.running) markSessionRead(id);
  }
  writeLastSessionId(id);
  bump();
  if (!sess || sessionIsLive(id)) return;
  if (sess.msgs.length && sess.hydratedSize === sess.sizeBytes) {
    if (sess.running) setState({ pendingResume: id });
    return;
  }
  void (async () => {
    await hydrateSession(id, true);
    if (getState().curSess !== id) return;
    if (getState().sessions[id]?.running && !sessionIsLive(id)) {
      setState({ pendingResume: id });
    }
  })();
}

/** The tier the composer shows and the next run is sent with. A chat that
 *  stored none is a conversation from before per-chat tiers; it uses the
 *  gateway default (`auto`), never the account's current pick — that pick is
 *  only where a brand-new chat starts (see ``resolveChatTier``). */
export function chatApprovalMode(id: string | null): string {
  const st = getState();
  const sess = id ? st.sessions[id] : undefined;
  // Server-side log size, not the message list: the first send pushes the user
  // bubble before this runs, so `msgs.length` cannot tell new from old. Until
  // the catalog loads, `sizeBytes` is unknown for a restored chat — its cached
  // request count is what distinguishes it from a locally created draft.
  const hasLog = !!sess && (
    sess.sizeBytes !== undefined
      ? sess.sizeBytes > 0
      : (sess.requests || 0) > 0 || !!sess.running
  );
  return resolveChatTier(
    id,
    sess?.approvalMode,
    normalizeApprovalMode(st.selectedApprovalMode),
    hasLog,
  );
}

/** Pick a tier for the open chat only; it also becomes the tier the next new
 *  chat starts on. Other chats keep theirs: each took its own when opened
 *  (see {@link switchTo}). */
export function setChatApprovalMode(mode: "read-only" | "auto" | "allow-all") {
  const st = getState();
  const id = st.curSess;
  const sess = id ? st.sessions[id] : undefined;
  if (sess) sess.approvalMode = mode;
  setState({ selectedApprovalMode: mode, approvalMenuOpen: false });
  try { localStorage.setItem("ag_approval", mode); } catch { /* the in-memory value still applies */ }
  pushPrefs();
  // A draft has no log yet: its first run carries the tier.
  if (!id || !sess || !(sess.sizeBytes || sess.msgs.length || sess.running)) return;
  pendingApprovalModes[id] = mode;
  void api.setSessionApprovalMode(id, mode).finally(() => {
    if (pendingApprovalModes[id] === mode) delete pendingApprovalModes[id];
  });
}

/** The page this session was last left on: its trace, or the chat. */
export function sessionPath(id: string): string {
  return sessionViews.get(id)?.page === "traces"
    ? `/traces?sessionId=${encodeURIComponent(id)}`
    : "/chat";
}

/** A server session whose transcript has not been read yet: the chat pane
 *  shows a loading state, not the empty new-chat screen. */
export function sessionHydrating(sess: Session | null | undefined): boolean {
  return !!sess && !sess.msgs.length && !!sess.sizeBytes && sess.hydratedSize !== sess.sizeBytes;
}

export function markSessionRead(id: string) {
  const sess = getState().sessions[id];
  if (sess) sess.unread = false;
  void api.markSessionReadApi(id);
}

/** Poll only active runs; refresh the catalog once when a remote run finishes. */
export async function syncSessionStatus() {
  const st = getState();
  const ids = Object.entries(st.sessions)
    .filter(([id, sess]) => sess.running && !sessionIsLive(id))
    .map(([id]) => id);
  if (!ids.length) return;
  const results = await Promise.all(ids.map((id) => api.fetchActiveRun(id)));
  let changed = false;
  let finished = false;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const { ok, data } = results[i];
    if (!ok) continue;
    const sess = getState().sessions[id];
    if (!sess) continue;
    const running = sessionIsLive(id) || !!data?.run;
    if (sess.running !== running) {
      sess.running = running;
      changed = true;
    }
    if (!running) finished = true;
  }
  if (changed) bump();
  if (finished) await syncFromServer(false);
}

/**
 * Pick up what another client (a browser tab, the desktop window, the CLI)
 * did to these sessions: refresh the catalog, then bring the open session up
 * to date — attach to a run started elsewhere, or re-read a log that grew
 * since this client last read it. Each client otherwise only reads the
 * catalog once at start-up and an open transcript once, so a turn finished
 * in one window never showed in the other.
 */
export async function syncFromServer(force = false) {
  if (!force && Date.now() - lastCatalogLoadAt < FOCUS_SYNC_COOLDOWN_MS) return false;
  // A completion pulse cannot be acknowledged by a catalog requested before it.
  if (force && catalogFlight) await catalogFlight;
  // A scheduled run starting or finishing moves the pulse too; its job's
  // "running" and next-run time come with the catalog.
  const [loaded] = await Promise.all([loadSessions(), loadCronJobs()]);
  if (!loaded) return false;
  const id = getState().curSess;
  const sess = id ? getState().sessions[id] : null;
  if (!id || !sess || sessionIsLive(id)) return true;
  if (sess.sizeBytes && sess.hydratedSize !== sess.sizeBytes) {
    if (sess.hasNewer) {
      // Viewer is reading an earlier window: refresh the global outline quietly
      // when the log file actually grew, without yanking their viewport back.
      void syncSessionTurnOutline(id);
    } else {
      await hydrateSession(id, true);
    }
    void syncSessionUsage(id);
  }
  const now = getState().sessions[id];
  if (getState().curSess === id && now?.running && !sessionIsLive(id)) {
    setState({ pendingResume: id });
  }
  return true;
}

let lastPulseVer: number | null = null;
let pulseInFlight = false;

/** Zero-I/O in-memory pulse check: triggers a catalog/session sync only when
 *  a remote run (e.g. WeChat/Feishu IM or another tab) starts or finishes. */
export async function pollSessionsPulse() {
  if (pulseInFlight) return;
  pulseInFlight = true;
  try {
    const { ok, data } = await api.fetchSessionsPulse();
    if (!ok || !data || typeof data.ver !== "number") return;
    // Startup has no shared snapshot between the catalog and the first pulse.
    // Retry an unacknowledged pulse on the next tick if the refresh failed.
    if (data.ver !== lastPulseVer && await syncFromServer(true)) {
      lastPulseVer = data.ver;
    }
  } finally {
    pulseInFlight = false;
  }
}

function sessionIsLive(id: string, allowResuming = false): boolean {
  const st = getState();
  return !!(st.streams[id] || (!allowResuming && isStreamResuming(id)) || st.goalRuns[id] || st.commandRuns[id]);
}

function countUserTurns(msgs: Session["msgs"]): number {
  let n = 0;
  for (const m of msgs) {
    if (m.role === "user" && !m.steer && !m.automated) n++;
  }
  return n;
}

const verifiedMentions = new WeakMap<ChatMsg, { account: string; workspace: string; paths: string[] }>();

function prepareFileMentions(msgs: ChatMsg[], sess: Session, sessionId: string) {
  const { accountId: account } = getState();
  const workspace = sess.dir;
  const settled = msgs.filter((msg) => !msg.inFlight);
  const previous = new Map(sess.msgs.filter((msg) => msg.uuid).map((msg) => [msg.uuid, msg]));
  for (const msg of settled) {
    const oldMsg = previous.get(msg.uuid);
    const cached = oldMsg && verifiedMentions.get(oldMsg);
    if (oldMsg && cached?.workspace === workspace && cached.account === account) {
      verifiedMentions.set(msg, cached);
      msg.mentionedFiles = oldMsg.mentionedFiles ?? [];
    } else msg.mentionedFiles = [];
  }
  if (!workspace || !settled.length) return;
  const current = () => getState().accountId === account && getState().sessions[sessionId] === sess && sess.dir === workspace;
  const warm = async () => {
    if (!current()) return;
    const candidates = settled.map((m) => mentionedFileCandidates({
      ...m, content: m.role === "assistant" ? finalAnswerOf(m) : m.content,
    }, workspace));
    const paths = [...new Set(candidates.flat())];
    if (!paths.length) return;
    const { ok, data } = await api.fetchWorkspaceScope(sessionId);
    if (!current()) return;
    const scope = ok && data ? data : undefined;
    const found = new Set(cachedExisting(scope ?? workspace, paths) ?? await statWorkspaceFilesBatched(workspace, paths, scope));
    if (!current()) return;
    settled.forEach((msg, i) => {
      verifiedMentions.set(msg, { account, workspace, paths: candidates[i].filter((path) => found.has(path)) });
    });
  };
  // Keep the current transcript's height stable. Optional file mentions are
  // ready for a later visit, never awaited or appended to the current paint.
  window.setTimeout(() => { void warm(); }, 0);
}

export function prefetchSessionTranscript(id: string) {
  if (!id || prefetchedTurnPages.has(id)) return;
  prefetchedTurnPages.set(id, {
    turns: CHAT_PAGE_TURNS,
    promise: api.fetchTraceTurnPage(id, CHAT_PAGE_TURNS),
  });
}

export function clearPrefetchedSessionTranscript(id?: string) {
  if (id) prefetchedTurnPages.delete(id);
  else prefetchedTurnPages.clear();
}

export function awaitSessionHydration(id: string | null | undefined): Promise<void> {
  if (!id) return Promise.resolve();
  return hydrateFlights.get(id)?.promise ?? Promise.resolve();
}

/** Enter in-chat turn picking for a whole-session share: the chat opens (or
 *  stays on) the session and every loaded turn gets a checkbox in front of it. */
export function openShareSelect(id: string) {
  if (getState().curSess !== id) switchTo(id);
  setState({ shareSelect: { sessionId: id, selected: null }, shareTarget: null });
}

/** Replay a session's transcript from the server log so a reload (or another
 *  machine) still shows history localStorage never had — including tool
 *  calls, matching the live web turn. */
export async function hydrateSession(id: string, force = false, allowResuming = false) {
  if (sessionIsLive(id, allowResuming)) return;
  const existing = getState().sessions[id];
  if (!force && existing?.msgs.length && (existing.hydratedSize === existing.sizeBytes || existing.hasNewer)) {
    if ((existing.hasOlder || existing.hasNewer) && (!existing.turnOutline || existing.outlineSize !== existing.sizeBytes)) {
      void syncSessionTurnOutline(id);
    }
    return;
  }
  const turns = existing && existing.hasOlder === false && !existing.hasNewer
    ? 200
    : existing?.hasNewer
      ? CHAT_PAGE_TURNS
      : Math.max(CHAT_PAGE_TURNS, countUserTurns(existing?.msgs || []));
  const inflight = hydrateFlights.get(id);
  if (inflight && inflight.turns >= turns) {
    if (allowResuming) inflight.allowResuming = true;
    return inflight.promise;
  }
  if (existing?.msgs.length) {
    rememberSteersFromMsgs(id, existing.msgs, existing.olderTurns || 0);
  }
  // Kick off the lightweight global outline in parallel when the catalog already
  // tells us this session has more turns than the initial page.
  if (existing?.sizeBytes && (existing.userCount || 0) > turns) {
    void syncSessionTurnOutline(id, force);
  }
  const generation = (hydrateGenerations[id] || 0) + 1;
  hydrateGenerations[id] = generation;
  const flight = {
    turns,
    allowResuming,
    promise: Promise.resolve(),
  };
  flight.promise = (async () => {
      const prefetched = prefetchedTurnPages.get(id);
      let pageReq: ReturnType<typeof api.fetchTraceTurnPage>;
      if (prefetched && prefetched.turns === turns) {
        prefetchedTurnPages.delete(id);
        pageReq = prefetched.promise;
      } else {
        if (prefetched) prefetchedTurnPages.delete(id);
        pageReq = api.fetchTraceTurnPage(id, turns);
      }
      const { ok, data } = await pageReq;
      if (!ok || !data?.events || hydrateGenerations[id] !== generation) return;
      const sess = getState().sessions[id];
      if (!sess || sessionIsLive(id, flight.allowResuming)) return;
      if (sess.msgs.length) {
        rememberSteersFromMsgs(id, sess.msgs, sess.olderTurns || 0);
      }
      const olderTurns = data.older_turns ?? 0;
      const msgs = mergeClientSteers(id, eventsToChatMsgs(data.events), olderTurns);
      prepareFileMentions(msgs, sess, id);
      sess.msgs = msgs;
      sess.hasOlder = !!data.has_more;
      sess.olderCursor = data.next_before ?? 0;
      sess.olderTurns = olderTurns;
      sess.loadingOlder = false;
      sess.hasNewer = !!data.has_newer;
      sess.newerCursor = data.next_after ?? 0;
      sess.loadingNewer = false;
      sess.hydratedSize = sess.sizeBytes;
      if (!sess.hasOlder && !sess.hasNewer) {
        sess.turnOutline = undefined;
        sess.outlineSize = undefined;
      }
      sess.interrupted = !sess.running && Boolean(data.interrupted ?? msgs.at(-1)?.interrupted);
      sess.lastTs = lastQueryTs(sess);
      saveSessions();
      bump();
      if (sess.hasOlder || sess.hasNewer) {
        void syncSessionTurnOutline(id, force);
      }
      if (sess.msgs.length) {
        void syncSessionRoundStats(id);
        void syncFeedback(id);
      }
      void api.fetchCuaActivity(id).then(({ ok: cuaOk, data: cuaData }) => {
        if (cuaOk && cuaData && (cuaData.count > 0 || cuaData.apps?.length > 0)) {
          applyCuaActivity(id, cuaData, false);
        }
      });
    })().finally(() => {
      if (hydrateFlights.get(id)?.promise === flight.promise) hydrateFlights.delete(id);
    });
  hydrateFlights.set(id, flight);
  return flight.promise;
}

/** Fetch the lightweight global turn outline so the navigator rail shows every
 *  turn of a paginated session without loading full history upfront. */
export async function syncSessionTurnOutline(id: string, force = false): Promise<void> {
  const existing = getState().sessions[id];
  if (!existing || !existing.sizeBytes) return;
  const targetSize = existing.sizeBytes;
  const inflight = outlineFlights.get(id);
  if (inflight && !force && inflight.sizeBytes === targetSize) return inflight.promise;
  if (!force && existing.turnOutline && existing.outlineSize === targetSize) return;
  const generation = (outlineGenerations[id] || 0) + 1;
  outlineGenerations[id] = generation;
  const promise = (async () => {
    const { ok, data } = await api.fetchTraceOutline(id);
    if (!ok || !Array.isArray(data?.turns) || outlineGenerations[id] !== generation) return;
    const sess = getState().sessions[id];
    if (!sess) return;
    sess.turnOutline = data.turns;
    sess.outlineSize = targetSize;
    bump();
  })().finally(() => {
    if (outlineFlights.get(id)?.promise === promise) outlineFlights.delete(id);
  });
  outlineFlights.set(id, { sizeBytes: targetSize, promise });
  return promise;
}

/** Prepend one older page of turns above the currently loaded window.
 *  `includeTurn`: reach back far enough, in this one read, to take in that turn
 *  (a search hit); a gateway that predates it just returns the usual page. */
export async function loadOlderMessages(id: string, includeTurn?: number): Promise<boolean> {
  const sess = getState().sessions[id];
  if (!sess || !sess.hasOlder || sess.loadingOlder) return false;
  const before = sess.olderCursor;
  if (before == null || before <= 0) {
    sess.hasOlder = false;
    bump();
    return false;
  }
  const generation = hydrateGenerations[id] || 0;
  sess.loadingOlder = true;
  bump();
  const promise = (async () => {
    const { ok, data } = await api.fetchTraceTurnPage(id, CHAT_PAGE_TURNS, before, includeTurn);
    const cur = getState().sessions[id];
    if (!cur) return false;
    cur.loadingOlder = false;
    // A re-read of the tail replaced the window meanwhile; this page was cut
    // against the old cursor, so drop it rather than splice it in twice.
    if ((hydrateGenerations[id] || 0) !== generation) {
      bump();
      return false;
    }
    if (!ok || !data?.events) {
      bump();
      return false;
    }
    const older = eventsToChatMsgs(data.events);
    prepareFileMentions(older, cur, id);
    const olderTurns = data.older_turns ?? 0;
    cur.msgs = mergeClientSteers(id, [...older, ...cur.msgs], olderTurns);
    cur.hasOlder = !!data.has_more;
    cur.olderCursor = data.next_before ?? 0;
    cur.olderTurns = olderTurns;
    if (!cur.hasOlder && !cur.hasNewer) {
      cur.turnOutline = undefined;
      cur.outlineSize = undefined;
    }
    bump();
    if (older.length) {
      void syncSessionRoundStats(id);
      void syncFeedback(id);
    }
    return older.length > 0;
  })().finally(() => {
    if (olderLoadFlights.get(id) === promise) olderLoadFlights.delete(id);
  });
  olderLoadFlights.set(id, promise);
  return promise;
}

/** Append one newer page of turns below the currently loaded historical window. */
export async function loadNewerMessages(id: string): Promise<boolean> {
  const sess = getState().sessions[id];
  if (!sess || !sess.hasNewer || sess.loadingNewer) return false;
  const after = sess.newerCursor;
  if (after == null || after < 0) {
    sess.hasNewer = false;
    bump();
    return false;
  }
  const generation = hydrateGenerations[id] || 0;
  sess.loadingNewer = true;
  bump();
  const promise = (async () => {
    const { ok, data } = await api.fetchTraceTurnPageAfter(id, CHAT_PAGE_TURNS, after);
    const cur = getState().sessions[id];
    if (!cur) return false;
    cur.loadingNewer = false;
    if ((hydrateGenerations[id] || 0) !== generation) {
      bump();
      return false;
    }
    if (!ok || !data?.events) {
      bump();
      return false;
    }
    const newer = eventsToChatMsgs(data.events);
    prepareFileMentions(newer, cur, id);
    const olderTurns = cur.olderTurns || 0;
    cur.msgs = mergeClientSteers(id, [...cur.msgs, ...newer], olderTurns);
    cur.hasNewer = !!data.has_newer;
    cur.newerCursor = data.next_after ?? 0;
    if (!cur.hasNewer) {
      cur.hydratedSize = cur.sizeBytes;
      cur.interrupted = !cur.running && Boolean(data.interrupted ?? cur.msgs.at(-1)?.interrupted);
    }
    if (!cur.hasOlder && !cur.hasNewer) {
      cur.turnOutline = undefined;
      cur.outlineSize = undefined;
    }
    bump();
    if (newer.length) {
      void syncSessionRoundStats(id);
      void syncFeedback(id);
    }
    return newer.length > 0;
  })().finally(() => {
    if (newerLoadFlights.get(id) === promise) newerLoadFlights.delete(id);
  });
  newerLoadFlights.set(id, promise);
  return promise;
}

function loadedTurnBounds(sess: Session): { min: number; max: number } | null {
  let min = Infinity;
  let max = -Infinity;
  let last = sess.olderTurns || 0;
  for (const m of sess.msgs) {
    if (m.role !== "user" || m.steer || m.automated || m.command) continue;
    const t = typeof m.turn === "number" && Number.isSafeInteger(m.turn) && m.turn >= 1 ? m.turn : last + 1;
    last = Math.max(last, t);
    if (t < min) min = t;
    if (t > max) max = t;
  }
  return min <= max ? { min, max } : null;
}

/** Jump the chat window to global 1-based `turn`.
 *
 *  - Already loaded: returns immediately.
 *  - Adjacent within one page above/below: stitches continuously via `loadOlderMessages`/`loadNewerMessages`.
 *  - Far jump (e.g. turn 3000 -> turn 1): replaces the window with a bounded `around_turn` slice (~6 turns)
 *    so jumping across huge sessions stays O(1) in network payload and DOM size.
 */
export async function jumpToTurn(id: string, turn: number): Promise<boolean> {
  await awaitSessionHydration(id);
  const olderFlight = olderLoadFlights.get(id);
  if (olderFlight) await olderFlight;
  const newerFlight = newerLoadFlights.get(id);
  if (newerFlight) await newerFlight;

  const sess = getState().sessions[id];
  if (!sess) return false;
  const bounds = loadedTurnBounds(sess);
  if (bounds) {
    if (turn >= bounds.min && turn <= bounds.max) return true;
    // Never replace `sess.msgs` while a live run/stream is appending to the tail:
    // replacing the array would orphan the in-flight user/assistant messages.
    // Fall back to prepending older pages so the live tail stays intact.
    if (sessionIsLive(id)) {
      let guard = 0;
      while (guard++ < 35) {
        const inflight = olderLoadFlights.get(id);
        if (inflight) await inflight;
        const cur = getState().sessions[id];
        if (!cur) return false;
        if ((cur.olderTurns || 0) < turn || !cur.hasOlder) return true;
        const loaded = await loadOlderMessages(id, turn);
        if (!loaded) return false;
      }
      const cur = getState().sessions[id];
      return !!cur && ((cur.olderTurns || 0) < turn || !cur.hasOlder);
    }
    if (turn < bounds.min && bounds.min - turn <= CHAT_PAGE_TURNS && sess.hasOlder) {
      const ok = await loadOlderMessages(id);
      const after = getState().sessions[id];
      const nextBounds = after ? loadedTurnBounds(after) : null;
      if (ok && nextBounds && turn >= nextBounds.min && turn <= nextBounds.max) return true;
    }
    if (turn > bounds.max && turn - bounds.max <= CHAT_PAGE_TURNS && sess.hasNewer) {
      const ok = await loadNewerMessages(id);
      const after = getState().sessions[id];
      const nextBounds = after ? loadedTurnBounds(after) : null;
      if (ok && nextBounds && turn >= nextBounds.min && turn <= nextBounds.max) return true;
    }
  }
  if (sess.msgs.length) {
    rememberSteersFromMsgs(id, sess.msgs, sess.olderTurns || 0);
  }
  const generation = (hydrateGenerations[id] || 0) + 1;
  hydrateGenerations[id] = generation;
  const { ok, data } = await api.fetchTraceTurnWindow(id, CHAT_PAGE_TURNS, turn);
  if (!ok || !data?.events || (hydrateGenerations[id] || 0) !== generation) return false;
  const cur = getState().sessions[id];
  if (!cur) return false;
  const olderTurns = data.older_turns ?? 0;
  const msgs = mergeClientSteers(id, eventsToChatMsgs(data.events), olderTurns);
  prepareFileMentions(msgs, cur, id);
  cur.msgs = msgs;
  cur.hasOlder = !!data.has_more;
  cur.olderCursor = data.next_before ?? 0;
  cur.olderTurns = olderTurns;
  cur.loadingOlder = false;
  cur.hasNewer = !!data.has_newer;
  cur.newerCursor = data.next_after ?? 0;
  cur.loadingNewer = false;
  if (!cur.hasNewer) {
    cur.hydratedSize = cur.sizeBytes;
    cur.interrupted = !cur.running && Boolean(data.interrupted ?? msgs.at(-1)?.interrupted);
  } else {
    cur.interrupted = false;
  }
  if (!cur.hasOlder && !cur.hasNewer) {
    cur.turnOutline = undefined;
    cur.outlineSize = undefined;
  }
  bump();
  if (cur.hasOlder || cur.hasNewer) {
    void syncSessionTurnOutline(id);
  }
  if (cur.msgs.length) {
    void syncSessionRoundStats(id);
    void syncFeedback(id);
  }
  return true;
}

/** Return from an earlier historical window back to the latest tail of the session. */
export async function jumpToLatest(id: string): Promise<boolean> {
  const sess = getState().sessions[id];
  if (!sess) return false;
  if (!sess.hasNewer) return true;
  await hydrateSession(id, true, true);
  return !getState().sessions[id]?.hasNewer;
}

export const ensureTurnLoaded = jumpToTurn;

/** Stamp thumbs up/down (kept in the session sidecar) onto the replies. */
async function syncFeedback(id: string) {
  const { ok, data } = await api.fetchFeedbackApi(id);
  const sess = getState().sessions[id];
  if (!ok || !data?.feedback || !sess) return;
  let changed = false;
  for (const m of sess.msgs) {
    const fb = m.uuid ? data.feedback[m.uuid] : undefined;
    if (!fb && !m.feedback) continue;
    m.feedback = fb ? { rating: fb.rating, comment: fb.comment, tags: fb.tags } : undefined;
    changed = true;
  }
  if (changed) bump();
}

/** The log uuid of message ``idx``. A reply that just streamed in has none
 *  until the transcript is read back from the server log. */
async function msgUuid(id: string, idx: number): Promise<string | undefined> {
  const sess = getState().sessions[id];
  const cur = sess?.msgs[idx];
  if (cur?.uuid) return cur.uuid;
  if (!sess) return undefined;
  const fromEnd = sess.msgs.length - idx;
  const { ok, data } = await api.fetchTraceTurnPage(id, Math.max(1, CHAT_PAGE_TURNS));
  if (!ok || !data?.events) return undefined;
  const tail = eventsToChatMsgs(data.events);
  return tail[tail.length - fromEnd]?.uuid;
}

/** Branch the conversation after reply ``idx`` into a new session and open it. */
export async function forkAt(id: string, idx: number) {
  const S = getStrings();
  const at = await msgUuid(id, idx);
  if (!at) { showToast(S.chat.forkNotSaved, 2500); return; }
  const { ok, data } = await api.forkSessionApi(id, at);
  if (!ok || !data?.session_id) { showToast(S.chat.forkFailed, 2500); return; }
  await loadSessions();
  switchTo(data.session_id);
  showToast(S.chat.forkDone);
}

/** Thumbs up/down (click the active one again to clear), dislike tags, and an optional note. */
export async function rateMessage(
  id: string, idx: number, rating: "up" | "down" | null, comment = "", tags: string[] = [],
) {
  const S = getStrings();
  const at = await msgUuid(id, idx);
  if (!at) { showToast(S.chat.forkNotSaved, 2500); return false; }
  const m = getState().sessions[id]?.msgs[idx];
  const before = m?.feedback;
  if (m) { m.uuid = at; m.feedback = rating || comment || tags.length ? { rating, comment, tags } : undefined; bump(); }
  const { ok } = await api.setFeedbackApi(id, at, rating, comment, tags);
  if (!ok) {
    if (m) { m.feedback = before; bump(); }
    showToast(S.chat.feedbackFailed, 2500);
    return false;
  }
  return true;
}

/** Stamp each reply footer with its round from the Trace analysis. A round
 *  names the reply it belongs to (``replyUuid``, the uuid of the bubble's last
 *  log row), so footers are matched by identity, never by position. */
export async function syncSessionRoundStats(id: string) {
  const inflight = roundStatsFlights.get(id);
  if (inflight) return inflight;
  // New Chat has a client id and no jsonl yet; the analysis route 404s.
  const existing = getState().sessions[id];
  if (!existing || (!existing.sizeBytes && !existing.msgs.some((m) => m.role === "assistant"))) return;
  const promise = (async () => {
    const recentRounds = Math.max(80, Math.ceil((existing.msgs.length || 0) / 2) + 20);
    const { ok, data } = await api.fetchTraceRounds(id, recentRounds);
    if (!ok || !data?.rounds) return;
  const sess = getState().sessions[id];
  if (!sess) return;
  const rounds = data.rounds;
  const model = typeof data.meta?.model === "string" ? data.meta.model : "";
  const byReply = new Map(rounds.filter((r) => r.replyUuid && !r.inFlight).map((r) => [r.replyUuid, r]));
  let changed = false;
  const lastRound = rounds[rounds.length - 1];
  if (lastRound?.tokens?.prompt && sess.lastInputTokens !== lastRound.tokens.prompt) {
    sess.lastInputTokens = lastRound.tokens.prompt;
    changed = true;
  }
  for (const m of sess.msgs) {
    if (m.role !== "assistant" || m.compact || m.modelSwitch || !m.uuid) continue;
    const rd = byReply.get(m.uuid);
    if (!rd) continue;
    const rdModel = typeof rd.model === "string" && rd.model ? rd.model : model;
    const nextSub = normalizeSubagentUsage(rd.subagentUsage);
    const subSame = JSON.stringify(m.subagentUsage || []) === JSON.stringify(nextSub || []);
    if (
      m.llmMs === rd.llmMs
      && m.durationMs === rd.durationMs
      && m.tokIn === rd.tokens.prompt
      && m.tokOut === rd.tokens.output
      && m.cacheWrite === (rd.tokens.cacheWrite ?? m.cacheWrite)
      && m.requests === (rd.requests ?? m.requests)
      && (!rdModel || m.model === rdModel)
      && subSame
    ) continue;
    m.llmMs = rd.llmMs;
    m.durationMs = rd.durationMs;
    m.durationSec = rd.durationMs / 1000;
    m.tokIn = rd.tokens.prompt;
    m.tokOut = rd.tokens.output;
    m.cacheRead = rd.tokens.cacheRead;
    if (rd.tokens.cacheWrite != null) m.cacheWrite = rd.tokens.cacheWrite;
    m.cacheHitPercent = rd.tokens.cacheHitPercent;
    if (rd.requests != null) m.requests = rd.requests;
    if (rdModel) m.model = rdModel;
    if (rd.costUsd != null) m.costUsd = rd.costUsd;
    if (nextSub) m.subagentUsage = nextSub;
    else delete m.subagentUsage;
    changed = true;
  }
  if (!changed) return;
  saveSessions();
  bump();
  })().finally(() => {
    if (roundStatsFlights.get(id) === promise) roundStatsFlights.delete(id);
  });
  roundStatsFlights.set(id, promise);
  return promise;
}

/**
 * Create (or reuse) the workspace's single unsent "New Chat".
 *
 * Sidebar + buttons, the top New chat button and `ensureSession()` all land
 * here. Without reuse, clicking + N times left N identical empty rows in the
 * sidebar — none of them has a server-side log, so they disappear on refresh
 * and the user loses what looked like N conversations.
 */
export function createSession(dir: string) {
  const st = getState();
  const drafts = emptyChatIds(st.sessions, dir);
  if (drafts.length) {
    const [keep, ...stale] = drafts;
    for (const id of stale) delete st.sessions[id];
    saveSessions();
    switchTo(keep);
    return keep;
  }
  const id = uid();
  st.sessions[id] = {
    title: "New Chat", msgs: [], ts: Date.now(), lastTs: Date.now(), tokIn: 0, tokOut: 0, tokTotal: 0,
    requests: 0, totalTime: 0, lastInputTokens: 0, contextTokens: 0, contextWindow: 0, costUsd: 0,
    dir, projectId: projectIdForDir(dir),
  };
  saveSessions();
  switchTo(id);
  return id;
}

export function newChat() {
  const st = getState();
  const cur = st.curSess ? st.sessions[st.curSess] : null;
  const dir = (cur && (cur.projectDir || cur.dir)) || st.pendingNewChatDir || st.serverDir;
  if (!dir) { setState({ dirModal: { open: true, forNewSession: true, value: st.serverDir } }); return; }
  // The top button and a workspace's + must land on the same unsent draft.
  // Otherwise the sidebar can show a "New Chat" row while the main pane shows
  // a second, unrelated empty welcome screen.
  const drafts = emptyChatIds(st.sessions, dir);
  if (drafts.length) {
    for (const id of drafts.slice(1)) delete st.sessions[id];
    setState({ pendingNewChatDir: dir });
    switchTo(drafts[0]);
    return;
  }
  setState({ curSess: null, pendingNewChatDir: dir });
  writeLastSessionId(null);
}

/** New empty conversation in a specific project (the sidebar + on that folder). */
export function newChatInDir(dir: string) {
  if (!dir) {
    setState({ dirModal: { open: true, forNewSession: true, value: "" } });
    return;
  }
  createSession(dir);
}

/** Rename a chat. A chat with no turn yet has no log on the server, so the
 *  name is kept on the session (`named`) and pushed once its first run exists
 *  (see `pushPendingName`); the first message then no longer overwrites it. */
export async function renameSession(id: string, name: string): Promise<void> {
  const sess = getState().sessions[id];
  const title = name.trim();
  if (!sess || !title || title === sess.title) return;
  const previous = sess.title;
  sess.title = title;
  sess.named = true;
  saveSessions();
  bump();
  if (!sess.msgs.length && !sess.sizeBytes) return;
  pendingNames[id] = title;
  const { ok } = await api.renameSessionApi(id, title);
  if (pendingNames[id] === title) delete pendingNames[id];
  if (ok) return;
  if (sess.title === title) {
    sess.title = previous;
    saveSessions();
    bump();
  }
  showToast(getStrings().chat.renameFailed, 2500);
}

/** After a renamed-before-first-message chat gets its first run. */
export function pushPendingName(id: string) {
  const sess = getState().sessions[id];
  if (!sess?.named) return;
  const title = sess.title;
  pendingNames[id] = title;
  void api.renameSessionApi(id, title).then(({ ok }) => {
    if (pendingNames[id] === title) delete pendingNames[id];
    if (!ok) showToast(getStrings().chat.renameFailed, 2500);
  });
}

export function archiveSession(id: string) {
  const st = getState();
  if (!st.sessions[id]) return;
  st.sessions[id].archived = true;
  noteLocalEdit(id, { archived: true });
  saveSessions();
  void api.archiveSessionApi(id);
  if (st.curSess === id) {
    st.curSess = null;
    writeLastSessionId(null);
  }
  bump();
  showToast(getStrings().session.archived);
}

/** Archive a batch of sessions (e.g. every unarchived chat in one workspace).
 *  Unsent local drafts with no server log are dropped cleanly rather than
 *  archived; real sessions are marked archived locally and synced to the server. */
export async function archiveSessionsBatch(ids: string[]): Promise<number> {
  const st = getState();
  const realIds: string[] = [];
  let count = 0;
  for (const id of ids) {
    const sess = st.sessions[id];
    if (!sess || sess.archived) continue;
    const isLocalDraft = !sess.msgs.length && !sess.sizeBytes;
    if (isLocalDraft) {
      delete st.sessions[id];
    } else {
      sess.archived = true;
      noteLocalEdit(id, { archived: true });
      realIds.push(id);
      count += 1;
    }
    if (st.curSess === id) {
      st.curSess = null;
      writeLastSessionId(null);
    }
  }
  saveSessions();
  bump();
  if (realIds.length) {
    await Promise.all(realIds.map((id) => api.archiveSessionApi(id)));
  }
  return count;
}

export function pinSession(id: string, pinned: boolean) {
  const sess = getState().sessions[id];
  if (!sess) return;
  sess.pinned = pinned;
  saveSessions();
  bump();
  // A session with no log yet has no sidecar to write; the flag stays local
  // until its first message creates one.
  if (!sess.msgs.length && !sess.sizeBytes) return;
  void api.pinSessionApi(id, pinned).then(({ ok }) => {
    if (ok) return;
    sess.pinned = !pinned;
    saveSessions();
    bump();
    showToast(getStrings().session.pinFailed, 2500);
  });
}

export function settleSession(id: string, settled: boolean, opts: { silent?: boolean } = {}) {
  const sess = getState().sessions[id];
  if (!sess) return;
  const prevSettledAt = sess.settledAt || "";
  const prevSnoozedUntil = sess.snoozedUntil || "";
  const prevMarkedUnread = !!sess.markedUnread;
  const prevUnread = !!sess.unread;
  const nextSettledAt = settled ? new Date().toISOString() : "";
  sess.settledAt = nextSettledAt;
  if (settled) {
    sess.snoozedUntil = "";
    sess.markedUnread = false;
    sess.unread = false;
  }
  noteLocalEdit(id, {
    settledAt: nextSettledAt,
    ...(settled ? { snoozedUntil: "", markedUnread: false, unread: false } : {}),
  });
  saveSessions();
  bump();
  if (!opts.silent) {
    const S = getStrings().session;
    showToast(
      settled ? S.settledToast : S.unsettledToast,
      3500,
      { label: S.undo, onClick: () => settleSession(id, !settled, { silent: true }) },
    );
  }
  if (!sess.msgs.length && !sess.sizeBytes) return;
  void api.organizeSessionApi(id, settled ? "settle" : "unsettle").then(({ ok }) => {
    if (ok) return;
    sess.settledAt = prevSettledAt;
    sess.snoozedUntil = prevSnoozedUntil;
    sess.markedUnread = prevMarkedUnread;
    sess.unread = prevUnread;
    noteLocalEdit(id, {
      settledAt: prevSettledAt,
      snoozedUntil: prevSnoozedUntil,
      markedUnread: prevMarkedUnread,
      unread: prevUnread,
    });
    saveSessions();
    bump();
    showToast(getStrings().session.organizeFailed, 2500);
  });
}

export function snoozeSession(id: string, snoozedUntil: string | null, opts: { silent?: boolean } = {}) {
  const sess = getState().sessions[id];
  if (!sess) return;
  const prevSettledAt = sess.settledAt || "";
  const prevSnoozedUntil = sess.snoozedUntil || "";
  const prevMarkedUnread = !!sess.markedUnread;
  const prevUnread = !!sess.unread;
  const nextSnooze = snoozedUntil || "";
  sess.snoozedUntil = nextSnooze;
  if (nextSnooze) {
    sess.settledAt = "";
    sess.markedUnread = false;
    sess.unread = false;
  }
  noteLocalEdit(id, {
    snoozedUntil: nextSnooze,
    ...(nextSnooze ? { settledAt: "", markedUnread: false, unread: false } : {}),
  });
  saveSessions();
  bump();
  if (!opts.silent) {
    const S = getStrings().session;
    showToast(
      nextSnooze ? S.snoozedToast : S.unsnoozedToast,
      3500,
      { label: S.undo, onClick: () => snoozeSession(id, prevSnoozedUntil || null, { silent: true }) },
    );
  }
  if (!sess.msgs.length && !sess.sizeBytes) return;
  void api.organizeSessionApi(id, nextSnooze ? "snooze" : "unsnooze", nextSnooze || undefined).then(({ ok }) => {
    if (ok) return;
    sess.settledAt = prevSettledAt;
    sess.snoozedUntil = prevSnoozedUntil;
    sess.markedUnread = prevMarkedUnread;
    sess.unread = prevUnread;
    noteLocalEdit(id, {
      settledAt: prevSettledAt,
      snoozedUntil: prevSnoozedUntil,
      markedUnread: prevMarkedUnread,
      unread: prevUnread,
    });
    saveSessions();
    bump();
    showToast(getStrings().session.organizeFailed, 2500);
  });
}

export function markSessionUnread(id: string) {
  const sess = getState().sessions[id];
  if (!sess) return;
  const prevSettledAt = sess.settledAt || "";
  const prevSnoozedUntil = sess.snoozedUntil || "";
  const prevMarkedUnread = !!sess.markedUnread;
  const prevUnread = !!sess.unread;
  sess.markedUnread = true;
  sess.unread = true;
  sess.settledAt = "";
  sess.snoozedUntil = "";
  noteLocalEdit(id, {
    markedUnread: true,
    unread: true,
    settledAt: "",
    snoozedUntil: "",
  });
  saveSessions();
  bump();
  showToast(getStrings().session.markedUnreadToast, 2200);
  if (!sess.msgs.length && !sess.sizeBytes) return;
  void api.organizeSessionApi(id, "mark_unread").then(({ ok }) => {
    if (ok) return;
    sess.settledAt = prevSettledAt;
    sess.snoozedUntil = prevSnoozedUntil;
    sess.markedUnread = prevMarkedUnread;
    sess.unread = prevUnread;
    saveSessions();
    bump();
    showToast(getStrings().session.organizeFailed, 2500);
  });
}

/** Branch the whole conversation into a new session and open it. */
export async function forkSession(id: string) {
  const S = getStrings();
  const { ok, data } = await api.forkSessionApi(id);
  if (!ok || !data?.session_id) { showToast(S.chat.forkFailed, 2500); return; }
  await loadSessions();
  switchTo(data.session_id);
  showToast(S.chat.forkDone);
}

export function unarchiveSession(id: string) {
  const sess = getState().sessions[id];
  if (!sess) return;
  sess.archived = false;
  noteLocalEdit(id, { archived: false });
  saveSessions();
  void api.unarchiveSessionApi(id);
  bump();
  showToast(getStrings().session.restored);
}

export function deleteSession(id: string) {
  const sess = getState().sessions[id];
  if (!sess) return;
  const S = getStrings();
  askConfirm({
    title: S.session.removeSession,
    msg: S.session.removeSessionMsg(sess.title),
    onOk: async () => {
      const st = getState();
      delete st.sessions[id];
      noteLocalEdit(id, { deleted: true });
      if (st.curSess === id) {
        st.curSess = null;
        writeLastSessionId(null);
      }
      saveSessions();
      bump();
      await api.deleteSessionApi(id);
      showToast(S.session.deleted);
    },
  });
}

/** Matches returned for the session being read (the rest return a handful). */
const FOCUS_SESSION_HITS = 100;

/**
 * Search user queries and assistant answers across all visible sessions.
 * The gateway searches the logs; sessions still in memory are merged in below.
 */
export async function searchAllSessionsContent(
  query: string,
  signal?: AbortSignal,
  /** The session being read: it is searched again for every match (the others
   *  keep a handful), so the next hit is always a click away. */
  focusSessionId?: string | null,
  archiveFilter: "hide" | "all" | "only" = "hide",
): Promise<Record<string, SessionContentHit[]>> {
  const q = query.trim();
  if (!q) return {};
  const out: Record<string, SessionContentHit[]> = {};

  const focusedSess = focusSessionId ? getState().sessions[focusSessionId] : undefined;
  const effectiveFocusId = focusSessionId && (
    archiveFilter === "all"
    || (archiveFilter === "only" ? !!focusedSess?.archived : !focusedSess?.archived)
  ) ? focusSessionId : null;

  const [{ ok, data }, focused] = await Promise.all([
    api.searchSessionsApi(q, signal, undefined, archiveFilter),
    effectiveFocusId
      ? api.searchSessionsApi(q, signal, { sessionId: effectiveFocusId, perSession: FOCUS_SESSION_HITS }, archiveFilter)
      : Promise.resolve(null),
  ]);
  if (signal?.aborted) return {};
  if (ok && data?.results && typeof data.results === "object") {
    Object.assign(out, data.results);
    const full = focused?.ok ? focused.data?.results?.[effectiveFocusId!] : undefined;
    if (full?.length) out[effectiveFocusId!] = full;
  }
  // Merge any in-memory live messages that haven't been flushed or hydrated yet.
  for (const [id, sess] of Object.entries(getState().sessions)) {
    if (archiveFilter === "hide" && sess.archived) continue;
    if (archiveFilter === "only" && !sess.archived) continue;
    if (!sess.msgs.length) continue;
    const memHits = searchMsgsConversation(sess.msgs, sess.olderTurns || 0, q);
    if (!memHits.length) continue;
    const existing = out[id] || [];
    const byKey = new Set(existing.map((h) => `${h.turn}:${h.kind || h.role}`));
    for (const h of memHits) {
      if (!byKey.has(`${h.turn}:${h.kind || h.role}`)) existing.push(h);
    }
    existing.sort((a, b) => a.turn - b.turn);
    out[id] = existing;
  }
  return out;
}

/**
 * Open session `id`, load older pages if needed until `turn` is in the DOM,
 * and focus/highlight that turn's message.
 */
export async function openSessionAtTurn(
  id: string,
  turn: number,
  query: string,
  role?: "user" | "assistant",
) {
  switchTo(id);
  await hydrateSession(id);
  await ensureTurnLoaded(id, turn);
  setState({
    chatSearchTarget: { sessionId: id, query, turn, role, seq: Date.now() },
  });
}
