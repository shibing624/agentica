import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router";
import { getStrings, useStrings } from "../i18n";
import { lastQueryTs, sessionSideStatus } from "../lib/format";
import { collectNeedsYou } from "../lib/needsYou";
import { collapseSessionRows, sessionMatches, sessionSourceBadge, sessionSourceTitle, type SessionContentHit } from "../lib/sessionRows";
import {
  computeTriageCounts, countArchivedSessions, formatSnoozeRemaining, matchesArchiveFilter, matchesTriageFilter,
  resolveRowLeadingMarks, resolveTriageState, shouldShowDraftIndicator, type InlineLeadingMark, type TriageState,
} from "../lib/sessionTriage";
import {
  deleteSession, loadSessions, newChatInDir, openSessionAtTurn,
  pinSession, renameSession, searchAllSessionsContent, sessionPath, switchTo, syncSessionStatus, unarchiveSession,
} from "../sessions";
import {
  IconArchive, IconChat, IconCheck, IconChevronRight, IconClock, IconClose, IconDraft, IconFolder, IconLayers, IconMore,
  IconPencil, IconFinder, IconFolderOpen, IconPin, IconPinOff, IconPlus, IconRestore, IconSnooze, IconSpinner, IconTrash,
} from "../icons";
import * as api from "../api";
import {
  getState, normDir, projectIdForDir, projectNameForDir, sessionHasComposerDraft,
  setArchiveFilter, setState, setTriageFilter, showToast, useAppState, type Session,
} from "../store";
import { archiveWorkspaceSessions, pinWorkspace, removeWorkspace, renameWorkspace } from "../workspaces";
import { isImeKey } from "../lib/ime";
import { isDraftSession } from "../lib/sessionDrafts";
import { computeFixedMenuPos, resolveSessionHoverStatus, sortWorkspaceGroups } from "../lib/workspaceUi";
import { SessionActionMenu } from "./SessionActionMenu";
import { SessionHoverCard, type HoverStatusInfo } from "./SessionHoverCard";

type EnrichedRow = { id: string; session: Session; state: TriageState; workspaceName: string };

const HOVER_OPEN_DELAY_MS = 450;
const HOVER_CLOSE_DELAY_MS = 140;

type Group = {
  id: string;
  name: string;
  dir: string;
  pinned: boolean;
  sessions: EnrichedRow[];
  snoozed: EnrichedRow[];
  settled: EnrichedRow[];
};

/** Matches listed under a session before "N more". */
const HITS_PREVIEW = 3;

export function SessionTree() {
  const s = useAppState();
  // Conversations with an active (enabled) automation delivering into them:
  // row mark + hover card. Paused / ended jobs stay hidden so the mark only
  // signals live recurring/scheduled work.
  const automatedBySession = useMemo(() => {
    const map = new Map<string, { count: number; name: string }>();
    for (const j of s.cronJobs) {
      if (!j.session_id || j.status !== "active" || !j.enabled) continue;
      if (j.target === "new") continue;
      const prev = map.get(j.session_id);
      if (prev) prev.count += 1;
      else map.set(j.session_id, { count: 1, name: (j.name || "").trim() });
    }
    return map;
  }, [s.cronJobs]);
  const S = useStrings();
  const nav = useNavigate();
  const { pathname, search } = useLocation();
  const q = s.sidebarSearch.trim();
  const triageFilter = s.triageFilter;
  const archiveFilter = s.archiveFilter;
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [foldOpen, setFoldOpen] = useState<Record<string, boolean>>({});
  const [workspaceMenu, setWorkspaceMenu] = useState<{
    id: string;
    anchor: DOMRect;
    trigger?: HTMLElement | null;
  } | null>(null);
  const [workspaceMenuPos, setWorkspaceMenuPos] = useState<{ left: number; top: number }>({ left: 8, top: 8 });
  const [renaming, setRenaming] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");
  const [editingSession, setEditingSession] = useState<string | null>(null);
  const [rowMenu, setRowMenu] = useState<{ id: string; anchor: DOMRect } | null>(null);
  const [hoverCard, setHoverCard] = useState<{ id: string; workspaceName: string; anchor: DOMRect } | null>(null);
  const hoverOpenTimerRef = useRef<number | null>(null);
  const hoverCloseTimerRef = useRef<number | null>(null);
  const hoverOpenRef = useRef(false);
  hoverOpenRef.current = hoverCard !== null;
  const [contentHits, setContentHits] = useState<Record<string, SessionContentHit[]>>({});
  const [searchingContent, setSearchingContent] = useState(false);
  // Sessions whose hit list is shown in full instead of the first few.
  const [allHits, setAllHits] = useState<Record<string, boolean>>({});
  // Read at request time: opening a hit switches the chat, and re-running the
  // search for that would blank the list the user is clicking through.
  const focusSessRef = useRef(s.curSess);
  focusSessRef.current = s.curSess;

  // Lightweight 30s tick so expired snoozes automatically surface back to Active.
  useEffect(() => {
    const timer = window.setInterval(() => setNowMs(Date.now()), 30_000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    setAllHits({});
    if (!q) {
      setContentHits({});
      setSearchingContent(false);
      if (getState().chatSearchTarget) setState({ chatSearchTarget: null });
      return;
    }
    setSearchingContent(true);
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      void searchAllSessionsContent(q, ctrl.signal, focusSessRef.current, archiveFilter).then((res) => {
        if (ctrl.signal.aborted) return;
        setContentHits(res);
        setSearchingContent(false);
      });
    }, 180);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [q, archiveFilter]);

  const { labels, pinnedPids } = useMemo(() => {
    const labelMap: Record<string, string> = {};
    const pinnedSet = new Set<string>();
    for (const w of s.workspaces) {
      const pid = projectIdForDir(w.dir);
      if (w.name) labelMap[pid] = w.name;
      if (w.pinned) pinnedSet.add(pid);
    }
    return { labels: labelMap, pinnedPids: pinnedSet };
  }, [s.workspaces]);

  // Always measure against live wall-clock time on render (while `nowMs` ticks
  // every 30s to refresh countdowns and wake expired snoozes) so a newly
  // snoozed 1h session is never diffed against a stale tick and bumped to 2h.
  const liveNowMs = Math.max(nowMs, Date.now());

  const triageCounts = useMemo(
    () => computeTriageCounts(s.sessions, s.streams, liveNowMs),
    [s.rev, nowMs],
  );
  const archivedCount = useMemo(
    () => countArchivedSessions(s.sessions),
    [s.rev],
  );

  const groups = useMemo(() => {
    const by: Record<string, Group> = {};
    const ensureGroup = (pid: string, name: string, dir: string) => {
      if (!by[pid]) {
        by[pid] = { id: pid, name, dir: normDir(dir), pinned: pinnedPids.has(pid), sessions: [], snoozed: [], settled: [] };
      }
      return by[pid];
    };
    for (const [id, sess] of Object.entries(s.sessions)) {
      if (!matchesArchiveFilter(sess.archived, archiveFilter)) continue;
      if (sess.archived && triageFilter !== "active" && !q) continue;
      const pid = sess.projectId || projectIdForDir(sess.dir);
      const projectDir = sess.projectDir || sess.dir;
      const name = labels[pid] || projectNameForDir(projectDir);
      if (!sessionMatches({ id, session: sess }, name, q, contentHits[id])) continue;
      const running = !!(sess.running || s.streams[id] || s.goalRuns[id] || s.commandRuns[id]);
      const enrichedSess: Session = { ...sess, running };
      const state = resolveTriageState(enrichedSess, s.streams[id], liveNowMs);
      const row: EnrichedRow = { id, session: enrichedSess, state, workspaceName: name };

      if (q || sess.archived) {
        ensureGroup(pid, name, projectDir).sessions.push(row);
        continue;
      }
      if (triageFilter === "active") {
        const g = ensureGroup(pid, name, projectDir);
        if (state === "snoozed") g.snoozed.push(row);
        else if (state === "settled") g.settled.push(row);
        else g.sessions.push(row);
      } else if (matchesTriageFilter(state, triageFilter)) {
        ensureGroup(pid, name, projectDir).sessions.push(row);
      }
    }
    // A workspace the user added is listed even before its first chat (in Active view).
    if (triageFilter === "active" && archiveFilter !== "only") {
      for (const w of s.workspaces) {
        const pid = projectIdForDir(w.dir);
        if (by[pid]) continue;
        const name = w.name || projectNameForDir(w.dir);
        if (q && !name.toLocaleLowerCase().includes(q.toLocaleLowerCase())) continue;
        by[pid] = { id: pid, name, dir: normDir(w.dir), pinned: !!w.pinned, sessions: [], snoozed: [], settled: [] };
      }
    }
    const sortRows = (list: EnrichedRow[]) => {
      list.sort((a, b) => (Number(!!(b.session.pinned && !b.session.archived)) - Number(!!(a.session.pinned && !a.session.archived)))
        || (lastQueryTs(b.session) - lastQueryTs(a.session)));
    };
    const grouped = Object.values(by);
    for (const g of grouped) {
      sortRows(g.sessions);
      sortRows(g.snoozed);
      sortRows(g.settled);
    }
    const first = (g: Group) => {
      const all = [...g.sessions, ...g.snoozed, ...g.settled];
      return all.length ? Math.min(...all.map((x) => x.session.ts)) : Date.now();
    };
    return sortWorkspaceGroups(grouped, first);
  }, [s.rev, s.sidebarSearch, contentHits, triageFilter, archiveFilter, nowMs, labels, pinnedPids]);

  const needsYou = useMemo(
    () => collectNeedsYou(s.sessions, s.streams),
    [s.rev],
  );

  const menuRef = useRef<HTMLDivElement | null>(null);
  const activeWorkspaceMenuGroup = workspaceMenu
    ? groups.find((item) => item.id === workspaceMenu.id) ?? null
    : null;

  useLayoutEffect(() => {
    if (!workspaceMenu || !activeWorkspaceMenuGroup) return;
    const el = menuRef.current;
    if (!el) return;
    const { left, top } = computeFixedMenuPos(
      workspaceMenu.anchor,
      el.offsetWidth,
      el.offsetHeight,
      window.innerWidth,
      window.innerHeight,
    );
    setWorkspaceMenuPos({ left, top });
    el.querySelector<HTMLButtonElement>(".p-menu-item:not(:disabled)")?.focus({ preventScroll: true });
  }, [workspaceMenu, activeWorkspaceMenuGroup?.id]);

  useEffect(() => {
    if (!workspaceMenu) return;
    const close = () => setWorkspaceMenu(null);
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (menuRef.current?.contains(target)) return;
      if (workspaceMenu.trigger?.contains(target)) return;
      close();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        close();
        return;
      }
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      e.preventDefault();
      const items = [...(menuRef.current?.querySelectorAll<HTMLButtonElement>(".p-menu-item:not(:disabled)") || [])];
      if (!items.length) return;
      const at = items.indexOf(document.activeElement as HTMLButtonElement);
      const next = (at + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      items[next]?.focus();
    };
    const onScroll = (e: Event) => {
      if (!menuRef.current?.contains(e.target as Node)) close();
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("resize", close);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", onScroll, true);
      window.removeEventListener("resize", close);
    };
  }, [workspaceMenu]);

  const commitRename = (g: Group) => {
    const text = renameText;
    setRenaming(null);
    void renameWorkspace(g.dir, text);
  };

  const remoteBusyKey = Object.entries(s.sessions)
    .filter(([id, sess]) => sess.running && !s.streams[id] && !s.goalRuns[id] && !s.commandRuns[id])
    .map(([id]) => id)
    .sort()
    .join(",");
  useEffect(() => {
    if (!remoteBusyKey) return;
    const timer = window.setInterval(() => { void syncSessionStatus(); }, 2500);
    return () => window.clearInterval(timer);
  }, [remoteBusyKey]);

  const pick = (id: string) => {
    const firstHit = q ? contentHits[id]?.[0] : undefined;
    if (firstHit) {
      void openSessionAtTurn(id, firstHit.turn, q, firstHit.role);
    } else {
      switchTo(id);
      // Back to the page this session was left on (chat or its trace).
      const path = sessionPath(id);
      if (pathname + search !== path) nav(path);
      return;
    }
    if (pathname !== "/chat") nav("/chat");
  };

  const pickHit = (id: string, hit: SessionContentHit) => {
    void openSessionAtTurn(id, hit.turn, q, hit.role);
    if (pathname !== "/chat") nav("/chat");
  };

  const addIn = (dir: string) => {
    newChatInDir(dir);
    if (pathname !== "/chat") nav("/chat");
  };

  const clearHoverTimers = () => {
    if (hoverOpenTimerRef.current !== null) {
      window.clearTimeout(hoverOpenTimerRef.current);
      hoverOpenTimerRef.current = null;
    }
    if (hoverCloseTimerRef.current !== null) {
      window.clearTimeout(hoverCloseTimerRef.current);
      hoverCloseTimerRef.current = null;
    }
  };

  const hideHoverCard = () => {
    clearHoverTimers();
    setHoverCard(null);
  };

  const scheduleHoverOpen = (id: string, workspaceName: string, el: HTMLElement) => {
    if (rowMenu || workspaceMenu || editingSession || renaming) return;
    clearHoverTimers();
    const show = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width === 0 && rect.height === 0) return;
      setHoverCard({ id, workspaceName, anchor: rect });
    };
    if (hoverOpenRef.current) {
      show();
      return;
    }
    hoverOpenTimerRef.current = window.setTimeout(() => {
      hoverOpenTimerRef.current = null;
      show();
    }, HOVER_OPEN_DELAY_MS);
  };

  const scheduleHoverClose = () => {
    if (hoverOpenTimerRef.current !== null) {
      window.clearTimeout(hoverOpenTimerRef.current);
      hoverOpenTimerRef.current = null;
    }
    if (hoverCloseTimerRef.current !== null) {
      window.clearTimeout(hoverCloseTimerRef.current);
    }
    hoverCloseTimerRef.current = window.setTimeout(() => {
      hoverCloseTimerRef.current = null;
      setHoverCard(null);
    }, HOVER_CLOSE_DELAY_MS);
  };

  useEffect(() => {
    if (rowMenu || workspaceMenu || editingSession || renaming) {
      hideHoverCard();
    }
  }, [rowMenu, workspaceMenu, editingSession, renaming]);

  useEffect(() => () => clearHoverTimers(), []);

  const archiveFilterMeta = archiveFilter === "only"
    ? { label: S.chat.archiveOnly, count: archivedCount, icon: <IconArchive />, cls: "", clear: () => setArchiveFilter("hide") }
    : archiveFilter === "all"
      ? { label: S.chat.archiveAll, count: null, icon: <IconChat />, cls: "", clear: () => setArchiveFilter("hide") }
      : null;

  const activeFilterMeta = q
    ? archiveFilterMeta
    : triageFilter === "needs_you"
      ? { label: S.chat.triageNeedsYou, count: triageCounts.needs_you, icon: <span className="needs-you-dot" aria-hidden="true" />, cls: " alert", clear: () => setTriageFilter("active") }
      : triageFilter === "working"
        ? { label: S.chat.triageWorking, count: triageCounts.working, icon: <IconSpinner />, cls: "", clear: () => setTriageFilter("active") }
        : triageFilter === "snoozed"
          ? { label: S.chat.triageSnoozed, count: triageCounts.snoozed, icon: <IconSnooze />, cls: "", clear: () => setTriageFilter("active") }
          : triageFilter === "settled"
            ? { label: S.chat.triageSettled, count: triageCounts.settled, icon: <IconCheck />, cls: "", clear: () => setTriageFilter("active") }
            : archiveFilterMeta;

  const renderSessionRow = ({ id, session, state, workspaceName }: EnrichedRow) => {
    const isArchived = !!session.archived;
    const side = sessionSideStatus({
      id, curSess: s.curSess, unread: !isArchived && session.unread, running: session.running,
      busy: !!session.cliBusy || (session.subagentsRunning || 0) > 0 || (session.activeSupervision || 0) > 0,
    });
    const sourceBadge = sessionSourceBadge(session.source, S.chat.sourceLabels);
    const hits = q ? contentHits[id] : undefined;
    // The session being read lists every match so the next one is a
    // click away; the others show a few and expand on request.
    const showAll = !!allHits[id] || id === s.curSess;
    const shown = hits ? (showAll ? hits : hits.slice(0, HITS_PREVIEW)) : [];
    const isSettled = !isArchived && state === "settled";
    const isSnoozed = !isArchived && state === "snoozed";
    const hasDraft = shouldShowDraftIndicator(id, s.curSess, sessionHasComposerDraft(id));
    const leading = resolveRowLeadingMarks({
      side,
      pinned: false,
    });
    // Pin mark sits at the first slot of the session title (inline before the
    // title text), never in the far-left gutter aligned with the project caret.
    const inlineMarks: InlineLeadingMark[] = [
      ...(session.pinned && !isArchived ? (["pinned"] as const) : []),
      ...leading.inlineMarks,
    ];
    return (
      <div key={id} className="s-item-block">
        <div
          className={"s-item"
            + (id === s.curSess ? " active" : "")
            + (hasDraft ? " has-draft" : "")
            + (session.pinned && !isArchived ? " pinned" : "")
            + (isArchived ? " archived" : "")
            + (isSettled ? " settled" : "")
            + (isSnoozed ? " snoozed" : "")
            + (rowMenu?.id === id ? " menu-open" : "")
            + (editingSession === id ? " editing" : "")}
          role="button" tabIndex={0}
          onClick={() => { hideHoverCard(); pick(id); }}
          onMouseDown={() => hideHoverCard()}
          onPointerEnter={(e) => {
            if (editingSession === id) return;
            scheduleHoverOpen(id, workspaceName, e.currentTarget);
          }}
          onPointerLeave={() => scheduleHoverClose()}
          onContextMenu={(e) => {
            e.preventDefault();
            e.stopPropagation();
            hideHoverCard();
            setWorkspaceMenu(null);
            setRowMenu({ id, anchor: new DOMRect(e.clientX, e.clientY, 0, 0) });
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              hideHoverCard();
              pick(id);
            }
          }}
        >
          {/* Left gutter: reserved for live status (busy / unread) so titles
              stay cleanly aligned. Automation is a trailing mark, like CLI. */}
          {editingSession !== id && leading.gutter && (
            <span
              className={"s-lead " + leading.gutter}
              title={
                leading.gutter === "busy" ? S.chat.sessionBusy
                  : leading.gutter === "unread" ? S.chat.sessionUnread
                    : S.chat.pinnedTip
              }
            >
              {leading.gutter === "busy" && <IconSpinner />}
              {leading.gutter === "pinned" && <IconPin filled />}
            </span>
          )}
          {editingSession !== id && (isArchived || inlineMarks.length > 0) && (
            <span className="s-prefix">
              {isArchived && (
                <span className="s-prefix-mark archived" title={S.chat.archivedTip}>
                  <IconArchive />
                </span>
              )}
              {inlineMarks.map((mark) => (
                <span
                  key={mark}
                  className={"s-prefix-mark " + mark}
                  title={S.chat.pinnedTip}
                >
                  <IconPin filled />
                </span>
              ))}
            </span>
          )}
          <div className="s-main">
            {editingSession === id ? (
              <RenameInput className="s-rename-input" initial={session.title}
                           onDone={(name) => {
                             setEditingSession(null);
                             if (name !== null) void renameSession(id, name);
                           }} />
            ) : (
              <>
                {hasDraft && (
                  <span className="s-draft-mark" title={S.chat.unsentDraft} aria-label={S.chat.unsentDraft}>
                    <IconDraft />
                  </span>
                )}
                <span className="ti" onDoubleClick={(e) => { e.stopPropagation(); setEditingSession(id); }}>
                  {session.title}
                </span>
              </>
            )}
          </div>
          {editingSession !== id && isSnoozed && session.snoozedUntil && (
            <span
              className="s-snooze-badge"
              title={new Date(session.snoozedUntil).toLocaleString(undefined, {
                month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit",
              })}
            >
              <IconSnooze />
              <span>{formatSnoozeRemaining(session.snoozedUntil, liveNowMs, s.lang)}</span>
            </span>
          )}
          {editingSession !== id && !session.running && (
            (session.backgroundJobs || 0) + (session.subagentsRunning || 0) + (session.activeSupervision || 0)
          ) > 0 && (
            <span
              className="s-bg-badge"
              title={S.chat.bgWorkSummary(
                session.backgroundJobs || 0,
                session.subagentsRunning || 0,
                session.activeSupervision || 0,
              )}
            >
              <IconLayers />
              <span>{(session.backgroundJobs || 0) + (session.subagentsRunning || 0) + (session.activeSupervision || 0)}</span>
            </span>
          )}
          {editingSession !== id && automatedBySession.has(id) && (
            <span className="s-auto-mark" title={S.automation.sessionMark} aria-label={S.automation.sessionMark}>
              <IconClock />
            </span>
          )}
          {editingSession !== id && sourceBadge && (
            <span className={"s-source" + (sourceBadge.isIm ? " im" : "")}
                  title={sessionSourceTitle(session.source, session.origin, S.chat.sourceLabels, S.chat)}>
              {sourceBadge.label}
            </span>
          )}
          {editingSession !== id && (
            <div className="s-actions">
              {isArchived ? (
                <>
                  <button type="button" className="db"
                          title={S.common.restore} aria-label={S.common.restore}
                          onClick={(e) => { e.stopPropagation(); hideHoverCard(); unarchiveSession(id); }}>
                    <IconRestore />
                  </button>
                  <button type="button" className="db danger"
                          title={S.common.delete} aria-label={S.common.delete}
                          onClick={(e) => { e.stopPropagation(); hideHoverCard(); deleteSession(id); }}>
                    <IconTrash />
                  </button>
                </>
              ) : (
                <button type="button" className={"db" + (session.pinned ? " on" : "")}
                        title={session.pinned ? S.chat.unpinSession : S.chat.pinSession}
                        aria-label={session.pinned ? S.chat.unpinSession : S.chat.pinSession} aria-pressed={!!session.pinned}
                        onClick={(e) => { e.stopPropagation(); hideHoverCard(); pinSession(id, !session.pinned); }}>
                  {session.pinned ? <IconPinOff /> : <IconPin />}
                </button>
              )}
              <button type="button" className="db" title={S.chat.sessionMore} aria-label={S.chat.sessionMore}
                      aria-haspopup="menu" aria-expanded={rowMenu?.id === id}
                      onClick={(e) => {
                        e.stopPropagation();
                        hideHoverCard();
                        const anchor = e.currentTarget.getBoundingClientRect();
                        setRowMenu(rowMenu?.id === id ? null : { id, anchor });
                      }}>
                <IconMore />
              </button>
            </div>
          )}
        </div>
        {hits && hits.length > 0 && (
          <div className="s-hits">
            {shown.map((hit, idx) => (
              <button
                key={`${hit.turn}:${hit.role}:${idx}`}
                type="button"
                className={"s-hit" + (s.chatSearchTarget?.sessionId === id && s.chatSearchTarget?.turn === hit.turn && s.chatSearchTarget?.role === hit.role ? " active" : "")}
                onClick={(e) => { e.stopPropagation(); pickHit(id, hit); }}
                title={hit.snippet}
              >
                <span className={"s-hit-tag " + (hit.kind || hit.role)}>
                  {hit.kind === "title"
                    ? S.chat.searchHitTitle
                    : hit.kind === "thinking"
                      ? S.chat.searchTurnThink(hit.turn)
                      : hit.kind === "tool"
                        ? S.chat.searchTurnTool(hit.turn)
                        : hit.role === "user"
                          ? S.chat.searchTurnQ(hit.turn)
                          : S.chat.searchTurnA(hit.turn)}
                </span>
                <span className="s-hit-text">{highlightSnippet(hit.snippet, q)}</span>
              </button>
            ))}
            {!showAll && hits.length > HITS_PREVIEW && (
              <button
                type="button"
                className="s-hit-more"
                onClick={(e) => { e.stopPropagation(); setAllHits((v) => ({ ...v, [id]: true })); }}
              >
                {S.chat.searchMoreHits(hits.length - HITS_PREVIEW)}
              </button>
            )}
          </div>
        )}
      </div>
    );
  };

  const hoverSession = hoverCard ? s.sessions[hoverCard.id] : null;
  const hoverStatus: HoverStatusInfo | null = (() => {
    if (!hoverCard || !hoverSession) return null;
    const live = s.streams[hoverCard.id];
    const running = !!(hoverSession.running || live || s.goalRuns[hoverCard.id] || s.commandRuns[hoverCard.id]);
    const triageState = resolveTriageState({ ...hoverSession, running }, live, liveNowMs);
    const hasApproval = !!(live?.pendingApprovals?.length || hoverSession.pendingApproval);
    const hasQuestion = !!(live?.pendingQuestions?.length || hoverSession.pendingQuestion);
    const bgTerms = hoverSession.backgroundJobs || 0;
    const bgSubs = hoverSession.subagentsRunning || 0;
    const bgSv = hoverSession.activeSupervision || 0;
    return resolveSessionHoverStatus({
      triageState,
      running,
      hasApproval,
      hasQuestion,
      backgroundJobs: bgTerms + bgSubs + bgSv,
      unread: !!(hoverSession.unread && hoverCard.id !== s.curSess),
      archived: !!hoverSession.archived,
      labels: {
        waitingApproval: S.chat.statusWaitingApproval,
        waitingAnswer: S.chat.statusWaitingAnswer,
        running: S.chat.statusRunning,
        bgCount: () => S.chat.bgWorkSummary(bgTerms, bgSubs, bgSv),
        unread: S.chat.statusUnread,
        snoozed: S.chat.triageSnoozed,
        settled: S.chat.triageSettled,
        idle: S.chat.statusIdle,
      },
    });
  })();
  const hoverSourceLabel = hoverSession
    ? (() => {
      const badge = sessionSourceBadge(hoverSession.source, S.chat.sourceLabels);
      return badge ? sessionSourceTitle(hoverSession.source, hoverSession.origin, S.chat.sourceLabels, S.chat) : null;
    })()
    : null;
  const hoverAutomationLabel = hoverCard
    ? (() => {
      const info = automatedBySession.get(hoverCard.id);
      if (!info) return null;
      return info.count === 1 && info.name ? S.automation.scheduledRunOf(info.name) : S.automation.scheduledRun;
    })()
    : null;

  return (
    <div className="s-list" onScroll={hideHoverCard}>
      {s.sessionsError && (
        <div className="session-error" role="alert">
          <span>{S.chat.loadSessionsFailed}</span>
          <button type="button" onClick={() => void loadSessions()}>{S.common.refresh}</button>
        </div>
      )}
      {activeFilterMeta && (
        <div className={"triage-active-bar" + activeFilterMeta.cls} role="status">
          <span className="triage-active-icon">{activeFilterMeta.icon}</span>
          <span className="triage-active-label">{activeFilterMeta.label}</span>
          {activeFilterMeta.count != null && <span className="triage-active-count">{activeFilterMeta.count}</span>}
          <button
            type="button"
            className="triage-active-clear"
            title={S.chat.triageClear}
            aria-label={S.chat.triageClear}
            onClick={activeFilterMeta.clear}
          >
            <IconClose />
          </button>
        </div>
      )}
      {!q && triageFilter === "active" && archiveFilter !== "only" && needsYou.length > 0 && (
        <section className="needs-you" aria-label={S.chat.needsYouTitle}>
          <div className="needs-you-head">
            <span className="needs-you-dot" aria-hidden="true" />
            <span className="needs-you-title">{S.chat.needsYouTitle}</span>
            <span className="needs-you-count">{needsYou.length}</span>
          </div>
          {needsYou.map((item) => {
            const label = item.kind === "approval"
              ? S.chat.needsApproval(item.detail)
              : S.chat.needsQuestion(item.detail);
            return (
              <button
                key={item.id}
                type="button"
                className={"needs-you-item" + (item.id === s.curSess ? " active" : "")}
                title={`${item.title} — ${label}`}
                onClick={() => pick(item.id)}
              >
                <span className="needs-you-sess">{item.title}</span>
                <span className={"needs-you-kind " + item.kind}>{label}</span>
              </button>
            );
          })}
        </section>
      )}
      {!groups.length && (
        <div className="s-empty">
          {s.sessionsLoading || searchingContent
            ? S.common.loading
            : q
              ? S.chat.noMatch
              : archiveFilter === "only"
                ? S.settings.noArchived
                : triageFilter !== "active"
                  ? S.chat.triageEmpty
                  : S.chat.noSessions}
        </div>
      )}
      {groups.map((g) => {
        const shut = !!collapsed[g.id];
        const allInGroup = [...g.sessions, ...g.snoozed, ...g.settled];
        const active = allInGroup.some(({ id }) => id === s.curSess);
        const busyWhileShut = shut && allInGroup.some(({ session }) => session.running);
        const isExpanded = !!expanded[g.id];
        const rows = collapseSessionRows(
          g.sessions,
          s.curSess,
          isExpanded || !!q || triageFilter !== "active" || archiveFilter === "only",
        );
        const snoozeFoldKey = `${g.id}:snoozed`;
        const settledFoldKey = `${g.id}:settled`;
        const showSnoozedFold = !shut && !q && triageFilter === "active" && g.snoozed.length > 0;
        const showSettledFold = !shut && !q && triageFilter === "active" && g.settled.length > 0;
        const snoozedOpen = !!foldOpen[snoozeFoldKey];
        const settledOpen = !!foldOpen[settledFoldKey];
        return (
          <section className="p-group" key={g.id}>
            <div
              className={"p-head" + (active ? " workspace-active" : "") + (workspaceMenu?.id === g.id ? " menu-open" : "")}
              onContextMenu={(e) => {
                if (renaming === g.id) return;
                e.preventDefault();
                e.stopPropagation();
                setRowMenu(null);
                setWorkspaceMenu({ id: g.id, anchor: new DOMRect(e.clientX, e.clientY, 0, 0) });
              }}
            >
              <button type="button" className={"p-caret" + (shut ? "" : " open")} title={g.name}
                      aria-label={shut ? S.chat.expandProject : S.chat.collapseProject}
                      onClick={() => setCollapsed((c) => ({ ...c, [g.id]: !c[g.id] }))}>
                <IconChevronRight />
              </button>
              {renaming === g.id ? (
                <input className="p-rename-input" autoFocus value={renameText}
                       placeholder={S.workspace.renamePrompt}
                       onChange={(e) => setRenameText(e.target.value)}
                       onBlur={() => commitRename(g)}
                       onKeyDown={(e) => {
                         if (isImeKey(e.nativeEvent)) return;
                         if (e.key === "Enter") { e.preventDefault(); commitRename(g); }
                         if (e.key === "Escape") { e.preventDefault(); setRenaming(null); }
                       }} />
              ) : (
                <button type="button" className="p-main" title={g.dir}
                        onClick={() => setCollapsed((c) => ({ ...c, [g.id]: !c[g.id] }))}
                        onDoubleClick={() => { setRenameText(g.name); setRenaming(g.id); }}>
                  <div className="p-title">
                    <span className="p-icon">{active ? <IconFolderOpen /> : <IconFolder />}</span>
                    <span className="p-title-text">{g.name}</span>
                    {g.pinned && (
                      <span className="p-pin" title={S.workspace.pinnedTip}><IconPin filled /></span>
                    )}
                    {/* Folded project: a running session inside is invisible, so the
                        header carries dsh's busy spinner in its place. */}
                    {busyWhileShut && (
                      <span className="p-busy" title={S.chat.sessionBusy}><IconSpinner /></span>
                    )}
                  </div>
                </button>
              )}
              {renaming !== g.id && (
                <div className="p-tools">
                  <button
                    type="button"
                    className="p-more"
                    title={S.workspace.more}
                    aria-haspopup="menu"
                    aria-expanded={workspaceMenu?.id === g.id}
                    onClick={(e) => {
                      e.stopPropagation();
                      setRowMenu(null);
                      if (workspaceMenu?.id === g.id) {
                        setWorkspaceMenu(null);
                        return;
                      }
                      setWorkspaceMenu({
                        id: g.id,
                        anchor: e.currentTarget.getBoundingClientRect(),
                        trigger: e.currentTarget,
                      });
                    }}
                  >
                    <IconMore />
                  </button>
                  <button type="button" className="p-add" title={S.chat.newInProject}
                          onClick={(e) => { e.stopPropagation(); addIn(g.dir); }}>
                    <IconPlus />
                  </button>
                </div>
              )}
            </div>
            {!shut && !allInGroup.length && <div className="s-hint">{S.workspace.emptyHint}</div>}
            {!shut && rows.visible.map(renderSessionRow)}
            {!shut && !q && triageFilter === "active" && archiveFilter !== "only" && (rows.hiddenCount > 0 || isExpanded) && (
              <button type="button" className="s-more"
                      onClick={() => setExpanded((value) => ({ ...value, [g.id]: !value[g.id] }))}>
                {isExpanded ? S.chat.showLessSessions : S.chat.showMore(rows.hiddenCount)}
              </button>
            )}
            {showSnoozedFold && (
              <div className="s-fold-group">
                <button
                  type="button"
                  className={"s-fold-toggle" + (snoozedOpen ? " open" : "")}
                  aria-expanded={snoozedOpen}
                  onClick={() => setFoldOpen((f) => ({ ...f, [snoozeFoldKey]: !snoozedOpen }))}
                >
                  <IconChevronRight />
                  <IconSnooze />
                  <span>{S.chat.foldedSnoozed(g.snoozed.length)}</span>
                </button>
                {snoozedOpen && g.snoozed.map(renderSessionRow)}
              </div>
            )}
            {showSettledFold && (
              <div className="s-fold-group">
                <button
                  type="button"
                  className={"s-fold-toggle" + (settledOpen ? " open" : "")}
                  aria-expanded={settledOpen}
                  onClick={() => setFoldOpen((f) => ({ ...f, [settledFoldKey]: !settledOpen }))}
                >
                  <IconChevronRight />
                  <IconCheck />
                  <span>{S.chat.foldedSettled(g.settled.length)}</span>
                </button>
                {settledOpen && g.settled.map(renderSessionRow)}
              </div>
            )}
          </section>
        );
      })}
      {activeWorkspaceMenuGroup && (() => {
        const g = activeWorkspaceMenuGroup;
        const groupKey = normDir(g.dir);
        const hasUnarchived = Object.values(s.sessions).some(
          (sess) => !sess.archived && normDir(sess.projectDir || sess.dir) === groupKey,
        );
        return (
          <div
            ref={menuRef}
            className="p-menu s-menu"
            role="menu"
            style={{ left: workspaceMenuPos.left, top: workspaceMenuPos.top }}
          >
            <button
              type="button"
              role="menuitem"
              className="p-menu-item"
              onClick={() => {
                setWorkspaceMenu(null);
                void pinWorkspace(g.dir, !g.pinned);
              }}
            >
              {g.pinned ? <IconPinOff /> : <IconPin />}
              <span>{g.pinned ? S.workspace.unpin : S.workspace.pin}</span>
            </button>
            {s.serverPlatform === "darwin" && (
              <button
                type="button"
                role="menuitem"
                className="p-menu-item"
                onClick={() => {
                  setWorkspaceMenu(null);
                  void api.revealPathApi(g.dir).then(({ ok, data }) => {
                    if (!ok) showToast((data as any)?.detail || S.workspace.revealFailed, 2500);
                  });
                }}
              >
                <IconFinder /><span>{S.workspace.revealInFinder}</span>
              </button>
            )}
            <button
              type="button"
              role="menuitem"
              className="p-menu-item"
              onClick={() => {
                setWorkspaceMenu(null);
                setRenameText(g.name);
                setRenaming(g.id);
              }}
            >
              <IconPencil /><span>{S.workspace.rename}</span>
            </button>
            <button
              type="button"
              role="menuitem"
              className="p-menu-item"
              disabled={!hasUnarchived}
              onClick={() => {
                setWorkspaceMenu(null);
                void archiveWorkspaceSessions(g.dir);
              }}
            >
              <IconArchive /><span>{S.workspace.archiveAll}</span>
            </button>
            <div className="p-menu-sep" role="separator" />
            <button
              type="button"
              role="menuitem"
              className="p-menu-item danger"
              onClick={() => {
                setWorkspaceMenu(null);
                removeWorkspace(g.dir, g.name);
              }}
            >
              <IconTrash /><span>{S.workspace.remove}</span>
            </button>
          </div>
        );
      })()}
      {rowMenu && s.sessions[rowMenu.id] && (
        <SessionActionMenu
          id={rowMenu.id}
          anchor={rowMenu.anchor}
          pinned={!!s.sessions[rowMenu.id].pinned}
          isDraft={isDraftSession(s.sessions[rowMenu.id])}
          gitBranch={s.sessions[rowMenu.id].gitBranch}
          dir={s.sessions[rowMenu.id].projectDir || s.sessions[rowMenu.id].dir}
          onClose={() => setRowMenu(null)}
          onRename={() => setEditingSession(rowMenu.id)}
          onAfterNavigate={() => { if (pathname !== "/chat") nav("/chat"); }}
        />
      )}
      {hoverCard && hoverSession && (
        <SessionHoverCard
          session={hoverSession}
          workspaceName={hoverCard.workspaceName}
          anchor={hoverCard.anchor}
          status={hoverStatus}
          sourceLabel={hoverSourceLabel}
          automationLabel={hoverAutomationLabel}
          lang={s.lang}
          nowMs={liveNowMs}
        />
      )}
    </div>
  );
}

/** Inline title editor. Enter or blur saves, Esc cancels (`onDone(null)`).
 *  Clicks and keys stay inside so the row underneath does not open or toggle. */
export function RenameInput({ initial, className, onDone }: {
  initial: string;
  className: string;
  onDone: (name: string | null) => void;
}) {
  const S = getStrings();
  const [text, setText] = useState(initial);
  const done = useRef(false);
  const finish = (name: string | null) => {
    if (done.current) return;
    done.current = true;
    onDone(name === null || !name.trim() ? null : name.trim());
  };
  return (
    <input className={className} autoFocus value={text} placeholder={S.chat.renamePrompt}
           aria-label={S.chat.rename}
           onFocus={(e) => e.currentTarget.select()}
           onChange={(e) => setText(e.target.value)}
           onClick={(e) => e.stopPropagation()}
           onDoubleClick={(e) => e.stopPropagation()}
           onBlur={() => finish(text)}
           onKeyDown={(e) => {
             e.stopPropagation();
             if (isImeKey(e.nativeEvent)) return;
             if (e.key === "Enter") { e.preventDefault(); finish(text); }
             if (e.key === "Escape") { e.preventDefault(); finish(null); }
           }} />
  );
}

function highlightSnippet(snippet: string, query: string) {
  const needle = query.trim();
  if (!needle) return snippet;
  const lower = snippet.toLocaleLowerCase();
  const qLower = needle.toLocaleLowerCase();
  const at = lower.indexOf(qLower);
  if (at < 0) return snippet;
  return (
    <>
      {snippet.slice(0, at)}
      <mark>{snippet.slice(at, at + needle.length)}</mark>
      {snippet.slice(at + needle.length)}
    </>
  );
}
