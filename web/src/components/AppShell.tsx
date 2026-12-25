import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { Outlet, useLocation, useNavigate } from "react-router";
import * as api from "../api";
import {
  loadAuthStatus, loadCronJobs, loadPlugins, loadPrefs, loadProfiles,
  loadStatus, loadUpdateCheck, triggerUpdateOrCheck,
} from "../data";
import { useStrings } from "../i18n";
import { fmtN, fmtTime } from "../lib/format";
import {
  collapseSidebarAuto, initialSidebarAutoState, onNarrowChange, SIDEBAR_AUTO_COLLAPSE_PX,
  sidebarCollapsed as resolveSidebarCollapsed, toggleSidebarAuto,
} from "../lib/sidebarAutoCollapse";
import { computeTriageCounts, countArchivedSessions, type ArchiveFilter, type TriageFilter } from "../lib/sessionTriage";
import { primeSettings } from "../lib/settingsModal";
const SettingsModal = lazy(() => import("../panels/SettingsModal").then((m) => ({ default: m.SettingsModal })));
import {
  awaitSessionHydration, clearPrefetchedSessionTranscript, loadSessions, newChat,
  pollSessionsPulse, prefetchSessionTranscript, sessionPath, switchTo, syncFromServer,
} from "../sessions";
import {
  Logo, IconNewChat, IconSearch, IconClose, IconClock, IconPlug, IconFilter, IconSnooze, IconCheck, IconTick,
  IconSidebar, IconArchive, IconArchiveOff, IconGear, IconProfiles, IconLogout,
  IconChat, IconDatabase, IconFolderPlus, IconDownload, IconSpinner, DefaultAvatar,
} from "../icons";
import {
  clampSidebarWidth, getState, readLastSessionId, resolveSidebarDrag, sessionViews,
  setArchiveFilter, setState, setTriageFilter, useAppState, type Session,
} from "../store";
import { pickWorkspace } from "../workspaces";
import { AddWorkspaceDialog } from "./AddWorkspaceDialog";
import { ChangePasswordDialog } from "./ChangePasswordDialog";
import { DirModal } from "./DirModal";
import { SessionTree } from "./SessionTree";

/**
 * The frame every page inside the app shares: left navigation, the account
 * popover, and the modals any of that navigation can open.
 *
 * Trace is a session accessory, not a top-level tab: the only way in is the
 * "view trace" chip next to the conversation title, so this nav has no traces
 * item. The session tree still sits here on `/traces` so leaving a trace for
 * that conversation is one click.
 *
 * Chat / traces / automations share one shell via `<AppLayout>` so navigating to a
 * trace does not remount this tree and refetch `/api/sessions` (that refetch
 * used to replace the sidebar and drop a conversation the list had not yet
 * included).
 *
 * `list` is the column under the nav — chat, traces, and automations all put the
 * same session tree there.
 */
export function AppLayout() {
  const { pathname } = useLocation();
  const active = pathname.startsWith("/traces")
    ? "traces"
    : pathname.startsWith("/automations") ? "automations" : "chat";
  return (
    <AppShell
      active={active}
      list={<SessionTree />}
    >
      <Outlet />
    </AppShell>
  );
}

export function AppShell({
  active, list, children,
}: {
  active: "chat" | "traces" | "automations";
  list?: React.ReactNode;
  children: React.ReactNode;
}) {
  const s = useAppState();
  const S = useStrings();
  const nav = useNavigate();
  const activeAutomations = s.cronJobs.filter((j) => j.status === "active").length;
  const newChatShortcut = s.serverPlatform === "darwin"
    || (typeof navigator !== "undefined" && /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent))
    ? "⌘N"
    : "Ctrl+N";

  // Every page needs the same server state, and any of them can be the first
  // one loaded (a deep link to /traces is a cold start too).
  useEffect(() => {
    void (async () => {
      const params = new URLSearchParams(
        window.location.pathname.startsWith("/automations") ? "" : window.location.search,
      );
      const targetSess = params.get("session");
      const isNew = params.get("new") === "1";
      const candidateLast = !isNew && !targetSess ? readLastSessionId() : null;
      if (candidateLast) prefetchSessionTranscript(candidateLast);
      let restoredSessId: string | null = null;
      try {
        await Promise.all([
          loadStatus(),
          loadAuthStatus(),
          loadPrefs(),
          loadSessions({ restoreLast: false }),
        ]);
        if (isNew) {
          clearPrefetchedSessionTranscript();
          newChat();
          nav("/chat", { replace: true });
        } else if (targetSess && getState().sessions[targetSess]) {
          if (targetSess !== candidateLast) clearPrefetchedSessionTranscript();
          switchTo(targetSess);
          restoredSessId = targetSess;
          nav(sessionPath(targetSess), { replace: true });
        } else {
          const last = readLastSessionId();
          if (last && getState().sessions[last] && !getState().curSess) {
            if (last !== candidateLast) clearPrefetchedSessionTranscript();
            switchTo(last);
          } else {
            clearPrefetchedSessionTranscript();
          }
          // The last open chat was restored by loadSessions; if it was left on
          // its trace, reopen the trace (the desktop app always loads /chat).
          const restored = getState().curSess;
          restoredSessId = restored;
          if (restored && window.location.pathname === "/chat" && sessionPath(restored) !== "/chat") {
            nav(sessionPath(restored), { replace: true });
          }
        }
      } finally {
        // After the redirect: the chat page records "left on chat" only once
        // booting is over, so it cannot overwrite the trace it is leaving for.
        setState({ booting: false });
      }
      await awaitSessionHydration(restoredSessId);
      await Promise.all([loadProfiles(), loadPlugins(), loadCronJobs(), loadUpdateCheck()]);
    })();
  }, []);

  // Desktop Dock menu actions arrive as a DOM event when the window is already
  // open so switching sessions or starting a new chat does not reload the SPA.
  useEffect(() => {
    const onDesktopNav = (ev: Event) => {
      const detail = (ev as CustomEvent<{ action?: string; sessionId?: string }>).detail;
      if (!detail) return;
      if (detail.action === "new-chat") {
        nav("/chat");
        newChat();
      } else if (detail.action === "session" && detail.sessionId) {
        const sid = detail.sessionId;
        if (getState().sessions[sid]) {
          switchTo(sid);
          nav(sessionPath(sid));
        } else {
          nav("/chat");
          void loadSessions().then(() => {
            if (!getState().sessions[sid]) return;
            switchTo(sid);
            nav(sessionPath(sid));
          });
        }
      }
    };
    window.addEventListener("agentica:desktop-nav", onDesktopNav);
    return () => window.removeEventListener("agentica:desktop-nav", onDesktopNav);
  }, [nav]);

  // Keep the window / tab title and <html> session dataset in sync with the
  // active conversation so browser tabs, the macOS Window list, and the
  // Desktop Dock menu all reflect what is currently open.
  const curSess = s.curSess ? s.sessions[s.curSess] : null;
  useEffect(() => {
    const title = curSess?.title?.trim() || "";
    const prefix = curSess?.running ? "● " : "";
    document.title = title ? `${prefix}${title} — Agentica` : "Agentica";
    const root = document.documentElement;
    if (s.curSess) root.dataset.sessionId = s.curSess;
    else delete root.dataset.sessionId;
    if (title) root.dataset.sessionTitle = title;
    else delete root.dataset.sessionTitle;
    if (curSess?.running) root.dataset.sessionRunning = "1";
    else delete root.dataset.sessionRunning;
  }, [s.curSess, curSess?.title, curSess?.running]);

  // Another client (browser tab, desktop window, CLI) may have run a turn.
  // Sync on window focus / tab visibility rather than polling `/api/sessions`
  // every 5s in the background; active remote runs already poll their own
  // `/api/sessions/{id}/run` status in `SessionTree`.
  useEffect(() => {
    const sync = () => { if (document.visibilityState === "visible") void syncFromServer(); };
    // Positions are written on a short timer; a closing window must not lose the last one.
    const flushViews = () => sessionViews.flush();
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") void pollSessionsPulse();
    }, 2000);
    window.addEventListener("focus", sync);
    document.addEventListener("visibilitychange", sync);
    window.addEventListener("pagehide", flushViews);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", sync);
      document.removeEventListener("visibilitychange", sync);
      window.removeEventListener("pagehide", flushViews);
    };
  }, []);

  const usage = accountUsage(s.sessions);
  const [searchOpen, setSearchOpen] = useState(false);
  const [filterOpen, setFilterOpen] = useState(false);
  const filterRef = useRef<HTMLDivElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const asideRef = useRef<HTMLElement | null>(null);
  const sidebarAutoRef = useRef(initialSidebarAutoState());
  const narrowRef = useRef(false);
  const showSearch = active === "chat" || active === "traces";

  const triageCounts = useMemo(
    () => computeTriageCounts(s.sessions, s.streams),
    [s.rev, filterOpen],
  );
  const archivedCount = useMemo(
    () => countArchivedSessions(s.sessions),
    [s.rev, filterOpen],
  );
  const filterActive = s.triageFilter !== "active" || s.archiveFilter !== "hide";

  useEffect(() => {
    if (!filterOpen) return;
    const onDown = (e: MouseEvent) => {
      if (filterRef.current && !filterRef.current.contains(e.target as Node)) setFilterOpen(false);
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setFilterOpen(false); };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [filterOpen]);

  const triageOptions: Array<{
    key: Exclude<TriageFilter, "active">;
    label: string;
    count: number;
    icon: React.ReactNode;
  }> = [
    { key: "needs_you", label: S.chat.triageNeedsYou, count: triageCounts.needs_you, icon: <span className="needs-you-dot" aria-hidden="true" /> },
    { key: "working", label: S.chat.triageWorking, count: triageCounts.working, icon: triageCounts.working > 0 ? <IconSpinner /> : <span className="triage-idle-ring" aria-hidden="true" /> },
    { key: "snoozed", label: S.chat.triageSnoozed, count: triageCounts.snoozed, icon: <IconSnooze /> },
    { key: "settled", label: S.chat.triageSettled, count: triageCounts.settled, icon: <IconCheck /> },
  ];

  const archiveOptions: Array<{
    key: ArchiveFilter;
    label: string;
    count?: number;
    icon: React.ReactNode;
  }> = [
    { key: "hide", label: S.chat.archiveHide, icon: <IconArchiveOff /> },
    { key: "all", label: S.chat.archiveAll, icon: <IconChat /> },
    { key: "only", label: S.chat.archiveOnly, count: archivedCount, icon: <IconArchive /> },
  ];

  // On <html> so every page (chat topbar, trace page, automations) can clear the
  // floating seat without each one reading the store for it.
  useEffect(() => {
    const root = document.documentElement;
    if (s.sidebarCollapsed) root.dataset.sidebarCollapsed = "";
    else delete root.dataset.sidebarCollapsed;
  }, [s.sidebarCollapsed]);

  // Narrow windows auto-collapse the sidebar; widening restores the user's own
  // preference. A toggle while narrow is an override only, so a squeeze never
  // overwrites what was chosen at full width (deepseek-harness ui-layout).
  useEffect(() => {
    const mq = window.matchMedia(`(max-width: ${SIDEBAR_AUTO_COLLAPSE_PX - 1}px)`);
    const apply = (narrow: boolean, force = false) => {
      if (!force && narrowRef.current === narrow) return;
      narrowRef.current = narrow;
      sidebarAutoRef.current = onNarrowChange(sidebarAutoRef.current);
      setState({ sidebarCollapsed: resolveSidebarCollapsed(sidebarAutoRef.current, narrow) });
    };
    apply(mq.matches, true);
    const onChange = (e: MediaQueryListEvent) => apply(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const toggleSidebar = () => {
    const narrow = narrowRef.current;
    sidebarAutoRef.current = toggleSidebarAuto(sidebarAutoRef.current, narrow);
    setState({ sidebarCollapsed: resolveSidebarCollapsed(sidebarAutoRef.current, narrow) });
  };

  const startResize = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (s.sidebarCollapsed) return;
    e.preventDefault();
    const left = asideRef.current?.getBoundingClientRect().left ?? 0;
    const el = e.currentTarget;
    el.setPointerCapture(e.pointerId);
    document.documentElement.dataset.resizing = "x";
    setDragging(true);
    let width = s.sidebarWidth;
    const cleanup = () => {
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerup", up);
      el.removeEventListener("pointercancel", up);
      el.removeEventListener("lostpointercapture", up);
      delete document.documentElement.dataset.resizing;
      setDragging(false);
    };
    const move = (ev: PointerEvent) => {
      const next = resolveSidebarDrag(ev.clientX - left);
      if (next.collapse) {
        cleanup();
        if (typeof el.hasPointerCapture === "function" && el.hasPointerCapture(ev.pointerId)) {
          el.releasePointerCapture(ev.pointerId);
        }
        // Keep the last real width: expanding again returns to what the user
        // had, not to the minimum they were fighting. The drag preview wrote an
        // inline --sidebar-w that React will not reconcile (its own value never
        // changed), so put it back here.
        asideRef.current?.style.setProperty("--sidebar-w", s.sidebarWidth + "px");
        sidebarAutoRef.current = collapseSidebarAuto(sidebarAutoRef.current, narrowRef.current);
        setState({ sidebarCollapsed: true });
        return;
      }
      width = next.width;
      asideRef.current?.style.setProperty("--sidebar-w", width + "px");
    };
    const up = () => {
      cleanup();
      localStorage.setItem("ag_sidebar_w", String(width));
      setState({ sidebarWidth: width });
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
    el.addEventListener("pointercancel", up);
    el.addEventListener("lostpointercapture", up);
  };

  return (
    <>
      <aside ref={asideRef}
             className={"sidebar" + (s.sidebarCollapsed ? " collapsed" : "") + (dragging ? " resizing" : "")}
             style={{ "--sidebar-w": s.sidebarWidth + "px" } as React.CSSProperties}>
        <div className="side-head">
          <div className="brand"><Logo /><span>Agentica</span></div>
          <button className="ib" onClick={toggleSidebar}
                  title={s.sidebarCollapsed ? S.nav.expand : S.nav.collapse}><IconSidebar /></button>
        </div>
        <button
          type="button"
          className="side-new"
          onClick={() => { nav("/chat"); newChat(); }}
          title={`${S.nav.newChat} (${newChatShortcut})`}
        >
          <span className="side-new-icon" aria-hidden="true"><IconNewChat /></span>
          <span className="nav-label">{S.nav.newChat}</span>
          <kbd className="side-new-kbd" aria-hidden="true">{newChatShortcut}</kbd>
        </button>
        <nav className="side-nav" aria-label="Primary">
          <button className={"side-nav-item" + (active === "automations" ? " active" : "")}
                  onClick={() => nav("/automations")} title={S.nav.cron}>
            <span className="nav-icon"><IconClock /></span>
            <span className="nav-label">{S.nav.cron}</span>
            {activeAutomations ? <span className="nav-badge">{activeAutomations}</span> : null}
          </button>
          <button className="side-nav-item" onClick={() => void primeSettings("plugins")}
                  title={S.nav.plugins}>
            <span className="nav-icon"><IconPlug /></span>
            <span className="nav-label">{S.nav.plugins}</span>
          </button>
        </nav>
        <div className="side-section">
          <span className="side-section-title">{S.workspace.title}</span>
          <div className="side-section-actions">
            <div className="side-filter-wrap" ref={filterRef}>
              <button
                type="button"
                className={"ib sm side-filter-btn" + (filterActive || filterOpen ? " on" : "")}
                title={S.chat.triageFilter}
                aria-label={S.chat.triageFilter}
                aria-haspopup="menu"
                aria-expanded={filterOpen}
                onClick={() => setFilterOpen((v) => !v)}
              >
                <IconFilter />
                {filterActive && <span className="side-filter-dot" aria-hidden="true" />}
              </button>
              {filterOpen && (
                <div className="p-menu triage-menu" role="menu" aria-label={S.chat.triageFilter}>
                  <div className="triage-menu-section">{S.chat.triageStatusSection}</div>
                  {triageOptions.map((opt) => {
                    const selected = s.triageFilter === opt.key;
                    return (
                      <button
                        key={opt.key}
                        type="button"
                        role="menuitemradio"
                        aria-checked={selected}
                        className={"p-menu-item triage-menu-item" + (selected ? " on" : "")}
                        onClick={() => {
                          setTriageFilter(selected ? "active" : opt.key);
                          setFilterOpen(false);
                        }}
                      >
                        <span className="triage-menu-icon">{opt.icon}</span>
                        <span className="triage-menu-label">{opt.label}</span>
                        <span className="triage-menu-count">{opt.count}</span>
                        <span className="triage-menu-check">{selected ? <IconTick /> : null}</span>
                      </button>
                    );
                  })}
                  <div className="p-menu-sep" role="separator" />
                  <div className="triage-menu-section">{S.chat.archiveFilterSection}</div>
                  {archiveOptions.map((opt) => {
                    const selected = s.archiveFilter === opt.key;
                    return (
                      <button
                        key={opt.key}
                        type="button"
                        role="menuitemradio"
                        aria-checked={selected}
                        className={"p-menu-item triage-menu-item" + (selected ? " on" : "")}
                        onClick={() => {
                          setArchiveFilter(opt.key);
                          setFilterOpen(false);
                        }}
                      >
                        <span className="triage-menu-icon">{opt.icon}</span>
                        <span className="triage-menu-label">{opt.label}</span>
                        {opt.count != null && <span className="triage-menu-count">{opt.count}</span>}
                        <span className="triage-menu-check">{selected ? <IconTick /> : null}</span>
                      </button>
                    );
                  })}
                  {filterActive && (
                    <>
                      <div className="p-menu-sep" role="separator" />
                      <button
                        type="button"
                        role="menuitem"
                        className="p-menu-item triage-menu-clear"
                        onClick={() => {
                          setTriageFilter("active");
                          setArchiveFilter("hide");
                          setFilterOpen(false);
                        }}
                      >
                        <IconClose /><span>{S.chat.triageClear}</span>
                      </button>
                    </>
                  )}
                </div>
              )}
            </div>
            {showSearch && (
              <button className={"ib sm" + (searchOpen || s.sidebarSearch ? " on" : "")}
                      title={S.nav.search} onClick={() => setSearchOpen((v) => !v)}>
                <IconSearch />
              </button>
            )}
            <button className="ib sm" title={S.workspace.add} onClick={() => void pickWorkspace().then((added) => { if (added) nav("/chat"); })}>
              <IconFolderPlus />
            </button>
          </div>
        </div>
        {showSearch && (searchOpen || !!s.sidebarSearch) && (
          <label className="side-search">
            <IconSearch />
            <input autoFocus placeholder={S.nav.searchSessions} value={s.sidebarSearch}
                   onChange={(e) => setState({ sidebarSearch: e.target.value })}
                   onKeyDown={(e) => {
                     if (e.key === "Escape") { setState({ sidebarSearch: "" }); setSearchOpen(false); }
                   }} />
            {s.sidebarSearch ? (
              <button className="search-clear"
                      onClick={(e) => { e.preventDefault(); setState({ sidebarSearch: "" }); }}>
                <IconClose />
              </button>
            ) : null}
          </label>
        )}
        {list}
        <div className="account-wrap">
          <div className={"account-pop" + (s.accountPanelOpen ? " open" : "")} onClick={(e) => e.stopPropagation()}>
            <div className="account-pop-usage">
              <div className="ctx-tip-header">{S.nav.usageTitle} <span className="account-usage-scope">{S.nav.allSessions}</span></div>
              <div className="ctx-tip-row"><span>{S.nav.input}</span><span>{fmtN(usage.tokIn)}</span></div>
              <div className="ctx-tip-row"><span>{S.nav.output}</span><span>{fmtN(usage.tokOut)}</span></div>
              <div className="ctx-tip-row ctx-tip-total"><span>{S.nav.total}</span><span>{fmtN(usage.tokTotal)}</span></div>
              {usage.totalTime > 0 && (
                <div className="ctx-tip-row"><span>{S.nav.elapsed}</span><span>{fmtTime(usage.totalTime)}</span></div>
              )}
            </div>
            {([["settings", S.nav.generalSettings, <IconGear key="g" />, "settings"],
               ["profiles", S.nav.profile, <IconProfiles key="p" />, "profiles"],
               ["memory", S.nav.memory, <IconDatabase key="m" />, "memory"],
               ["plugins", S.nav.plugins, <IconPlug key="pl" />, "plugins"],
               ["assistant", S.nav.assistant, <IconChat key="asst" />, "assistant"]] as const)
              .map(([key, label, icon, tab]) => (
                <button key={key} className="account-action"
                        onClick={() => {
                          setState({ accountPanelOpen: false });
                          void primeSettings(tab);
                        }}>
                  {icon}<span>{label}</span>
                </button>
              ))}
            <button className="account-action"
                    onClick={() => { setState({ accountPanelOpen: false }); void signOut(); }}>
              <IconLogout /><span>{S.settings.logout}</span>
            </button>
          </div>
          <div className="side-foot">
            <button
              type="button"
              className={"account-entry" + (s.accountPanelOpen ? " active" : "")}
              onClick={() => setState({ accountPanelOpen: !s.accountPanelOpen })}
              title={S.nav.account}
              aria-label={S.nav.account}
              aria-expanded={s.accountPanelOpen}
            >
              <span className="account-avatar"><DefaultAvatar /></span>
            </button>
            <button
              type="button"
              className={
                "side-update-btn"
                + (s.updateAvailable ? " has-update" : "")
                + (s.updateBusy !== "idle" ? " busy" : "")
              }
              disabled={s.updateBusy !== "idle"}
              title={
                s.updateAvailable && s.latestVersion
                  ? S.nav.updateHint(s.serverVersion || "-", s.latestVersion)
                  : S.nav.checkUpdateTitle
              }
              onClick={() => void triggerUpdateOrCheck()}
            >
              {s.updateBusy === "updating" ? (
                <>
                  <IconSpinner />
                  <span>{S.nav.updating}</span>
                </>
              ) : s.updateBusy === "checking" ? (
                <>
                  <IconSpinner />
                  <span>{S.nav.checkingUpdate}</span>
                </>
              ) : s.updateAvailable && s.latestVersion ? (
                <>
                  <IconDownload />
                  <span>{S.nav.updateTo(s.latestVersion)}</span>
                  <span className="side-update-dot" aria-hidden="true" />
                </>
              ) : (
                <span>{s.serverVersion ? "v" + s.serverVersion : S.nav.checkUpdate}</span>
              )}
            </button>
          </div>
        </div>
        <div className="sidebar-resize-handle" role="separator" aria-orientation="vertical"
             title={S.workspace.resize} onPointerDown={startResize}
             onDoubleClick={() => { localStorage.removeItem("ag_sidebar_w"); setState({ sidebarWidth: clampSidebarWidth(280) }); }} />
      </aside>
      <div className={"account-pop-backdrop" + (s.accountPanelOpen ? " open" : "")}
           onClick={() => setState({ accountPanelOpen: false })} />
      {children}
      {/* After the page on purpose: on macOS the window's drag regions are
          applied in document order, so a control has to come after every
          drag row it overlaps (sidebar head, page topbar) to stay clickable. */}
      {s.sidebarCollapsed && (
        <div className="side-seat">
          <button className="ib" onClick={toggleSidebar}
                  title={S.nav.expand} aria-label={S.nav.expand}><IconSidebar /></button>
          <button className="ib" onClick={() => { nav("/chat"); newChat(); }}
                  title={S.nav.newChat} aria-label={S.nav.newChat}><IconNewChat /></button>
        </div>
      )}
      {s.dirModal.open && <DirModal />}
      {s.workspaceAdd.open && <AddWorkspaceDialog />}
      {s.settingsModal.open && <Suspense fallback={null}><SettingsModal /></Suspense>}
      <ChangePasswordDialog />
    </>
  );
}

async function signOut() {
  await api.logoutApi();
  window.location.href = "/login";
}

function accountUsage(sessions: Record<string, Session>) {
  let tokIn = 0, tokOut = 0, tokTotal = 0, totalTime = 0;
  for (const sess of Object.values(sessions)) {
    tokIn += sess.tokIn || 0;
    tokOut += sess.tokOut || 0;
    tokTotal += sess.tokTotal || 0;
    totalTime += sess.totalTime || 0;
  }
  return { tokIn, tokOut, tokTotal, totalTime };
}
