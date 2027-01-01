import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "../api";
import { clearPendingSubagentOpen, getState, sessionViews, setState, useAppState, showToast } from "../store";
import { uid } from "../lib/format";
import { isDirectoryLinkPath, resolveHostPath, splitFilePathPosition, toWorkspaceRelative } from "../lib/filePath";
import { useStrings } from "../i18n";
import { browserNavigationUrl } from "../lib/browserUrl";
import {
  activateTab, adoptTerminals, closeTab, browserKey, closeTabs, confirmBrowserNavigation, dismissBrowserNavigation,
  fileKey, requestBrowserNavigation, reviewKey, FILES_TAB, GUIDE_TAB, initialSessionPanel,
  nextTerminalOrdinal, openTab, readSessionPanel, replaceTab, skillKey, subagentKey, tabsToClose, terminalKey, upsertTab, writeSessionPanel,
  type PanelTab, type SessionPanelRecord, type TabsState,
} from "../lib/panelTabs";
import type { FileEdits } from "../lib/fileDiff";
import { CENTER_MIN, clampWidth, PANEL_MAX_RATIO, PANEL_MIN, preferredWidth, resolvePanelLayout, TREE_DEFAULT_WIDTH } from "./panelWidth";

export type FilesPanelState = {
  sessionKey: string;
  scope: api.WorkspaceScope | null;
  scopeError: boolean;
  accountId: string;
  revision: string;
  previewRevision: string;
  tabReloads: Record<string, number>;
  open: boolean;
  setOpen: (open: boolean) => void;
  width: number;
  maxWidth: number;
  treeWidth: number;
  setTreeWidth: (width?: number) => void;
  floating: boolean;
  commitWidth: (width: number) => void;
  /** Double-click on the handle: back to the first-open default. */
  resetWidth: () => void;
  /** Panel covers the whole chat column (and the sidebar). */
  fullscreen: boolean;
  setFullscreen: (on: boolean) => void;
  tabs: PanelTab[];
  active: string;
  activate: (key: string) => void;
  close: (key: string) => void;
  /** Close every other tab / every tab to the right of `key` (never the file browser). */
  closeMany: (key: string, scope: "others" | "right") => void;
  projectDir: string;
  /** Open a workspace file in its own tab (or focus the tab it already has). */
  browsePath: (path: string) => void;
  focusFolder?: { path: string; nonce: number } | null;
  focusTreeFolder?: (dirPath: string) => void;
  replacePreview: (path: string) => void;
  /** Open an installed skill's SKILL.md in a tab. */
  openSkill: (name: string) => void;
  /** Review round `turn`'s edits with `path` on screen (one tab per round). */
  openReview: (turn: number, files: FileEdits[], path: string) => void;
  selectReviewFile: (key: string, path: string) => void;
  /** Open a subagent's persistent multi-turn thread in its own sidebar tab. */
  openSubagent: (agentId: string, label?: string, runId?: string | null) => void;
  updateSubagentTab: (key: string, patch: { label?: string }) => void;
  /** "+": open the start page (or focus it), where the user picks what to open. */
  openGuide: () => void;
  /** Start-page cards: the start page turns into the picked page. */
  pickFiles: () => void;
  /** Start a shell in the session's working directory. Admin only. */
  canTerminal: boolean;
  pickTerminal: () => void;
  /** Start page card: the start page turns into a new browser tab. */
  pickBrowser: () => void;
  /** The page in a browser tab moved or retitled; remembered for the next load. */
  updateBrowser: (key: string, patch: { url?: string; title?: string }) => void;
  /** The agent's proposed URL is only loaded after the user confirms it. */
  confirmBrowser: (key: string) => void;
  dismissBrowser: (key: string) => void;
  /** The gateway no longer has this shell (closed elsewhere, or the gateway
   *  restarted): drop its tab without asking the gateway to close it. */
  terminalGone: (id: string) => void;
};

// New key: widths saved under the old one were clamped to the old 640px cap,
// and would keep the panel at that size forever.
const WIDTH_KEY = "ag_files_panel_w";
function readSaved(): number | null {
  const raw = localStorage.getItem(WIDTH_KEY);
  if (raw == null) return null;
  const n = Number(raw);
  return Number.isFinite(n) && n > 0 ? n : null;
}

function useViewportWidth() {
  const [w, setW] = useState(window.innerWidth);
  useEffect(() => {
    const on = () => setW(window.innerWidth);
    window.addEventListener("resize", on);
    return () => window.removeEventListener("resize", on);
  }, []);
  return w;
}

export function useFilesPanel(sessionId: string | null, workspace: string): FilesPanelState {
  const s = useAppState();
  const S = useStrings();
  const viewport = useViewportWidth();
  const sidebar = s.sidebarCollapsed ? 0 : s.sidebarWidth;
  const [fullscreen, setFullscreen] = useState(false);
  const [saved, setSaved] = useState(readSaved);
  const [focusFolder, setFocusFolder] = useState<{ path: string; nonce: number } | null>(null);
  const { width, floating } = resolvePanelLayout(preferredWidth(saved, viewport), viewport, sidebar);
  const maxWidth = Math.max(
    PANEL_MIN,
    Math.min(viewport * PANEL_MAX_RATIO, floating ? viewport : viewport - sidebar - CENTER_MIN),
  );
  const canTerminal = true;

  // Panel state (open + opened file history tabs + active tab + directory path)
  // belongs to each session (dsh's `dsh.sidebar-right.v1.<sessionId>`):
  // switching sessions swaps the whole record synchronously during render, and
  // localStorage preserves each session's opened file tabs across reloads.
  const bySession = useRef(new Map<string, SessionPanelRecord>());
  const sessionKey = sessionId || "";
  const loadForSession = useCallback((key: string, prevKey?: string): SessionPanelRecord => {
    const cached = bySession.current.get(key);
    if (cached) return cached;
    const persisted = readSessionPanel(key);
    if (persisted) {
      bySession.current.set(key, persisted);
      return persisted;
    }
    // A new chat draft (`""`) that just got its first sessionId inherits any
    // tabs/open state the user opened before sending the first message.
    if (prevKey === "" && key) {
      const draft = bySession.current.get("");
      if (draft && (draft.open || draft.tabs.length > 1 || draft.dirPath)) {
        bySession.current.set("", initialSessionPanel());
        bySession.current.set(key, draft);
        writeSessionPanel(key, draft);
        return draft;
      }
    }
    const fresh = initialSessionPanel();
    bySession.current.set(key, fresh);
    return fresh;
  }, []);

  const [renderedKey, setRenderedKey] = useState(sessionKey);
  const [state, setRecord] = useState<SessionPanelRecord>(() => loadForSession(sessionKey));
  if (renderedKey !== sessionKey) {
    const nextRecord = loadForSession(sessionKey, renderedKey);
    setRenderedKey(sessionKey);
    setRecord(nextRecord);
    if (!nextRecord.open && fullscreen) setFullscreen(false);
  }
  const stateRef = useRef(state);
  stateRef.current = state;
  const updateRecord = useCallback((fn: (rec: SessionPanelRecord) => SessionPanelRecord) => {
    setRecord((rec) => {
      const next = fn(rec);
      bySession.current.set(sessionKey, next);
      writeSessionPanel(sessionKey, next);
      return next;
    });
  }, [sessionKey]);

  const pendingBrowserUrl = s.pendingBrowserUrls.get(sessionKey);
  useEffect(() => {
    if (!pendingBrowserUrl) return;
    const pending = getState().pendingBrowserUrls;
    if (pending.get(sessionKey) !== pendingBrowserUrl) return;
    const remaining = new Map(pending);
    remaining.delete(sessionKey);
    updateRecord((rec) => requestBrowserNavigation(rec, pendingBrowserUrl));
    setState({ pendingBrowserUrls: remaining });
  }, [sessionKey, pendingBrowserUrl, updateRecord]);

  const update = useCallback((fn: (st: TabsState) => TabsState) => {
    updateRecord((rec) => {
      const nextTabs = fn({ tabs: rec.tabs, active: rec.active });
      return { ...rec, tabs: nextTabs.tabs, active: nextTabs.active, preferredActive: undefined };
    });
  }, [updateRecord]);

  const open = state.open;
  const sess = sessionId ? s.sessions[sessionId] : undefined;
  const revision = String(sess?.sizeBytes ?? 0);
  const previewRevision = sessionId
    ? `${revision}:${sess?.msgs.length ?? 0}:${s.streams[sessionId] ? 1 : 0}`
    : revision;
  const [tabReloads, setTabReloads] = useState<Record<string, number>>({});
  const scopeKey = JSON.stringify([s.accountId, sessionKey, workspace]);
  const [scoped, setScoped] = useState<{ key: string; scope: api.WorkspaceScope | null } | null>(null);
  useEffect(() => {
    if (!open || !sessionKey || !workspace) return;
    let cancelled = false;
    void (async () => {
      const current = await api.fetchWorkspaceScope(sessionKey);
      if (cancelled) return;
      const result = current.status === 404 ? await api.bindWorkspaceDraft(sessionKey, workspace) : current;
      if (!cancelled) setScoped({ key: scopeKey, scope: result.ok ? result.data : null });
    })();
    return () => { cancelled = true; };
  }, [open, sessionKey, workspace, scopeKey]);
  const resolvedScope = scoped?.key === scopeKey ? scoped : null;
  const setOpen = useCallback((nextOpen: boolean) => {
    updateRecord((rec) => ({ ...rec, open: nextOpen }));
  }, [updateRecord]);
  const setTreeWidth = useCallback((treeWidth?: number) => {
    updateRecord((rec) => ({ ...rec, treeWidth }));
  }, [updateRecord]);

  const projectDir = sessionId ? s.sessions[sessionId]?.projectDir || "" : "";

  // After a reload the tab list is gone but the shells are not.
  useEffect(() => {
    if (!canTerminal || !sessionKey) return;
    let cancelled = false;
    void api.fetchTerminals().then(({ ok, data }) => {
      if (cancelled || !ok || !data) return;
      const drawer = sessionViews.get(sessionKey)?.terminalDrawer;
      const mine = (data.terminals || [])
        .filter((t) => t.session_id === sessionKey && !t.exited && !drawer?.terms.some(term => term.id === t.id))
        .sort((a, b) => a.created_at - b.created_at)
        .map((t) => t.id);
      if (mine.length) {
        updateRecord((rec) => {
          const adopted = adoptTerminals({ tabs: rec.tabs, active: rec.active }, mine);
          const restoreTerm = rec.preferredActive && adopted.tabs.some((t) => t.key === rec.preferredActive)
            ? rec.preferredActive
            : adopted.active;
          return { ...rec, tabs: adopted.tabs, active: restoreTerm, preferredActive: undefined };
        });
      }
    });
    return () => { cancelled = true; };
  }, [canTerminal, sessionKey, updateRecord]);

  // Closing leaves fullscreen: the next open is the normal column again.
  useEffect(() => { if (!open) setFullscreen(false); }, [open]);
  useEffect(() => {
    if (!fullscreen) return;
    const onKey = (e: KeyboardEvent) => {
      // A full-screen program in a terminal or an inner overlay (e.g. find bar) owns Esc.
      if (e.key !== "Escape" || e.defaultPrevented || (e.target as HTMLElement | null)?.closest(".term-screen")) return;
      setFullscreen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fullscreen]);

  const resetWidth = useCallback(() => {
    localStorage.removeItem(WIDTH_KEY);
    setSaved(null);
  }, []);

  const commitWidth = useCallback((nextWidth: number) => {
    const clamped = clampWidth(nextWidth, PANEL_MIN, Math.max(PANEL_MIN, window.innerWidth * PANEL_MAX_RATIO));
    localStorage.setItem(WIDTH_KEY, String(clamped));
    setSaved(clamped);
  }, []);

  const focusTreeFolder = useCallback((dirPath: string) => {
    setFocusFolder((prev) => ({ path: dirPath, nonce: (prev?.nonce ?? 0) + 1 }));
  }, []);

  const browsePath = useCallback((path: string) => {
    const pos = splitFilePathPosition(path);
    if (isDirectoryLinkPath(pos.path)) {
      const clean = pos.path.trim().replace(/[\\/]+$/, "");
      const workspaceRoot = (resolvedScope?.scope?.root || workspace || "").replaceAll("\\", "/");
      const rel = clean === "." || clean === "" ? "" : toWorkspaceRelative(pos.path, workspaceRoot || null);
      if (rel !== null) {
        updateRecord((rec) => ({ ...rec, open: true, active: FILES_TAB.key, preferredActive: undefined }));
        focusTreeFolder(rel);
      } else {
        const hostDir = resolveHostPath(pos.path, workspaceRoot, getState().serverHome);
        void api.openPathApi(hostDir, "finder").then(({ ok }) => {
          if (!ok) showToast(S.chat.openFailed);
        });
      }
      return;
    }
    const key = fileKey(pos.path);
    const existing = stateRef.current.tabs.find((t) => t.key === key && t.kind === "file");
    const revealNonce = (existing?.kind === "file" ? (existing.revealNonce ?? 0) : 0) + 1;
    setTabReloads((prev) => ({ ...prev, [key]: (prev[key] || 0) + 1 }));
    updateRecord((rec) => {
      const tab: PanelTab = {
        key,
        kind: "file",
        path: pos.path,
        ...(pos.line !== undefined ? { line: pos.line, revealNonce } : {}),
        ...(pos.endLine !== undefined ? { endLine: pos.endLine } : {}),
      };
      const next = openTab({ tabs: rec.tabs, active: rec.active }, tab);
      return { ...rec, open: true, tabs: next.tabs, active: next.active, preferredActive: undefined };
    });
  }, [updateRecord, resolvedScope?.scope?.root, workspace, focusTreeFolder, S.chat.openFailed]);

  const replacePreview = useCallback((path: string) => {
    const pos = splitFilePathPosition(path);
    update((record) => replaceTab(record, record.active, {
      key: fileKey(pos.path),
      kind: "file",
      path: pos.path,
      ...(pos.line !== undefined ? { line: pos.line, revealNonce: 1 } : {}),
      ...(pos.endLine !== undefined ? { endLine: pos.endLine } : {}),
    }));
  }, [update]);

  const openSkill = useCallback((name: string) => {
    updateRecord((rec) => {
      const next = openTab({ tabs: rec.tabs, active: rec.active }, { key: skillKey(name), kind: "skill", name });
      return { ...rec, open: true, tabs: next.tabs, active: next.active, preferredActive: undefined };
    });
  }, [updateRecord]);

  const openReview = useCallback((turn: number, files: FileEdits[], path: string) => {
    updateRecord((rec) => {
      const next = upsertTab({ tabs: rec.tabs, active: rec.active }, { key: reviewKey(turn), kind: "review", turn, files, path });
      return { ...rec, open: true, tabs: next.tabs, active: next.active, preferredActive: undefined };
    });
  }, [updateRecord]);

  const selectReviewFile = useCallback((key: string, path: string) => {
    update((st) => ({ ...st, tabs: st.tabs.map((t) => (t.key === key && t.kind === "review" ? { ...t, path } : t)) }));
  }, [update]);

  const openSubagent = useCallback((agentId: string, label?: string, runId?: string | null) => {
    updateRecord((rec) => {
      const next = openTab(
        { tabs: rec.tabs, active: rec.active },
        { key: subagentKey(agentId), kind: "subagent", agentId, ...(label ? { label } : {}), ...(runId !== undefined ? { runId } : {}) },
      );
      return { ...rec, open: true, tabs: next.tabs, active: next.active, preferredActive: undefined };
    });
  }, [updateRecord]);

  const updateSubagentTab = useCallback((key: string, patch: { label?: string }) => {
    updateRecord((rec) => {
      const target = rec.tabs.find((t) => t.key === key && t.kind === "subagent");
      if (!target || target.kind !== "subagent") return rec;
      const nextLabel = patch.label ?? target.label;
      if (nextLabel === target.label) return rec;
      return {
        ...rec,
        tabs: rec.tabs.map((t) => (t === target ? { ...target, label: nextLabel } : t)),
      };
    });
  }, [updateRecord]);

  const pendingSubagentOpen = s.pendingSubagentOpen;
  useEffect(() => {
    if (!pendingSubagentOpen || pendingSubagentOpen.sessionId !== sessionKey) return;
    openSubagent(pendingSubagentOpen.agentId, pendingSubagentOpen.label, pendingSubagentOpen.runId);
    clearPendingSubagentOpen(pendingSubagentOpen.nonce);
  }, [pendingSubagentOpen, sessionKey, openSubagent]);

  const activate = useCallback((key: string) => update((st) => activateTab(st, key)), [update]);

  const close = useCallback((key: string) => {
    const tab = stateRef.current.tabs.find((t) => t.key === key);
    // Closing a terminal tab ends its shell, as in dsh; collapsing the panel does not.
    if (tab?.kind === "terminal") void api.closeTerminal(tab.id);
    update((st) => closeTab(st, key));
  }, [update]);

  const closeMany = useCallback((key: string, scope: "others" | "right") => {
    const st = stateRef.current;
    const keys = tabsToClose(st, key, scope);
    for (const k of keys) {
      const tab = st.tabs.find((t) => t.key === k);
      if (tab?.kind === "terminal") void api.closeTerminal(tab.id);
    }
    update((cur) => closeTabs(cur, keys, key));
  }, [update]);

  const openGuide = useCallback(() => {
    updateRecord((rec) => {
      const next = openTab({ tabs: rec.tabs, active: rec.active }, GUIDE_TAB);
      return { ...rec, open: true, tabs: next.tabs, active: next.active, preferredActive: undefined };
    });
  }, [updateRecord]);

  const pickFiles = useCallback(() => update((st) => replaceTab(st, GUIDE_TAB.key, FILES_TAB)), [update]);

  const pickTerminal = useCallback(() => {
    if (!workspace) { showToast(S.files.noRoot, 2500); return; }
    void api.createTerminal({ cwd: workspace, session_id: sessionKey }).then(({ ok, data }) => {
      if (!ok || !data) { showToast((data as any)?.detail || S.terminal.startFailed, 3000); return; }
      update((st) => replaceTab(st, GUIDE_TAB.key,
        { key: terminalKey(data.id), kind: "terminal", id: data.id, ordinal: nextTerminalOrdinal(st) }));
    });
  }, [workspace, sessionKey, update, S.files.noRoot, S.terminal.startFailed]);

  const pickBrowser = useCallback(() => {
    const id = uid();
    update((st) => replaceTab(st, GUIDE_TAB.key, { key: browserKey(id), kind: "browser", id, url: "", title: "" }));
  }, [update]);

  const updateBrowser = useCallback((key: string, patch: { url?: string; title?: string }) => {
    update((st) => ({
      ...st,
      tabs: st.tabs.map((t) => (t.key === key && t.kind === "browser" ? { ...t, ...patch } : t)),
    }));
  }, [update]);

  const confirmBrowser = useCallback((key: string) => {
    updateRecord((rec) => {
      const tab = rec.tabs.find((t) => t.key === key);
      if (tab?.kind !== "browser" || !tab.pendingUrl) return rec;
      // The proposal came over SSE or a past session; validate again at the
      // only point where it would actually be loaded.
      if (!browserNavigationUrl(tab.pendingUrl, window.location.origin)) {
        return dismissBrowserNavigation(rec, key);
      }
      return confirmBrowserNavigation(rec, key);
    });
  }, [updateRecord]);

  const dismissBrowser = useCallback((key: string) => {
    updateRecord((rec) => dismissBrowserNavigation(rec, key));
  }, [updateRecord]);

  const terminalGone = useCallback((id: string) => update((st) => closeTab(st, terminalKey(id))), [update]);

  return {
    sessionKey,
    accountId: s.accountId, revision,
    previewRevision, tabReloads,
    scope: resolvedScope?.scope ?? null, scopeError: resolvedScope !== null && !resolvedScope.scope,
    open, setOpen, width, maxWidth, floating, commitWidth, resetWidth, fullscreen, setFullscreen,
    treeWidth: state.treeWidth ?? TREE_DEFAULT_WIDTH, setTreeWidth,
    tabs: state.tabs, active: state.active, activate, close, closeMany,
    projectDir,
    browsePath, replacePreview, openSkill, openReview, selectReviewFile,
    openSubagent, updateSubagentTab,
    focusFolder, focusTreeFolder,
    openGuide, pickFiles, canTerminal, pickTerminal, pickBrowser,
    updateBrowser, confirmBrowser, dismissBrowser, terminalGone,
  };
}
