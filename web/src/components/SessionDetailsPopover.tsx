import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import {
  IconCheck, IconChevronDown, IconChevronRight, IconClose, IconCopy, IconCornerUpLeft, IconDiff, IconFinder,
  IconFolder, IconFork, IconGitBranch, IconLaptop, IconSpinner, IconTerminal, IconTick,
} from "../icons";
import { groupSubagents, isLiveSubagent, stableSubagentLabel } from "../lib/backgroundJobs";
import { parseFileDiffs, type FileEdits } from "../lib/fileDiff";
import { isAbsOrHomePath, toWorkspaceRelative } from "../lib/filePath";
import { fmtDurationMs } from "../lib/format";
import { formatCuaRelativeTime } from "../lib/cuaFloat";
import { dockTodos } from "../lib/workActivity";
import { switchTo } from "../sessions";
import {
  applyCuaActivity, bump, getState, openCuaFloat, openSubagentMain, projectNameForDir, requestOpenSubagentTab, sessionViews, setState, showToast, useAppState,
} from "../store";
import { CommitBar } from "../workspace/CommitBar";

const APP_CHOICE_KEY = "ag_open_in_app";

function AppGlyph({ app }: { app: api.OpenApp }) {
  const [failed, setFailed] = useState(false);
  if (failed) {
    return app.kind === "terminal" ? <IconTerminal /> : app.kind === "files" ? <IconFinder /> : <IconFolder />;
  }
  return (
    <img
      className="sd-app-icon"
      src={api.openAppIconUrl(app.id)}
      alt=""
      width={15}
      height={15}
      draggable={false}
      onError={() => setFailed(true)}
    />
  );
}

function CuaAppGlyph({ name }: { name: string }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => { setFailed(false); }, [name]);
  if (!name || failed) return <IconLaptop />;
  return (
    <img
      className="sd-app-icon"
      src={api.cuaAppIconUrl(name)}
      alt=""
      width={15}
      height={15}
      draggable={false}
      onError={() => setFailed(true)}
    />
  );
}

/**
 * High-density session details popover (t3code ThreadDetailsPanel style):
 * - Block 1: Workspace row + split Open-in picker.
 * - Block 2: Version control 3-row stack (`branch`, `Commit & Push`, `Changes +N -M`).
 * - Block 3: Session relationships (shown only when parent or child forks exist).
 * - Block 4: Active tasks (shown only when present).
 */
export function SessionDetailsPopover({
  anchorRef,
  sessionId,
  workspace,
  initialGitStatus,
  onGitStatus,
  onClose,
  onOpenDiff,
  onOpenFiles,
}: {
  anchorRef: { current: HTMLElement | null };
  sessionId: string | null;
  workspace: string;
  initialGitStatus?: api.GitStatus | null;
  onGitStatus?: (status: api.GitStatus | null) => void;
  onClose: () => void;
  onOpenDiff: (files: FileEdits[], path: string) => void;
  onOpenFiles: () => void;
}) {
  const s = useAppState();
  const S = useStrings();
  const ref = useRef<HTMLDivElement>(null);
  const cur = sessionId ? s.sessions[sessionId] : null;

  const [gitStatus, setGitStatus] = useState<api.GitStatus | null>(() => initialGitStatus ?? null);
  const [branches, setBranches] = useState<api.GitBranchEntry[]>([]);
  const [branchesOpen, setBranchesOpen] = useState(false);
  const [branchQuery, setBranchQuery] = useState("");
  const [switchingBranch, setSwitchingBranch] = useState("");
  const [commitMenuOpen, setCommitMenuOpen] = useState(false);
  const [diffLoading, setDiffLoading] = useState(false);

  const [apps, setApps] = useState<api.OpenApp[]>([]);
  const [appChoice, setAppChoice] = useState(() => localStorage.getItem(APP_CHOICE_KEY) || "cursor");
  const [appsOpen, setAppsOpen] = useState(false);
  const onGitStatusRef = useRef(onGitStatus);
  onGitStatusRef.current = onGitStatus;

  const refreshGit = useCallback(async () => {
    if (!workspace) {
      setGitStatus(null);
      setBranches([]);
      onGitStatusRef.current?.(null);
      return;
    }
    const [stRes, brRes] = await Promise.all([
      api.gitStatusApi(workspace, []),
      api.gitBranchesApi(workspace),
    ]);
    if (stRes.ok && stRes.data) {
      setGitStatus(stRes.data);
      onGitStatusRef.current?.(stRes.data);
    } else {
      setGitStatus(null);
      onGitStatusRef.current?.(null);
    }
    if (brRes.ok && brRes.data?.branches) {
      setBranches(brRes.data.branches);
    } else {
      setBranches([]);
    }
  }, [workspace]);

  useEffect(() => {
    void refreshGit();
    void api.fetchOpenApps().then(({ ok, data }) => {
      if (ok && data?.apps) setApps(data.apps);
    });
    if (sessionId) {
      void api.fetchCuaActivity(sessionId).then(({ ok, data }) => {
        if (ok && data && (data.count > 0 || data.apps?.length > 0)) {
          applyCuaActivity(sessionId, data, false);
        }
      });
    }
  }, [refreshGit, sessionId]);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (ref.current?.contains(target) || anchorRef.current?.contains(target)) return;
      if ((target as Element).closest?.(".dp-overlay")) return;
      onClose();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !document.querySelector(".dp-overlay")) {
        e.preventDefault();
        if (appsOpen) { setAppsOpen(false); return; }
        if (branchesOpen) { setBranchesOpen(false); return; }
        if (commitMenuOpen) { setCommitMenuOpen(false); return; }
        onClose();
      }
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [anchorRef, appsOpen, branchesOpen, commitMenuOpen, onClose]);

  const preferredApp = useMemo(
    () => apps.find((a) => a.id === appChoice) ?? apps.find((a) => a.kind === "editor") ?? apps[0] ?? null,
    [apps, appChoice],
  );

  const launchApp = (app: api.OpenApp) => {
    setAppsOpen(false);
    void api.openPathApi(workspace, app.id).then(({ ok }) => {
      if (!ok) {
        showToast(S.chat.openFailed, 2500);
        return;
      }
      localStorage.setItem(APP_CHOICE_KEY, app.id);
      setAppChoice(app.id);
    });
  };

  const resolveGitPath = (gitRel: string): string => {
    if (isAbsOrHomePath(gitRel)) return gitRel;
    const gitRoot = gitStatus?.root?.replace(/\/+$/, "");
    const ws = workspace.replace(/\/+$/, "");
    if (!gitRoot || gitRoot === ws) return gitRel;
    const abs = `${gitRoot}/${gitRel}`;
    return toWorkspaceRelative(abs, ws) ?? abs;
  };

  const openWorkingDiff = async (focusPath?: string) => {
    if (!workspace || diffLoading) return;
    setDiffLoading(true);
    const res = await api.gitDiffApi(workspace, []);
    setDiffLoading(false);
    if (!res.ok || !res.data) {
      showToast((res.data as any)?.detail || S.files.loadFailed, 3000);
      return;
    }
    const parsed = parseFileDiffs(res.data.diff || "");
    const edits: FileEdits[] = parsed.length
      ? parsed.map((f) => ({ path: resolveGitPath(f.path), edits: [f.hunks] }))
      : (gitStatus?.changes || []).map((c) => ({ path: resolveGitPath(c.path), edits: [] }));
    if (!edits.length) {
      onOpenFiles();
      onClose();
      return;
    }
    const resolvedFocus = focusPath ? resolveGitPath(focusPath) : undefined;
    const target = resolvedFocus && edits.some((f) => f.path === resolvedFocus) ? resolvedFocus : edits[0].path;
    onOpenDiff(edits, target);
    onClose();
  };

  const openBranchCode = async (branchName?: string) => {
    if (!workspace || diffLoading) return;
    const isCurrent = !branchName || branchName === gitStatus?.branch;
    if (isCurrent && (gitStatus?.changes?.length || 0) > 0) {
      await openWorkingDiff();
      return;
    }
    setDiffLoading(true);
    const res = await api.gitBranchDiffApi(workspace, branchName || "");
    setDiffLoading(false);
    if (res.ok && res.data?.diff) {
      const parsed = parseFileDiffs(res.data.diff);
      if (parsed.length) {
        const edits: FileEdits[] = parsed.map((f) => ({ path: resolveGitPath(f.path), edits: [f.hunks] }));
        onOpenDiff(edits, edits[0].path);
        onClose();
        return;
      }
    }
    onOpenFiles();
    onClose();
  };

  const handleCheckout = async (name: string) => {
    if (!workspace || switchingBranch) return;
    if (name === gitStatus?.branch) {
      setBranchesOpen(false);
      return;
    }
    setSwitchingBranch(name);
    const res = await api.gitCheckoutApi(workspace, name);
    setSwitchingBranch("");
    if (!res.ok) {
      showToast((res.data as any)?.detail || S.chat.detailsSwitchFailed, 3500);
      return;
    }
    showToast(S.chat.detailsSwitchedBranch(name), 2200);
    setBranchesOpen(false);
    setBranchQuery("");
    void refreshGit();
  };

  const workspaceLabel = workspace ? projectNameForDir(workspace) : "";
  const changes = gitStatus?.changes ?? [];
  const totalAdded = useMemo(() => changes.reduce((sum, c) => sum + (c.added || 0), 0), [changes]);
  const totalRemoved = useMemo(() => changes.reduce((sum, c) => sum + (c.removed || 0), 0), [changes]);
  const commitFiles: FileEdits[] = useMemo(
    () => (gitStatus?.changed || []).map((p) => ({ path: p, edits: [] })),
    [gitStatus?.changed],
  );
  const filteredBranches = useMemo(() => {
    const q = branchQuery.trim().toLowerCase();
    if (!q) return branches;
    return branches.filter((b) => b.name.toLowerCase().includes(q));
  }, [branches, branchQuery]);

  const rawParent = cur?.forkedFrom ? s.sessions[cur.forkedFrom] : null;
  const visibleParent = rawParent && !rawParent.archived ? { id: cur!.forkedFrom!, sess: rawParent } : null;
  const childSessions = useMemo(() => {
    if (!sessionId) return [];
    return Object.entries(s.sessions)
      .filter(([id, sess]) => id !== sessionId && !sess.archived && sess.forkedFrom === sessionId)
      .sort((a, b) => (b[1].lastTs || b[1].ts) - (a[1].lastTs || a[1].ts));
  }, [sessionId, s.rev]);
  const hasRelationships = !!(visibleParent || childSessions.length > 0);

  const dismissedSubs = useMemo(
    () => new Set(sessionId ? sessionViews.get(sessionId)?.clearedSubagents : undefined),
    [sessionId, s.rev],
  );
  const { live: liveSubs, settled: settledSubs } = useMemo(
    () => groupSubagents(cur?.subagents ?? [], dismissedSubs, null),
    [cur?.subagents, dismissedSubs],
  );
  const visibleSubs = useMemo(() => [...liveSubs, ...settledSubs], [liveSubs, settledSubs]);
  const [subNow, setSubNow] = useState(() => Date.now());
  useEffect(() => {
    if (!liveSubs.length) return;
    setSubNow(Date.now());
    const id = window.setInterval(() => setSubNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [liveSubs.length]);
  const dismissSubagent = (runId: string) => {
    if (!sessionId) return;
    const ids = new Set([...dismissedSubs, runId]);
    sessionViews.update(sessionId, { clearedSubagents: [...ids] });
    sessionViews.flush();
    bump();
  };

  const todos = cur ? dockTodos(cur.msgs, !!cur.running) : [];
  const todoDone = todos.filter((t) => t.status === "completed").length;
  const cuaState = sessionId ? s.cuaBySession[sessionId] : undefined;
  const cuaApps = cuaState?.apps ?? [];
  const hasCua = Boolean(sessionId && cuaState && (cuaState.count > 0 || cuaApps.length > 0));
  const cuaRunning = cuaState?.status === "running";
  const nowSec = Math.floor(Date.now() / 1000);
  const isZh = s.lang === "zh";

  return (
    <div ref={ref} className="sd-pop" role="dialog" aria-label={S.chat.sessionDetails}>
      <div className="sd-body">
        {/* Block 1: Workspace + Open in app */}
        {workspace && (
          <section className="sd-sec">
            <div className="sd-row">
              <button
                type="button"
                className="sd-row-main"
                title={workspace}
                onClick={() => {
                  void navigator.clipboard.writeText(workspace).then(() => showToast(S.common.copied));
                }}
              >
                <span className="sd-row-icon"><IconLaptop /></span>
                <span className="sd-row-label">{workspaceLabel}</span>
              </button>
              <div className="sd-row-tail">
                <button
                  type="button"
                  className="sd-icon-btn has-hint hint-end hint-below"
                  data-hint={S.chat.detailsBrowseFiles}
                  aria-label={S.chat.detailsBrowseFiles}
                  onClick={() => {
                    onOpenFiles();
                    onClose();
                  }}
                >
                  <IconFolder />
                </button>
                {sessionId && gitStatus && (
                  <button
                    type="button"
                    className="sd-icon-btn has-hint hint-end hint-below"
                    data-hint={S.chat.detailsWorktrees}
                    aria-label={S.chat.detailsWorktrees}
                    onClick={() => {
                      setState({
                        worktreePanel: {
                          ...getState().worktreePanel,
                          open: true,
                          state: null,
                          output: "",
                          error: "",
                        },
                      });
                      onClose();
                    }}
                  >
                    <IconFork />
                  </button>
                )}
              </div>
            </div>

            {preferredApp && (
              <div className="sd-split-wrap">
                <div className={"sd-split-row" + (appsOpen ? " open" : "")}>
                  <button
                    type="button"
                    className="sd-split-main"
                    title={S.files.openIn(preferredApp.name)}
                    onClick={() => launchApp(preferredApp)}
                  >
                    <span className="sd-row-icon"><AppGlyph app={preferredApp} /></span>
                    <span className="sd-row-label">{S.files.openIn(preferredApp.name)}</span>
                  </button>
                  <span className="sd-split-sep" aria-hidden="true" />
                  <button
                    type="button"
                    className={"sd-split-caret" + (appsOpen ? " open" : "")}
                    aria-haspopup="menu"
                    aria-expanded={appsOpen}
                    aria-label={S.files.openInMore}
                    onClick={() => {
                      setBranchesOpen(false);
                      setCommitMenuOpen(false);
                      setAppsOpen((v) => !v);
                    }}
                  >
                    <IconChevronDown />
                  </button>
                </div>
                {appsOpen && (
                  <div className="sd-sublist" role="menu">
                    {apps.map((app) => (
                      <button
                        key={app.id}
                        type="button"
                        role="menuitem"
                        className={"sd-sub-item" + (app.id === preferredApp.id ? " active" : "")}
                        onClick={() => launchApp(app)}
                      >
                        <span className="sd-row-icon"><AppGlyph app={app} /></span>
                        <span className="sd-row-label">{app.name}</span>
                        {app.id === preferredApp.id && <span className="sd-sub-check"><IconTick /></span>}
                      </button>
                    ))}
                    <div className="sd-sub-sep" />
                    <button
                      type="button"
                      role="menuitem"
                      className="sd-sub-item"
                      onClick={() => {
                        setAppsOpen(false);
                        void navigator.clipboard.writeText(workspace).then(() => showToast(S.common.copied));
                      }}
                    >
                      <span className="sd-row-icon"><IconCopy /></span>
                      <span className="sd-row-label">{S.files.copyFolderPath}</span>
                    </button>
                  </div>
                )}
              </div>
            )}
          </section>
        )}

        {/* Block 1.5: Computer Use (hidden when no CUA activity in this session) */}
        {hasCua && sessionId && cuaState && (
          <section className="sd-sec sd-cua-sec">
            <div className="sd-sec-label">
              <span className="sd-cua-head">
                {cuaRunning && <span className="sd-cua-dot running" aria-hidden="true" />}
                <span>{S.chat.detailsCuaTitle}</span>
                <span className="sd-cua-badge">{cuaApps.length || cuaState.count}</span>
              </span>
            </div>
            {(cuaApps.length ? cuaApps : [{
              name: cuaState.appName || S.chat.detailsCuaTitle,
              status: cuaState.status,
              last_ts: cuaState.ts,
              count: cuaState.count,
            }]).map((app) => {
              const appActive = app.status === "running" && cuaRunning;
              const rel = appActive
                ? S.chat.detailsCuaOperating
                : formatCuaRelativeTime(app.last_ts, nowSec, isZh);
              return (
                <div key={app.name} className="sd-row">
                  <button
                    type="button"
                    className="sd-row-main"
                    title={S.chat.detailsCuaPreview}
                    onClick={() => {
                      openCuaFloat(sessionId);
                      onClose();
                    }}
                  >
                    <span className="sd-row-icon"><CuaAppGlyph name={app.name} /></span>
                    <span className="sd-row-label">{app.name}</span>
                    <span className={"sd-cua-status" + (appActive ? " running" : "")}>{rel}</span>
                  </button>
                </div>
              );
            })}
          </section>
        )}

        {/* Block 2: Version Control — 3 aligned T3 Code rows: Branch / Commit & Push / Changes */}
        {workspace && gitStatus && (
          <section className="sd-sec">
            {/* Row 1: Branch */}
            <div className="sd-split-wrap">
              <div className={"sd-split-row" + (branchesOpen ? " open" : "")}>
                <button
                  type="button"
                  className="sd-split-main"
                  title={gitStatus.branch || S.git.detached}
                  aria-expanded={branchesOpen}
                  onClick={() => {
                    setAppsOpen(false);
                    setCommitMenuOpen(false);
                    setBranchesOpen((v) => !v);
                  }}
                >
                  <span className="sd-row-icon"><IconGitBranch /></span>
                  <span className="sd-row-label sd-branch-text">{gitStatus.branch || S.git.detached}</span>
                  {gitStatus.ahead > 0 && <span className="sd-ahead">↑{gitStatus.ahead}</span>}
                  {gitStatus.behind > 0 && <span className="sd-behind">↓{gitStatus.behind}</span>}
                </button>
                <span className="sd-split-sep" aria-hidden="true" />
                <button
                  type="button"
                  className={"sd-split-caret" + (branchesOpen ? " open" : "")}
                  aria-label={S.chat.detailsSwitchBranch}
                  aria-expanded={branchesOpen}
                  onClick={() => {
                    setAppsOpen(false);
                    setCommitMenuOpen(false);
                    setBranchesOpen((v) => !v);
                  }}
                >
                  <IconChevronDown />
                </button>
              </div>

              {branchesOpen && (
                <div className="sd-sublist sd-branches">
                  {branches.length > 6 && (
                    <input
                      type="search"
                      className="sd-branch-search"
                      value={branchQuery}
                      placeholder={S.chat.detailsSearchBranches}
                      onChange={(e) => setBranchQuery(e.target.value)}
                      autoFocus
                    />
                  )}
                  <div className="sd-branch-list">
                    {filteredBranches.map((b) => (
                      <div key={b.name} className={"sd-branch-item" + (b.current ? " active" : "")}>
                        <button
                          type="button"
                          className="sd-branch-pick"
                          disabled={!!switchingBranch}
                          onClick={() => void handleCheckout(b.name)}
                        >
                          <span className="sd-sub-check">{b.current ? <IconTick /> : null}</span>
                          <span className="sd-row-label">{b.name}</span>
                        </button>
                        <button
                          type="button"
                          className="sd-icon-btn"
                          title={S.chat.detailsViewBranchCode}
                          aria-label={`${S.chat.detailsViewBranchCode}: ${b.name}`}
                          disabled={diffLoading}
                          onClick={() => void openBranchCode(b.name)}
                        >
                          <IconDiff />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Row 2: Commit & Push (default primary action) */}
            <CommitBar
              root={gitStatus.root}
              files={commitFiles}
              menuOpen={commitMenuOpen}
              onMenuOpenChange={(next) => {
                if (next) {
                  setAppsOpen(false);
                  setBranchesOpen(false);
                }
                setCommitMenuOpen(next);
              }}
              onCommitted={() => void refreshGit()}
            />

            {/* Row 3: Changes (+N -M) */}
            <button
              type="button"
              className="sd-row-full"
              disabled={diffLoading}
              title={changes.length > 0 ? `${S.git.changes} (${changes.length})` : S.git.changes}
              onClick={() => void (changes.length > 0 ? openWorkingDiff() : openBranchCode(gitStatus.branch))}
            >
              <span className="sd-row-icon"><IconDiff /></span>
              <span className="sd-row-label">{S.git.changes}</span>
              <span className="sd-changes-totals">
                <span className={"sd-cnt" + (totalAdded > 0 ? " add" : "")}>+{totalAdded}</span>
                <span className={"sd-cnt" + (totalRemoved > 0 ? " del" : "")}>-{totalRemoved}</span>
              </span>
            </button>
          </section>
        )}

        {/* Block 3: Session relationships (shown only when parent or children exist) */}
        {hasRelationships && (
          <section className="sd-sec">
            <div className="sd-sec-label">{S.chat.detailsRelationships}</div>
            {visibleParent && (
              <button
                type="button"
                className="sd-rel-row"
                onClick={() => {
                  switchTo(visibleParent.id);
                  onClose();
                }}
              >
                <span className="sd-rel-icon">
                  <IconCornerUpLeft />
                  {visibleParent.sess.running && <span className="sd-rel-dot" aria-hidden="true" />}
                </span>
                <span className="sd-row-label">{visibleParent.sess.title}</span>
                {visibleParent.sess.running && (
                  <span className="sd-rel-meta">
                    <IconGitBranch />
                    <span>{S.chat.detailsRunning}</span>
                  </span>
                )}
              </button>
            )}
            {childSessions.map(([cid, csess]) => (
              <button
                key={cid}
                type="button"
                className="sd-rel-row"
                onClick={() => {
                  switchTo(cid);
                  onClose();
                }}
              >
                <span className="sd-rel-icon">
                  <IconFork />
                  {csess.running && <span className="sd-rel-dot" aria-hidden="true" />}
                </span>
                <span className="sd-row-label">{csess.title}</span>
                {csess.running && (
                  <span className="sd-rel-meta">
                    <IconGitBranch />
                    <span>{S.chat.detailsRunning}</span>
                  </span>
                )}
              </button>
            ))}
          </section>
        )}

        {/* Block 3.5: Subagents (DSH SessionPanel style — only when live or un-dismissed) */}
        {sessionId && visibleSubs.length > 0 && (
          <section className="sd-sec">
            <div className="sd-sec-label sd-sec-label-split">
              <span className="sd-sa-head">
                <span>{S.chat.bgSubagents}</span>
                <span className="sd-sa-count">{visibleSubs.length}</span>
              </span>
              {settledSubs.length > 0 && (
                <button
                  type="button"
                  className="bg-clear"
                  onClick={() => {
                    const ids = new Set([...dismissedSubs, ...settledSubs.map((r) => r.run_id)]);
                    sessionViews.update(sessionId, { clearedSubagents: [...ids] });
                    sessionViews.flush();
                    bump();
                  }}
                >
                  {S.chat.bgClear}
                </button>
              )}
            </div>
            <div className="sd-sa-list">
              {visibleSubs.map((r) => {
                const liveRow = isLiveSubagent(r);
                const name = stableSubagentLabel(cur?.subagents ?? [], r.agent_id, r.agent_name || r.agent_id);
                const dur = r.started_ms ? fmtDurationMs((r.ended_ms ?? subNow) - r.started_ms) : "";
                const dotTone = liveRow
                  ? "running"
                  : r.status === "completed"
                    ? "completed"
                    : r.status === "error"
                      ? "failed"
                      : "stalled";
                return (
                  <div key={r.run_id} className="sd-sa-item">
                    <button
                      type="button"
                      className="sd-sa-row"
                      title={S.chat.subagentThreadOpenMain}
                      onClick={() => {
                        openSubagentMain(sessionId, r.agent_id, { label: name, runId: r.run_id });
                        onClose();
                      }}
                    >
                      <span className={"bg-dot " + dotTone}>
                        {liveRow && <IconSpinner />}
                      </span>
                      <span className="sd-row-label">{name}</span>
                      {dur && <span className="sd-sa-dur">{dur}</span>}
                    </button>
                    <button
                      type="button"
                      className="bg-open-aside"
                      title={S.chat.subagentThreadOpen}
                      aria-label={`${S.chat.subagentThreadOpen}: ${name}`}
                      onClick={() => {
                        requestOpenSubagentTab(sessionId, r.agent_id, { label: name, runId: r.run_id });
                        onClose();
                      }}
                    >
                      <IconChevronRight />
                    </button>
                    {!liveRow && (
                      <button
                        type="button"
                        className="bg-dismiss"
                        title={S.chat.bgDismiss}
                        aria-label={`${S.chat.bgDismiss} ${name}`}
                        onClick={() => dismissSubagent(r.run_id)}
                      >
                        <IconClose />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          </section>
        )}

        {/* Block 4: Tasks (only when active) */}
        {todos.length > 0 && (
          <section className="sd-sec">
            <div className="sd-sec-label sd-sec-label-split">
              <span>{S.chat.detailsTasks}</span>
              <span>{todoDone}/{todos.length}</span>
            </div>
            <div className="sd-todo-list">
              {todos.slice(0, 6).map((t, i) => (
                <div key={i} className={"sd-todo-item " + t.status}>
                  <span className="sd-todo-mark">{t.status === "completed" ? <IconCheck /> : "•"}</span>
                  <span>{t.content}</span>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
