import { useCallback, useEffect } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import { getState, setState, showToast, useAppState } from "../store";

function normalizeDir(p?: string): string {
  return (p || "").replace(/[\\/]+$/, "");
}

export function WorktreePanel() {
  const s = useAppState();
  const S = useStrings();
  const F = S.files;
  const panel = s.worktreePanel;
  const curSess = s.curSess;
  const session = curSess ? s.sessions[curSess] : undefined;
  const workspace = session?.dir || s.pendingNewChatDir || s.serverDir || "";

  const close = useCallback(() => {
    setState({ worktreePanel: { ...getState().worktreePanel, open: false } });
  }, []);

  const loadWorktrees = useCallback(async () => {
    if (!curSess || !workspace) return;
    setState({ worktreePanel: { ...getState().worktreePanel, loading: true, error: "" } });
    try {
      const res = await api.getWorktrees(curSess, workspace);
      if (!res.ok || !res.data) {
        const detail = (res.data as any)?.detail;
        throw new Error(detail || (res.error ? String(res.error) : `HTTP ${res.status}`));
      }
      setState({ worktreePanel: { ...getState().worktreePanel, state: res.data, loading: false, error: "" } });
    } catch (e) {
      setState({ worktreePanel: { ...getState().worktreePanel, state: null, loading: false, error: String(e) } });
    }
  }, [curSess, workspace]);

  useEffect(() => {
    if (!panel.open) return;
    void loadWorktrees();
  }, [panel.open, loadWorktrees]);

  useEffect(() => {
    if (!panel.open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        close();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [panel.open, close]);

  const runAction = async (kind: "new" | "bind" | "merge" | "remove", name: string) => {
    if (!curSess) return;
    const curPanel = getState().worktreePanel;
    setState({ worktreePanel: { ...curPanel, busy: true, error: "", output: "" } });
    try {
      const res = await api.postWorktree(curSess, kind, name, curPanel.base, workspace);
      if (!res.ok || !res.data) {
        const detail = (res.data as any)?.detail;
        throw new Error(detail || (res.error ? String(res.error) : `HTTP ${res.status}`));
      }
      const nextWorkDir = res.data.work_dir || workspace;
      if (kind === "bind" && res.data.work_dir) {
        const st = getState();
        const sess = st.sessions[curSess];
        if (sess) {
          setState({
            sessions: {
              ...st.sessions,
              [curSess]: {
                ...sess,
                projectDir: sess.projectDir || sess.dir,
                dir: res.data.work_dir,
              },
            },
          });
        }
      }
      const refreshed = await api.getWorktrees(curSess, nextWorkDir);
      if (!refreshed.ok || !refreshed.data) {
        const detail = (refreshed.data as any)?.detail;
        throw new Error(detail || (refreshed.error ? String(refreshed.error) : `HTTP ${refreshed.status}`));
      }
      setState({
        worktreePanel: {
          ...getState().worktreePanel,
          state: refreshed.data,
          busy: false,
          output: res.data.output || refreshed.data.output || "",
          name: kind === "new" ? "" : getState().worktreePanel.name,
        },
      });
      if (kind === "bind" || kind === "merge" || kind === "remove") showToast(F.worktreeUpdated);
    } catch (e) {
      setState({ worktreePanel: { ...getState().worktreePanel, busy: false, error: String(e) } });
    }
  };

  if (!panel.open) return null;
  const entries = panel.state?.worktrees || [];
  const activeWorkDir = panel.state?.work_dir || workspace;
  const activeNorm = normalizeDir(activeWorkDir);

  return (
    <div className="dlg-overlay open" onMouseDown={(e) => { if (e.target === e.currentTarget) close(); }}>
      <div className="dlg worktree-panel" role="dialog" aria-label={F.worktreeTitle} onMouseDown={(e) => e.stopPropagation()}>
        <div className="dlg-head">
          <strong>{F.worktreeTitle}</strong>
          <button type="button" className="wt-close" aria-label={S.common.close} onClick={close}>×</button>
        </div>
        <div className="worktree-current">{F.worktreeWorkDir}: {activeWorkDir}</div>
        <div className="worktree-list">
          {panel.loading && <div className="worktree-empty">{S.common.loading}</div>}
          {!panel.loading && !entries.length && <div className="worktree-empty">{F.worktreeEmpty}</div>}
          {entries.map((entry) => {
            const isCurrent = normalizeDir(entry.path) === activeNorm;
            return (
              <div className="worktree-row" key={entry.path || entry.name}>
                <div className="worktree-name">
                  <div className="worktree-title-row">
                    <strong>{entry.name}</strong>
                    {entry.is_main && <span className="worktree-badge">{F.worktreeMain}</span>}
                    {isCurrent && <span className="worktree-badge current">{F.worktreeCurrent}</span>}
                  </div>
                  <span>{entry.describe}</span>
                </div>
                <div className="worktree-actions">
                  {!isCurrent && (
                    <button type="button" disabled={panel.busy} onClick={() => void runAction("bind", entry.name)}>
                      {F.worktreeSwitch}
                    </button>
                  )}
                  {!entry.is_main && (
                    <button type="button" disabled={panel.busy} onClick={() => void runAction("merge", entry.name)}>
                      {F.worktreeMerge}
                    </button>
                  )}
                  {!entry.is_main && !isCurrent && (
                    <button type="button" disabled={panel.busy} onClick={() => void runAction("remove", entry.name)}>
                      {F.worktreeRemove}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
        <div className="worktree-form">
          <input
            aria-label={F.worktreeNamePlaceholder}
            placeholder={F.worktreeNamePlaceholder}
            value={panel.name}
            onChange={(e) => setState({ worktreePanel: { ...panel, name: e.currentTarget.value } })}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !panel.busy && panel.name.trim()) {
                e.preventDefault();
                void runAction("new", panel.name.trim());
              }
            }}
          />
          <button
            type="button"
            disabled={panel.busy || !panel.name.trim()}
            onClick={() => void runAction("new", panel.name.trim())}
          >{F.worktreeCreate}</button>
          <button type="button" disabled={panel.busy} onClick={() => void loadWorktrees()}>{F.refresh}</button>
        </div>
        {panel.output && <pre className="worktree-output">{panel.output}</pre>}
        {panel.error && <pre className="worktree-output worktree-error">{panel.error}</pre>}
      </div>
    </div>
  );
}
