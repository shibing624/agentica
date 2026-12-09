import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import {
  IconCheck, IconCopy, IconDiff, IconFork, IconHandoff, IconRefresh, IconSplit,
} from "../icons";
import { fmtCost, fmtDurationMs, fmtN } from "../lib/format";
import { parseFileDiffs, type FileEdits } from "../lib/fileDiff";
import { dockTodos } from "../lib/workActivity";
import { switchTo } from "../sessions";
import { cachedSessionModel } from "../sessionModel";
import { getState, setState, showToast, useAppState } from "../store";
import { CommitBar } from "../workspace/CommitBar";
import { cachedSessionUsage, prefetchSessionUsage, sessionRingPercent } from "./ContextUsageTip";

/**
 * Session details popover card (t3code ThreadDetailsPanel style):
 * workspace & Open-in apps, Git branch + Commit/Push/PR + uncommitted diff list,
 * model/context usage + quick handoff, lineage, and todo progress.
 */
export function SessionDetailsPopover({
  anchorRef,
  sessionId,
  workspace,
  onClose,
  onOpenDiff,
  onCompact,
  compacting,
}: {
  anchorRef: { current: HTMLElement | null };
  sessionId: string | null;
  workspace: string;
  onClose: () => void;
  onOpenDiff: (files: FileEdits[], path: string) => void;
  onCompact: () => void;
  compacting: boolean;
}) {
  const s = useAppState();
  const S = useStrings();
  const ref = useRef<HTMLDivElement>(null);
  const cur = sessionId ? s.sessions[sessionId] : null;

  const [gitStatus, setGitStatus] = useState<api.GitStatus | null>(null);
  const [gitError, setGitError] = useState("");
  const [gitLoading, setGitLoading] = useState(false);
  const [diffLoading, setDiffLoading] = useState(false);
  const [apps, setApps] = useState<api.OpenApp[]>([]);

  const refreshGit = useCallback(async () => {
    if (!workspace) {
      setGitStatus(null);
      setGitError("");
      return;
    }
    setGitLoading(true);
    setGitError("");
    const res = await api.gitStatusApi(workspace, []);
    setGitLoading(false);
    if (res.ok && res.data) {
      setGitStatus(res.data);
    } else {
      setGitStatus(null);
      setGitError(String((res.data as any)?.detail || ""));
    }
  }, [workspace]);

  useEffect(() => {
    void refreshGit();
    if (sessionId) void prefetchSessionUsage(sessionId);
    void api.fetchOpenApps().then(({ ok, data }) => {
      if (ok && data?.apps) setApps(data.apps);
    });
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
        onClose();
      }
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [anchorRef, onClose]);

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
      ? parsed.map((f) => ({ path: f.path, edits: [f.hunks] }))
      : (gitStatus?.changes || []).map((c) => ({ path: c.path, edits: [] }));
    if (!edits.length) {
      showToast(S.chat.detailsNoChanges, 2500);
      return;
    }
    const target = focusPath && edits.some((f) => f.path === focusPath) ? focusPath : edits[0].path;
    onOpenDiff(edits, target);
    onClose();
  };

  const changes = gitStatus?.changes ?? [];
  const commitFiles: FileEdits[] = useMemo(
    () => (gitStatus?.changed || []).map((p) => ({ path: p, edits: [] })),
    [gitStatus?.changed],
  );

  const chatModel = sessionId ? (s.sessionModel?.id === sessionId ? s.sessionModel : cachedSessionModel(sessionId)) : null;
  const activeProfile = chatModel?.profile || (!sessionId ? s.pendingModel : "") || s.serverProfile || s.profilesData.active;
  const modelLabel = chatModel
    ? `${chatModel.provider}/${chatModel.model}`
    : `${s.serverProvider}/${s.serverModel}`;
  const usage = sessionId ? cachedSessionUsage(sessionId) : undefined;
  const ctxPct = sessionId ? sessionRingPercent(sessionId, cur || null) : null;
  const todos = cur ? dockTodos(cur.msgs, !!cur.running) : [];
  const todoDone = todos.filter((t) => t.status === "completed").length;
  const forkSource = cur?.forkedFrom ? s.sessions[cur.forkedFrom] : null;

  return (
    <div ref={ref} className="sd-pop" role="dialog" aria-label={S.chat.sessionDetails}>
      <div className="sd-head">
        <span className="sd-title">{S.chat.sessionDetails}</span>
        <div className="sd-head-acts">
          {workspace && (
            <button
              type="button"
              className="sd-icon-btn"
              title={S.common.refresh}
              aria-label={S.common.refresh}
              onClick={() => void refreshGit()}
            >
              <IconRefresh />
            </button>
          )}
        </div>
      </div>

      <div className="sd-body">
        {/* Workspace & Open in */}
        {workspace && (
          <section className="sd-sec">
            <div className="sd-sec-head">
              <span>{S.chat.detailsWorkspace}</span>
              {sessionId && (
                <button
                  type="button"
                  className="sd-link-btn"
                  onClick={() => {
                    setState({ worktreePanel: { ...getState().worktreePanel, open: true } });
                    onClose();
                  }}
                >
                  <IconSplit />
                  <span>{S.chat.detailsWorktrees}</span>
                </button>
              )}
            </div>
            <div className="sd-path-row">
              <span className="sd-path" title={workspace}>{workspace}</span>
              <button
                type="button"
                className="sd-icon-btn"
                title={S.files.copyPath}
                aria-label={S.files.copyPath}
                onClick={() => {
                  void navigator.clipboard.writeText(workspace).then(() => showToast(S.common.copied));
                }}
              >
                <IconCopy />
              </button>
            </div>
            {apps.length > 0 && (
              <div className="sd-apps">
                {apps.slice(0, 5).map((app) => (
                  <button
                    key={app.id}
                    type="button"
                    className="sd-app-chip"
                    title={`${S.chat.detailsOpenIn} ${app.name}`}
                    onClick={() => {
                      void api.openPathApi(workspace, app.id).then(({ ok }) => {
                        if (!ok) showToast(S.chat.openFailed, 2500);
                      });
                    }}
                  >
                    <img src={api.openAppIconUrl(app.id)} alt="" width={14} height={14} />
                    <span>{app.name}</span>
                  </button>
                ))}
              </div>
            )}
          </section>
        )}

        {/* Git status, Commit & Push, and uncommitted Diffs */}
        {workspace && (
          <section className="sd-sec">
            <div className="sd-sec-head">
              <span>{S.chat.detailsChanges}</span>
              {gitStatus && changes.length > 0 && (
                <button
                  type="button"
                  className="sd-link-btn"
                  disabled={diffLoading}
                  onClick={() => void openWorkingDiff()}
                >
                  <IconDiff />
                  <span>{S.chat.detailsViewAllDiff}</span>
                </button>
              )}
            </div>
            {gitLoading && !gitStatus ? (
              <div className="sd-muted">{S.common.loading}</div>
            ) : gitStatus ? (
              <>
                <div className="sd-git-bar">
                  <div className="sd-branch" title={gitStatus.root}>
                    <span className="sd-branch-name">{gitStatus.branch || S.git.detached}</span>
                    {gitStatus.upstream && <span className="sd-upstream">→ {gitStatus.upstream}</span>}
                    {gitStatus.ahead > 0 && <span className="sd-ahead">↑{gitStatus.ahead}</span>}
                    {gitStatus.behind > 0 && <span className="sd-behind">↓{gitStatus.behind}</span>}
                  </div>
                  <CommitBar root={gitStatus.root} files={commitFiles} onCommitted={() => void refreshGit()} />
                </div>
                {changes.length > 0 ? (
                  <div className="sd-changes">
                    {changes.slice(0, 30).map((ch) => (
                      <button
                        key={ch.path}
                        type="button"
                        className="sd-change-row"
                        title={ch.path}
                        onClick={() => void openWorkingDiff(ch.path)}
                      >
                        <span className={"sd-change-st st-" + (ch.status === "?" ? "u" : ch.status.toLowerCase())}>
                          {ch.status}
                        </span>
                        <span className="sd-change-path">{ch.path}</span>
                        <span className="sd-change-counts">
                          {ch.added > 0 && <span className="add">+{ch.added}</span>}
                          {ch.removed > 0 && <span className="del">-{ch.removed}</span>}
                        </span>
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="sd-muted">{S.chat.detailsNoChanges}</div>
                )}
              </>
            ) : (
              <div className="sd-muted">{gitError || S.chat.detailsNotGitRepo}</div>
            )}
          </section>
        )}

        {/* Model & Context */}
        <section className="sd-sec">
          <div className="sd-sec-head">
            <span>{S.chat.detailsContext}</span>
            {sessionId && cur && cur.msgs.length > 0 && (
              <button
                type="button"
                className="sd-link-btn"
                disabled={compacting || !!cur.running}
                onClick={() => {
                  onClose();
                  onCompact();
                }}
              >
                <IconHandoff />
                <span>{S.chat.detailsCompactNow}</span>
              </button>
            )}
          </div>
          <div className="sd-kv">
            <span>{activeProfile || "default"}</span>
            <code>{modelLabel}</code>
          </div>
          {ctxPct !== null && (
            <div className="sd-ctx">
              <div className="sd-ctx-bar">
                <span className="sd-ctx-fill" style={{ width: `${Math.min(100, Math.max(0, ctxPct))}%` }} />
              </div>
              <span className="sd-ctx-pct">{ctxPct}%</span>
            </div>
          )}
          {(usage || cur) && (
            <div className="sd-stats-grid">
              <div className="sd-stat">
                <span>Tokens</span>
                <strong>{fmtN((usage?.input_tokens ?? cur?.tokIn ?? 0) + (usage?.output_tokens ?? cur?.tokOut ?? 0))}</strong>
              </div>
              {usage?.stats?.rounds != null && (
                <div className="sd-stat">
                  <span>{S.chat.detailsUsage}</span>
                  <strong>{usage.stats.rounds} / {usage.stats.steps}</strong>
                </div>
              )}
              {(usage?.cost_usd ?? cur?.costUsd ?? 0) > 0 && (
                <div className="sd-stat">
                  <span>Cost</span>
                  <strong>{fmtCost(usage?.cost_usd ?? cur?.costUsd ?? 0)}</strong>
                </div>
              )}
              {(usage?.stats?.llm_ms ?? 0) > 0 && (
                <div className="sd-stat">
                  <span>LLM</span>
                  <strong>{fmtDurationMs(usage!.stats!.llm_ms)}</strong>
                </div>
              )}
            </div>
          )}
        </section>

        {/* Lineage / Tasks */}
        {(cur?.forkedFrom || todos.length > 0) && (
          <section className="sd-sec">
            {cur?.forkedFrom && (
              <div className="sd-lineage">
                <IconFork />
                <span>{S.chat.forkedFromDivider}:</span>
                {forkSource ? (
                  <button
                    type="button"
                    className="sd-link-btn"
                    onClick={() => {
                      switchTo(cur.forkedFrom!);
                      onClose();
                    }}
                  >
                    {forkSource.title}
                  </button>
                ) : (
                  <code>{cur.forkedFrom}</code>
                )}
              </div>
            )}
            {todos.length > 0 && (
              <div className="sd-todos">
                <div className="sd-sec-head">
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
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  );
}
