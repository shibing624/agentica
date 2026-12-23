import * as api from "./api";
import { getStrings } from "./i18n";
import { pickOutcome } from "./lib/workspacePick";
import { archiveSessionsBatch, newChatInDir } from "./sessions";
import {
  askConfirm, bump, getState, normDir, projectNameForDir, saveSessions, setState, showToast,
  writeLastSessionId,
} from "./store";

/**
 * Workspace actions. A workspace is a directory: sessions belong to it through
 * their work dir, so adding one only registers the folder (and a label/pin),
 * and removing one clears its sidebar entry and chats — never the folder on disk.
 */

type Entry = { dir: string; name?: string; pinned?: boolean };

async function saveWorkspaces(next: Entry[]): Promise<{ ok: boolean; detail: string }> {
  const { ok, data } = await api.savePrefsApi({ workspaces: next });
  if (!ok) return { ok: false, detail: (data as any)?.detail || "" };
  setState({ workspaces: Array.isArray((data as any)?.workspaces) ? (data as any).workspaces : next });
  return { ok: true, detail: "" };
}

function openAddWorkspaceDialog() {
  setState({ workspaceAdd: { open: true, value: getState().serverDir || "" } });
}

let picking = false;

/**
 * "Add workspace" is one step: the OS folder dialog (dsh's "open a folder"),
 * and the chosen folder becomes a workspace with a fresh chat in it. Where the
 * gateway cannot show a dialog to this person — a remote browser, a system
 * without a chooser — it falls back to the in-page folder walk.
 * Resolves true when a workspace was added and the caller should open the chat.
 */
export async function pickWorkspace(): Promise<boolean> {
  if (picking) return false;
  picking = true;
  try {
    const outcome = pickOutcome(await api.pickDirectoryApi());
    if (outcome.kind === "fallback") { openAddWorkspaceDialog(); return false; }
    if (outcome.kind === "cancelled") return false;
    return await addWorkspace(outcome.path);
  } finally {
    picking = false;
  }
}

export function closeAddWorkspace() {
  setState({ workspaceAdd: { open: false, value: "" }, dirBrowse: { open: false, path: "", parent: null, dirs: [] } });
}

/** Register a folder as a workspace and open a fresh chat in it. */
export async function addWorkspace(rawDir: string): Promise<boolean> {
  const S = getStrings();
  const dir = normDir(rawDir);
  if (!dir) { showToast(S.dir.empty); return false; }
  const known = getState().workspaces;
  if (!known.some((w) => normDir(w.dir) === dir)) {
    const res = await saveWorkspaces([...known, { dir }]);
    if (!res.ok) { showToast(res.detail || S.workspace.addFailed, 3500); return false; }
  }
  closeAddWorkspace();
  newChatInDir(dir);
  return true;
}

/** Register a folder in the workspace list if not already present (without switching chats). */
export async function ensureWorkspace(rawDir: string): Promise<boolean> {
  const dir = normDir(rawDir);
  if (!dir) return false;
  const known = getState().workspaces;
  if (known.some((w) => normDir(w.dir) === dir)) return true;
  const res = await saveWorkspaces([...known, { dir }]);
  if (!res.ok) { showToast(res.detail || getStrings().workspace.addFailed, 3500); return false; }
  return true;
}

/** Archive every unarchived session under a workspace (dsh's "Archive all sessions").
 *  Refuses to archive any session when one in the workspace is currently running. */
export async function archiveWorkspaceSessions(dir: string): Promise<void> {
  const T = getStrings();
  const key = normDir(dir);
  const st = getState();
  const ids = Object.entries(st.sessions)
    .filter(([, s]) => !s.archived && normDir(s.projectDir || s.dir) === key)
    .map(([id]) => id);
  if (!ids.length) return;
  const running = ids.filter((id) => st.sessions[id].running || st.streams[id] || st.goalRuns[id] || st.commandRuns[id]);
  if (running.length) {
    showToast(T.workspace.archiveAllActive(running.length), 3000);
    return;
  }
  const archived = await archiveSessionsBatch(ids);
  if (archived > 0) showToast(T.workspace.archivedAllCount(archived));
}

export async function renameWorkspace(dir: string, name: string) {
  const key = normDir(dir);
  const label = name.trim();
  if (label === workspaceLabel(key)) return;
  const known = getState().workspaces;
  const exists = known.some((w) => normDir(w.dir) === key);
  const next = exists
    ? known.map((w) => (normDir(w.dir) === key
      ? { dir: w.dir, ...(label ? { name: label } : {}), ...(w.pinned ? { pinned: true } : {}) }
      : w))
    : [...known, { dir: key, ...(label ? { name: label } : {}) }];
  const res = await saveWorkspaces(next);
  if (!res.ok) showToast(res.detail || S().workspace.renameFailed, 3000);
}

export async function pinWorkspace(dir: string, pinned: boolean) {
  const key = normDir(dir);
  const known = getState().workspaces;
  const exists = known.some((w) => normDir(w.dir) === key);
  const next = exists
    ? known.map((w) => (normDir(w.dir) === key
      ? { dir: w.dir, ...(w.name ? { name: w.name } : {}), ...(pinned ? { pinned: true } : {}) }
      : w))
    : [...known, { dir: key, ...(pinned ? { pinned: true } : {}) }];
  const res = await saveWorkspaces(next);
  if (!res.ok) showToast(res.detail || S().workspace.pinFailed, 3000);
}

function S() { return getStrings(); }

function workspaceLabel(key: string) {
  return getState().workspaces.find((w) => normDir(w.dir) === key)?.name || projectNameForDir(key);
}

export function removeWorkspace(dir: string, name: string) {
  const T = getStrings();
  const key = normDir(dir);
  const st = getState();
  const ids = Object.entries(st.sessions)
    .filter(([, s]) => !s.archived && normDir(s.projectDir || s.dir) === key)
    .map(([id]) => id);
  const busy = ids.some((id) => st.sessions[id].running || st.streams[id] || st.goalRuns[id] || st.commandRuns[id]);
  if (busy) { showToast(T.workspace.busy, 3000); return; }
  askConfirm({
    title: T.workspace.removeTitle,
    msg: T.workspace.removeMsg(name, ids.length),
    okLabel: T.workspace.removeOk,
    onOk: async () => {
      const results = await Promise.all(ids.map((id) => api.deleteSessionApi(id)));
      const failed = results.filter((r) => !r.ok).length;
      const cur = getState();
      ids.forEach((id, i) => {
        if (!results[i].ok) return;
        delete cur.sessions[id];
        if (cur.curSess === id) {
          cur.curSess = null;
          writeLastSessionId(null);
        }
      });
      saveSessions();
      bump();
      await saveWorkspaces(cur.workspaces.filter((w) => normDir(w.dir) !== key));
      showToast(failed ? T.workspace.removePartial(failed) : T.workspace.removed, failed ? 3500 : 1800);
    },
  });
}
