import { useEffect, useMemo, useRef, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import { IconChevronDown, IconFolder, IconFolderPlus, IconSearch, IconTick } from "../icons";
import { normDir, projectNameForDir, saveSessions, setState, showToast, useAppState } from "../store";
import { shortenPath } from "../lib/format";
import { isImeKey } from "../lib/ime";
import { pickOutcome } from "../lib/workspacePick";
import { ensureWorkspace } from "../workspaces";

type ProjectOption = { dir: string; key: string; name: string };

/**
 * Working-directory / Project picker on a brand-new chat (mirrors dsh's
 * WorkspacePicker): clicking the chip opens a clean menu of known projects
 * (with optional search), and "Choose folder…" at the bottom invokes the OS
 * native folder dialog. Only when no native dialog is available (remote
 * browser, headless host) does it fall back to manual path input.
 */
export function ComposerDir() {
  const s = useAppState();
  const S = useStrings();
  const cur = s.curSess ? s.sessions[s.curSess] : null;
  const canPick = !cur || !cur.msgs.length;
  const dir = (cur && cur.dir) || s.pendingNewChatDir || s.serverDir || "";
  const curKey = normDir(dir);

  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [pickingNative, setPickingNative] = useState(false);
  const [fallbackOpen, setFallbackOpen] = useState(false);
  const [pathDraft, setPathDraft] = useState(dir);
  const wrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => { setPathDraft(dir); }, [dir]);

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
        setFallbackOpen(false);
        setQuery("");
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        setFallbackOpen(false);
        setQuery("");
      }
    };
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const projects = useMemo<ProjectOption[]>(() => {
    const byKey = new Map<string, ProjectOption>();
    const push = (raw: string | undefined, explicitName?: string) => {
      const key = normDir(raw || "");
      if (!key) return;
      const existing = byKey.get(key);
      if (existing) {
        if (explicitName && !existing.name) existing.name = explicitName;
        return;
      }
      byKey.set(key, { dir: key, key, name: explicitName || projectNameForDir(key) || key });
    };
    for (const w of s.workspaces || []) push(w.dir, w.name);
    for (const sess of Object.values(s.sessions || {})) {
      if (sess.archived) continue;
      push(sess.projectDir || sess.dir);
    }
    push(dir);
    push(s.serverDir);
    return Array.from(byKey.values());
  }, [s.workspaces, s.rev, dir, s.serverDir]);

  if (!canPick) return null;

  const q = query.trim().toLowerCase();
  const visibleProjects = q
    ? projects.filter((p) => p.name.toLowerCase().includes(q) || p.dir.toLowerCase().includes(q))
    : projects;
  const showSearch = projects.length > 4;

  const apply = (p: string) => {
    const clean = normDir(p);
    if (!clean) return;
    if (s.curSess && s.sessions[s.curSess]) {
      s.sessions[s.curSess].dir = clean;
      s.sessions[s.curSess].projectDir = clean;
      saveSessions();
    }
    setState({ pendingNewChatDir: clean });
    setOpen(false);
    setFallbackOpen(false);
    setQuery("");
    showToast(S.dir.setTo(shortenPath(clean)));
  };

  const pickFolderNative = async () => {
    if (pickingNative) return;
    setPickingNative(true);
    try {
      const outcome = pickOutcome(await api.pickDirectoryApi());
      if (outcome.kind === "picked") {
        await ensureWorkspace(outcome.path);
        apply(outcome.path);
        return;
      }
      if (outcome.kind === "cancelled") return;
      // Remote client or OS without native dialog: fall back to inline path input.
      setFallbackOpen(true);
      setPathDraft(dir);
    } finally {
      setPickingNative(false);
    }
  };

  const commitFallbackPath = async () => {
    const typed = pathDraft.trim();
    if (!typed) { showToast(S.dir.empty); return; }
    const { ok, data } = await api.fetchFsBrowse(typed);
    if (!ok || !data?.path) {
      showToast(S.dir.invalid);
      return;
    }
    await ensureWorkspace(data.path);
    apply(data.path);
  };

  const useTemp = async () => {
    const { ok, data } = await api.makeTempDirApi();
    if (!ok || !data?.path) { showToast(S.dir.setFailed); return; }
    apply(data.path);
  };

  const currentLabel = (() => {
    const matched = projects.find((p) => p.key === curKey);
    return matched?.name || projectNameForDir(dir) || S.dir.title;
  })();

  return (
    <div className="composer-dir" ref={wrapRef}>
      <button
        type="button"
        className="foot-btn composer-dir-btn has-hint hint-start"
        data-hint={open ? undefined : (dir || S.dir.title)}
        aria-label={S.dir.title}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => {
          setOpen((v) => !v);
          setFallbackOpen(false);
          setQuery("");
        }}
      >
        <IconFolder />
        <span>{currentLabel}</span>
        <IconChevronDown />
      </button>
      {open && (
        <div className="composer-dir-pop" role="menu">
          {showSearch && (
            <div className="composer-dir-search">
              <IconSearch />
              <input
                autoFocus
                value={query}
                placeholder={S.dir.searchProjects}
                onChange={(e) => setQuery(e.target.value)}
              />
            </div>
          )}
          <div className="composer-dir-list">
            {!visibleProjects.length && <div className="settings-empty">{S.dir.noMatchingProject}</div>}
            {visibleProjects.map((p) => {
              const selected = p.key === curKey;
              return (
                <button
                  type="button"
                  role="menuitemradio"
                  aria-checked={selected}
                  key={p.key}
                  className={"composer-dir-item" + (selected ? " active" : "")}
                  title={p.dir}
                  onClick={() => apply(p.dir)}
                >
                  <span className="composer-dir-icon"><IconFolder /></span>
                  <span className="composer-dir-meta">
                    <span className="composer-dir-name">{p.name}</span>
                    <span className="composer-dir-path">{shortenPath(p.dir)}</span>
                  </span>
                  {selected && <span className="composer-dir-check"><IconTick /></span>}
                </button>
              );
            })}
          </div>
          {fallbackOpen && (
            <div className="composer-dir-fallback">
              <input
                className="dir-browse-path"
                autoFocus
                value={pathDraft}
                placeholder="/absolute/path"
                spellCheck={false}
                onChange={(e) => setPathDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !isImeKey(e.nativeEvent)) {
                    e.preventDefault();
                    void commitFallbackPath();
                  }
                }}
              />
              <button type="button" className="dp-btn primary" onClick={() => void commitFallbackPath()}>
                {S.dir.pick}
              </button>
            </div>
          )}
          <div className="composer-dir-actions">
            <button
              type="button"
              role="menuitem"
              className="composer-dir-action"
              disabled={pickingNative}
              onClick={() => void pickFolderNative()}
            >
              <IconFolderPlus />
              <span>{S.dir.nativePick}</span>
            </button>
            <button
              type="button"
              role="menuitem"
              className="composer-dir-action subtle"
              onClick={() => void useTemp()}
            >
              <span>{S.dir.useTemp}</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
