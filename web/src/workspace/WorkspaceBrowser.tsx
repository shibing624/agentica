/**
 * Workspace file browser: scoped directory tree and file previews.
 * Text over 256 KiB is truncated; source highlighting stops at 64 KiB.
 * Markdown has rendered/source views. Source views (and fenced blocks inside
 * rendered Markdown) use CodeFrame.
 */
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent, ReactNode } from "react";
import Markdown, { type ExtraProps } from "react-markdown";
import rehypeRaw from "rehype-raw";
import * as api from "../api";
import { MarkdownCode } from "../components/CodeFrame";
import { useStrings } from "../i18n";
import { fmtFileSize } from "../lib/format";
import { HIGHLIGHT_LIMIT } from "../lib/highlight";
import { classifyPreviewTarget, expandHomePath, formatFilePathPosition, joinWorkspacePath, splitExternalTarget, splitFilePathPosition, toWorkspaceRelative } from "../lib/filePath";
import { bustPreviewAssetUrl, GFM_PLUGINS, localMarkdownPath, markdownUrlTransform } from "../lib/markdownPlugins";
import { hasMathDelimiters, useMathPlugins } from "../lib/markdownMath";
import { expandWorkspaceAncestors, toggleWorkspaceDirectory } from "../lib/panelTabs";
import {
  AUTOSAVE_DEBOUNCE_MS, applyLineEnding, detectLineEnding, isViewEditable, normalizeToLf, shouldSkipBackgroundReload,
  type LineEnding, type SaveStatus,
} from "../lib/fileEdit";
import { previewScrollKey, useRememberScroll } from "../lib/previewScroll";
import { MarkdownLink } from "../components/ChatMarkdown";
import { FileContextMenu } from "../components/FileContextMenu";
import { askConfirm, getState, showToast } from "../store";
import { FileTypeIcon, IconChevronDown, IconChevronRight, IconClose, IconCopy, IconFinder, IconFolder, IconRefresh, IconSearch, IconTerminal, IconUpload } from "../icons";
import { PlainText, PreviewActions, type ViewMode } from "./PreviewActions";
import { LazyCodeViewer } from "./codeViewer/LazyCodeViewer";
import { FileBreadcrumbs } from "./FileBreadcrumbs";
import { SheetView } from "./SheetView";
import { PreviewableImage } from "../components/ImageLightbox";

const EXTERNAL_REF_RE = /^[a-z][a-z0-9+.-]*:/i;

// Manual refresh generations persist for the page session, so closing and
// reopening a file tab keeps Markdown image URLs cache-busted instead of
// falling back to the browser's stale copy.
const refreshGenerations = new Map<string, number>();

type Entry = { name: string; kind: "dir" | "file"; sizeBytes: number; mtime?: string };
type Preview = {
  path: string;
  resolvedRel?: string;
  name: string;
  kind: "code" | "text" | "md" | "table" | "workbook" | "image" | "html" | "pdf" | "unsupported" | "missing" | "ambiguous";
  content?: string;
  truncated?: boolean;
  candidates?: string[];
  version: number;
};

type EditSession = {
  target: api.WorkspaceTarget;
  rel: string;
  key: string;
  eol: LineEnding;
  savedRaw: string;
  savedDraft: string;
  draft: string;
  mtimeNs: string | undefined;
  inFlight: Promise<boolean> | null;
  inFlightDraft: string | null;
  queued: boolean;
  queuedForce: boolean;
};

function dirOf(filePath: string): string {
  return filePath.includes("/") ? filePath.slice(0, filePath.lastIndexOf("/")) : "";
}

function resolveRelative(baseDir: string, ref: string): string {
  const trimmed = ref.trim();
  if (trimmed === "~" || trimmed.startsWith("~/")) return trimmed;
  const out = ref.startsWith("/") || baseDir === "" ? [] : baseDir.split("/");
  for (const seg of ref.split("/")) {
    if (seg === "" || seg === ".") continue;
    if (seg === "..") out.pop();
    else out.push(seg);
  }
  return (ref.startsWith("/") ? "/" : "") + out.join("/");
}

/** Decide whether `FilePreview` should fetch (and whether to preserve its view mode). */
export function planPreviewLoad(
  prev: { targetKey: string; revision: string },
  next: { active: boolean; targetKey: string; revision: string },
): "skip" | "load" | "reload" {
  if (!next.active && prev.targetKey === next.targetKey) return "skip";
  if (prev.targetKey !== next.targetKey) return "load";
  if (prev.revision !== next.revision) return "reload";
  return "skip";
}

/**
 * One file in its own panel tab: loads on mount and on refresh, keeps its view
 * mode. A relative link in rendered Markdown opens the target in another tab.
 */
/** A workspace Markdown file. Memoized on its inputs: `img` / `a` are component
 *  types, and fresh ones on every app-state tick (each keystroke in the
 *  composer) remounted every image and link, which reloaded and jumped. */
const MarkdownDoc = memo(function MarkdownDoc({
  root, scope, path: docPath, content, isExternal, onOpenFile, cacheBust,
}: {
  root: string;
  scope?: api.WorkspaceScope;
  path: string;
  content: string;
  isExternal: boolean;
  onOpenFile: (path: string) => void;
  cacheBust?: number;
}) {
  const mathPlugins = useMathPlugins(hasMathDelimiters(content));
  const remarkPlugins = useMemo(
    () => (mathPlugins ? [...GFM_PLUGINS, mathPlugins.remarkMath] : GFM_PLUGINS),
    [mathPlugins],
  );
  const rehypePlugins = useMemo(
    () => (mathPlugins ? [rehypeRaw, mathPlugins.rehypeKatex] : BASE_MD_REHYPE),
    [mathPlugins],
  );
  const components = useMemo(() => ({
    img: ({ src, alt }: { src?: string; alt?: string }) => {
      if (!src) return <img alt={alt || ""} />;
      const resolved = EXTERNAL_REF_RE.test(src)
        ? src
        : api.workspaceContentUrl(scope ?? root, resolveRelative(dirOf(docPath), src));
      return (
        <img
          src={bustPreviewAssetUrl(resolved, cacheBust ?? 0)}
          alt={alt || ""}
        />
      );
    },
    a: ({ href, title, children, node }: { href?: string; title?: string; children?: React.ReactNode } & ExtraProps) => {
      const localPath = localMarkdownPath(node);
      if (localPath !== undefined) {
        return <MarkdownLink localPath={localPath} title={title} onOpenFile={onOpenFile}>{children}</MarkdownLink>;
      }
      if (!href) return <>{children}</>;
      if (href.startsWith("#") || EXTERNAL_REF_RE.test(href)) {
        return <a href={href} title={title} target={EXTERNAL_REF_RE.test(href) ? "_blank" : undefined} rel="noreferrer">{children}</a>;
      }
      const pos = splitFilePathPosition(href);
      const target = resolveRelative(dirOf(docPath), pos.path);
      const cleanOpen = isExternal ? splitExternalTarget(target, root).absPath : target;
      const openPath = formatFilePathPosition({ path: cleanOpen, line: pos.line, endLine: pos.endLine });
      return <a href={api.workspaceContentUrl(scope ?? root, target)} title={title} onClick={(e) => { e.preventDefault(); onOpenFile(openPath); }}>{children}</a>;
    },
    table: ({ children }: { children?: React.ReactNode }) => <div className="md-table"><table>{children}</table></div>,
    pre: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
    code: MarkdownCode,
  }), [root, scope, docPath, isExternal, onOpenFile, cacheBust]);
  return (
    <div className="md-doc">
      <Markdown remarkPlugins={remarkPlugins} rehypePlugins={rehypePlugins} components={components} urlTransform={markdownUrlTransform}>{content}</Markdown>
    </div>
  );
});

const BASE_MD_REHYPE = [rehypeRaw];

export function FilePreview({
  root, scope, path: filePath, line, endLine, revealNonce = 0, onOpenFile, onNavigateFolder, allowNativeOpen = true, showFileMenu = false, active = true, revision = "", scrollScope = "", endAction,
}: {
  root: string;
  scope?: api.WorkspaceScope;
  path: string;
  line?: number;
  endLine?: number;
  revealNonce?: number;
  onOpenFile: (path: string) => void;
  onNavigateFolder?: (dirPath: string) => void;
  allowNativeOpen?: boolean;
  showFileMenu?: boolean;
  active?: boolean;
  revision?: string;
  scrollScope?: string;
  endAction?: ReactNode;
}) {
  const S = useStrings();
  const [preview, setPreview] = useState<Preview | null>(null);
  const [mode, setMode] = useState<ViewMode>("markdown");
  // dsh `TextTabState.wrap`: per-tab line-wrap preference, enabled by default.
  const [wrap, setWrap] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  // Workbooks fetch their own bytes; a refresh remounts the table to refetch.
  const [refreshKey, setRefreshKey] = useState(0);
  const [saveStatus, setSaveStatus] = useState<SaveStatus>("idle");
  const [saveError, setSaveError] = useState("");
  const seq = useRef(0);
  const loadedTargetRef = useRef("");
  const loadedRevisionRef = useRef("");
  const previewBodyRef = useRef<HTMLDivElement>(null);
  const mountedRef = useRef(true);
  const saveStatusRef = useRef<SaveStatus>("idle");
  const setStatus = useCallback((next: SaveStatus) => {
    saveStatusRef.current = next;
    if (mountedRef.current) setSaveStatus(next);
  }, []);
  const activeSessionRef = useRef<EditSession | null>(null);
  const debounceTimerRef = useRef<number | null>(null);
  const savedBadgeTimerRef = useRef<number | null>(null);
  const saveFailedMsgRef = useRef(S.files.saveFailed);
  saveFailedMsgRef.current = S.files.saveFailed;
  const saveConflictMsgRef = useRef(S.files.saveConflict);
  saveConflictMsgRef.current = S.files.saveConflict;

  const parsedPos = splitFilePathPosition(filePath);
  const cleanFilePath = parsedPos.path;
  const targetLine = line ?? parsedPos.line;
  const targetEndLine = endLine ?? parsedPos.endLine;
  const relative = scope && toWorkspaceRelative(cleanFilePath, scope.root.replaceAll("\\", "/"));
  const { targetRoot, targetRel, absPath: resolvedAbsPath, isExternal } = splitExternalTarget(relative || cleanFilePath, root);
  const target = !isExternal && scope ? scope : targetRoot;
  const targetKey = `${cleanFilePath}\0${typeof target === "string" ? target : target.binding}\0${targetRel}`;
  const lineRef = useRef(targetLine);
  lineRef.current = targetLine;

  const clearSaveTimers = useCallback(() => {
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    if (savedBadgeTimerRef.current !== null) {
      window.clearTimeout(savedBadgeTimerRef.current);
      savedBadgeTimerRef.current = null;
    }
  }, []);

  const resetSaveUi = useCallback(() => {
    clearSaveTimers();
    setStatus("idle");
    if (mountedRef.current) setSaveError("");
  }, [clearSaveTimers, setStatus]);

  const commitSave = useCallback((force = false): Promise<boolean> => {
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    const session = activeSessionRef.current;
    if (!session) return Promise.resolve(true);
    if (session.inFlight) {
      if (force || session.draft !== session.inFlightDraft) {
        session.queued = true;
        if (force) session.queuedForce = true;
      }
      return session.inFlight;
    }
    if (!force && session.draft === session.savedDraft) {
      if (saveStatusRef.current !== "idle") setStatus("idle");
      return Promise.resolve(true);
    }

    // Invalidate any earlier background GET so it cannot overwrite this save.
    seq.current += 1;

    const run = (async (): Promise<boolean> => {
      let nextForce = force;
      try {
        for (;;) {
          const draftToWrite = session.draft;
          const contentToWrite = applyLineEnding(draftToWrite, session.eol);
          if (!nextForce && draftToWrite === session.savedDraft) {
            if (activeSessionRef.current === session && saveStatusRef.current !== "idle") setStatus("idle");
            return true;
          }
          session.inFlightDraft = draftToWrite;
          session.queued = false;
          session.queuedForce = false;
          if (activeSessionRef.current === session) {
            setStatus("saving");
            if (mountedRef.current) setSaveError("");
          }
          const expected = nextForce ? undefined : session.mtimeNs;
          const res = await api.saveWorkspaceFile(session.target, session.rel, contentToWrite, expected);

          if (res.ok && res.data) {
            session.savedRaw = contentToWrite;
            session.savedDraft = draftToWrite;
            session.mtimeNs = res.data.mtime_ns;
            if (session.draft !== session.savedDraft || session.queued) {
              nextForce = session.queuedForce;
              continue;
            }
            if (activeSessionRef.current === session && mountedRef.current) {
              setStatus("saved");
              if (savedBadgeTimerRef.current !== null) window.clearTimeout(savedBadgeTimerRef.current);
              savedBadgeTimerRef.current = window.setTimeout(() => {
                savedBadgeTimerRef.current = null;
                if (mountedRef.current && saveStatusRef.current === "saved") setStatus("idle");
              }, 2000);
            }
            return true;
          }

          session.queued = false;
          session.queuedForce = false;
          const detail = (res.data as { detail?: string } | null)?.detail || saveFailedMsgRef.current;
          const isMtimeConflict = res.status === 409 && expected !== undefined && detail === "file changed on disk";
          if (activeSessionRef.current === session && mountedRef.current) {
            if (isMtimeConflict) {
              setStatus("conflict");
            } else {
              setStatus("error");
              setSaveError(detail);
              showToast(detail, 3500);
            }
          } else {
            showToast(isMtimeConflict ? saveConflictMsgRef.current : detail, 4000);
          }
          return false;
        }
      } finally {
        session.inFlight = null;
        session.inFlightDraft = null;
      }
    })();

    session.inFlight = run;
    return run;
  }, [setStatus]);

  const flushSave = useCallback(() => {
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    const session = activeSessionRef.current;
    if (!session || saveStatusRef.current === "conflict") return;
    if (session.draft !== session.savedDraft) {
      void commitSave(false);
    }
  }, [commitSave]);

  const handleEdit = useCallback((nextLf: string, composing = false) => {
    const session = activeSessionRef.current;
    if (!session) return;
    // Invalidate any in-flight background reload as soon as the user edits.
    seq.current += 1;
    session.draft = nextLf;
    setPreview((prev) => (prev ? { ...prev, content: nextLf } : prev));
    if (savedBadgeTimerRef.current !== null) {
      window.clearTimeout(savedBadgeTimerRef.current);
      savedBadgeTimerRef.current = null;
    }
    if (nextLf === session.savedDraft) {
      if (debounceTimerRef.current !== null) {
        window.clearTimeout(debounceTimerRef.current);
        debounceTimerRef.current = null;
      }
      if (!session.inFlight && saveStatusRef.current !== "conflict") {
        setStatus("idle");
      }
      return;
    }
    if (saveStatusRef.current === "conflict") return;
    setStatus("dirty");
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    if (composing) return;
    debounceTimerRef.current = window.setTimeout(() => {
      debounceTimerRef.current = null;
      void commitSave(false);
    }, AUTOSAVE_DEBOUNCE_MS);
  }, [commitSave, setStatus]);

  const handleSaveNow = useCallback(() => {
    if (saveStatusRef.current === "conflict") return;
    void commitSave(false);
  }, [commitSave]);

  /** `keepMode` is a refresh: same file, same view. `forceReset` bypasses the unchanged shortcut. */
  const load = useCallback(async (keepMode: boolean, forceReset = false) => {
    const name = cleanFilePath.includes("/") ? cleanFilePath.slice(cleanFilePath.lastIndexOf("/") + 1) : cleanFilePath;
    const targetKind = classifyPreviewTarget(name);
    const nonce = ++seq.current;
    const present = (p: Preview) => { if (nonce === seq.current) setPreview(p); };
    if (targetKind === "unsupported") {
      activeSessionRef.current = null;
      resetSaveUi();
      present({ path: cleanFilePath, name, kind: "unsupported", version: nonce });
      return;
    }
    if (targetKind === "image" || targetKind === "pdf" || targetKind === "workbook") {
      activeSessionRef.current = null;
      resetSaveUi();
      if (!isExternal) {
        const res = await api.resolveWorkspacePath(target, targetRel);
        if (nonce !== seq.current) return;
        if (res.ok && res.data) {
          if (res.data.resolved) {
            present({ path: cleanFilePath, resolvedRel: res.data.resolved, name, kind: targetKind, version: nonce });
            return;
          }
          if (res.data.candidates.length > 1) {
            present({ path: cleanFilePath, name, kind: "ambiguous", candidates: res.data.candidates, version: nonce });
            return;
          }
          if (res.data.candidates.length === 0) {
            present({ path: cleanFilePath, name, kind: "missing", version: nonce });
            return;
          }
        }
      }
      present({ path: cleanFilePath, name, kind: targetKind, version: nonce });
      return;
    }
    let activeRel = targetRel;
    let resp = await api.fetchWorkspacePreview(target, activeRel);
    if (nonce !== seq.current) return;
    if (!resp.ok && resp.status === 404 && !isExternal) {
      const resolved = await api.resolveWorkspacePath(target, targetRel);
      if (nonce !== seq.current) return;
      if (resolved.ok && resolved.data) {
        if (resolved.data.resolved) {
          activeRel = resolved.data.resolved;
          resp = await api.fetchWorkspacePreview(target, activeRel);
          if (nonce !== seq.current) return;
        } else if (resolved.data.candidates.length > 1) {
          activeSessionRef.current = null;
          resetSaveUi();
          present({ path: cleanFilePath, name, kind: "ambiguous", candidates: resolved.data.candidates, version: nonce });
          return;
        } else {
          activeSessionRef.current = null;
          resetSaveUi();
          present({ path: cleanFilePath, name, kind: "missing", version: nonce });
          return;
        }
      }
    }
    if (!resp.ok || !resp.data) {
      activeSessionRef.current = null;
      resetSaveUi();
      present({ path: cleanFilePath, name, kind: resp.status === 404 ? "missing" : "unsupported", version: nonce });
      return;
    }
    const existing = activeSessionRef.current;
    if (!forceReset && keepMode && existing?.key === targetKey) {
      const dirty = existing.draft !== existing.savedDraft;
      if (shouldSkipBackgroundReload({ dirty, saving: Boolean(existing.inFlight), status: saveStatusRef.current })) {
        return;
      }
    }
    const rawContent = resp.data.content || "";
    const truncated = !!resp.data.truncated;
    const unchangedReload =
      !forceReset
      && keepMode
      && !truncated
      && existing?.key === targetKey
      && rawContent === existing.savedRaw;
    if (unchangedReload) {
      existing.mtimeNs = resp.data.mtime_ns;
      return;
    }
    resetSaveUi();
    const eol = detectLineEnding(rawContent);
    const normalized = normalizeToLf(rawContent);
    activeSessionRef.current = truncated
      ? null
      : {
          target,
          rel: activeRel,
          key: targetKey,
          eol,
          savedRaw: rawContent,
          savedDraft: normalized,
          draft: normalized,
          mtimeNs: resp.data.mtime_ns,
          inFlight: null,
          inFlightDraft: null,
          queued: false,
          queuedForce: false,
        };
    if (!keepMode) {
      setMode(
        targetKind === "md"
          ? (lineRef.current || normalized.length > HIGHLIGHT_LIMIT ? "code" : "markdown")
          : targetKind === "html"
            ? "web"
            : targetKind === "table"
              ? "table"
            : targetKind === "code"
              ? "code"
              : "text",
      );
    }
    present({
      path: cleanFilePath,
      resolvedRel: activeRel !== targetRel ? activeRel : undefined,
      name,
      kind: targetKind,
      content: normalized,
      truncated,
      version: nonce,
    });
  }, [cleanFilePath, isExternal, target, targetRel, targetKey, resetSaveUi]);

  useEffect(() => {
    mountedRef.current = true;
    const onVisibility = () => {
      if (document.hidden) flushSave();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      mountedRef.current = false;
      document.removeEventListener("visibilitychange", onVisibility);
      clearSaveTimers();
      flushSave();
    };
  }, [clearSaveTimers, flushSave]);

  const prevActiveRef = useRef(active);
  useEffect(() => {
    if (prevActiveRef.current && !active) {
      flushSave();
    }
    prevActiveRef.current = active;
  }, [active, flushSave]);

  useEffect(() => {
    if (targetLine && preview?.kind === "md" && mode === "markdown") {
      setMode("code");
    }
  }, [targetLine, revealNonce, preview?.kind]);

  useEffect(() => {
    const action = planPreviewLoad(
      { targetKey: loadedTargetRef.current, revision: loadedRevisionRef.current },
      { active, targetKey, revision },
    );
    if (action === "skip") return;
    if (action === "reload") {
      const session = activeSessionRef.current;
      const dirty = Boolean(session && session.draft !== session.savedDraft);
      if (shouldSkipBackgroundReload({ dirty, saving: Boolean(session?.inFlight), status: saveStatusRef.current })) {
        loadedRevisionRef.current = revision;
        return;
      }
    } else if (loadedTargetRef.current && loadedTargetRef.current !== targetKey) {
      flushSave();
    }
    loadedTargetRef.current = targetKey;
    loadedRevisionRef.current = revision;
    void load(action === "reload");
  }, [active, targetKey, revision, load, flushSave]);

  const resolvedModes: ViewMode[] = !preview ? []
    : preview.kind === "md" ? ["markdown", "code", "text"]
    : preview.kind === "html" ? ["web", "code", "text"]
    : preview.kind === "table" ? ["table", "code", "text"]
    : preview.kind === "code" ? ["code", "text"]
    : preview.kind === "text" ? ["text", "code"]
    : [];
  const resolvedView: ViewMode | null = resolvedModes.includes(mode) ? mode : (resolvedModes[0] ?? null);
  const bodyScrollsDirectly =
    !!preview
    && resolvedView !== "code"
    && resolvedView !== "text"
    && resolvedView !== "web"
    && resolvedView !== "table"
    && preview.kind !== "pdf"
    && preview.kind !== "workbook";

  useRememberScroll(previewBodyRef, {
    scrollKey: previewScrollKey(scrollScope, targetKey, resolvedView ?? preview?.kind ?? "body"),
    active,
    ready: bodyScrollsDirectly,
    contentToken: preview ? `${preview.version}:${resolvedView ?? preview.kind}` : "",
  });

  const cleanWorkspaceRoot = (scope?.root ?? root).replace(/[\\/]+$/, "");
  const workspaceName = cleanWorkspaceRoot.split(/[\\/]/).at(-1) || cleanWorkspaceRoot || "Workspace";

  if (!preview) {
    return (
      <div className="ws-browser">
        <div className="ws-preview-bar">
          <FileBreadcrumbs
            scope={!isExternal ? scope : undefined}
            projectName={workspaceName}
            relativePath={!isExternal ? targetRel : cleanFilePath}
            onNavigateFolder={onNavigateFolder}
            onOpenFile={onOpenFile}
            renderCurrentFile={(label) => label}
          />
          {endAction && <div className="pv-actions">{endAction}</div>}
        </div>
        <div className="ws-preview-body">
          <p className="ws-muted">{S.common.loading}</p>
        </div>
      </div>
    );
  }

  const effectiveRel = preview.resolvedRel ?? targetRel;
  const effectiveAbsPath = preview.resolvedRel && !isExternal
    ? splitExternalTarget(preview.resolvedRel, root).absPath
    : resolvedAbsPath;
  const baseSrc = api.workspaceContentUrl(target, effectiveRel);
  const src = preview.version > 1 ? `${baseSrc}&_v=${preview.version}` : baseSrc;
  const dl = api.workspaceContentUrl(target, effectiveRel, true);
  const absPath = expandHomePath(isExternal ? preview.path : effectiveAbsPath, getState().serverHome);
  const hasText = preview.content !== undefined;
  const modes = resolvedModes;
  const view = resolvedView;
  const supportsWrap = view === "code" || view === "text";
  const canEdit = isViewEditable(view, preview.truncated);
  const saveBadge =
    saveStatus === "dirty" ? S.files.saveUnsaved
    : saveStatus === "saving" ? S.files.saveSaving
    : saveStatus === "saved" ? S.files.saveSaved
    : null;
  const handleMode = (nextMode: ViewMode) => {
    flushSave();
    setMode(nextMode);
  };
  const cacheBust = Math.max(refreshKey, refreshGenerations.get(targetKey) ?? 0);
  const reloadFromDisk = () => {
    clearSaveTimers();
    const next = cacheBust + 1;
    refreshGenerations.set(targetKey, next);
    setRefreshing(true);
    setRefreshKey(next);
    void load(true, true).finally(() => setRefreshing(false));
  };
  const refresh = () => {
    const session = activeSessionRef.current;
    const dirty = Boolean(session && (session.draft !== session.savedDraft || session.inFlight));
    if (dirty && saveStatusRef.current !== "conflict" && saveStatusRef.current !== "error") {
      setRefreshing(true);
      void commitSave(false).then((ok) => {
        if (ok) reloadFromDisk();
        else setRefreshing(false);
      });
      return;
    }
    reloadFromDisk();
  };
  const crumbPath = !isExternal ? effectiveRel : preview.path;
  const fileExists = preview.kind !== "missing" && preview.kind !== "ambiguous";
  return (
    <div className="ws-browser">
      <div className="ws-preview-bar">
        <FileBreadcrumbs
          scope={!isExternal ? scope : undefined}
          projectName={workspaceName}
          relativePath={crumbPath}
          onNavigateFolder={onNavigateFolder}
          onOpenFile={onOpenFile}
          renderCurrentFile={(label) => (
            fileExists && showFileMenu && (typeof target !== "string" || allowNativeOpen) ? (
              <FileContextMenu
                path={effectiveRel}
                source={{ target, path: effectiveRel }}
                canOpenHost={allowNativeOpen}
                onOpenSidebar={() => onOpenFile(effectiveRel)}
              >
                <span className="ws-crumb-file-trigger" tabIndex={0}>{label}</span>
              </FileContextMenu>
            ) : label
          )}
        />
        {saveBadge && (
          <span className={`pv-save-status ${saveStatus}`} role="status" aria-live="polite">
            {saveBadge}
          </span>
        )}
        <PreviewActions
          modes={modes}
          mode={view ?? "code"}
          onMode={handleMode}
          wrap={supportsWrap ? wrap : undefined}
          onToggleWrap={supportsWrap ? () => setWrap((v) => !v) : undefined}
          onRefresh={refresh}
          refreshing={refreshing}
          absPath={allowNativeOpen && fileExists ? absPath : undefined}
          downloadHref={fileExists ? dl : undefined}
          downloadName={preview.name}
          endAction={endAction}
        />
      </div>
      {saveStatus === "conflict" && (
        <div className="pv-save-banner conflict" role="alert">
          <span>{S.files.saveConflict}</span>
          <div className="pv-save-banner-actions">
            <button type="button" className="pv-banner-btn" onClick={reloadFromDisk}>{S.files.reloadFromDisk}</button>
            <button type="button" className="pv-banner-btn danger" onClick={() => void commitSave(true)}>{S.files.overwriteSave}</button>
          </div>
        </div>
      )}
      {saveStatus === "error" && (
        <div className="pv-save-banner error" role="alert">
          <span>{saveError || S.files.saveFailed}</span>
          <div className="pv-save-banner-actions">
            <button type="button" className="pv-banner-btn" onClick={() => void commitSave(false)}>{S.files.retrySave}</button>
          </div>
        </div>
      )}
      <div ref={previewBodyRef} className={"ws-preview-body" + (view === "code" || view === "text" ? " source" : "")
        + (view === "table" || preview.kind === "workbook" ? " sheet" : "")
        + (view === "web" || preview.kind === "pdf" ? " frame" : "")}>
        {preview.kind === "image" && <PreviewableImage className="ws-preview-img" src={src} alt={preview.name} />}
        {preview.kind === "pdf" && <iframe key={preview.version} src={src} title={preview.name} />}
        {preview.kind === "workbook" && <SheetView key={`${refreshKey}:${preview.version}`} name={preview.name} src={src} />}
        {view === "table" && hasText && (
          <SheetView name={preview.name} text={preview.content} truncated={preview.truncated} />
        )}
        {view === "web" && hasText && (
          <iframe key={preview.version} srcDoc={preview.content} title={preview.name} sandbox="allow-scripts" />
        )}
        {view === "markdown" && (
          <MarkdownDoc root={targetRoot} scope={!isExternal ? scope : undefined} path={effectiveRel} content={preview.content || ""} isExternal={isExternal} onOpenFile={onOpenFile} cacheBust={cacheBust} />
        )}
        {view === "code" && (
          <LazyCodeViewer
            key={targetKey}
            code={preview.content || ""}
            filename={preview.name}
            wrap={wrap}
            editable={canEdit}
            onChange={canEdit ? handleEdit : undefined}
            onSave={canEdit ? handleSaveNow : undefined}
            onBlur={canEdit ? flushSave : undefined}
            revealLine={targetLine}
            revealEndLine={targetEndLine}
            revealNonce={revealNonce}
            active={active}
            scrollKey={previewScrollKey(scrollScope, targetKey, "code")}
          />
        )}
        {view === "text" && (
          <PlainText
            key={targetKey}
            text={preview.content || ""}
            label={preview.name}
            wrap={wrap}
            editable={canEdit}
            onChange={canEdit ? handleEdit : undefined}
            onSave={canEdit ? handleSaveNow : undefined}
            onBlur={canEdit ? flushSave : undefined}
            revealLine={targetLine}
            revealNonce={revealNonce}
            active={active}
            scrollKey={previewScrollKey(scrollScope, targetKey, "text")}
          />
        )}
        {preview.truncated && view && <p className="ws-trunc">{S.files.previewTruncated}</p>}
        {preview.kind === "unsupported" && <p className="ws-muted">{S.files.previewUnsupported}</p>}
        {preview.kind === "missing" && <p className="ws-muted">{S.files.previewNotFound(preview.path)}</p>}
        {preview.kind === "ambiguous" && preview.candidates && (
          <div className="pv-candidates">
            <p className="pv-candidates-title">{S.files.previewMultipleMatches(preview.path)}</p>
            <div className="pv-candidates-list">
              {preview.candidates.map((cand) => (
                <button
                  key={cand}
                  type="button"
                  className="pv-candidate-btn"
                  onClick={() => onOpenFile(formatFilePathPosition({ path: cand, line: targetLine, endLine: targetEndLine }))}
                >
                  <FileTypeIcon path={cand} size={15} />
                  <span>{cand}</span>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

type DirectoryProps = {
  scope: api.WorkspaceScope;
  path: string;
  active: boolean;
  expanded: string[];
  selected: string;
  currentFile: string | null;
  revealDir: string | null;
  onCurrentRow: (row: HTMLButtonElement | null) => void;
  onRevealDirRow: (row: HTMLButtonElement | null) => void;
  revision: string;
  toggle: (path: string) => void;
  onOpenFile: (path: string) => void;
};

function DirectoryChildren(props: DirectoryProps) {
  const { scope, path, active, expanded, selected, currentFile, revealDir, onCurrentRow, onRevealDirRow, revision, toggle, onOpenFile } = props;
  const S = useStrings();
  const [entries, setEntries] = useState<Entry[] | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!active) return;
    const request = new AbortController();
    void api.fetchWorkspaceFiles(scope, path, request.signal).then(({ ok, data }) => {
      if (request.signal.aborted) return;
      setFailed(!ok);
      if (ok) setEntries(data.entries);
    });
    return () => request.abort();
  }, [scope, path, active, revision]);
  if (failed) return <p className="ws-err">{S.files.loadFailed}</p>;
  if (!entries) return <p className="ws-muted">{S.common.loading}</p>;
  if (!entries.length) return <p className="ws-muted">{S.files.empty}</p>;
  return (
    <ul className="ws-tree-level">
      {entries.map((entry) => {
        const child = joinWorkspacePath(path, entry.name);
        const directory = entry.kind === "dir";
        const open = directory && expanded.includes(child);
        const current = !directory && child === currentFile;
        const isRevealDir = directory && child === revealDir;
        return (
          <li key={child}>
            <div className={"ws-tree-row" + (current || directory && selected === child ? " selected" : "")}>
              <FileContextMenu path={child} source={{ target: scope, path: child }} canOpenHost={true}
                               directory={directory} onOpenSidebar={() => onOpenFile(child)}>
                <button type="button" className="ws-row" ref={active && current ? onCurrentRow : (active && isRevealDir ? onRevealDirRow : undefined)}
                        title={child} aria-expanded={directory ? open : undefined} aria-current={current ? true : undefined}
                        onClick={() => directory ? toggle(child) : onOpenFile(child)}>
                  <span className="ws-tree-caret" aria-hidden="true">
                    {directory && (open ? <IconChevronDown /> : <IconChevronRight />)}
                  </span>
                  <span className="ws-row-icon"><FileTypeIcon path={entry.name} kind={directory ? "folder" : undefined} size={16} /></span>
                  <span className="ws-row-name">{entry.name}</span>
                  {!directory && <span className="ws-row-meta">{fmtFileSize(entry.sizeBytes)}</span>}
                </button>
              </FileContextMenu>
              {!directory && <a className="ws-row-dl" href={api.workspaceContentUrl(scope, child, true)} download={entry.name}
                                title={S.files.download} aria-label={`${S.files.download}: ${entry.name}`}>↓</a>}
            </div>
            {open && <DirectoryChildren {...props} path={child} />}
          </li>
        );
      })}
    </ul>
  );
}

/** One tree for a scoped session, shared by the Files page and its previews. */
export function WorkspaceBrowser({
  scope, accountId, active, revision, currentFile, focusFolder, projectDir, onOpenFile,
}: {
  scope: api.WorkspaceScope;
  accountId: string;
  active: boolean;
  revision: string;
  currentFile: string | null;
  focusFolder?: { path: string; nonce: number } | null;
  projectDir: string;
  onOpenFile: (path: string) => void;
}) {
  const S = useStrings();
  const { root } = scope;
  const storageKey = "ag_workspace_tree:" + JSON.stringify([accountId, scope.session_id, scope.binding]);
  const [expanded, setExpanded] = useState<string[]>(() => {
    try {
      const value = JSON.parse(localStorage.getItem(storageKey) ?? "[]");
      return Array.isArray(value) ? value.filter((path): path is string => typeof path === "string").slice(0, 128) : [];
    } catch { return []; }
  });
  const [path, setPath] = useState(() => {
    try { return localStorage.getItem(`${storageKey}:selection`) || ""; } catch { return ""; }
  });
  const [uploading, setUploading] = useState(false);
  const [reloadTick, setReloadTick] = useState(0);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<{ paths: string[]; truncated: boolean; failed?: boolean } | null>(null);
  const [reveal, setReveal] = useState<string | null>(null);
  const [revealDir, setRevealDir] = useState<string | null>(null);
  const lastFocusNonce = useRef<number>(0);
  const currentRow = useRef<HTMLButtonElement>(null);
  const searchInput = useRef<HTMLInputElement>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  useEffect(() => {
    try { localStorage.setItem(storageKey, JSON.stringify(expanded)); } catch { /* in-memory tree still works */ }
  }, [storageKey, expanded]);
  useEffect(() => {
    try { localStorage.setItem(`${storageKey}:selection`, path); } catch { /* in-memory selection still works */ }
  }, [storageKey, path]);
  useEffect(() => {
    const list = scroll.current;
    const tree = content.current;
    if (!active || !list || !tree || query.trim() || currentFile || revealDir || focusFolder) return;
    let offset = 0;
    try { offset = Number(localStorage.getItem(`${storageKey}:scroll`)) || 0; } catch { return; }
    if (!offset) return;
    const observer = new ResizeObserver(() => {
      if (list.scrollHeight - list.clientHeight < offset) return;
      list.scrollTop = offset;
      observer.disconnect();
    });
    observer.observe(tree);
    const release = () => observer.disconnect();
    list.addEventListener("wheel", release, { once: true, passive: true });
    list.addEventListener("pointerdown", release, { once: true });
    return () => {
      release();
      list.removeEventListener("wheel", release);
      list.removeEventListener("pointerdown", release);
    };
  }, [storageKey, active, query, currentFile, revealDir, focusFolder]);
  const locateFile = useCallback((file: string) => {
    setExpanded((previous) => expandWorkspaceAncestors(previous, file));
    setReveal(file);
  }, []);
  useLayoutEffect(() => {
    if (!active || !currentFile) return;
    setQuery("");
    setResults(null);
    locateFile(currentFile);
  }, [active, currentFile, locateFile]);
  // Lazy ancestor requests may finish after the tab change. Scroll only when
  // the selected row actually mounts, and only once for this reveal.
  const onCurrentRow = useCallback((row: HTMLButtonElement | null) => {
    currentRow.current = row;
    if (!row || reveal !== currentFile || !reveal) return;
    row.scrollIntoView({ block: "nearest", inline: "nearest" });
    setReveal(null);
  }, [reveal, currentFile]);
  const onRevealDirRow = useCallback((row: HTMLButtonElement | null) => {
    if (!row || !revealDir) return;
    row.scrollIntoView({ block: "center", inline: "nearest" });
    setRevealDir(null);
  }, [revealDir]);
  useLayoutEffect(() => {
    if (!active || !focusFolder || focusFolder.nonce === lastFocusNonce.current) return;
    lastFocusNonce.current = focusFolder.nonce;
    setQuery("");
    setResults(null);
    setReveal(null);
    const dir = focusFolder.path;
    setPath(dir);
    if (!dir) {
      setRevealDir(null);
      if (scroll.current) scroll.current.scrollTop = 0;
      return;
    }
    setExpanded((previous) => expandWorkspaceAncestors(previous, `${dir}/_`));
    setRevealDir(dir);
  }, [active, focusFolder]);
  useEffect(() => {
    const list = scroll.current;
    if (!list || !active || !currentFile || query.trim()) return;
    let width = list.clientWidth;
    let height = list.clientHeight;
    const observer = new ResizeObserver(() => {
      const nextWidth = list.clientWidth;
      const nextHeight = list.clientHeight;
      if (nextWidth === width && nextHeight === height) return;
      width = nextWidth;
      height = nextHeight;
      currentRow.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
    });
    observer.observe(list);
    return () => observer.disconnect();
  }, [active, currentFile, query]);
  const clearSearch = () => {
    setQuery("");
    setResults(null);
    if (currentFile) locateFile(currentFile);
  };
  useEffect(() => {
    if (!active || !query.trim()) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      void api.searchWorkspaceFiles(scope, query.trim(), controller.signal).then(({ ok, data }) => {
        if (!controller.signal.aborted) setResults(ok && data ? data : { paths: [], truncated: false, failed: true });
      });
    }, 180);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [active, scope, query, revision, reloadTick]);

  const doUpload = (files: File[], destination: string) => {
    setUploading(true);
    void (async () => {
      try {
        for (const file of files) {
          const up = await api.uploadWorkspaceFile(file, scope, destination);
          if (!up.ok) showToast(S.chat.uploadFailed(file.name, up.data?.detail), 5000);
        }
        showToast(S.files.uploaded);
        setReloadTick((t) => t + 1);
      } finally {
        setUploading(false);
      }
    })();
  };

  const onUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? [...e.target.files] : [];
    e.target.value = "";
    if (!files.length) return;
    const target = path;
    const { ok, data } = await api.fetchWorkspaceFiles(scope, target);
    if (!ok) { showToast(S.files.loadFailed); return; }
    const existing = new Set((data.entries as Entry[]).map((x) => x.name));
    const clashes = files.filter((f) => existing.has(f.name)).map((f) => f.name);
    if (clashes.length) {
      askConfirm({
        title: S.files.overwriteTitle,
        msg: S.files.overwriteConfirm(clashes.length) + "\n" + clashes.join("\n"),
        okLabel: S.files.upload,
        onOk: () => doUpload(files, target),
      });
    } else doUpload(files, target);
  };
  const cleanRoot = root.replace(/[\\/]+$/, "");
  const label = cleanRoot.split(/[\\/]/).at(-1) || root;
  const parent = cleanRoot.slice(0, -(label.length + 1));

  return (
    <div className="ws-browser">
      <div className="ws-toolbar">
        <button type="button" className="ws-crumb ws-crumb-root ws-scope-title" title={root} onClick={() => setPath("")}>
          <FileTypeIcon kind="folder" size={14} />
          <span><strong>{label}{projectDir && projectDir !== root ? ` · ${S.files.boundWorktree}` : ""}</strong>
            <small>{parent && (parent + (path ? ` · ${path}` : ""))}</small></span>
        </button>
        <span className="ws-toolbar-grow" />
        <button type="button" className="ws-tool" title={S.files.refresh} aria-label={S.files.refresh}
                onClick={() => setReloadTick((t) => t + 1)}>
          <IconRefresh />
        </button>
        <label className={"ws-tool" + (uploading ? " busy" : "")} title={uploading ? S.files.uploading : S.files.upload}
               aria-label={S.files.upload}>
          <input type="file" multiple hidden disabled={uploading} onChange={onUpload} />
          <IconUpload />
        </label>
        <OpenFolderButton dir={path ? cleanRoot + "/" + path : root} />
      </div>
      <div className="ws-search-field">
        <span className="ws-search-icon" aria-hidden="true"><IconSearch /></span>
        <input ref={searchInput} type="search" className="ws-search" placeholder={S.files.searchNames} aria-label={S.files.searchNames}
               value={query} maxLength={160} autoComplete="off" spellCheck={false}
               onChange={(event) => { setQuery(event.currentTarget.value); setResults(null); }}
               onKeyDown={(event) => {
                 if (event.key !== "Escape" || !query || event.nativeEvent.isComposing) return;
                 event.preventDefault();
                 event.stopPropagation();
                 clearSearch();
               }} />
        {query && <button type="button" className="ws-tool ws-search-clear" aria-label={S.files.clearSearch} title={S.files.clearSearch}
                          onClick={() => { clearSearch(); searchInput.current?.focus(); }}><IconClose /></button>}
      </div>
      <div className="ws-list" ref={scroll} onScroll={(e) => {
        if (active && e.currentTarget.clientHeight > 0 && !query.trim()) {
          try { localStorage.setItem(`${storageKey}:scroll`, String(e.currentTarget.scrollTop)); } catch { /* session remains usable */ }
        }
      }}>
        <div ref={content} hidden={!!query.trim()}>
          <DirectoryChildren scope={scope} path="" active={active && !query.trim()} expanded={expanded} selected={path}
                             currentFile={currentFile} revealDir={revealDir}
                             onCurrentRow={onCurrentRow} onRevealDirRow={onRevealDirRow}
                             revision={`${revision}:${reloadTick}`} onOpenFile={onOpenFile} toggle={(next) => {
              const opens = !expanded.includes(next);
              setExpanded((value) => toggleWorkspaceDirectory(value, next).slice(0, 128));
              setPath(opens ? next : "");
            }} />
        </div>
        {query.trim() && (
          <div className="ws-search-results">
            {!results ? <p className="ws-muted">{S.common.loading}</p> : results.failed ? <p className="ws-err">{S.files.loadFailed}</p> : (
              <>
                {!results.paths.length && <p className="ws-muted">{S.files.empty}</p>}
                {results.truncated && <p className="ws-muted">{S.files.searchLimited}</p>}
                {results.paths.map((match) => {
                  const open = () => { clearSearch(); onOpenFile(match); };
                  return <FileContextMenu key={match} path={match} source={{ target: scope, path: match }}
                                          canOpenHost={true} onOpenSidebar={open}>
                    <button type="button" className="ws-row" title={match} onClick={open}>
                      <span className="ws-tree-caret" aria-hidden="true" /><FileTypeIcon path={match} size={16} />
                      <span className="ws-row-name">{match}</span>
                    </button>
                  </FileContextMenu>;
                })}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

const APP_CHOICE_KEY = "ag_open_in_app";
let appsCache: Promise<api.OpenApp[]> | null = null;
function loadApps(): Promise<api.OpenApp[]> {
  appsCache ??= api.fetchOpenApps().then(({ ok, data }) => (ok && data ? data.apps : []));
  return appsCache;
}

/** The app's own icon from the gateway; a glyph by kind when it has none. */
function AppIcon({ app }: { app: api.OpenApp }) {
  const [failed, setFailed] = useState(false);
  if (failed) return app.kind === "terminal" ? <IconTerminal /> : app.kind === "files" ? <IconFinder /> : <IconFolder />;
  return <img className="ws-app-icon" src={api.openAppIconUrl(app.id)} alt="" draggable={false} onError={() => setFailed(true)} />;
}

/**
 * dsh's open-in-app split button for the folder on screen: the main half opens
 * it in the last app picked (Finder at first); the chevron lists every
 * installed file manager, editor and terminal, with "copy path" below them.
 */
function OpenFolderButton({ dir }: { dir: string }) {
  const S = useStrings();
  const [apps, setApps] = useState<api.OpenApp[]>([]);
  const [choice, setChoice] = useState(() => localStorage.getItem(APP_CHOICE_KEY) || "finder");
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => { void loadApps().then(setApps); }, []);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("mousedown", onDown); document.removeEventListener("keydown", onKey); };
  }, [open]);
  const preferred = apps.find((a) => a.id === choice) ?? apps[0];
  const launch = (app: api.OpenApp) => {
    setOpen(false);
    void api.openPathApi(dir, app.id).then(({ ok }) => {
      if (!ok) { showToast(S.chat.openFailed, 2500); return; }
      localStorage.setItem(APP_CHOICE_KEY, app.id);
      setChoice(app.id);
    });
  };
  const copy = () => {
    setOpen(false);
    void navigator.clipboard.writeText(dir).then(() => showToast(S.common.copied));
  };
  const icon = (a: api.OpenApp) => <AppIcon app={a} />;
  const groups = (["files", "editor", "terminal"] as const)
    .map((kind) => apps.filter((a) => a.kind === kind))
    .filter((g) => g.length);
  return (
    <div className="ws-open" ref={ref}>
      <button type="button" className="ws-open-main" disabled={!preferred} title={preferred ? S.files.openIn(preferred.name) : ""}
              aria-label={preferred ? S.files.openIn(preferred.name) : ""} onClick={() => preferred && launch(preferred)}>
        {preferred ? icon(preferred) : <IconFinder />}
      </button>
      <button type="button" className={"ws-open-more" + (open ? " on" : "")} aria-haspopup="menu" aria-expanded={open}
              title={S.files.openInMore} aria-label={S.files.openInMore} onClick={() => setOpen((v) => !v)}>
        <IconChevronDown />
      </button>
      {open && (
        <div className="ws-open-menu" role="menu">
          <p className="ws-open-path" title={dir}><bdi dir="ltr">{dir}</bdi></p>
          {groups.map((g, gi) => (
            <div key={gi} className="ws-open-group">
              {g.map((a) => (
                <button key={a.id} type="button" role="menuitem" className={"ws-open-item" + (a.id === preferred?.id ? " on" : "")}
                        onClick={() => launch(a)}>
                  {icon(a)}<span>{a.name}</span>
                </button>
              ))}
            </div>
          ))}
          <div className="ws-open-group">
            <button type="button" role="menuitem" className="ws-open-item" onClick={copy}>
              <IconCopy /><span>{S.files.copyFolderPath}</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
