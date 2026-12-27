import * as ContextMenu from "@radix-ui/react-context-menu";
import { lazy, Suspense, useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import {
  FileTypeIcon, IconClose, IconCompass, IconDiff, IconExitFullscreen, IconFileTree, IconFullscreen, IconGlobe, IconPlus, IconSidebarRight, IconSubagent, IconTerminal,
} from "../icons";
import { useStrings } from "../i18n";
import { isAbsOrHomePath, toWorkspaceRelative } from "../lib/filePath";
import { FileContextMenu, panelFileResource } from "../components/FileContextMenu";
import { browserTabLabel, inDesktopShell } from "../lib/browserUrl";
import { baseName, closeTabShortcut, isCloseTabKey, tabsToClose, type PanelTab } from "../lib/panelTabs";
import { previewScrollKey } from "../lib/previewScroll";
import { BrowserView } from "./BrowserView";
import { DiffView } from "./DiffView";
import { SkillPane } from "./SkillPane";
import { TerminalView } from "./TerminalView";
import { SubagentThreadPane } from "../components/SubagentThreadView";
import { clampWidth, PANEL_MIN, resolveTreeLayout } from "./panelWidth";
import type { FilesPanelState } from "./useFilesPanel";

// The browser renders Markdown with raw HTML and KaTeX (~600 kB with their
// parsers). Importing it statically made every page load fetch that before the
// panel was ever opened, which defeated the lazy ChatMarkdown in the chat.
const WorkspaceBrowser = lazy(() => import("./WorkspaceBrowser").then((m) => ({ default: m.WorkspaceBrowser })));
const FilePreview = lazy(() => import("./WorkspaceBrowser").then((m) => ({ default: m.FilePreview })));

function TabLabel({ tab }: { tab: PanelTab }) {
  const S = useStrings();
  if (tab.kind === "files") return <><FileTypeIcon kind="folder" size={15} />{S.files.title}</>;
  if (tab.kind === "guide") return <><IconCompass />{S.files.guideTitle}</>;
  if (tab.kind === "file") return <><FileTypeIcon path={tab.path} size={15} />{baseName(tab.path)}</>;
  if (tab.kind === "review") return <><IconDiff />{S.files.reviewTitle(tab.turn)}</>;
  if (tab.kind === "skill") return <><FileTypeIcon kind="markdown" size={15} />/{tab.name}</>;
  if (tab.kind === "browser") return <><IconGlobe />{tab.url || tab.title ? browserTabLabel(tab.url, tab.title) : S.browser.newTab}</>;
  if (tab.kind === "subagent") return <><IconSubagent />{tab.label || tab.agentId}</>;
  return <><IconTerminal />{S.terminal.title(tab.ordinal)}</>;
}

function tabTitle(tab: PanelTab): string | undefined {
  if (tab.kind === "file") return tab.path;
  if (tab.kind === "skill") return tab.name;
  if (tab.kind === "browser") return tab.url || undefined;
  if (tab.kind === "subagent") return tab.label ? `${tab.label} (${tab.agentId})` : tab.agentId;
  return undefined;
}

/** Width of the strip's fade at a hidden side; mirrors the stylesheet. */
const STRIP_FADE = 24;

/** dsh's chip box: a mouse wheel scrolls the row sideways, the active chip is
 *  kept in view, and only a side that actually hides chips fades. */
function useTabStrip(active: string, tabs: PanelTab[]) {
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const apply = () => {
      const start = el.scrollLeft > 1;
      const end = el.scrollLeft + el.clientWidth < el.scrollWidth - 1;
      if (start || end) el.dataset.scroll = [start && "start", end && "end"].filter(Boolean).join(" ");
      else delete el.dataset.scroll;
    };
    // A vertical wheel has nowhere to go in a one-row strip; trackpads already
    // send deltaX and are left alone.
    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) <= Math.abs(e.deltaX) || el.scrollWidth <= el.clientWidth) return;
      e.preventDefault();
      el.scrollLeft += e.deltaY;
    };
    apply();
    el.addEventListener("scroll", apply, { passive: true });
    el.addEventListener("wheel", onWheel, { passive: false });
    const ro = new ResizeObserver(apply);
    ro.observe(el);
    return () => {
      el.removeEventListener("scroll", apply);
      el.removeEventListener("wheel", onWheel);
      ro.disconnect();
    };
  }, []);

  useLayoutEffect(() => {
    const el = box.current;
    const chip = el?.querySelector<HTMLElement>(".pt-tab.active");
    if (!el || !chip) return;
    const bounds = el.getBoundingClientRect();
    const rect = chip.getBoundingClientRect();
    if (rect.left < bounds.left) el.scrollLeft += rect.left - bounds.left - STRIP_FADE;
    else if (rect.right > bounds.right) el.scrollLeft += rect.right - bounds.right + STRIP_FADE;
  }, [active, tabs]);

  return box;
}

/** dsh's guide: a muted compass over one card per page type. Picking a card
 *  turns this tab into that page, so the start page is a doorway, not a page
 *  that stays open. */
function GuidePage({ panel }: { panel: FilesPanelState }) {
  const S = useStrings();
  const cards = [
    { id: "files", icon: <FileTypeIcon kind="folder" size={22} />, title: S.files.guideFiles, desc: S.files.guideFilesDesc, pick: panel.pickFiles },
    ...(panel.canTerminal
      ? [{ id: "terminal", icon: <IconTerminal />, title: S.terminal.newTerminal, desc: S.terminal.guideDesc, pick: panel.pickTerminal }]
      : []),
    { id: "browser", icon: <IconGlobe />, title: S.files.guideBrowser, desc: S.files.guideBrowserDesc, pick: panel.pickBrowser },
  ];
  return (
    <div className="pg-guide">
      <span className="pg-hero" aria-hidden="true"><IconCompass /></span>
      {cards.map((c) => (
        <button key={c.id} type="button" className="pg-entry" data-guide-entry={c.id} onClick={c.pick}>
          <span className="pg-entry-icon">{c.icon}</span>
          <span className="pg-entry-text">
            <span className="pg-entry-title">{c.title}</span>
            <span className="pg-entry-desc">{c.desc}</span>
          </span>
        </button>
      ))}
    </div>
  );
}

export function FilesPanel({
  root, panel, onInsertReview, onSendReview,
}: {
  root: string;
  panel: FilesPanelState;
  onInsertReview?: (text: string) => void;
  onSendReview?: (text: string) => boolean;
}) {
  const S = useStrings();
  const shown = panel.open;
  const panelRef = useRef<HTMLElement>(null);
  const strip = useTabStrip(panel.active, panel.tabs);
  const treeId = useId();
  const treeToggle = useRef<HTMLButtonElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const [contentWidth, setContentWidth] = useState(0);
  const [dragWidth, setDragWidth] = useState<number | null>(null);
  const drag = useRef<{ x: number; width: number; final: number } | null>(null);
  const [dragPanelWidth, setDragPanelWidth] = useState<number | null>(null);
  const panelDrag = useRef<{ x: number; width: number; final: number; pointerId: number } | null>(null);
  const [showTree, setShowTree] = useState(false);
  const [localFocusFolder, setLocalFocusFolder] = useState<{ path: string; nonce: number } | null>(null);
  const navigateFolder = (dirPath: string) => {
    setShowTree(true);
    if (panel.focusTreeFolder) panel.focusTreeFolder(dirPath);
    else setLocalFocusFolder((prev) => ({ path: dirPath, nonce: (prev?.nonce ?? 0) + 1 }));
  };
  const activeFocusFolder = panel.focusFolder ?? localFocusFolder;
  const activeTab = panel.tabs.find((tab) => tab.key === panel.active);
  const onPreview = activeTab?.kind === "file";
  const onFiles = panel.active === "files";
  const sideTree = onPreview && Boolean(panel.scope) && showTree;
  useLayoutEffect(() => {
    const el = content.current;
    if (!shown || !sideTree || !el) return;
    const measure = () => setContentWidth(el.clientWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [shown, sideTree]);
  const treeLayout = resolveTreeLayout(contentWidth, dragWidth ?? panel.treeWidth);
  const currentFile = activeTab?.kind === "file" && panel.scope
    ? toWorkspaceRelative(activeTab.path, panel.scope.root.replaceAll("\\", "/")) : null;
  const treeLabel = showTree ? S.files.hideTree : S.files.showTree;
  const closeTabLabel = closeTabShortcut(inDesktopShell());

  const closeFocusedTab = useCallback((): boolean => {
    const aside = panelRef.current;
    const activeEl = document.activeElement;
    if (!shown || !aside || !activeEl || !aside.contains(activeEl)) return false;
    if (panel.active !== "files") {
      panel.close(panel.active);
      requestAnimationFrame(() => {
        if (aside.isConnected && !aside.contains(document.activeElement)) {
          aside.focus({ preventScroll: true });
        }
      });
      return true;
    }
    panel.setOpen(false);
    if (activeEl instanceof HTMLElement) activeEl.blur();
    return true;
  }, [shown, panel]);

  useEffect(() => {
    const win = window as Window & { __agenticaCloseFocusedPanel?: () => boolean };
    win.__agenticaCloseFocusedPanel = closeFocusedTab;
    return () => {
      if (win.__agenticaCloseFocusedPanel === closeFocusedTab) {
        delete win.__agenticaCloseFocusedPanel;
      }
    };
  }, [closeFocusedTab]);

  const endPanelDrag = useCallback((commit: boolean) => {
    const active = panelDrag.current;
    if (!active) return;
    panelDrag.current = null;
    delete document.documentElement.dataset.resizing;
    setDragPanelWidth(null);
    if (commit && active.final !== active.width) {
      panel.commitWidth(active.final);
    }
  }, [panel]);

  useEffect(() => {
    const cancelAll = () => {
      endPanelDrag(true);
      if (drag.current) {
        if (drag.current.final !== drag.current.width) panel.setTreeWidth(drag.current.final);
        drag.current = null;
        setDragWidth(null);
        delete document.documentElement.dataset.resizing;
      }
    };
    window.addEventListener("blur", cancelAll);
    return () => {
      window.removeEventListener("blur", cancelAll);
      delete document.documentElement.dataset.resizing;
    };
  }, [endPanelDrag, panel]);

  return (
    <>
      {shown && !panel.fullscreen && !panel.floating && (
        <div
          className={"files-resize" + (dragPanelWidth !== null ? " dragging" : "")}
          role="separator"
          aria-orientation="vertical"
          title={S.files.resizeHandle}
          onDoubleClick={panel.resetWidth}
          onPointerDown={(event) => {
            if (!event.isPrimary || event.button !== 0) return;
            event.preventDefault();
            event.currentTarget.setPointerCapture(event.pointerId);
            document.documentElement.dataset.resizing = "x";
            panelDrag.current = { x: event.clientX, width: panel.width, final: panel.width, pointerId: event.pointerId };
            setDragPanelWidth(panel.width);
          }}
          onPointerMove={(event) => {
            const active = panelDrag.current;
            if (!event.isPrimary || !active || active.pointerId !== event.pointerId) return;
            const nextW = clampWidth(active.width + (active.x - event.clientX), PANEL_MIN, panel.maxWidth);
            active.final = nextW;
            setDragPanelWidth(nextW);
          }}
          onPointerUp={(event) => {
            if (!panelDrag.current || panelDrag.current.pointerId !== event.pointerId) return;
            if (event.currentTarget.hasPointerCapture(event.pointerId)) {
              event.currentTarget.releasePointerCapture(event.pointerId);
            }
            endPanelDrag(true);
          }}
          onPointerCancel={() => endPanelDrag(false)}
          onLostPointerCapture={() => endPanelDrag(true)}
        />
      )}
      <aside
        ref={panelRef}
        tabIndex={-1}
        className={"files-panel" + (shown ? " open" : "") + (panel.fullscreen ? " fullscreen" : panel.floating ? " floating" : "")}
        style={{ width: panel.fullscreen ? undefined : shown ? (dragPanelWidth ?? panel.width) : 0 }}
        inert={!shown}
        onKeyDownCapture={(e) => {
          const inTerminal = e.target instanceof Element && Boolean(e.target.closest(".xterm"));
          if (!isCloseTabKey({
            code: e.code,
            altKey: e.altKey,
            shiftKey: e.shiftKey,
            metaKey: e.metaKey,
            ctrlKey: e.ctrlKey,
            inTerminal,
          })) return;
          e.preventDefault();
          e.stopPropagation();
          closeFocusedTab();
        }}
      >
        <div className="files-panel-inner">
          <div className="files-panel-head">
            <div className="pt-strip" role="tablist" ref={strip}>
              {panel.tabs.map((tab, i) => {
                const active = tab.key === panel.active;
                const prevActive = i > 0 && panel.tabs[i - 1].key === panel.active;
                const file = tab.kind === "file" && panelFileResource(tab.path, panel.scope, panel.canTerminal);
                const chip = (
                  <div className={"pt-tab" + (active ? " active" : "") + (tab.kind === "files" ? " fixed" : "")}
                       role="tab" aria-selected={active} title={tabTitle(tab)} tabIndex={file ? 0 : undefined}
                       onMouseDown={(e) => { if (e.button === 1 && tab.kind !== "files") { e.preventDefault(); panel.close(tab.key); } }}
                       onKeyDown={(e) => { if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); panel.activate(tab.key); } }}
                       onClick={() => panel.activate(tab.key)}>
                    <span className="pt-title"><TabLabel tab={tab} /></span>
                    {tab.kind !== "files" && (
                      <button type="button" className="pt-close" aria-label={S.files.closeTab}
                              title={S.files.closeTab}
                              onClick={(e) => { e.stopPropagation(); panel.close(tab.key); }}>
                        <IconClose />
                      </button>
                    )}
                  </div>
                );
                const tabActions = <>
                  <ContextMenu.Item className="pt-menu-item" disabled={tab.kind === "files"} onSelect={() => panel.close(tab.key)}>
                    <span>{S.files.closeTab}</span><kbd>{closeTabLabel}</kbd>
                  </ContextMenu.Item>
                  <ContextMenu.Item className="pt-menu-item" disabled={tabsToClose(panel, tab.key, "others").length === 0}
                                    onSelect={() => panel.closeMany(tab.key, "others")}>
                    <span>{S.files.closeOthers}</span>
                  </ContextMenu.Item>
                  {tabsToClose(panel, tab.key, "right").length > 0 && (
                    <ContextMenu.Item className="pt-menu-item" onSelect={() => panel.closeMany(tab.key, "right")}>
                      <span>{S.files.closeRight}</span>
                    </ContextMenu.Item>
                  )}
                </>;
                return (
                  <div key={`${panel.sessionKey}:${tab.key}`} className="pt-cell">
                    {i > 0 && <span className={"pt-slot" + (active || prevActive ? " blank" : "")} />}
                    {tab.kind === "file" && file ? (
                      <FileContextMenu key={panel.scope?.binding} path={tab.path} source={file} canOpenHost={panel.canTerminal}
                                       onOpenSidebar={() => panel.activate(tab.key)} extraItems={tabActions}>{chip}</FileContextMenu>
                    ) : (
                      <ContextMenu.Root>
                        <ContextMenu.Trigger asChild>{chip}</ContextMenu.Trigger>
                        <ContextMenu.Portal><ContextMenu.Content className="pt-menu">{tabActions}</ContextMenu.Content></ContextMenu.Portal>
                      </ContextMenu.Root>
                    )}
                  </div>
                );
              })}
            </div>
            <div className="pt-actions">
              {/* One start page per panel: the control hides while it is open. */}
              {!panel.tabs.some((t) => t.kind === "guide") && (
                <button type="button" className="ib" onClick={panel.openGuide}
                        title={S.files.newTab} aria-label={S.files.newTab}>
                  <IconPlus />
                </button>
              )}
              <button type="button" className="ib" onClick={() => panel.setFullscreen(!panel.fullscreen)}
                      title={panel.fullscreen ? S.files.exitFullscreen : S.files.fullscreen}
                      aria-label={panel.fullscreen ? S.files.exitFullscreen : S.files.fullscreen}>
                {panel.fullscreen ? <IconExitFullscreen /> : <IconFullscreen />}
              </button>
              <button type="button" className="ib" title={S.files.collapse} aria-label={S.files.collapse}
                      onClick={() => panel.setOpen(false)}>
                <IconSidebarRight />
              </button>
            </div>
          </div>
          {/* Every tab stays mounted while it is open, so switching does not
              refetch a file or drop a terminal's screen. */}
          <div
            className="ws-panel-content"
            ref={content}
            style={sideTree && treeLayout.mode === "beside"
              ? ({ "--ws-side-tree-width": `${treeLayout.width}px` } as CSSProperties)
              : undefined}
          >
          {panel.tabs.filter((tab) => tab.kind !== "files").map((tab) => {
            const active = tab.key === panel.active;
            const scopedKey = `${panel.sessionKey}:${tab.key}`;
            return (
              <div key={scopedKey} className="files-panel-body" hidden={!active} role="tabpanel">
                {tab.kind === "guide" && <GuidePage panel={panel} />}
                {tab.kind === "file" && (panel.scope || isAbsOrHomePath(tab.path)) && (
                  <Suspense fallback={<p className="ws-muted">{S.common.loading}</p>}>
                    <FilePreview
                      root={panel.scope?.root ?? root}
                      scope={panel.scope ?? undefined}
                      path={tab.path}
                      line={tab.line}
                      endLine={tab.endLine}
                      revealNonce={tab.revealNonce}
                      onOpenFile={panel.browsePath}
                      onNavigateFolder={navigateFolder}
                      allowNativeOpen={panel.canTerminal}
                      active={shown && active}
                      revision={`${panel.previewRevision ?? panel.revision ?? ""}:${panel.tabReloads?.[tab.key] ?? 0}`}
                      scrollScope={panel.sessionKey}
                      showFileMenu
                      endAction={panel.scope ? (
                        <button
                          type="button"
                          className={"pv-icon" + (sideTree ? " on" : "")}
                          ref={active ? treeToggle : undefined}
                          title={treeLabel}
                          aria-label={treeLabel}
                          aria-controls={treeId}
                          aria-expanded={sideTree}
                          aria-pressed={sideTree}
                          onClick={() => setShowTree((v) => !v)}
                        >
                          <IconFileTree />
                        </button>
                      ) : undefined}
                    />
                  </Suspense>
                )}
                {tab.kind === "review" && (panel.scope?.root || root) && (
                  <DiffView root={panel.scope?.root ?? root} scope={panel.scope ?? undefined} turn={tab.turn} files={tab.files} path={tab.path}
                            active={shown && active}
                            scrollKey={previewScrollKey(panel.sessionKey, tab.key, tab.path)}
                            onSelect={(path) => panel.selectReviewFile(tab.key, path)} onOpenFile={panel.browsePath}
                            onInsertReview={onInsertReview} onSendReview={onSendReview} />
                )}
                {tab.kind === "skill" && <SkillPane name={tab.name} active={shown && active} scrollScope={panel.sessionKey} />}
                {tab.kind === "browser" && (
                  <BrowserView url={tab.url} pendingUrl={tab.pendingUrl || ""} visible={shown && active}
                               onChange={(patch) => panel.updateBrowser(tab.key, patch)}
                               onOpen={() => panel.confirmBrowser(tab.key)}
                               onDismiss={() => panel.dismissBrowser(tab.key)} />
                )}
                {tab.kind === "terminal" && (
                  <TerminalView id={tab.id} visible={shown && active}
                                onGone={() => panel.terminalGone(tab.id)} />
                )}
                {tab.kind === "subagent" && panel.sessionKey && (
                  <SubagentThreadPane
                    sessionId={panel.sessionKey}
                    agentId={tab.agentId}
                    targetRunId={tab.runId}
                    visible={shown && active}
                    onLabel={(label) => {
                      if (label && label !== tab.label) panel.updateSubagentTab(tab.key, { label });
                    }}
                    onOpenSubagent={(nextAgentId, nextLabel) => panel.openSubagent(nextAgentId, nextLabel)}
                    onOpenFile={panel.browsePath}
                  />
                )}
              </div>
            );
          })}
          <div id={treeId} hidden={!onFiles && !sideTree}
               className={sideTree ? `ws-tree-column side ${treeLayout.mode}` : "ws-tree-column"}
               style={sideTree && treeLayout.mode !== "fill" ? { width: treeLayout.width } : undefined}
               onKeyDown={(event) => {
                 if (event.key !== "Escape" || event.defaultPrevented || event.nativeEvent.isComposing || !sideTree) return;
                 event.stopPropagation();
                 setShowTree(false);
                 treeToggle.current?.focus();
               }}>
            {sideTree && treeLayout.mode !== "fill" && (
              <div className={"ws-tree-resize" + (dragWidth !== null ? " dragging" : "")} role="separator"
                   aria-orientation="vertical" aria-label={S.files.resizeTree} aria-valuemin={treeLayout.min}
                   aria-valuemax={treeLayout.max} aria-valuenow={treeLayout.width} title={S.files.resizeHandle} tabIndex={0}
                   onDoubleClick={() => panel.setTreeWidth()}
                   onKeyDown={(event) => {
                     const next = event.key === "ArrowLeft" ? treeLayout.width + 16
                       : event.key === "ArrowRight" ? treeLayout.width - 16
                       : event.key === "Home" ? treeLayout.min : event.key === "End" ? treeLayout.max : null;
                     if (next === null) return;
                     event.preventDefault();
                     panel.setTreeWidth(clampWidth(next, treeLayout.min, treeLayout.max));
                   }}
                   onPointerDown={(event) => {
                     if (!event.isPrimary || event.button !== 0) return;
                     event.preventDefault();
                     event.currentTarget.setPointerCapture(event.pointerId);
                     document.documentElement.dataset.resizing = "x";
                     drag.current = { x: event.clientX, width: treeLayout.width, final: treeLayout.width };
                     setDragWidth(treeLayout.width);
                   }}
                   onPointerMove={(event) => {
                     const start = drag.current;
                     if (!event.isPrimary || !start) return;
                     start.final = clampWidth(start.width + start.x - event.clientX, treeLayout.min, treeLayout.max);
                     setDragWidth(start.final);
                   }}
                   onPointerCancel={() => {
                     drag.current = null;
                     setDragWidth(null);
                     delete document.documentElement.dataset.resizing;
                   }}
                   onLostPointerCapture={() => {
                     if (drag.current && drag.current.final !== drag.current.width) panel.setTreeWidth(drag.current.final);
                     drag.current = null;
                     setDragWidth(null);
                     delete document.documentElement.dataset.resizing;
                   }} />
            )}
            {panel.scope ? (
              <Suspense fallback={<p className="ws-muted">{S.common.loading}</p>}>
                <WorkspaceBrowser key={`${panel.accountId}:${panel.sessionKey}:${panel.scope.binding}`} scope={panel.scope}
                                  accountId={panel.accountId} revision={panel.revision}
                                  active={shown && (onFiles || sideTree)} currentFile={currentFile}
                                  focusFolder={activeFocusFolder}
                                  projectDir={panel.projectDir} onOpenFile={sideTree ? panel.replacePreview : panel.browsePath} />
              </Suspense>
            ) : <p className="ws-muted">{panel.scopeError ? S.files.loadFailed : panel.sessionKey && root ? S.common.loading : S.files.noRoot}</p>}
          </div>
          </div>
        </div>
      </aside>
    </>
  );
}
