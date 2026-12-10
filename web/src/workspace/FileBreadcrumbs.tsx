import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import {
  FileTypeIcon, IconArrowLeft, IconChevronRight, IconRefresh, IconTick,
} from "../icons";
import { joinWorkspacePath } from "../lib/filePath";
import {
  buildFileBreadcrumbs, folderDisplayLabel, parentFolderPath, sortFolderEntries,
  type FileBreadcrumb, type FolderEntry,
} from "../lib/fileBreadcrumbs";

function FolderContentsMenu({
  scope,
  projectName,
  rootPath,
  currentFilePath,
  anchor,
  onOpenFile,
  onClose,
}: {
  scope: api.WorkspaceScope;
  projectName: string;
  rootPath: string;
  currentFilePath: string;
  anchor: DOMRect;
  onOpenFile: (path: string) => void;
  onClose: () => void;
}) {
  const S = useStrings();
  const ref = useRef<HTMLDivElement>(null);
  const [dirPath, setDirPath] = useState(rootPath);
  const [entries, setEntries] = useState<FolderEntry[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [retryTick, setRetryTick] = useState(0);
  const [pos, setPos] = useState<{ left: number; top: number }>({
    left: anchor.left,
    top: anchor.bottom + 4,
  });

  useEffect(() => {
    const controller = new AbortController();
    setEntries(null);
    setFailed(false);
    void api.fetchWorkspaceFiles(scope, dirPath, controller.signal).then(({ ok, data }) => {
      if (controller.signal.aborted) return;
      if (!ok || !data) {
        setFailed(true);
        return;
      }
      setEntries(sortFolderEntries(data.entries || []));
    });
    return () => controller.abort();
  }, [scope, dirPath, retryTick]);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const w = el.offsetWidth;
    const h = el.offsetHeight;
    const left = Math.min(Math.max(8, anchor.left), window.innerWidth - w - 8);
    const below = anchor.bottom + 4;
    const top = below + h > window.innerHeight - 8 ? Math.max(8, anchor.top - h - 4) : below;
    setPos({ left, top });
  }, [anchor, entries, dirPath]);

  const parent = parentFolderPath(dirPath);
  const canGoBack =
    dirPath !== rootPath
    && parent !== null
    && (rootPath === "" || parent === rootPath || parent.startsWith(`${rootPath}/`));

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) onClose();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      } else if (e.key === "ArrowLeft" && canGoBack && parent !== null) {
        e.preventDefault();
        setDirPath(parent);
      }
    };
    const onResize = () => onClose();
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    window.addEventListener("resize", onResize);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", onResize);
    };
  }, [canGoBack, parent, onClose]);

  return (
    <div
      ref={ref}
      className="ws-crumb-menu"
      role="menu"
      style={{ left: pos.left, top: pos.top }}
    >
      {canGoBack && parent !== null && (
        <>
          <button
            type="button"
            role="menuitem"
            className="ws-crumb-item back"
            onClick={() => setDirPath(parent)}
          >
            <IconArrowLeft />
            <span className="ws-crumb-item-name">
              {S.files.crumbBackTo(folderDisplayLabel(parent, projectName))}
            </span>
          </button>
          <div className="ws-crumb-sep" role="separator" />
        </>
      )}

      {failed ? (
        <button
          type="button"
          role="menuitem"
          className="ws-crumb-item"
          onClick={() => setRetryTick((n) => n + 1)}
        >
          <IconRefresh />
          <span className="ws-crumb-item-name">{S.files.loadFailed}</span>
        </button>
      ) : entries === null ? (
        <div className="ws-crumb-empty">{S.common.loading}</div>
      ) : entries.length === 0 ? (
        <div className="ws-crumb-empty">{S.files.crumbEmptyFolder}</div>
      ) : (
        <div className="ws-crumb-list">
          {entries.map((entry) => {
            const childPath = joinWorkspacePath(dirPath, entry.name);
            const isDir = entry.kind === "dir";
            const isCurrent = !isDir && childPath === currentFilePath;
            return (
              <button
                key={childPath}
                type="button"
                role="menuitem"
                className={"ws-crumb-item" + (isCurrent ? " current" : "")}
                title={childPath}
                onClick={() => {
                  if (isDir) {
                    setDirPath(childPath);
                  } else {
                    onClose();
                    onOpenFile(childPath);
                  }
                }}
              >
                <FileTypeIcon path={entry.name} kind={isDir ? "folder" : undefined} size={14} />
                <span className="ws-crumb-item-name">{entry.name}</span>
                {isDir ? (
                  <span className="ws-crumb-item-chev" aria-hidden="true"><IconChevronRight /></span>
                ) : isCurrent ? (
                  <span className="ws-crumb-item-check" aria-hidden="true"><IconTick /></span>
                ) : null}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

/**
 * Interactive path breadcrumb bar for an open workspace file (t3code
 * FileBreadcrumbs style):
 * - Click any folder segment to jump to that folder in the side file tree.
 * - Click any `>` chevron to browse sibling folders & files right from a menu.
 */
export function FileBreadcrumbs({
  scope,
  projectName,
  relativePath,
  onNavigateFolder,
  onOpenFile,
  renderCurrentFile,
}: {
  scope?: api.WorkspaceScope;
  projectName: string;
  relativePath: string;
  onNavigateFolder?: (dirPath: string) => void;
  onOpenFile: (path: string) => void;
  renderCurrentFile: (label: ReactNode, crumb: FileBreadcrumb) => ReactNode;
}) {
  const S = useStrings();
  const navRef = useRef<HTMLElement>(null);
  const [openMenu, setOpenMenu] = useState<{ path: string; anchor: DOMRect } | null>(null);
  const interactive = !!scope;
  const crumbs = useMemo(
    () => buildFileBreadcrumbs(projectName, relativePath, interactive),
    [projectName, relativePath, interactive],
  );

  useEffect(() => {
    setOpenMenu(null);
  }, [relativePath]);

  useLayoutEffect(() => {
    const el = navRef.current;
    if (el) el.scrollLeft = el.scrollWidth;
  }, [relativePath]);

  return (
    <>
      <nav ref={navRef} className="ws-crumbs" aria-label={S.files.crumbPathAria}>
        <ol className="ws-crumbs-list">
          {crumbs.map((crumb, index) => {
            const isLast = index === crumbs.length - 1;
            const isMenuOpen = openMenu?.path === crumb.path;
            return (
              <li key={crumb.path || "__root__"} className="ws-crumb-node">
                {isLast ? (
                  renderCurrentFile(
                    <span className="ws-crumb-file" title={relativePath}>
                      <FileTypeIcon path={crumb.label} size={14} className="ws-preview-type-icon" />
                      <span className="ws-crumb-file-name">{crumb.label}</span>
                    </span>,
                    crumb,
                  )
                ) : interactive ? (
                  <button
                    type="button"
                    className="ws-crumb-seg"
                    title={crumb.path || projectName}
                    onClick={() => {
                      setOpenMenu(null);
                      onNavigateFolder?.(crumb.path);
                    }}
                  >
                    {crumb.label}
                  </button>
                ) : (
                  <span className="ws-crumb-seg static" title={crumb.path}>
                    {crumb.label}
                  </span>
                )}

                {!isLast && (
                  interactive ? (
                    <button
                      type="button"
                      className={"ws-crumb-chev" + (isMenuOpen ? " open" : "")}
                      aria-label={S.files.crumbBrowseFolder(crumb.label)}
                      aria-haspopup="menu"
                      aria-expanded={isMenuOpen}
                      onClick={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        setOpenMenu((prev) => (prev?.path === crumb.path ? null : { path: crumb.path, anchor: rect }));
                      }}
                    >
                      <IconChevronRight />
                    </button>
                  ) : (
                    <span className="ws-crumb-chev static" aria-hidden="true">
                      <IconChevronRight />
                    </span>
                  )
                )}
              </li>
            );
          })}
        </ol>
      </nav>
      {openMenu && scope && (
        <FolderContentsMenu
          scope={scope}
          projectName={projectName}
          rootPath={openMenu.path}
          currentFilePath={relativePath}
          anchor={openMenu.anchor}
          onOpenFile={onOpenFile}
          onClose={() => setOpenMenu(null)}
        />
      )}
    </>
  );
}
