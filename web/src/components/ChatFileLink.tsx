import type { ReactNode } from "react";
import * as api from "../api";
import { getStrings } from "../i18n";
import { FileTypeIcon } from "../icons";
import { classifyPreviewTarget, formatFilePathPosition, isAbsOrHomePath, splitExternalTarget, splitFilePathPosition, toWorkspaceRelative } from "../lib/filePath";
import { showToast } from "../store";
import { downloadFile, FileContextMenu, type FileResource } from "./FileContextMenu";

export type ChatFileContext = {
  sessionId: string;
  workspace: string;
  canOpenHost: boolean;
  scope?: api.WorkspaceScope | null;
};

async function resolveTarget(path: string, context: ChatFileContext): Promise<FileResource | null> {
  if (context.scope) {
    const relative = toWorkspaceRelative(path, context.scope.root.replaceAll("\\", "/"));
    if (relative !== null) return { target: context.scope, path: relative };
  }
  if (toWorkspaceRelative(path, context.workspace.replaceAll("\\", "/")) !== null) {
    const { ok, data } = await api.fetchWorkspaceScope(context.sessionId);
    if (ok && data) {
      const relative = toWorkspaceRelative(path, data.root.replaceAll("\\", "/"));
      return relative === null ? null : { target: data, path: relative };
    }
  }
  if (!context.canOpenHost) return null;
  const { targetRoot, targetRel } = splitExternalTarget(path, context.workspace);
  return { target: targetRoot, path: targetRel };
}

export function ChatFileLink({ path, title, line, endLine, children, context, onOpenFile }: {
  path: string; title?: string; line?: number; endLine?: number; children?: ReactNode; context: ChatFileContext; onOpenFile?: (path: string) => void;
}) {
  const parsed = splitFilePathPosition(path);
  const cleanPath = parsed.path;
  const targetLine = line ?? parsed.line;
  const targetEndLine = endLine ?? parsed.endLine;
  const openTarget = formatFilePathPosition({ path: cleanPath, line: targetLine, endLine: targetEndLine });
  if (!context.canOpenHost && toWorkspaceRelative(cleanPath, context.workspace.replaceAll("\\", "/")) === null) return <>{children}</>;
  const source = (file: string) => resolveTarget(splitFilePathPosition(file).path, context);
  const canPreview = classifyPreviewTarget(cleanPath) !== "unsupported";
  const openSidebar = onOpenFile && (() => onOpenFile(openTarget));
  const workspaceRoot = context.scope?.root || context.workspace;
  const scopedRel = context.scope && !isAbsOrHomePath(cleanPath) ? cleanPath : context.scope ? toWorkspaceRelative(cleanPath, context.scope.root.replaceAll("\\", "/")) : null;
  const linkTarget: { target: api.WorkspaceTarget; rel: string } = scopedRel !== null && context.scope
    ? { target: context.scope, rel: scopedRel }
    : (() => {
      const { targetRoot, targetRel } = splitExternalTarget(cleanPath, workspaceRoot);
      return { target: targetRoot, rel: targetRel };
    })();
  const contents = <><FileTypeIcon path={cleanPath} size={15} />{children}</>;
  return <FileContextMenu path={cleanPath} source={source} workspace={workspaceRoot} canOpenHost={context.canOpenHost} onOpenSidebar={openSidebar}>
    {context.canOpenHost ? <a className="chat-file-link" title={title}
        href={api.workspaceContentUrl(linkTarget.target, linkTarget.rel, true)} download
        onClick={(event) => {
          if (!canPreview || !openSidebar || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
          event.preventDefault();
          openSidebar();
        }}>{contents}</a>
      : <button type="button" className="chat-file-link" title={title} onClick={async () => {
          if (canPreview && openSidebar) openSidebar();
          else if (!await downloadFile(source, cleanPath)) showToast(getStrings().chat.openFailed);
        }}>{contents}</button>}
  </FileContextMenu>;
}
