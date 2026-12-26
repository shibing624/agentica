import { useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useStrings } from "../i18n";
import { IconArchive, IconClock, IconFolder, IconFolderOpen, IconGitBranch } from "../icons";
import { lastQueryTs } from "../lib/format";
import {
  abbreviateHomePath, computeHoverCardPos, formatHoverTimestamp, middleTruncate,
  type HoverStatusInfo,
} from "../lib/workspaceUi";
import type { Session } from "../store";

export type { HoverStatusInfo };

/**
 * Shared singleton hover card for sidebar session rows, styled after T3 Code's
 * glass ThreadHoverCard and dsh's SessionHoverContent. Rendered into
 * `document.body` so the sidebar scroll container never clips it.
 */
export function SessionHoverCard({
  session,
  workspaceName,
  anchor,
  status,
  sourceLabel,
  automationLabel,
  lang,
  nowMs,
}: {
  session: Session;
  workspaceName: string;
  anchor: DOMRect;
  status: HoverStatusInfo | null;
  sourceLabel: string | null;
  automationLabel?: string | null;
  lang: "zh" | "en";
  nowMs: number;
}) {
  const S = useStrings();
  const ref = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number; side: "right" | "left" }>(() =>
    computeHoverCardPos(anchor, 288, 132, window.innerWidth, window.innerHeight),
  );

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setPos(
      computeHoverCardPos(
        anchor,
        el.offsetWidth || 288,
        el.offsetHeight || 132,
        window.innerWidth,
        window.innerHeight,
      ),
    );
  }, [anchor, session.title, session.dir, session.gitBranch, status?.text, sourceLabel, automationLabel]);

  const rawDir = (session.dir || session.projectDir || "").trim();
  const displayDir = rawDir ? middleTruncate(abbreviateHomePath(rawDir), 36) : "";
  const branch = (session.gitBranch || "").trim();
  const displayBranch = branch ? middleTruncate(branch, 34) : "";
  const updatedTs = lastQueryTs(session);
  const updatedText = updatedTs ? formatHoverTimestamp(updatedTs, lang, nowMs) : "";
  const hasFooter = !!(status || sourceLabel || automationLabel || session.archived);

  return createPortal(
    <div
      ref={ref}
      className={"s-hover-card side-" + pos.side}
      role="tooltip"
      style={{ left: pos.left, top: pos.top }}
    >
      <div className="s-hover-head">
        <div className="s-hover-title">{session.title}</div>
        {updatedText && <span className="s-hover-time">{updatedText}</span>}
      </div>

      {(workspaceName || displayDir || displayBranch) && (
        <div className="s-hover-meta">
          {workspaceName && (
            <div className="s-hover-row">
              <span className="s-hover-ico" aria-hidden="true"><IconFolder /></span>
              <span className="s-hover-val strong">{workspaceName}</span>
            </div>
          )}
          {displayDir && (
            <div className="s-hover-row" title={rawDir}>
              <span className="s-hover-ico" aria-hidden="true"><IconFolderOpen /></span>
              <span className="s-hover-val mono">{displayDir}</span>
            </div>
          )}
          {displayBranch && (
            <div className="s-hover-row" title={branch}>
              <span className="s-hover-ico" aria-hidden="true"><IconGitBranch /></span>
              <span className="s-hover-val mono">{displayBranch}</span>
            </div>
          )}
        </div>
      )}

      {hasFooter && (
        <div className="s-hover-foot">
          {status && (
            <span className={"s-hover-status " + status.kind}>
              <span className="s-hover-dot" aria-hidden="true" />
              <span>{status.text}</span>
            </span>
          )}
          {sourceLabel && <span className="s-hover-tag">{sourceLabel}</span>}
          {automationLabel && (
            <span className="s-hover-tag" title={S.automation.sessionMark}>
              <IconClock />
              <span>{automationLabel}</span>
            </span>
          )}
          {session.archived && (
            <span className="s-hover-tag">
              <IconArchive />
              <span>{S.chat.archive}</span>
            </span>
          )}
        </div>
      )}
    </div>,
    document.body,
  );
}
