import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useStrings } from "../i18n";
import {
  IconArchive, IconClock, IconCopyOutline, IconFolder, IconFolderOpen, IconGitBranch, IconTick,
} from "../icons";
import { agoStr, lastQueryTs } from "../lib/format";
import { abbreviateHomePath, computeHoverCardPos, formatHoverTimestamp, middleTruncate } from "../lib/workspaceUi";
import type { Session } from "../store";

export type HoverStatusInfo = {
  kind: "busy" | "attention" | "unread" | "bg";
  text: string;
};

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
  lang,
  nowMs,
  onPointerEnter,
  onPointerLeave,
}: {
  session: Session;
  workspaceName: string;
  anchor: DOMRect;
  status: HoverStatusInfo | null;
  sourceLabel: string | null;
  lang: "zh" | "en";
  nowMs: number;
  onPointerEnter: () => void;
  onPointerLeave: () => void;
}) {
  const S = useStrings();
  const ref = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number; side: "right" | "left" }>(() =>
    computeHoverCardPos(anchor, 288, 132, window.innerWidth, window.innerHeight),
  );
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setCopied(false);
  }, [session.title, anchor.top, anchor.left]);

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
  }, [anchor, session.title, session.dir, session.gitBranch, status?.text, sourceLabel]);

  const rawDir = (session.dir || session.projectDir || "").trim();
  const displayDir = rawDir ? middleTruncate(abbreviateHomePath(rawDir), 36) : "";
  const branch = (session.gitBranch || "").trim();
  const displayBranch = branch ? middleTruncate(branch, 34) : "";
  const updatedTs = lastQueryTs(session);
  const updatedText = updatedTs
    ? formatHoverTimestamp(updatedTs, lang, agoStr(updatedTs, S.chat), nowMs)
    : "";
  const hasFooter = !!(status || sourceLabel || session.archived);

  const handleCopyTitle = () => {
    const text = session.title.trim();
    if (!text) return;
    void navigator.clipboard.writeText(text).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    });
  };

  return createPortal(
    <div
      ref={ref}
      className={"s-hover-card side-" + pos.side}
      role="tooltip"
      style={{ left: pos.left, top: pos.top }}
      onPointerEnter={onPointerEnter}
      onPointerLeave={onPointerLeave}
    >
      <div className="s-hover-head">
        <div className="s-hover-title">{session.title}</div>
        {session.title.trim() && (
          <button
            type="button"
            className={"s-hover-copy" + (copied ? " copied" : "")}
            title={copied ? S.chat.copiedTitle : S.chat.copyTitle}
            aria-label={copied ? S.chat.copiedTitle : S.chat.copyTitle}
            onClick={(e) => {
              e.stopPropagation();
              handleCopyTitle();
            }}
          >
            {copied ? <IconTick /> : <IconCopyOutline />}
          </button>
        )}
      </div>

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
        {updatedText && (
          <div className="s-hover-row">
            <span className="s-hover-ico" aria-hidden="true"><IconClock /></span>
            <span className="s-hover-val">{updatedText}</span>
          </div>
        )}
      </div>

      {hasFooter && (
        <div className="s-hover-foot">
          {status && (
            <span className={"s-hover-status " + status.kind}>
              <span className="s-hover-dot" aria-hidden="true" />
              <span>{status.text}</span>
            </span>
          )}
          {sourceLabel && <span className="s-hover-tag">{sourceLabel}</span>}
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
