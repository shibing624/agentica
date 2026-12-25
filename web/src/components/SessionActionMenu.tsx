import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useStrings } from "../i18n";
import {
  IconArchive, IconCheck, IconCopyOutline, IconFork, IconPencil, IconPin, IconPinOff, IconPlus, IconRestore, IconSearch, IconShare, IconSnooze, IconTrash,
} from "../icons";
import { computeSnoozeUntil, isSnoozeActive, type SnoozePreset } from "../lib/sessionTriage";
import { computeFixedMenuPos } from "../lib/workspaceUi";
import {
  archiveSession, deleteSession, forkSession, markSessionUnread, newChatInDir,
  openShareSelect, pinSession, settleSession, snoozeSession, switchTo, unarchiveSession,
} from "../sessions";
import { getState, showToast } from "../store";
import { openPageFind } from "./PageFind";

/**
 * Shared session context / title dropdown menu (used by both the sidebar rows
 * and the topbar breadcrumb title button).
 */
export function SessionActionMenu({
  id,
  anchor,
  pinned,
  isDraft = false,
  gitBranch,
  dir,
  onClose,
  onRename,
  onAfterNavigate,
}: {
  id: string;
  anchor: DOMRect;
  pinned: boolean;
  /** Unsent local draft ("New Chat"): fork and archive are disabled. */
  isDraft?: boolean;
  gitBranch?: string;
  dir?: string;
  onClose: () => void;
  onRename: () => void;
  onAfterNavigate?: () => void;
}) {
  const S = useStrings();
  const ref = useRef<HTMLDivElement>(null);
  const [showSnooze, setShowSnooze] = useState(false);
  const [pos, setPos] = useState<{ left: number; top: number }>({
    left: anchor.left,
    top: anchor.bottom + 4,
  });

  const sess = getState().sessions[id];
  const isArchived = !!sess?.archived;
  const isSettled = !!sess?.settledAt;
  const isSnoozed = isSnoozeActive(sess?.snoozedUntil);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const { left, top } = computeFixedMenuPos(
      anchor,
      el.offsetWidth,
      el.offsetHeight,
      window.innerWidth,
      window.innerHeight,
    );
    setPos({ left, top });
    if (!showSnooze) {
      el.querySelector<HTMLButtonElement>(".p-menu-item:not(:disabled)")?.focus({ preventScroll: true });
    }
  }, [anchor, showSnooze]);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) onClose();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      e.preventDefault();
      const items = [...(ref.current?.querySelectorAll<HTMLButtonElement>(".p-menu-item:not(:disabled)") || [])];
      if (!items.length) return;
      const at = items.indexOf(document.activeElement as HTMLButtonElement);
      const next = (at + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      items[next]?.focus();
    };
    const onScroll = (e: Event) => {
      if (!ref.current?.contains(e.target as Node)) onClose();
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    window.addEventListener("scroll", onScroll, true);
    window.addEventListener("resize", onClose);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", onScroll, true);
      window.removeEventListener("resize", onClose);
    };
  }, [onClose]);

  const run = (fn: () => void) => () => {
    onClose();
    fn();
  };

  const handleFind = () => {
    if (getState().curSess !== id) {
      switchTo(id);
    }
    onAfterNavigate?.();
    requestAnimationFrame(() => openPageFind());
  };

  const handleNewInBranch = () => {
    if (!dir) return;
    newChatInDir(dir);
    onAfterNavigate?.();
  };

  const handleSnoozePreset = (preset: SnoozePreset) => () => {
    onClose();
    snoozeSession(id, computeSnoozeUntil(preset));
  };

  return (
    <div ref={ref} className="p-menu s-menu" role="menu" style={{ left: pos.left, top: pos.top }}>
      {!isArchived && (
        <>
          <button type="button" role="menuitem" className="p-menu-item" onClick={run(() => settleSession(id, !isSettled))}>
            <IconCheck /><span>{isSettled ? S.chat.unsettleSession : S.chat.settleSession}</span>
          </button>
          {isSnoozed ? (
            <button type="button" role="menuitem" className="p-menu-item" onClick={run(() => snoozeSession(id, null))}>
              <IconSnooze /><span>{S.chat.unsnoozeSession}</span>
            </button>
          ) : (
            <>
              <button
                type="button"
                role="menuitem"
                className={"p-menu-item" + (showSnooze ? " on" : "")}
                aria-expanded={showSnooze}
                onClick={() => setShowSnooze((v) => !v)}
              >
                <IconSnooze /><span>{S.chat.snoozeSession}</span>
              </button>
              {showSnooze && (
                <div className="s-menu-snooze" role="group" aria-label={S.chat.snoozeSession}>
                  <button type="button" role="menuitem" className="p-menu-item sub" onClick={handleSnoozePreset("1h")}>
                    <span>{S.chat.snooze1h}</span>
                  </button>
                  <button type="button" role="menuitem" className="p-menu-item sub" onClick={handleSnoozePreset("tonight")}>
                    <span>{S.chat.snoozeTonight}</span>
                  </button>
                  <button type="button" role="menuitem" className="p-menu-item sub" onClick={handleSnoozePreset("tomorrow")}>
                    <span>{S.chat.snoozeTomorrow}</span>
                  </button>
                  <button type="button" role="menuitem" className="p-menu-item sub" onClick={handleSnoozePreset("next_week")}>
                    <span>{S.chat.snoozeNextWeek}</span>
                  </button>
                </div>
              )}
            </>
          )}
          <button type="button" role="menuitem" className="p-menu-item" onClick={run(() => markSessionUnread(id))}>
            <span className="s-menu-dot" aria-hidden="true" /><span>{S.chat.markUnread}</span>
          </button>
          <div className="p-menu-sep" role="separator" />
        </>
      )}
      <button type="button" role="menuitem" className="p-menu-item" onClick={run(handleFind)}>
        <IconSearch /><span>{S.chat.findInSession}</span>
      </button>
      {gitBranch && dir && (
        <button type="button" role="menuitem" className="p-menu-item" onClick={run(handleNewInBranch)}>
          <IconPlus /><span>{S.chat.newInBranch(gitBranch)}</span>
        </button>
      )}
      {!isArchived && (
        <button type="button" role="menuitem" className="p-menu-item" onClick={run(() => pinSession(id, !pinned))}>
          {pinned ? <IconPinOff /> : <IconPin />}<span>{pinned ? S.chat.unpinSession : S.chat.pinSession}</span>
        </button>
      )}
      <div className="p-menu-sep" role="separator" />
      <button type="button" role="menuitem" className="p-menu-item" onClick={run(onRename)}>
        <IconPencil /><span>{S.chat.rename}</span>
      </button>
      <button
        type="button"
        role="menuitem"
        className="p-menu-item"
        disabled={isDraft}
        aria-disabled={isDraft}
        onClick={run(() => { if (!isDraft) void forkSession(id); })}
      >
        <IconFork /><span>{S.chat.forkSession}</span>
      </button>
      <button
        type="button"
        role="menuitem"
        className="p-menu-item"
        disabled={isDraft}
        aria-disabled={isDraft}
        onClick={run(() => {
          if (isDraft) return;
          openShareSelect(id);
          onAfterNavigate?.();
        })}
      >
        <IconShare /><span>{S.chat.shareSession}</span>
      </button>
      <button
        type="button"
        role="menuitem"
        className="p-menu-item"
        onClick={run(() => {
          void navigator.clipboard.writeText(id).then(() => showToast(S.chat.sessionIdCopied));
        })}
      >
        <IconCopyOutline /><span>{S.chat.copySessionId}</span>
      </button>
      <div className="p-menu-sep" role="separator" />
      {isArchived ? (
        <button
          type="button"
          role="menuitem"
          className="p-menu-item"
          onClick={run(() => unarchiveSession(id))}
        >
          <IconRestore /><span>{S.chat.restoreSession}</span>
        </button>
      ) : (
        <button
          type="button"
          role="menuitem"
          className="p-menu-item"
          disabled={isDraft}
          aria-disabled={isDraft}
          onClick={run(() => { if (!isDraft) archiveSession(id); })}
        >
          <IconArchive /><span>{S.chat.archiveSession}</span>
        </button>
      )}
      <button type="button" role="menuitem" className="p-menu-item danger" onClick={run(() => deleteSession(id))}>
        <IconTrash /><span>{S.chat.deleteSession}</span>
      </button>
    </div>
  );
}
