import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import {
  IconClose, IconPlus, IconSplitHorizontal, IconSplitVertical, IconTerminal, IconTrash,
} from "../icons";
import { showToast } from "../store";
import { TerminalView } from "../workspace/TerminalView";

type DrawerTerm = { id: string; ordinal: number };
type SplitDirection = "horizontal" | "vertical";
type TerminalGroup = {
  id: string;
  direction: SplitDirection;
  terminalIds: string[];
};

const HEIGHT_KEY = "ag_term_drawer_h";
const MIN_H = 160;
const MAX_H = 520;
const DEFAULT_H = 240;
const MAX_SPLITS = 4;

function readDrawerHeight(): number {
  const raw = Number(localStorage.getItem(HEIGHT_KEY));
  if (Number.isFinite(raw) && raw >= MIN_H && raw <= MAX_H) return raw;
  return DEFAULT_H;
}

/**
 * Bottom terminal drawer (t3code ThreadTerminalDrawer style):
 * - Single terminal: clean full-bleed canvas with a floating segmented pill at
 *   top-right (`split horizontal | split vertical | new | close`).
 * - Multiple / split terminals: side-by-side or stacked panes plus a compact
 *   right-hand terminal list sidebar.
 */
export function TerminalDrawer({
  open,
  workspace,
  sessionId,
  onClose,
}: {
  open: boolean;
  workspace: string;
  sessionId: string | null;
  onClose: () => void;
}) {
  const S = useStrings();
  const [terms, setTerms] = useState<DrawerTerm[]>([]);
  const [groups, setGroups] = useState<TerminalGroup[]>([]);
  const [activeId, setActiveId] = useState<string>("");
  const [height, setHeight] = useState<number>(readDrawerHeight);
  const creatingRef = useRef(false);
  const dragRef = useRef<{ y: number; h: number } | null>(null);

  const activeGroup =
    groups.find((g) => g.terminalIds.includes(activeId))
    ?? groups[0]
    ?? null;
  const activeGroupSize = activeGroup?.terminalIds.length ?? 0;
  const splitDisabled = activeGroupSize >= MAX_SPLITS;
  const hasSidebar = terms.length > 1;

  const spawnTerminal = useCallback(async (mode: "new" | SplitDirection = "new") => {
    if (!workspace) {
      showToast(S.files.noRoot, 2500);
      return;
    }
    if (creatingRef.current) return;
    creatingRef.current = true;
    try {
      const { ok, data } = await api.createTerminal({
        cwd: workspace,
        session_id: sessionId || "",
      });
      if (!ok || !data?.id) {
        showToast((data as any)?.detail || S.terminal.startFailed, 3000);
        return;
      }
      const newId = data.id;
      setTerms((prev) => {
        const nextOrd = prev.reduce((m, t) => Math.max(m, t.ordinal), 0) + 1;
        return [...prev, { id: newId, ordinal: nextOrd }];
      });
      setGroups((prev) => {
        if (mode === "new" || prev.length === 0) {
          return [...prev, { id: `grp-${newId}`, direction: "horizontal", terminalIds: [newId] }];
        }
        const idx = prev.findIndex((g) => g.terminalIds.includes(activeId));
        const targetIdx = idx >= 0 ? idx : prev.length - 1;
        const target = prev[targetIdx]!;
        if (target.terminalIds.length >= MAX_SPLITS) {
          return [...prev, { id: `grp-${newId}`, direction: mode, terminalIds: [newId] }];
        }
        const next = [...prev];
        next[targetIdx] = {
          ...target,
          direction: mode,
          terminalIds: [...target.terminalIds, newId],
        };
        return next;
      });
      setActiveId(newId);
    } finally {
      creatingRef.current = false;
    }
  }, [workspace, sessionId, activeId, S.files.noRoot, S.terminal.startFailed]);

  useEffect(() => {
    if (open && terms.length === 0 && workspace) {
      void spawnTerminal("new");
    }
  }, [open, terms.length, workspace, spawnTerminal]);

  const closeTerm = useCallback((id: string, killServer = true) => {
    if (!id) return;
    if (killServer) void api.closeTerminal(id);
    setTerms((prev) => {
      const next = prev.filter((t) => t.id !== id);
      setActiveId((cur) => (cur === id ? (next[next.length - 1]?.id || "") : cur));
      if (next.length === 0) onClose();
      return next;
    });
    setGroups((prev) =>
      prev
        .map((g) => ({ ...g, terminalIds: g.terminalIds.filter((tid) => tid !== id) }))
        .filter((g) => g.terminalIds.length > 0),
    );
  }, [onClose]);

  const startResize = (e: React.MouseEvent) => {
    e.preventDefault();
    dragRef.current = { y: e.clientY, h: height };
    const onMove = (ev: MouseEvent) => {
      if (!dragRef.current) return;
      const next = Math.min(MAX_H, Math.max(MIN_H, dragRef.current.h + (dragRef.current.y - ev.clientY)));
      setHeight(next);
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      setHeight((h) => {
        try { localStorage.setItem(HEIGHT_KEY, String(h)); } catch { /* ignore */ }
        return h;
      });
      dragRef.current = null;
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  if (!terms.length && !open) return null;

  const visibleIds = new Set(activeGroup?.terminalIds ?? (activeId ? [activeId] : []));
  const splitDir: SplitDirection = activeGroup?.direction ?? "horizontal";
  const termById = new Map(terms.map((t) => [t.id, t]));

  const actionButtons = (
    <>
      <button
        type="button"
        className="term-act-btn has-hint hint-end hint-below"
        data-hint={S.terminal.splitHorizontal}
        aria-label={S.terminal.splitHorizontal}
        disabled={splitDisabled}
        onClick={() => void spawnTerminal("horizontal")}
      >
        <IconSplitHorizontal />
      </button>
      <span className="term-act-sep" aria-hidden="true" />
      <button
        type="button"
        className="term-act-btn has-hint hint-end hint-below"
        data-hint={S.terminal.splitVertical}
        aria-label={S.terminal.splitVertical}
        disabled={splitDisabled}
        onClick={() => void spawnTerminal("vertical")}
      >
        <IconSplitVertical />
      </button>
      <span className="term-act-sep" aria-hidden="true" />
      <button
        type="button"
        className="term-act-btn has-hint hint-end hint-below"
        data-hint={S.terminal.newTerminal}
        aria-label={S.terminal.newTerminal}
        onClick={() => void spawnTerminal("new")}
      >
        <IconPlus />
      </button>
      <span className="term-act-sep" aria-hidden="true" />
      <button
        type="button"
        className="term-act-btn has-hint hint-end hint-below"
        data-hint={S.terminal.closeTerminal}
        aria-label={S.terminal.closeTerminal}
        onClick={() => closeTerm(activeId, true)}
      >
        <IconTrash />
      </button>
    </>
  );

  return (
    <section
      className={"term-drawer" + (open ? " open" : "")}
      style={{ height: open ? height : 0 }}
      hidden={!open}
      aria-label={S.chat.terminalDrawerTitle}
    >
      <div className="term-drawer-resize" onMouseDown={startResize} title={S.files.resizeHandle} />

      {!hasSidebar && (
        <div className="term-float-bar">
          <div className="term-float-pill">{actionButtons}</div>
        </div>
      )}

      <div className="term-drawer-body">
        <div className={"term-split-stage " + splitDir}>
          {terms.map((tab) => {
            const shown = visibleIds.has(tab.id);
            const focused = tab.id === activeId;
            return (
              <div
                key={tab.id}
                className={"term-drawer-pane" + (focused && visibleIds.size > 1 ? " focused" : "")}
                hidden={!shown}
                onMouseDown={() => {
                  if (activeId !== tab.id) setActiveId(tab.id);
                }}
              >
                <TerminalView
                  id={tab.id}
                  visible={open && shown}
                  onGone={() => closeTerm(tab.id, false)}
                />
              </div>
            );
          })}
        </div>

        {hasSidebar && (
          <aside className="term-sidebar">
            <div className="term-sidebar-head">
              <div className="term-sidebar-acts">{actionButtons}</div>
            </div>
            <div className="term-sidebar-list" role="tablist">
              {groups.map((grp, gi) => (
                <div key={grp.id} className={"term-sidebar-grp" + (gi > 0 ? " sep" : "")}>
                  {grp.terminalIds.map((tid) => {
                    const tab = termById.get(tid);
                    if (!tab) return null;
                    const active = tid === activeId;
                    return (
                      <div
                        key={tid}
                        role="tab"
                        aria-selected={active}
                        className={"term-sidebar-item" + (active ? " active" : "")}
                        onClick={() => setActiveId(tid)}
                      >
                        <IconTerminal />
                        <span className="term-sidebar-label">{S.terminal.title(tab.ordinal)}</span>
                        <button
                          type="button"
                          className="term-sidebar-close"
                          aria-label={S.common.close}
                          onClick={(e) => {
                            e.stopPropagation();
                            closeTerm(tid, true);
                          }}
                        >
                          <IconClose />
                        </button>
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          </aside>
        )}
      </div>
    </section>
  );
}
