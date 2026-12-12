import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import {
  IconClose, IconPlus, IconSplitHorizontal, IconSplitVertical, IconTerminal, IconTrash,
} from "../icons";
import {
  addDrawerTerminal,
  closeDrawerTerminal,
  createEmptyDrawerState,
  resolveDrawerLayout,
  selectDrawerTerminal,
  type TerminalDrawerState,
} from "../lib/terminalDrawer";
import { showToast } from "../store";
import { TerminalView } from "../workspace/TerminalView";

type SplitDirection = "horizontal" | "vertical";

const HEIGHT_KEY = "ag_term_drawer_h";
const MIN_H = 160;
const MAX_H = 520;
const DEFAULT_H = 240;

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
  const [drawer, setDrawer] = useState<TerminalDrawerState>(createEmptyDrawerState);
  const [height, setHeight] = useState<number>(readDrawerHeight);
  const creatingRef = useRef(false);
  const closingRef = useRef(false);
  const termsRef = useRef(drawer.terms);
  termsRef.current = drawer.terms;
  const dragRef = useRef<{ y: number; h: number } | null>(null);

  const { terms, groups, activeId } = drawer;
  const { visibleIds, splitDir, hasSidebar, splitDisabled } = resolveDrawerLayout(drawer);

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
      setDrawer((prev) => addDrawerTerminal(prev, newId, mode));
    } finally {
      creatingRef.current = false;
    }
  }, [workspace, sessionId, S.files.noRoot, S.terminal.startFailed]);

  useEffect(() => {
    if (!open) {
      closingRef.current = false;
      return;
    }
    if (!closingRef.current && terms.length === 0 && workspace) {
      void spawnTerminal("new");
    }
  }, [open, terms.length, workspace, spawnTerminal]);

  const closeTerm = useCallback((id: string, killServer = true) => {
    if (!id) return;
    if (killServer) void api.closeTerminal(id);
    const willEmpty = termsRef.current.length <= 1 && termsRef.current.some((t) => t.id === id);
    if (willEmpty) {
      closingRef.current = true;
      onClose();
    }
    setDrawer((prev) => closeDrawerTerminal(prev, id));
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

  const visibleIndexById = new Map(visibleIds.map((id, idx) => [id, idx]));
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
            const visibleOrder = visibleIndexById.get(tab.id);
            const shown = visibleOrder !== undefined;
            const focused = tab.id === activeId;
            const multiVisible = visibleIds.length > 1;
            return (
              <div
                key={tab.id}
                className={
                  "term-drawer-pane"
                  + (shown && visibleOrder > 0 ? " split-sep" : "")
                  + (multiVisible ? (focused ? " focused" : " unfocused") : "")
                }
                style={shown ? { order: visibleOrder } : undefined}
                hidden={!shown}
                onMouseDown={() => {
                  setDrawer((prev) => selectDrawerTerminal(prev, tab.id));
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
              <span className="term-sidebar-title">{S.chat.terminalDrawerTitle}</span>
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
                        onClick={() => setDrawer((prev) => selectDrawerTerminal(prev, tid))}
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
