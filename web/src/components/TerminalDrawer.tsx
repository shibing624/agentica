import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import {
  IconClose, IconPlus, IconSplitHorizontal, IconSplitVertical, IconTerminal, IconTrash,
} from "../icons";
import {
  addDrawerTerminal,
  closeDrawerTerminal,
  resolveDrawerLayout,
  selectDrawerTerminal,
  type SplitDirection,
  type TerminalDrawerState,
} from "../lib/terminalDrawer";
import { getState, showToast, updateTerminalDrawer } from "../store";
import { TerminalView } from "../workspace/TerminalView";

// A quick A → B → A can remount the drawer before the first POST completes.
const creating = new Set<string>();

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
  drawer,
  workspace,
  sessionId,
}: {
  drawer: TerminalDrawerState;
  workspace: string;
  sessionId: string;
}) {
  const S = useStrings();
  const { accountId } = getState();
  const [height, setHeight] = useState(() => drawer.height ?? readDrawerHeight());
  const [dragHeight, setDragHeight] = useState<number | null>(null);
  const resizeRef = useRef<{ y: number; h: number; final: number; pointerId: number } | null>(null);
  const { open, terms, groups, activeId } = drawer;
  const { visibleIds, splitDir, hasSidebar, splitDisabled } = resolveDrawerLayout(drawer);

  const spawnTerminal = useCallback(async (mode: "new" | SplitDirection = "new") => {
    if (!workspace) {
      showToast(S.files.noRoot, 2500);
      return;
    }
    const key = JSON.stringify([accountId, sessionId]);
    if (creating.has(key)) return;
    creating.add(key);
    try {
      const { ok, data } = await api.createTerminal({ cwd: workspace, session_id: sessionId });
      if (getState().accountId !== accountId) return;
      if (!ok || !data?.id) {
        updateTerminalDrawer(sessionId, d => d.terms.length ? d : { ...d, open: false });
        if (getState().curSess === sessionId) showToast((data as any)?.detail || S.terminal.startFailed, 3000);
        return;
      }
      updateTerminalDrawer(sessionId, d => addDrawerTerminal(d, data.id, mode));
    } finally {
      creating.delete(key);
    }
  }, [workspace, accountId, sessionId, S.files.noRoot, S.terminal.startFailed]);

  useEffect(() => {
    if (open && !terms.length && workspace) void spawnTerminal();
  }, [open, terms.length, workspace, spawnTerminal]);

  const closeTerm = useCallback((id: string, killServer = true) => {
    if (!id || getState().accountId !== accountId) return;
    if (killServer) void api.closeTerminal(id);
    updateTerminalDrawer(sessionId, d => closeDrawerTerminal(d, id));
  }, [accountId, sessionId]);

  const endResize = useCallback((commit: boolean) => {
    const active = resizeRef.current;
    if (!active) return;
    resizeRef.current = null;
    delete document.documentElement.dataset.resizing;
    setDragHeight(null);
    if (commit) {
      setHeight(active.final);
      if (getState().accountId === accountId) updateTerminalDrawer(sessionId, d => ({ ...d, height: active.final }));
    }
  }, [accountId, sessionId]);

  useEffect(() => () => { delete document.documentElement.dataset.resizing; }, []);

  const startResize = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!e.isPrimary || e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    document.documentElement.dataset.resizing = "y";
    resizeRef.current = { y: e.clientY, h: height, final: height, pointerId: e.pointerId };
    setDragHeight(height);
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
      style={{ height: open ? (dragHeight ?? height) : 0 }}
      hidden={!open}
      aria-label={S.chat.terminalDrawerTitle}
    >
      <div
        className={"term-drawer-resize" + (dragHeight !== null ? " dragging" : "")}
        onPointerDown={startResize}
        onPointerMove={(e) => {
          const active = resizeRef.current;
          if (!e.isPrimary || !active || active.pointerId !== e.pointerId) return;
          const next = Math.min(MAX_H, Math.max(MIN_H, active.h + active.y - e.clientY));
          active.final = next;
          setDragHeight(next);
        }}
        onPointerUp={(e) => {
          if (!resizeRef.current || resizeRef.current.pointerId !== e.pointerId) return;
          if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
          endResize(true);
        }}
        onPointerCancel={() => endResize(false)}
        onLostPointerCapture={() => endResize(true)}
        title={S.files.resizeHandle}
      />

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
                  updateTerminalDrawer(sessionId, d => selectDrawerTerminal(d, tab.id));
                }}
              >
                <TerminalView
                  id={tab.id}
                  visible={open && shown}
                  focused={focused}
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
                        onClick={() => updateTerminalDrawer(sessionId, d => selectDrawerTerminal(d, tid))}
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
