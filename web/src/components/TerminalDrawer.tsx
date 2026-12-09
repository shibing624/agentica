import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import { IconChevronDown, IconClose, IconPlus, IconTerminal } from "../icons";
import { showToast } from "../store";
import { TerminalView } from "../workspace/TerminalView";

type DrawerTerm = { id: string; ordinal: number };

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
 * Bottom terminal drawer (t3code ThreadTerminalDrawer style), reusing
 * Agentica's live xterm.js TerminalView and /api/terminals backend.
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
  const [tabs, setTabs] = useState<DrawerTerm[]>([]);
  const [activeId, setActiveId] = useState<string>("");
  const [height, setHeight] = useState<number>(readDrawerHeight);
  const creatingRef = useRef(false);
  const dragRef = useRef<{ y: number; h: number } | null>(null);

  const spawnTerminal = useCallback(async () => {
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
      setTabs((prev) => {
        const nextOrd = prev.reduce((m, t) => Math.max(m, t.ordinal), 0) + 1;
        return [...prev, { id: data.id, ordinal: nextOrd }];
      });
      setActiveId(data.id);
    } finally {
      creatingRef.current = false;
    }
  }, [workspace, sessionId, S.files.noRoot, S.terminal.startFailed]);

  useEffect(() => {
    if (open && tabs.length === 0 && workspace) {
      void spawnTerminal();
    }
  }, [open, tabs.length, workspace, spawnTerminal]);

  const closeTerm = useCallback((id: string, killServer = true) => {
    if (killServer) void api.closeTerminal(id);
    setTabs((prev) => {
      const next = prev.filter((t) => t.id !== id);
      setActiveId((cur) => (cur === id ? (next[next.length - 1]?.id || "") : cur));
      if (next.length === 0) onClose();
      return next;
    });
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

  if (!tabs.length && !open) return null;

  return (
    <section
      className={"term-drawer" + (open ? " open" : "")}
      style={{ height: open ? height : 0 }}
      hidden={!open}
      aria-label={S.chat.terminalDrawerTitle}
    >
      <div className="term-drawer-resize" onMouseDown={startResize} title={S.files.resizeHandle} />
      <div className="term-drawer-head">
        <div className="term-drawer-tabs" role="tablist">
          {tabs.map((tab) => {
            const active = tab.id === activeId;
            return (
              <div
                key={tab.id}
                className={"term-drawer-tab" + (active ? " active" : "")}
                role="tab"
                aria-selected={active}
                onClick={() => setActiveId(tab.id)}
              >
                <IconTerminal />
                <span>{S.terminal.title(tab.ordinal)}</span>
                <button
                  type="button"
                  className="term-drawer-tab-close"
                  aria-label={S.common.close}
                  onClick={(e) => {
                    e.stopPropagation();
                    closeTerm(tab.id, true);
                  }}
                >
                  <IconClose />
                </button>
              </div>
            );
          })}
        </div>
        <div className="term-drawer-acts">
          <button
            type="button"
            className="ib"
            title={S.terminal.newTerminal}
            aria-label={S.terminal.newTerminal}
            onClick={() => void spawnTerminal()}
          >
            <IconPlus />
          </button>
          <button
            type="button"
            className="ib"
            title={S.chat.terminalDrawerClose}
            aria-label={S.chat.terminalDrawerClose}
            onClick={onClose}
          >
            <IconChevronDown />
          </button>
        </div>
      </div>
      <div className="term-drawer-body">
        {tabs.map((tab) => (
          <div key={tab.id} className="term-drawer-pane" hidden={tab.id !== activeId}>
            <TerminalView
              id={tab.id}
              visible={open && tab.id === activeId}
              onGone={() => closeTerm(tab.id, false)}
            />
          </div>
        ))}
      </div>
    </section>
  );
}
