/**
 * Right side of a preview bar: view-mode menu, line-wrap toggle, refresh,
 * download, and an "open with" split button (text editor; the menu adds the
 * default app and "show in folder"). Shared by the workspace file preview and SKILL.md.
 */
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import * as api from "../api";
import { CopyIconButton } from "../components/CopyButton";
import { useStrings } from "../i18n";
import {
  IconChevronDown, IconCopy, IconDownload, IconEditorApp, IconExternal, IconFinder,
  IconNowrap, IconRefresh, IconTick, IconWrap,
} from "../icons";
import { useRememberScroll, writePreviewScroll } from "../lib/previewScroll";
import { showToast } from "../store";

export type ViewMode = "markdown" | "web" | "table" | "code" | "text";

export function useDismiss(open: boolean, close: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) close(); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") close(); };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, close]);
  return ref;
}

export function PreviewActions({
  modes, mode, onMode, wrap, onToggleWrap, onRefresh, refreshing, absPath, downloadHref, downloadName, endAction,
}: {
  modes: ViewMode[];
  mode: ViewMode;
  onMode: (mode: ViewMode) => void;
  /** When defined, shows dsh's wrap/nowrap toggle in the preview header. */
  wrap?: boolean;
  onToggleWrap?: () => void;
  onRefresh: () => void;
  refreshing?: boolean;
  /** Absolute path on this machine; enables "open with". */
  absPath?: string;
  downloadHref?: string;
  downloadName?: string;
  /** Optional control anchored at the far right of the preview bar (e.g. file-tree toggle). */
  endAction?: ReactNode;
}) {
  const S = useStrings();
  const P = S.files;
  const [modeOpen, setModeOpen] = useState(false);
  const [openMenu, setOpenMenu] = useState(false);
  const modeRef = useDismiss(modeOpen, () => setModeOpen(false));
  const openRef = useDismiss(openMenu, () => setOpenMenu(false));
  const label = (m: ViewMode) => ({ markdown: P.viewMarkdown, web: P.viewWeb, table: P.viewTable, code: P.viewCode, text: P.viewText })[m];

  const open = (app: "editor" | "finder" | "reveal") => {
    setOpenMenu(false);
    if (!absPath) return;
    void api.openPathApi(absPath, app).then(({ ok, data }) => {
      if (!ok) showToast((data as any)?.detail || S.chat.openFailed, 2500);
    });
  };

  return (
    <div className="pv-actions">
      {modes.length > 1 && (
        <div className="pv-menu-wrap" ref={modeRef}>
          <button type="button" className={"pv-mode" + (modeOpen ? " on" : "")} aria-haspopup="menu" aria-expanded={modeOpen}
                  onClick={() => setModeOpen((v) => !v)}>
            {label(mode)}
          </button>
          {modeOpen && (
            <div className="pv-menu" role="menu">
              {modes.map((m) => (
                <button key={m} type="button" role="menuitemradio" aria-checked={m === mode} className="pv-menu-item"
                        onClick={() => { onMode(m); setModeOpen(false); }}>
                  <span>{label(m)}</span>
                  {m === mode && <IconTick />}
                </button>
              ))}
            </div>
          )}
        </div>
      )}
      {wrap !== undefined && onToggleWrap && (
        <button
          type="button"
          className="pv-icon"
          aria-pressed={wrap}
          aria-label={P.wrapAria}
          title={wrap ? P.diffNoWrap : P.diffWrap}
          onClick={onToggleWrap}
        >
          {wrap ? <IconNowrap /> : <IconWrap />}
        </button>
      )}
      <button type="button" className={"pv-icon" + (refreshing ? " spinning" : "")} title={P.refresh} aria-label={P.refresh}
              onClick={onRefresh}>
        <IconRefresh />
      </button>
      {downloadHref && (
        <a className="pv-icon" href={downloadHref} download={downloadName} title={P.download} aria-label={P.download}>
          <IconDownload />
        </a>
      )}
      {absPath && (
        <div className="pv-menu-wrap" ref={openRef}>
          <div className={"pv-split" + (openMenu ? " on" : "")}>
            <button type="button" className="pv-split-main" title={P.openInEditor} aria-label={P.openInEditor}
                    onClick={() => open("editor")}>
              <IconEditorApp />
            </button>
            <button type="button" className="pv-split-arrow" title={P.openWith} aria-label={P.openWith}
                    aria-haspopup="menu" aria-expanded={openMenu} onClick={() => setOpenMenu((v) => !v)}>
              <IconChevronDown />
            </button>
          </div>
          {openMenu && (
            <div className="pv-menu right" role="menu">
              <button type="button" role="menuitem" className="pv-menu-item" onClick={() => open("editor")}>
                <span className="pv-menu-ico"><IconEditorApp /></span><span>{P.openInEditor}</span>
              </button>
              <button type="button" role="menuitem" className="pv-menu-item" onClick={() => open("finder")}>
                <span className="pv-menu-ico"><IconExternal /></span><span>{P.openDefault}</span>
              </button>
              <button type="button" role="menuitem" className="pv-menu-item"
                      onClick={() => {
                        setOpenMenu(false);
                        void navigator.clipboard.writeText(absPath).then(() => showToast(S.common.copied));
                      }}>
                <span className="pv-menu-ico"><IconCopy /></span><span>{P.copyPath}</span>
              </button>
              <div className="pv-menu-sep" />
              <button type="button" role="menuitem" className="pv-menu-item" onClick={() => open("reveal")}>
                <span className="pv-menu-ico"><IconFinder /></span><span>{P.revealInFolder}</span>
              </button>
            </div>
          )}
        </div>
      )}
      {endAction}
    </div>
  );
}

/** Plain text in the sidebar preview (dsh `TextBody`: flush on pane background, controllable wrap). */
export function PlainText({
  text, label, wrap = true, editable = false, onChange, onSave, onBlur, revealLine, revealNonce = 0, active = true, scrollKey,
}: {
  text: string;
  label?: string;
  wrap?: boolean;
  editable?: boolean;
  onChange?: (next: string, composing?: boolean) => void;
  onSave?: () => void;
  onBlur?: () => void;
  revealLine?: number;
  revealNonce?: number;
  active?: boolean;
  scrollKey?: string;
}) {
  const preRef = useRef<HTMLPreElement>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const composingRef = useRef(false);
  const scrollElRef = editable && onChange ? taRef : preRef;
  const lastRevealedKey = useRef("");
  const revealTargetKey = revealLine && revealLine >= 1 && text.length > 0 ? `${scrollKey ?? ""}:${revealLine}:${revealNonce}` : "";
  const hasPendingReveal = !!revealTargetKey && lastRevealedKey.current !== revealTargetKey;

  useRememberScroll(scrollElRef, {
    scrollKey,
    active,
    ready: text.length > 0,
    suspendRestore: hasPendingReveal,
    contentToken: editable ? (text.length > 0 ? "ready" : "") : text.length,
  });

  useLayoutEffect(() => {
    const el = scrollElRef.current;
    if (!el || !revealLine || revealLine < 1 || !revealTargetKey) return;
    const scrollToTarget = () => {
      if (!active || el.clientHeight <= 0) return false;
      if (lastRevealedKey.current === revealTargetKey) return true;
      lastRevealedKey.current = revealTargetKey;
      const total = text.split("\n").length;
      const ratio = Math.min(revealLine - 1, Math.max(0, total - 1)) / Math.max(1, total);
      el.scrollTop = Math.max(0, ratio * el.scrollHeight - el.clientHeight / 2);
      if (scrollKey) writePreviewScroll(scrollKey, el.scrollTop);
      return true;
    };
    if (scrollToTarget()) return;
    const ro = new ResizeObserver(() => {
      if (scrollToTarget()) ro.disconnect();
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [text, revealLine, revealNonce, revealTargetKey, active, scrollKey, scrollElRef]);
  return (
    <div className={"pv-plain" + (wrap ? " wrap" : "")} data-code-wrap={wrap}>
      <CopyIconButton className="pv-plain-copy" text={text} />
      {editable && onChange ? (
        <textarea
          ref={taRef}
          className="pv-plain-editor"
          aria-label={label || "Plain text"}
          value={text}
          spellCheck={false}
          wrap={wrap ? "soft" : "off"}
          onCompositionStart={() => { composingRef.current = true; }}
          onCompositionEnd={(e) => {
            composingRef.current = false;
            onChange(e.currentTarget.value, false);
          }}
          onChange={(e) => onChange(e.currentTarget.value, composingRef.current)}
          onBlur={() => onBlur?.()}
          onKeyDown={(e) => {
            if (!e.nativeEvent.isComposing && (e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "s") {
              e.preventDefault();
              e.stopPropagation();
              onSave?.();
            }
          }}
        />
      ) : (
        <pre ref={preRef}>{text}</pre>
      )}
    </div>
  );
}
