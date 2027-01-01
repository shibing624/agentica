import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { IconCheck, IconCopy, IconSearch } from "../../icons";
import { readPreviewScroll, writePreviewScroll } from "../../lib/previewScroll";
import { useAppState } from "../../store";
import { PreviewEditor } from "./editor";
import { grammarIdForFilename } from "./grammar";

export interface CodeViewerProps {
  code: string;
  filename: string;
  wrap?: boolean;
  editable?: boolean;
  onChange?: (text: string, composing?: boolean) => void;
  onSave?: () => void;
  onBlur?: () => void;
  revealLine?: number;
  revealEndLine?: number;
  revealNonce?: number;
  active?: boolean;
  scrollKey?: string;
  onMountError?: () => void;
}

function isDarkTheme(): boolean {
  if (typeof document === "undefined") return false;
  return document.documentElement.getAttribute("data-theme") === "dark";
}

function useDarkTheme(): boolean {
  const [dark, setDark] = useState(isDarkTheme);
  useEffect(() => {
    if (typeof MutationObserver === "undefined" || typeof document === "undefined") return;
    const obs = new MutationObserver(() => {
      setDark(isDarkTheme());
    });
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => obs.disconnect();
  }, []);
  return dark;
}

export default function CodeViewer({
  code,
  filename,
  wrap = false,
  editable = false,
  onChange,
  onSave,
  onBlur,
  revealLine,
  revealEndLine,
  revealNonce = 0,
  active = true,
  scrollKey = "",
  onMountError,
}: CodeViewerProps) {
  const s = useAppState();
  const dark = useDarkTheme();
  const editorRef = useRef<PreviewEditor | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const [searchOpen, setSearchOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const [failed, setFailed] = useState(false);
  const activeRef = useRef(active);
  activeRef.current = active;
  const scrollKeyRef = useRef(scrollKey);
  scrollKeyRef.current = scrollKey;
  const restoringScrollRef = useRef(false);

  const langLabel = grammarIdForFilename(filename) || "text";
  const zh = s.lang === "zh";
  const phrases = useMemo<Record<string, string>>(() => ({
    Find: zh ? "在文件中查找…" : "Find in file…",
    next: zh ? "下一个匹配" : "Next match",
    previous: zh ? "上一个匹配" : "Previous match",
    "match case": zh ? "区分大小写" : "Match case",
    "by word": zh ? "全词匹配" : "Match whole word",
    regexp: zh ? "正则表达式" : "Regular expression",
    close: zh ? "关闭查找" : "Close find",
    "current match": zh ? "当前匹配" : "Current match",
    "on line": zh ? "位于第" : "on line",
    "match count": "$1 / $2",
    "no results": zh ? "无匹配" : "No results",
  }), [zh]);

  const latestRef = useRef({
    code, wrap, dark, phrases, filename, editable, onChange, onSave, onBlur, onMountError,
  });
  latestRef.current = { code, wrap, dark, phrases, filename, editable, onChange, onSave, onBlur, onMountError };

  const mountRef = useCallback((node: HTMLDivElement | null) => {
    editorRef.current?.destroy();
    editorRef.current = null;
    if (!node) return;
    try {
      const cur = latestRef.current;
      editorRef.current = new PreviewEditor(node, {
        text: cur.code,
        wrap: cur.wrap,
        dark: cur.dark,
        phrases: cur.phrases,
        label: cur.filename || "Source code",
        filename: cur.filename,
        editable: cur.editable,
        onChange: (next, composing) => latestRef.current.onChange?.(next, composing),
        onSave: () => latestRef.current.onSave?.(),
        onBlur: () => latestRef.current.onBlur?.(),
        onSearchOpenChange: setSearchOpen,
      });
    } catch {
      setFailed(true);
      latestRef.current.onMountError?.();
    }
  }, []);

  // Push prop updates into the live CodeMirror instance synchronously before scroll restore.
  useLayoutEffect(() => {
    editorRef.current?.update({
      text: code,
      wrap,
      dark,
      phrases,
      label: filename || "Source code",
      filename,
      editable,
      onChange: (next, composing) => latestRef.current.onChange?.(next, composing),
      onSave: () => latestRef.current.onSave?.(),
      onBlur: () => latestRef.current.onBlur?.(),
    });
  }, [code, wrap, dark, phrases, filename, editable]);

  // Record user scroll positions into previewScroll cache.
  useEffect(() => {
    const view = editorRef.current?.view;
    if (!view || !scrollKey) return;
    const scroller = view.scrollDOM;
    const onScroll = () => {
      if (!activeRef.current || restoringScrollRef.current || scroller.clientHeight <= 0) return;
      writePreviewScroll(scrollKeyRef.current, scroller.scrollTop);
    };
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => scroller.removeEventListener("scroll", onScroll);
  }, [scrollKey, failed]);

  // Restore saved scroll offset (including 0 for freshly opened files) when becoming active.
  useLayoutEffect(() => {
    const ed = editorRef.current;
    if (!ed || !active || !scrollKey || (revealLine && revealLine > 0)) return;
    const saved = readPreviewScroll(scrollKey);
    restoringScrollRef.current = true;
    ed.restoreScroll(saved);
    const raf = requestAnimationFrame(() => {
      restoringScrollRef.current = false;
    });
    return () => {
      cancelAnimationFrame(raf);
      restoringScrollRef.current = false;
    };
  }, [active, scrollKey, revealLine, filename]);

  // Explicit line/range reveal with 2s fade decoration (once per target, never on edits).
  const lastRevealedRef = useRef("");
  useEffect(() => {
    if (!active || !revealLine || revealLine < 1 || !code) return;
    const key = `${filename}:${revealLine}:${revealEndLine ?? ""}:${revealNonce}`;
    if (lastRevealedRef.current === key) return;
    lastRevealedRef.current = key;
    editorRef.current?.revealLine(revealLine, revealEndLine);
  }, [active, filename, revealLine, revealEndLine, revealNonce, code]);

  // Scoped Cmd/Ctrl+F opens CodeMirror's find bar; Cmd/Ctrl+S flushes save when editable.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.isComposing || !activeRef.current) return;
      if (!(e.ctrlKey || e.metaKey) || e.altKey || e.shiftKey) return;
      const root = rootRef.current;
      if (!root || !root.contains(document.activeElement)) return;
      const key = e.key.toLowerCase();
      if (key === "f") {
        e.preventDefault();
        e.stopPropagation();
        editorRef.current?.openSearch();
      } else if (key === "s" && latestRef.current.editable) {
        e.preventDefault();
        e.stopPropagation();
        latestRef.current.onSave?.();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, []);

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1200);
    return () => window.clearTimeout(timer);
  }, [copied]);

  if (failed) return null;

  const copyAll = () => {
    void navigator.clipboard?.writeText(code).then(() => setCopied(true)).catch(() => {});
  };

  return (
    <div ref={rootRef} className="cm-code-viewer" data-code-viewer="">
      <div className="cm-code-viewer-bar">
        <span className="cm-code-viewer-lang">{langLabel}</span>
        <div className="cm-code-viewer-actions">
          <button
            type="button"
            className={"cm-code-viewer-btn" + (searchOpen ? " active" : "")}
            title={zh ? "在文件中查找 (Cmd/Ctrl+F)" : "Find in file (Cmd/Ctrl+F)"}
            aria-label={zh ? "在文件中查找" : "Find in file"}
            aria-pressed={searchOpen}
            onClick={() => editorRef.current?.toggleSearch()}
          >
            <IconSearch />
          </button>
          <button
            type="button"
            className={"cm-code-viewer-btn" + (copied ? " active" : "")}
            title={copied ? (zh ? "已复制" : "Copied") : (zh ? "复制代码" : "Copy code")}
            aria-label={copied ? (zh ? "已复制" : "Copied") : (zh ? "复制代码" : "Copy code")}
            onClick={copyAll}
          >
            {copied ? <IconCheck /> : <IconCopy />}
          </button>
        </div>
      </div>
      <div ref={mountRef} className="cm-code-viewer-host" />
    </div>
  );
}
