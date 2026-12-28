import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useStrings } from "../i18n";
import { IconChevronDown, IconClose, IconSearch } from "../icons";
import { pageMatches, revealPageMatch } from "../lib/pageFind";

const EMPTY = { matches: [] as Range[], index: -1 };
const MATCH = "page-find-match";
const ACTIVE = "page-find-active";
const OPEN_FIND_EVENT = "agentica:page-find";

/** Open the in-page find bar (same as pressing Cmd/Ctrl+F). */
export function openPageFind() {
  window.dispatchEvent(new CustomEvent(OPEN_FIND_EVENT));
}

export function PageFind() {
  const S = useStrings();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [{ matches, index }, setResult] = useState(EMPTY);
  const [top, setTop] = useState(8);
  const input = useRef<HTMLInputElement>(null);
  const previousFocus = useRef<HTMLElement | null>(null);
  const bar = useRef<HTMLDivElement>(null);
  const current = matches[index];

  const close = () => {
    setOpen(false);
    setResult(EMPTY);
    if (previousFocus.current?.isConnected) previousFocus.current.focus({ preventScroll: true });
  };

  useEffect(() => {
    // Leave the browser's built-in find shortcut alone on older engines.
    if (!CSS.highlights) return;
    const activate = () => {
      if (open) {
        input.current?.focus({ preventScroll: true });
        input.current?.select();
      } else {
        previousFocus.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
        setOpen(true);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.isComposing) return;
      if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "f") {
        // Yield to the CodeMirror code viewer's own docked find bar when focus is inside it.
        const activeEl = document.activeElement;
        if (activeEl instanceof Element && activeEl.closest("[data-code-viewer]")) return;
        e.preventDefault();
        e.stopPropagation();
        activate();
      } else if (open && e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        close();
      }
    };
    window.addEventListener("keydown", onKey, true);
    window.addEventListener(OPEN_FIND_EVENT, activate);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener(OPEN_FIND_EVENT, activate);
    };
  }, [open]);

  useLayoutEffect(() => {
    if (!open) return;
    input.current?.focus({ preventScroll: true });
    input.current?.select();
  }, [open]);

  // Sit just under the page's top bar so the bar never covers its right-hand
  // controls (session details, panel toggles) — those stay clickable.
  useLayoutEffect(() => {
    if (!open) return;
    const measure = () => {
      const header = document.querySelector(".topbar");
      const bottom = header ? header.getBoundingClientRect().bottom : 0;
      setTop(Math.round(bottom + 8));
    };
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [open]);

  useEffect(() => {
    if (!open || !query.trim()) {
      setResult(EMPTY);
      return;
    }
    const first = pageMatches(document.body, query);
    setResult({ matches: first, index: first.length ? 0 : -1 });
    if (first.length) revealPageMatch(first[0]);

    let frame = 0;
    // Streaming replies and expanded panels can change without a navigation.
    const observer = new MutationObserver((records) => {
      if (frame || records.every((record) => bar.current?.contains(record.target))) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        const next = pageMatches(document.body, query);
        setResult((prev) => {
          const active = prev.matches[prev.index];
          const sameRange = (range: Range, other: Range) =>
            range.startContainer === other.startContainer && range.startOffset === other.startOffset &&
            range.endContainer === other.endContainer && range.endOffset === other.endOffset;
          if (next.length === prev.matches.length && next.every((range, i) => sameRange(range, prev.matches[i]))) return prev;
          const same = active ? next.findIndex((range) => sameRange(range, active)) : -1;
          const index = same >= 0 ? same : Math.min(Math.max(prev.index, 0), next.length - 1);
          return { matches: next, index };
        });
      });
    });
    observer.observe(document.body, {
      childList: true, characterData: true, subtree: true, attributes: true,
      attributeFilter: ["class", "style", "hidden", "open"],
    });
    return () => { observer.disconnect(); cancelAnimationFrame(frame); };
  }, [open, query]);

  useLayoutEffect(() => {
    if (!open) return;
    const highlight = new Highlight();
    for (const match of matches) highlight.add(match);
    CSS.highlights.set(MATCH, highlight);
    if (current) {
      const active = new Highlight(current);
      active.priority = 1;
      CSS.highlights.set(ACTIVE, active);
    }
    return () => { CSS.highlights.delete(MATCH); CSS.highlights.delete(ACTIVE); };
  }, [open, matches, current]);

  const move = (direction: number) => {
    if (!matches.length) return;
    const next = (index + direction + matches.length) % matches.length;
    setResult({ matches, index: next });
    revealPageMatch(matches[next]);
  };

  if (!open) return null;
  return (
    <div ref={bar} className="page-find" data-page-find role="search" aria-label={S.pageFind.label} style={{ top }}>
      <span className="page-find-icon" aria-hidden="true"><IconSearch /></span>
      <input ref={input} type="text" autoComplete="off" spellCheck={false} placeholder={S.pageFind.label}
             aria-label={S.pageFind.label} value={query} onChange={(e) => setQuery(e.target.value)}
             onKeyDown={(e) => {
               if (e.nativeEvent.isComposing) return;
               if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                 e.preventDefault();
                 move(e.key === "ArrowDown" ? 1 : -1);
                 return;
               }
               if (e.key !== "Enter" || e.nativeEvent.isComposing) return;
               e.preventDefault();
               move(e.shiftKey ? -1 : 1);
             }} />
      <span className="page-find-count" role="status">{query.trim() && S.pageFind.count(index + 1, matches.length)}</span>
      <button className="page-find-prev" type="button" title={S.pageFind.prev} aria-label={S.pageFind.prev} disabled={!matches.length} onClick={() => move(-1)}><IconChevronDown /></button>
      <button type="button" title={S.pageFind.next} aria-label={S.pageFind.next} disabled={!matches.length} onClick={() => move(1)}><IconChevronDown /></button>
      <button type="button" title={S.common.close} aria-label={S.common.close} onClick={close}><IconClose /></button>
    </div>
  );
}