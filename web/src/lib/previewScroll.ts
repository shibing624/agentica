import { useEffect, useLayoutEffect, useRef, type RefObject } from "react";

const STORAGE_KEY = "ag_preview_scroll_v1";
const MAX_ENTRIES = 200;

let cache: Map<string, number> | null = null;

function loadCache(): Map<string, number> {
  if (cache) return cache;
  const map = new Map<string, number>();
  try {
    const raw = typeof sessionStorage !== "undefined" ? sessionStorage.getItem(STORAGE_KEY) : null;
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        for (const entry of parsed) {
          if (
            Array.isArray(entry)
            && typeof entry[0] === "string"
            && typeof entry[1] === "number"
            && Number.isFinite(entry[1])
            && entry[1] >= 0
          ) {
            map.set(entry[0], entry[1]);
          }
        }
      }
    }
  } catch {
    // Storage unavailable or malformed: fall back to in-memory map.
  }
  cache = map;
  return map;
}

function persistCache(map: Map<string, number>): void {
  try {
    if (typeof sessionStorage === "undefined") return;
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify([...map.entries()]));
  } catch {
    // Quota or private mode: keep working in-memory.
  }
}

export function previewScrollKey(scope: string, target: string, view: string): string {
  return `${scope}\0${target}\0${view}`;
}

export function readPreviewScroll(key: string): number {
  if (!key) return 0;
  const value = loadCache().get(key);
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 0;
}

export function writePreviewScroll(key: string, top: number): void {
  if (!key || !Number.isFinite(top)) return;
  const next = Math.max(0, Math.round(top));
  const map = loadCache();
  if (map.get(key) === next) return;
  // Refresh LRU order on update.
  map.delete(key);
  if (next > 0) {
    map.set(key, next);
    while (map.size > MAX_ENTRIES) {
      const oldest = map.keys().next().value;
      if (oldest === undefined) break;
      map.delete(oldest);
    }
  }
  persistCache(map);
}

/** Test helper to reset the module cache between cases. */
export function _resetPreviewScrollCache(): void {
  cache = null;
}

/**
 * Remember and restore vertical scroll position for a right-sidebar preview
 * container across tab switches (`hidden` / `display: none` resets `scrollTop`
 * to 0 in Chromium/WebKit), panel collapse/reopen, session switches, and page
 * reloads.
 */
export function useRememberScroll(
  ref: RefObject<HTMLElement | null>,
  opts: {
    scrollKey?: string;
    active: boolean;
    /** False while content is still loading; flipping true triggers restore. */
    ready?: boolean;
    /** Skip restoring saved scroll while an explicit line-jump reveal is pending. */
    suspendRestore?: boolean;
    /** Optional version/content token that may re-render layout asynchronously. */
    contentToken?: string | number;
  },
): void {
  const { scrollKey = "", active, ready = true, suspendRestore = false, contentToken } = opts;
  const activeRef = useRef(active);
  activeRef.current = active;
  const keyRef = useRef(scrollKey);
  keyRef.current = scrollKey;
  const restoringRef = useRef(false);

  // Record user scroll positions while the container is actually visible.
  // Hiding a tab (`display: none`) resets scrollTop to 0 and collapses
  // clientHeight to 0; checking both prevents clobbering the saved offset.
  useEffect(() => {
    const el = ref.current;
    if (!el || !scrollKey) return;
    const onScroll = () => {
      if (!activeRef.current || restoringRef.current || el.clientHeight <= 0) return;
      writePreviewScroll(keyRef.current, el.scrollTop);
    };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      el.removeEventListener("scroll", onScroll);
    };
  }, [ref, scrollKey, ready, contentToken]);

  // Restore saved offset when becoming active or once content renders.
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || !scrollKey || !active || !ready || suspendRestore) return;
    const target = readPreviewScroll(scrollKey);
    if (target <= 0) return;

    let done = false;
    let rafId = 0;
    let timerId = 0;
    let ro: ResizeObserver | null = null;
    restoringRef.current = true;

    const finish = () => {
      if (done) return;
      done = true;
      restoringRef.current = false;
      if (rafId) cancelAnimationFrame(rafId);
      if (timerId) window.clearTimeout(timerId);
      ro?.disconnect();
      el.removeEventListener("wheel", finish);
      el.removeEventListener("pointerdown", finish);
      el.removeEventListener("touchstart", finish);
      el.removeEventListener("keydown", finish);
    };

    const apply = () => {
      if (done || !activeRef.current) return false;
      if (el.clientHeight <= 0) return false;
      const maxScroll = Math.max(0, el.scrollHeight - el.clientHeight);
      el.scrollTop = Math.min(target, maxScroll);
      if (maxScroll >= target - 1) {
        // Release restoring guard on the next frame so the scroll event
        // dispatched by setting `el.scrollTop` is ignored cleanly.
        rafId = requestAnimationFrame(finish);
        return true;
      }
      return false;
    };

    if (apply()) {
      return () => finish();
    }

    el.addEventListener("wheel", finish, { once: true, passive: true });
    el.addEventListener("pointerdown", finish, { once: true });
    el.addEventListener("touchstart", finish, { once: true, passive: true });
    el.addEventListener("keydown", finish, { once: true });

    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(() => {
        apply();
      });
      ro.observe(el);
      const child = el.firstElementChild;
      if (child) ro.observe(child);
    }
    // Bounded fallback so an edited shorter file never traps the guard.
    timerId = window.setTimeout(finish, 1800);

    return () => finish();
  }, [ref, scrollKey, active, ready, suspendRestore, contentToken]);
}
