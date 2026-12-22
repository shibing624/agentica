import { useEffect, useLayoutEffect, useMemo, useRef, useState, type RefObject } from "react";
import type { TurnOutlineItem } from "../api";
import { useStrings } from "../i18n";
import {
  CHAT_NAV_MIN_TICKS,
  activeTickTurn,
  buildChatNavTicks,
  ensureRailTickVisible,
  scrollChatToMessage,
  type ChatNavTick,
} from "../lib/chatNav";
import type { ChatMsg } from "../store";

/**
 * Codex-style chat navigation minimap:
 * - Positioned in the left gutter of the chat area.
 * - Shows only subtle dashes by default.
 * - Hovering a dash opens a popover with the question and, under it, what the
 *   turn answered (dsh `TurnNavigator` preview: one prompt line, up to three
 *   response lines) — the query alone cannot distinguish two turns that asked
 *   about the same file.
 * - Clicking jumps directly to that turn with a smooth scroll & subtle flash.
 * - Naturally hidden on narrower screens to avoid overlapping main conversation.
 */
export function ChatNav({
  sessionId,
  msgs,
  olderTurns = 0,
  hasOlder = false,
  hasNewer = false,
  outline,
  areaRef,
  onLeaveFollow,
  onRevealIdx,
  onLoadTurn,
}: {
  sessionId: string | null;
  msgs: ChatMsg[];
  olderTurns?: number;
  hasOlder?: boolean;
  hasNewer?: boolean;
  outline?: TurnOutlineItem[];
  areaRef: RefObject<HTMLDivElement | null>;
  onLeaveFollow: () => void;
  onRevealIdx?: (idx: number) => void;
  onLoadTurn?: (turn: number) => Promise<boolean>;
}) {
  const S = useStrings();
  const lastMsg = msgs.length ? msgs[msgs.length - 1] : undefined;
  const lastParts = lastMsg?.parts;
  const lastPart = lastParts?.length ? lastParts[lastParts.length - 1] : undefined;
  const lastTailSig = lastPart && "text" in lastPart ? lastPart.text.length : 0;
  const { ticks, tickKey } = useMemo(() => {
    const built = buildChatNavTicks(msgs, { olderTurns, hasOlder, hasNewer, outline });
    return {
      ticks: built,
      tickKey: built.map((t) => `${t.turn}:${t.idx ?? ""}`).join(","),
    };
  }, [msgs, msgs.length, lastMsg?.content, lastParts?.length, lastTailSig, olderTurns, hasOlder, hasNewer, outline]);
  const ticksRef = useRef<ChatNavTick[]>(ticks);
  ticksRef.current = ticks;
  const leaveRef = useRef(onLeaveFollow);
  leaveRef.current = onLeaveFollow;
  const navRef = useRef<HTMLElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const jumpSeqRef = useRef(0);
  const pendingJumpRef = useRef<{ seq: number; turn: number } | null>(null);
  const [activeTurn, setActiveTurn] = useState<number | null>(null);
  const [loadingTurn, setLoadingTurn] = useState<number | null>(null);
  // The popover lives on the nav, outside the scrolling list: inside it, the
  // list's overflow clip cut off anything taller than the rail itself.
  const [hover, setHover] = useState<{ turn: number; top: number; left: number } | null>(null);

  const showLabel = (turn: number, tick: HTMLElement) => {
    const nav = navRef.current;
    if (!nav) return;
    const n = nav.getBoundingClientRect();
    const r = tick.getBoundingClientRect();
    setHover({ turn, top: r.top + r.height / 2 - n.top, left: r.right - n.left });
  };
  const hoverTick = hover ? ticks.find((t) => t.turn === hover.turn) : undefined;

  const syncActive = () => {
    const area = areaRef.current;
    if (!area) return;
    setActiveTurn(activeTickTurn(ticksRef.current, area));
  };

  const jumpTo = (tick: ChatNavTick) => {
    const area = areaRef.current;
    if (!area) return;
    const seq = ++jumpSeqRef.current;
    leaveRef.current();
    if (tick.idx != null) {
      setLoadingTurn(null);
      if (scrollChatToMessage(area, tick.idx)) {
        pendingJumpRef.current = null;
        setActiveTurn(tick.turn);
        return;
      }
      if (onRevealIdx) {
        pendingJumpRef.current = { seq, turn: tick.turn };
        onRevealIdx(tick.idx);
      }
      return;
    }
    if (!onLoadTurn) return;
    pendingJumpRef.current = { seq, turn: tick.turn };
    setLoadingTurn(tick.turn);
    void onLoadTurn(tick.turn).then((ok) => {
      if (jumpSeqRef.current !== seq) return;
      if (!ok) {
        // Only abandon if the target turn really failed to arrive; a concurrent
        // load may already have anchored it while this call returned false.
        const current = ticksRef.current.find((t) => t.turn === tick.turn);
        if (!current || current.idx == null) {
          pendingJumpRef.current = null;
          setLoadingTurn(null);
        }
        return;
      }
      // Even on `ok`, schedule a post-commit check: if the loaded window still
      // does not contain `tick.turn` (e.g. stale outline), clear the spinner so
      // the tick cannot pulse forever.
      requestAnimationFrame(() => {
        if (jumpSeqRef.current !== seq || pendingJumpRef.current?.seq !== seq) return;
        const current = ticksRef.current.find((t) => t.turn === tick.turn);
        if (!current || current.idx == null) {
          pendingJumpRef.current = null;
          setLoadingTurn(null);
        }
      });
    });
  };

  useEffect(() => {
    jumpSeqRef.current += 1;
    pendingJumpRef.current = null;
    setLoadingTurn(null);
    setHover(null);
  }, [sessionId]);

  // Complete a jump once the target turn is paged in and/or revealed in the DOM.
  useLayoutEffect(() => {
    const pending = pendingJumpRef.current;
    const area = areaRef.current;
    if (!pending || !area) return;
    const target = ticksRef.current.find((t) => t.turn === pending.turn);
    if (!target || target.idx == null) {
      if (!hasOlder && !hasNewer) {
        pendingJumpRef.current = null;
        setLoadingTurn((cur) => (cur === pending.turn ? null : cur));
      }
      return;
    }
    if (scrollChatToMessage(area, target.idx)) {
      pendingJumpRef.current = null;
      setLoadingTurn((cur) => (cur === pending.turn ? null : cur));
      setActiveTurn(target.turn);
      return;
    }
    onRevealIdx?.(target.idx);
  });

  useEffect(() => {
    const area = areaRef.current;
    if (!area) return;
    syncActive();
    area.addEventListener("scroll", syncActive, { passive: true });
    return () => area.removeEventListener("scroll", syncActive);
  }, [areaRef, tickKey]);

  useEffect(() => {
    const list = listRef.current;
    const area = areaRef.current;
    if (!list || !area) return;
    const onWheel = (e: WheelEvent) => {
      if (list.scrollHeight > list.clientHeight + 1) {
        const atTop = list.scrollTop <= 0 && e.deltaY < 0;
        const atBottom = list.scrollTop + list.clientHeight >= list.scrollHeight - 1 && e.deltaY > 0;
        if (!atTop && !atBottom) return;
      }
      e.preventDefault();
      leaveRef.current();
      area.scrollTop += e.deltaY;
      syncActive();
    };
    list.addEventListener("wheel", onWheel, { passive: false });
    return () => list.removeEventListener("wheel", onWheel);
  }, [areaRef, tickKey]);

  useLayoutEffect(() => {
    const list = listRef.current;
    if (list == null || activeTurn == null) return;
    ensureRailTickVisible(list, activeTurn);
  }, [activeTurn, tickKey]);

  if (ticks.length < CHAT_NAV_MIN_TICKS) return null;

  return (
    <nav ref={navRef} className="chat-nav" aria-label={S.chat.navAria}>
      <div ref={listRef} className="chat-nav-list" onScroll={() => setHover(null)}>
        {ticks.map((t) => (
          <button
            key={t.turn}
            type="button"
            className="chat-nav-tick"
            data-turn={t.turn}
            data-idx={t.idx ?? undefined}
            data-loading={loadingTurn === t.turn ? "true" : undefined}
            aria-current={t.turn === activeTurn ? "true" : undefined}
            aria-label={t.query || S.chat.navEmpty}
            onMouseEnter={(e) => showLabel(t.turn, e.currentTarget)}
            onFocus={(e) => showLabel(t.turn, e.currentTarget)}
            onMouseLeave={() => setHover(null)}
            onBlur={() => setHover(null)}
            onClick={(e) => {
              e.preventDefault();
              jumpTo(t);
            }}
          >
            <span className="chat-nav-dash" />
          </button>
        ))}
      </div>
      {hover && hoverTick && (
        <span className="chat-nav-label" style={{ top: hover.top, left: hover.left }}>
          <span className="chat-nav-label-text">{hoverTick.query || S.chat.navEmpty}</span>
          {hoverTick.answer && <span className="chat-nav-label-answer">{hoverTick.answer}</span>}
        </span>
      )}
    </nav>
  );
}
