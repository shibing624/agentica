import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { createPortal } from "react-dom";
import * as api from "../api";
import { useStrings } from "../i18n";
import { IconClose, IconExternal, IconLaptop, IconPin, IconPinOff } from "../icons";
import {
  clampFloatRect, CUA_FLOAT_AUTOHIDE_MS, CUA_FLOAT_DEFAULT_EDGE,
  cuaPipUrl, resizeFloatRect, resolveCuaDisplayState, restoreFloatRect,
  shouldAutoHideCuaFloat, sizeForLongEdge, writeStoredFloatRect,
  type FloatRect, type ResizeCorner,
} from "../lib/cuaFloat";
import { closeCuaFloat, toggleCuaFloatPin, useAppState } from "../store";

/** `localStorage` can throw (private mode, blocked storage); the float then just uses defaults. */
function rectStorage() {
  try {
    return typeof localStorage === "undefined" ? null : localStorage;
  } catch {
    return null;
  }
}

function viewportNow() {
  return {
    width: typeof window !== "undefined" ? window.innerWidth : 1280,
    height: typeof window !== "undefined" ? window.innerHeight : 800,
  };
}

function CuaAppGlyph({ name }: { name: string }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => { setFailed(false); }, [name]);
  if (!name || failed) return <IconLaptop />;
  return (
    <img
      className="cua-app-icon"
      src={api.cuaAppIconUrl(name)}
      alt=""
      width={14}
      height={14}
      draggable={false}
      onError={() => setFailed(true)}
    />
  );
}

export function CuaFloatLayer({
  sessionId,
  turnBusy,
  hasPendingApproval = false,
  hasPendingQuestion = false,
}: {
  sessionId: string | null;
  turnBusy: boolean;
  hasPendingApproval?: boolean;
  hasPendingQuestion?: boolean;
}) {
  const s = useAppState();
  const S = useStrings();
  const cua = sessionId ? s.cuaBySession[sessionId] : undefined;
  const isVisible = Boolean(sessionId && cua?.floatOpen);

  // Open where the user left it last time; only a never-touched float adapts
  // its size to the frame aspect (the image is object-fit: contain anyway).
  const [boot] = useState(() => restoreFloatRect(rectStorage(), viewportNow()));
  const [aspect, setAspect] = useState(boot.rect.width / boot.rect.height);
  const [rect, setRect] = useState<FloatRect>(boot.rect);
  const rectRef = useRef(rect);
  rectRef.current = rect;
  const userSizedRef = useRef(boot.restored);
  const [interacting, setInteracting] = useState(false);
  const interactionRef = useRef<
    | { kind: "drag"; startX: number; startY: number; startRect: FloatRect }
    | { kind: "resize"; corner: ResizeCorner; startX: number; startY: number; startRect: FloatRect }
    | null
  >(null);

  // Re-clamp on viewport resize.
  useEffect(() => {
    const onResize = () => {
      setRect((prev) => clampFloatRect(prev, { width: window.innerWidth, height: window.innerHeight }));
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  // Auto-hide after turn ends unless pinned.
  useEffect(() => {
    if (!sessionId || !cua) return;
    if (!shouldAutoHideCuaFloat({
      floatOpen: cua.floatOpen,
      pinned: cua.pinned,
      cuaStatus: cua.status,
      turnBusy,
      hasPendingApproval,
      hasPendingQuestion,
    })) {
      return;
    }
    const timer = window.setTimeout(() => {
      closeCuaFloat(sessionId, { auto: true });
    }, CUA_FLOAT_AUTOHIDE_MS);
    return () => window.clearTimeout(timer);
  }, [sessionId, cua?.floatOpen, cua?.pinned, cua?.status, turnBusy, hasPendingApproval, hasPendingQuestion]);

  // Global pointer tracking during drag or resize.
  useEffect(() => {
    if (!interacting) return;
    const onMove = (e: PointerEvent) => {
      const cur = interactionRef.current;
      if (!cur) return;
      const vp = { width: window.innerWidth, height: window.innerHeight };
      const dx = e.clientX - cur.startX;
      const dy = e.clientY - cur.startY;
      if (cur.kind === "drag") {
        setRect(clampFloatRect({
          ...cur.startRect,
          x: cur.startRect.x + dx,
          y: cur.startRect.y + dy,
        }, vp));
      } else {
        setRect(resizeFloatRect(cur.startRect, cur.corner, dx, dy, aspect, vp));
      }
    };
    const onUp = () => {
      interactionRef.current = null;
      setInteracting(false);
      // A move or a resize is the user's decision: remember it for next time.
      userSizedRef.current = true;
      writeStoredFloatRect(rectStorage(), rectRef.current);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, [interacting, aspect]);

  if (!isVisible || !sessionId || !cua || typeof document === "undefined") return null;

  const startDrag = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    if ((e.target as HTMLElement).closest("button, [data-resize-corner]")) return;
    e.preventDefault();
    interactionRef.current = { kind: "drag", startX: e.clientX, startY: e.clientY, startRect: rect };
    setInteracting(true);
  };

  const startResize = (corner: ResizeCorner) => (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    interactionRef.current = { kind: "resize", corner, startX: e.clientX, startY: e.clientY, startRect: rect };
    setInteracting(true);
  };

  const openPopout = () => {
    window.open(
      cuaPipUrl(sessionId),
      `agentica-cua-${sessionId}`,
      "width=420,height=320,resizable=yes",
    );
  };

  const displayState = resolveCuaDisplayState({
    cuaStatus: cua.status,
    turnBusy,
    hasPendingApproval,
    hasPendingQuestion,
  });
  const isRunning = displayState === "running";
  const isPaused = displayState === "paused_approval" || displayState === "paused_question";
  const statusText = displayState === "paused_approval"
    ? S.chat.cuaPausedApproval
    : displayState === "paused_question"
      ? S.chat.cuaPausedQuestion
      : isRunning
        ? S.chat.detailsCuaOperating
        : "";
  const captionParts = [cua.appName || S.chat.detailsCuaTitle, cua.step].filter(Boolean);

  return createPortal(
    <div
      className={
        "cua-float"
        + (isRunning ? " running" : "")
        + (isPaused ? " paused" : "")
        + (interacting ? " dragging" : "")
      }
      style={{ left: rect.x, top: rect.y, width: rect.width, height: rect.height }}
      role="region"
      aria-label={S.chat.detailsCuaTitle}
      onPointerDown={startDrag}
    >
      {statusText && (
        <div className={"cua-status-capsule" + (isPaused ? " paused" : " running")} role="status">
          <span className={"cua-status-dot" + (isPaused ? " paused" : " running")} />
          <span>{statusText}</span>
        </div>
      )}
      {cua.frameUrl ? (
        <img
          className="cua-float-img"
          src={cua.frameUrl}
          alt={captionParts.join(" · ")}
          draggable={false}
          onLoad={(e) => {
            if (userSizedRef.current) return;
            const nw = e.currentTarget.naturalWidth;
            const nh = e.currentTarget.naturalHeight;
            if (nw > 0 && nh > 0) {
              const nextAspect = nw / nh;
              if (Math.abs(nextAspect - aspect) > 0.02) {
                setAspect(nextAspect);
                setRect((prev) => {
                  const longEdge = Math.max(prev.width, prev.height) || CUA_FLOAT_DEFAULT_EDGE;
                  const nextSize = sizeForLongEdge(longEdge, nextAspect);
                  return clampFloatRect(
                    { ...prev, width: nextSize.width, height: nextSize.height },
                    { width: window.innerWidth, height: window.innerHeight },
                  );
                });
              }
            }
          }}
        />
      ) : (
        <div className="cua-float-empty">
          <span className="cua-float-empty-icon"><CuaAppGlyph name={cua.appName} /></span>
          <span className="cua-float-empty-text">{cua.step || S.chat.cuaWaitingFrame}</span>
        </div>
      )}

      <div className="cua-float-overlay">
        <div className="cua-float-caption" title={captionParts.join(" · ")}>
          <span className={"cua-status-dot" + (isPaused ? " paused" : isRunning ? " running" : displayState === "error" ? " error" : "")} />
          <span className="cua-float-app-icon"><CuaAppGlyph name={cua.appName} /></span>
          <span className="cua-float-caption-text">{captionParts.join(" · ")}</span>
        </div>
        <div className="cua-float-actions">
          <button
            type="button"
            className={"cua-float-btn" + (cua.pinned ? " active" : "")}
            title={cua.pinned ? S.chat.cuaUnpin : S.chat.cuaPin}
            aria-label={cua.pinned ? S.chat.cuaUnpin : S.chat.cuaPin}
            aria-pressed={cua.pinned}
            onClick={() => toggleCuaFloatPin(sessionId)}
          >
            {cua.pinned ? <IconPinOff /> : <IconPin filled={false} />}
          </button>
          <button
            type="button"
            className="cua-float-btn"
            title={S.chat.detailsCuaPopout}
            aria-label={S.chat.detailsCuaPopout}
            onClick={openPopout}
          >
            <IconExternal />
          </button>
          <button
            type="button"
            className="cua-float-btn"
            title={S.chat.cuaClose}
            aria-label={S.chat.cuaClose}
            onClick={() => closeCuaFloat(sessionId)}
          >
            <IconClose />
          </button>
        </div>
      </div>

      {(["nw", "ne", "sw", "se"] as const).map((corner) => (
        <div
          key={corner}
          data-resize-corner={corner}
          className={`cua-float-handle cua-float-handle-${corner}`}
          onPointerDown={startResize(corner)}
        />
      ))}
    </div>,
    document.body,
  );
}
