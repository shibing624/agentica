export type FloatRect = { x: number; y: number; width: number; height: number };
export type ViewportSize = { width: number; height: number };
export type ResizeCorner = "nw" | "ne" | "sw" | "se";

export const CUA_FLOAT_DEFAULT_EDGE = 360;
export const CUA_FLOAT_MIN_EDGE = 240;
export const CUA_FLOAT_MAX_EDGE = 720;
export const CUA_FLOAT_MARGIN = 16;
export const CUA_FLOAT_AUTOHIDE_MS = 4000;

export function sizeForLongEdge(longEdge: number, aspect = 16 / 10): { width: number; height: number } {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.2 && aspect < 5 ? aspect : 16 / 10;
  const edge = Math.max(CUA_FLOAT_MIN_EDGE, Math.min(CUA_FLOAT_MAX_EDGE, Math.round(longEdge)));
  if (safeAspect >= 1) {
    return { width: edge, height: Math.max(120, Math.round(edge / safeAspect)) };
  }
  return { width: Math.max(120, Math.round(edge * safeAspect)), height: edge };
}

export function clampFloatRect(
  rect: FloatRect,
  viewport: ViewportSize,
  margin = CUA_FLOAT_MARGIN,
): FloatRect {
  const maxW = Math.max(120, viewport.width - margin * 2);
  const maxH = Math.max(100, viewport.height - margin * 2);
  const width = Math.min(rect.width, maxW);
  const height = Math.min(rect.height, maxH);
  const minX = margin;
  const minY = margin;
  const maxX = Math.max(minX, viewport.width - width - margin);
  const maxY = Math.max(minY, viewport.height - height - margin);
  return {
    x: Math.round(Math.min(maxX, Math.max(minX, rect.x))),
    y: Math.round(Math.min(maxY, Math.max(minY, rect.y))),
    width: Math.round(width),
    height: Math.round(height),
  };
}

export function computeDefaultFloatRect(
  viewport: ViewportSize,
  longEdge = CUA_FLOAT_DEFAULT_EDGE,
  aspect = 16 / 10,
): FloatRect {
  const { width, height } = sizeForLongEdge(longEdge, aspect);
  return clampFloatRect(
    {
      x: viewport.width - width - CUA_FLOAT_MARGIN - 8,
      y: viewport.height - height - CUA_FLOAT_MARGIN - 84,
      width,
      height,
    },
    viewport,
  );
}

export const CUA_FLOAT_RECT_KEY = "ag_cua_float_rect";

/** The slice of `Storage` the float needs, so tests can pass a plain object. */
export type RectStorage = {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
};

/** A persisted rect is only trusted when all four numbers are finite and usable. */
export function sanitizeFloatRect(raw: unknown): FloatRect | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const parts = [r.x, r.y, r.width, r.height];
  if (!parts.every((n) => typeof n === "number" && Number.isFinite(n))) return null;
  const width = Math.round(r.width as number);
  const height = Math.round(r.height as number);
  if (width < 120 || height < 90) return null;
  return {
    x: Math.round(r.x as number),
    y: Math.round(r.y as number),
    width,
    height,
  };
}

/** The remembered rect, clamped into the current viewport; null when unusable. */
export function readStoredFloatRect(
  storage: RectStorage | null | undefined,
  viewport: ViewportSize,
): FloatRect | null {
  if (!storage) return null;
  try {
    const raw = storage.getItem(CUA_FLOAT_RECT_KEY);
    if (!raw) return null;
    const rect = sanitizeFloatRect(JSON.parse(raw));
    return rect ? clampFloatRect(rect, viewport) : null;
  } catch {
    return null;
  }
}

export function writeStoredFloatRect(
  storage: RectStorage | null | undefined,
  rect: FloatRect,
): void {
  if (!storage) return;
  try {
    storage.setItem(CUA_FLOAT_RECT_KEY, JSON.stringify(rect));
  } catch {
    /* private mode / quota: the float just falls back to the default spot */
  }
}

/** Where the float opens: last time's rect when there is one, else bottom-right. */
export function restoreFloatRect(
  storage: RectStorage | null | undefined,
  viewport: ViewportSize,
): { rect: FloatRect; restored: boolean } {
  const stored = readStoredFloatRect(storage, viewport);
  return stored
    ? { rect: stored, restored: true }
    : { rect: computeDefaultFloatRect(viewport), restored: false };
}

export function resizeFloatRect(
  startRect: FloatRect,
  corner: ResizeCorner,
  dx: number,
  dy: number,
  aspect: number,
  viewport: ViewportSize,
  minEdge = CUA_FLOAT_MIN_EDGE,
  maxEdge = CUA_FLOAT_MAX_EDGE,
): FloatRect {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.2 && aspect < 5 ? aspect : 16 / 10;
  const xSign = corner === "ne" || corner === "se" ? 1 : -1;
  const ySign = corner === "sw" || corner === "se" ? 1 : -1;
  const rawW = startRect.width + xSign * dx;
  const rawH = startRect.height + ySign * dy;
  const candidateLong = Math.abs(dx) >= Math.abs(dy)
    ? (safeAspect >= 1 ? rawW : rawW / safeAspect)
    : (safeAspect >= 1 ? rawH * safeAspect : rawH);
  const clampedLong = Math.max(minEdge, Math.min(maxEdge, candidateLong));
  const { width, height } = sizeForLongEdge(clampedLong, safeAspect);
  const x = xSign < 0 ? startRect.x + (startRect.width - width) : startRect.x;
  const y = ySign < 0 ? startRect.y + (startRect.height - height) : startRect.y;
  return clampFloatRect({ x, y, width, height }, viewport);
}

export function formatCuaRelativeTime(
  tsSeconds: number,
  nowSeconds: number,
  zh: boolean,
): string {
  if (!Number.isFinite(tsSeconds) || tsSeconds <= 0) {
    return zh ? "刚刚" : "just now";
  }
  const diff = Math.max(0, Math.floor(nowSeconds - tsSeconds));
  if (diff < 60) return zh ? "刚刚" : "just now";
  const mins = Math.floor(diff / 60);
  if (mins < 60) return zh ? `${mins}分钟前` : `${mins}m ago`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return zh ? `${hours}小时前` : `${hours}h ago`;
  const days = Math.floor(hours / 24);
  return zh ? `${days}天前` : `${days}d ago`;
}

export type CuaDisplayState = "running" | "paused_approval" | "paused_question" | "idle" | "error";

export function resolveCuaDisplayState(params: {
  cuaStatus: string;
  turnBusy?: boolean;
  hasPendingApproval?: boolean;
  hasPendingQuestion?: boolean;
}): CuaDisplayState {
  if (params.hasPendingApproval) return "paused_approval";
  if (params.hasPendingQuestion) return "paused_question";
  if (params.cuaStatus === "running") return "running";
  if (params.cuaStatus === "error") return "error";
  return "idle";
}

export function shouldAutoHideCuaFloat(params: {
  floatOpen: boolean;
  pinned: boolean;
  cuaStatus: string;
  turnBusy: boolean;
  hasPendingApproval?: boolean;
  hasPendingQuestion?: boolean;
}): boolean {
  if (!params.floatOpen) return false;
  if (params.pinned) return false;
  if (params.hasPendingApproval || params.hasPendingQuestion) return false;
  if (params.turnBusy || params.cuaStatus === "running") return false;
  return true;
}

export function interruptedMarkerFor(
  session: { sizeBytes?: number; msgs?: Array<{ uuid?: string }> } | null | undefined,
): string {
  if (!session) return "none";
  const tailUuid = session.msgs?.at(-1)?.uuid;
  if (tailUuid) return `u:${tailUuid}`;
  if (typeof session.sizeBytes === "number" && session.sizeBytes > 0) return `s:${session.sizeBytes}`;
  return `n:${session.msgs?.length ?? 0}`;
}

export function isInterruptedBannerVisible(params: {
  session: { interrupted?: boolean; sizeBytes?: number; running?: boolean; msgs?: Array<{ uuid?: string }> } | null | undefined;
  busy: boolean;
  loadingChat: boolean;
  hasPendingApproval: boolean;
  hasPendingQuestion: boolean;
  dismissedMarker?: string;
}): boolean {
  const sess = params.session;
  if (!sess || !sess.interrupted) return false;
  if (sess.running || params.busy || params.loadingChat) return false;
  if (params.hasPendingApproval || params.hasPendingQuestion) return false;
  const marker = interruptedMarkerFor(sess);
  if (params.dismissedMarker !== undefined && params.dismissedMarker === marker) return false;
  return true;
}

export function cuaPipUrl(sessionId: string): string {
  return `/cua-pip?session=${encodeURIComponent(sessionId)}`;
}
