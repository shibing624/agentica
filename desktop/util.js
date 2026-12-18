"use strict";
/**
 * Pure helpers for the shell. No Electron imports, so they can be run under
 * plain `node` — which is the only way any of this gets tested without a
 * display.
 */

const path = require("node:path");

/** Max automatic gateway restarts before giving up with a dialog. */
const MAX_GATEWAY_RESTARTS = 3;

/** Restart backoff: 1s, 2s, 4s, capped at 8s (attempt is 0-based). */
function restartDelayMs(attempt) {
  return Math.min(1000 * 2 ** attempt, 8000);
}

/** Matches `--bg` in `web/src/style.css` so native window gutters match the page during fast resize. */
const WINDOW_BG_DARK = "#151517";
const WINDOW_BG_LIGHT = "#ffffff";

/** Map app theme preference (`auto`/`system`/`light`/`dark`) to Electron `nativeTheme.themeSource`. */
function resolveNativeThemeSource(rawTheme) {
  const v = String(rawTheme || "").trim().toLowerCase();
  if (v === "dark" || v === "light") return v;
  return "system";
}

/** Opaque window background color for the resolved dark/light state. */
function windowBackgroundColor(shouldUseDarkColors) {
  return shouldUseDarkColors ? WINDOW_BG_DARK : WINDOW_BG_LIGHT;
}

/**
 * A run that stayed up this long is healthy: the restart budget resets, so a
 * crash days later starts a fresh 1s/2s/4s ladder instead of immediately
 * hitting the cap left over from a bad start hours ago.
 */
const HEALTHY_AFTER_MS = 60_000;

/**
 * Whether a navigation target stays inside the app window.
 *
 * Only this instance's own origin qualifies. Anything else — including another
 * gateway on another port — is the web and belongs in the user's own browser,
 * where their extensions and password manager live. The previous rule was "any
 * loopback host", which quietly made every dev server on the machine part of
 * the app.
 */
function isAppUrl(url, origin) {
  if (!origin) return false;
  try {
    return new URL(url).origin === new URL(origin).origin;
  } catch {
    return false;
  }
}

/**
 * True only for the standalone `/cua-pip` SPA route on this instance's origin.
 * Used to open a compact, frameless, always-on-top BrowserWindow with zero IPC.
 */
function isCuaPipUrl(url, origin) {
  if (!isAppUrl(url, origin)) return false;
  try {
    return new URL(url).pathname === "/cua-pip";
  } catch {
    return false;
  }
}

/** First-run size of the `/cua-pip` popup; a saved rect overrides it. */
const CUA_PIP_DEFAULT_BOUNDS = Object.freeze({ width: 420, height: 320 });

/** Trust a saved popup rect only when every field is a usable integer. */
function normalizeCuaPipBounds(value) {
  const bounds = { ...CUA_PIP_DEFAULT_BOUNDS };
  if (!value || typeof value !== "object") return bounds;
  const { width, height, x, y } = value;
  if (Number.isInteger(width) && width >= 260 && width <= 3840) bounds.width = width;
  if (Number.isInteger(height) && height >= 200 && height <= 2160) bounds.height = height;
  if (Number.isInteger(x)) bounds.x = x;
  if (Number.isInteger(y)) bounds.y = y;
  return bounds;
}

/** BrowserWindow options for the pure-HTTP `/cua-pip` standalone popup. */
function cuaPipWindowOptions({ shouldUseDarkColors = false, icon = null, bounds = null } = {}) {
  const saved = normalizeCuaPipBounds(bounds);
  return {
    width: saved.width,
    height: saved.height,
    ...(Number.isInteger(saved.x) ? { x: saved.x } : {}),
    ...(Number.isInteger(saved.y) ? { y: saved.y } : {}),
    minWidth: 260,
    minHeight: 200,
    frame: false,
    alwaysOnTop: true,
    resizable: true,
    backgroundColor: windowBackgroundColor(shouldUseDarkColors),
    ...(icon ? { icon } : {}),
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      sandbox: true,
      webviewTag: false,
    },
  };
}

/** Reads a port out of the shell's own memory file; null when absent/invalid. */
function parsePort(content) {
  const m = /^(\d{1,5})\s*$/.exec(String(content).trim());
  if (!m) return null;
  const port = Number(m[1]);
  return Number.isInteger(port) && port >= 1 && port <= 65535 ? port : null;
}

/**
 * The icon file, for runs that need one from disk.
 *
 * The same waving cat as the browser tab and the SPA sidebar — the shell is a
 * window onto that UI, so a different mark here would be a second brand to keep
 * in sync. `make_icon.py` rebuilds the PNGs from `docs/assets/logo.png`.
 * `nativeImage` decodes PNG everywhere, whereas the ICO the favicon ships as
 * decodes **only** on Windows and yields an empty image — which looks identical
 * to having configured no icon at all — anywhere else.
 *
 * Unpackaged macOS uses `icon-dock.png`. `app.dock.setIcon` draws the PNG as-is,
 * so the squircle and its transparent margin are in the file. The installed
 * bundle uses `icon-mac.png`: the same badge flattened opaque to the edges.
 * The dock file's transparent margin is what gets nested inside the system plate.
 */
function iconPath(platform = process.platform) {
  return path.join(__dirname, "build", platform === "darwin" ? "icon-dock.png" : "icon.png");
}

/**
 * The built-in browser tab's pages live in their own storage partition: a page
 * opened there must never see the cookies of the app's own window (the gateway
 * session is a cookie on this very host).
 */
const BROWSER_PARTITION = "persist:agentica-browser";

/** Only web pages open in the browser tab; no file:, no custom schemes. */
function isBrowsableUrl(url) {
  try {
    const { protocol } = new URL(url);
    return protocol === "http:" || protocol === "https:";
  } catch {
    return false;
  }
}

/**
 * Format a turn-finished desktop banner like Codex / Cursor:
 * line 1 (`title`) is the completion status, line 2 (`body`) is the session title.
 */
function formatTurnNotification({ sessionTitle = "", lang = "zh", isTest = false } = {}) {
  const zh = /^zh/i.test(String(lang || ""));
  const title = zh ? "任务已完成" : "Task finished";
  const raw = String(sessionTitle || "").replace(/\s+/g, " ").trim();
  const generic = raw === "" || raw === "Chat" || raw === "New Chat";
  const fallback = isTest
    ? (zh ? "桌面通知测试 · Agentica" : "Desktop notification test · Agentica")
    : (zh ? "新对话" : "New Chat");
  const chosen = generic ? fallback : raw;
  const chars = Array.from(chosen);
  const body = chars.length <= 80 ? chosen : chars.slice(0, 79).join("") + "…";
  return { title, body };
}

/**
 * Format a scheduled-task completion desktop banner sent natively by Agentica
 * Desktop (instead of relying on external `osascript` calls that macOS attributes
 * to Script Editor).
 */
function formatCronNotification({ jobName = "", status = "ok", preview = "", lang = "zh" } = {}) {
  const zh = /^zh/i.test(String(lang || ""));
  const ok = String(status || "ok").toLowerCase() === "ok";
  const title = ok
    ? (zh ? "定时任务已完成" : "Scheduled task finished")
    : (zh ? "定时任务执行失败" : "Scheduled task failed");
  const name = String(jobName || "").replace(/\s+/g, " ").trim()
    || (zh ? "定时任务" : "Scheduled task");
  const summary = String(preview || "").replace(/\s+/g, " ").trim();
  const combined = summary ? `${name} · ${summary}` : name;
  const chars = Array.from(combined);
  const body = chars.length <= 100 ? combined : chars.slice(0, 99).join("") + "…";
  return { title, body };
}

/**
 * Track `last_run_at_ms` per scheduled job across gateway polls and return
 * newly completed runs. The initial poll seeds the baseline without notifying so
 * opening the desktop app never replays old runs.
 */
function collectFinishedCronNotifications(jobs, state) {
  if (!Array.isArray(jobs) || !state || !(state.lastRunById instanceof Map)) return [];
  const liveIds = new Set();
  if (!state.initialized) {
    for (const job of jobs) {
      if (!job || !job.id) continue;
      state.lastRunById.set(job.id, Number(job.last_run_at_ms || 0));
    }
    state.initialized = true;
    return [];
  }
  const finished = [];
  for (const job of jobs) {
    if (!job || !job.id) continue;
    liveIds.add(job.id);
    const runAt = Number(job.last_run_at_ms || 0);
    const prev = state.lastRunById.get(job.id) ?? 0;
    if (runAt > prev) {
      state.lastRunById.set(job.id, runAt);
      finished.push({
        jobId: String(job.id),
        jobName: String(job.name || ""),
        status: String(job.last_status || "ok"),
        sessionId: String(job.session_id || ""),
      });
    } else if (!state.lastRunById.has(job.id)) {
      state.lastRunById.set(job.id, runAt);
    }
  }
  for (const knownId of Array.from(state.lastRunById.keys())) {
    if (!liveIds.has(knownId)) state.lastRunById.delete(knownId);
  }
  return finished;
}

/**
 * Decide whether a `<webview>` the page asked for may attach, and strip it of
 * everything that is not a plain web page: no preload, no Node, sandboxed.
 * Returns false to refuse the attach. The storage partition is the page's own
 * attribute and is only *checked* here: Electron has already resolved it by
 * the time this runs, so rewriting `params.partition` changes nothing (a guest
 * "moved" that way still read the app window's cookies).
 */
function hardenWebview(webPreferences, params) {
  if (params.partition !== BROWSER_PARTITION) return false;
  if (params.src && !isBrowsableUrl(params.src)) return false;
  delete webPreferences.preload;
  delete webPreferences.preloadURL;
  webPreferences.nodeIntegration = false;
  webPreferences.nodeIntegrationInSubFrames = false;
  webPreferences.contextIsolation = true;
  webPreferences.sandbox = true;
  webPreferences.webSecurity = true;
  return true;
}

module.exports = {
  BROWSER_PARTITION,
  CUA_PIP_DEFAULT_BOUNDS,
  WINDOW_BG_DARK,
  WINDOW_BG_LIGHT,
  collectFinishedCronNotifications,
  formatCronNotification,
  formatTurnNotification,
  hardenWebview,
  isBrowsableUrl,
  MAX_GATEWAY_RESTARTS,
  HEALTHY_AFTER_MS,
  resolveNativeThemeSource,
  restartDelayMs,
  windowBackgroundColor,
  isAppUrl,
  isCuaPipUrl,
  cuaPipWindowOptions,
  normalizeCuaPipBounds,
  parsePort,
  iconPath,
};
