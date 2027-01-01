/**
 * Pure helpers for inline editing and autosave in the right-sidebar FilePreview.
 */
import type { ViewMode } from "../workspace/PreviewActions";

export type SaveStatus = "idle" | "dirty" | "saving" | "saved" | "conflict" | "error";

export type LineEnding = "\r\n" | "\n";

/** Delay after the last keystroke before autosave writes to disk. */
export const AUTOSAVE_DEBOUNCE_MS = 600;

/**
 * Only source code and plain text views of non-truncated files are editable.
 * Rendered Markdown / HTML / Table previews stay read-only, and truncated
 * previews (> 256 KiB) must never be written back or the tail would be lost.
 */
export function isViewEditable(view: ViewMode | null, truncated?: boolean): boolean {
  if (truncated) return false;
  return view === "code" || view === "text";
}

/** Detect the dominant line ending of a file as loaded from disk. */
export function detectLineEnding(text: string): LineEnding {
  return text.includes("\r\n") ? "\r\n" : "\n";
}

/** Normalize CRLF / lone CR to LF for in-editor manipulation. */
export function normalizeToLf(text: string): string {
  return text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
}

/** Restore the file's original line ending style before persisting to disk. */
export function applyLineEnding(lfText: string, eol: LineEnding): string {
  if (eol === "\n") return lfText;
  return lfText.replace(/\r?\n/g, "\r\n");
}

/**
 * Background reloads triggered by chat revisions must never clobber an active
 * edit, an in-flight save, or an unresolved conflict banner.
 */
export function shouldSkipBackgroundReload(state: {
  dirty: boolean;
  saving: boolean;
  status: SaveStatus;
}): boolean {
  return state.dirty || state.saving || state.status === "conflict";
}
