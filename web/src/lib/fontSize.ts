/**
 * Font-size specifications and CSS variable mapping (modeled after dsh `ui-theme`).
 * UI chrome stays fixed; these sizes scale conversation content, code/tool output,
 * and the sidebar terminal independently.
 */

export const FONT_ROLES = ["text", "code", "terminal"] as const;
export type FontRole = (typeof FONT_ROLES)[number];

export interface FontSizeSpec {
  readonly min: number;
  readonly max: number;
  readonly default: number;
  readonly storageKey: string;
  readonly prefKey: "font_size" | "code_font_size" | "terminal_font_size";
}

export const FONT_SIZE_SPECS = {
  text: { min: 10, max: 22, default: 15, storageKey: "ag_font_size", prefKey: "font_size" },
  code: { min: 10, max: 18, default: 12, storageKey: "ag_code_font_size", prefKey: "code_font_size" },
  terminal: { min: 10, max: 20, default: 12, storageKey: "ag_terminal_font_size", prefKey: "terminal_font_size" },
} as const satisfies Record<FontRole, FontSizeSpec>;

export type FontSizes = Readonly<Record<FontRole, number>>;

export function normalizeFontSize(role: FontRole, raw: unknown): number {
  const spec = FONT_SIZE_SPECS[role];
  if (typeof raw === "boolean" || raw === null || raw === undefined || raw === "") return spec.default;
  const n = typeof raw === "number" ? raw : Number(raw);
  if (!Number.isFinite(n)) return spec.default;
  const rounded = Math.round(n);
  return Math.min(spec.max, Math.max(spec.min, rounded));
}

export function readStoredFontSizes(storage: Pick<Storage, "getItem"> = localStorage): FontSizes {
  return {
    text: normalizeFontSize("text", storage.getItem(FONT_SIZE_SPECS.text.storageKey)),
    code: normalizeFontSize("code", storage.getItem(FONT_SIZE_SPECS.code.storageKey)),
    terminal: normalizeFontSize("terminal", storage.getItem(FONT_SIZE_SPECS.terminal.storageKey)),
  };
}

export function secondaryContentFontSize(textPx: number): number {
  return textPx <= 14 ? textPx - 1 : textPx - 2;
}

export function applyFontSizesToRoot(root: HTMLElement, sizes: FontSizes): void {
  const text = normalizeFontSize("text", sizes.text);
  const code = normalizeFontSize("code", sizes.code);
  const terminal = normalizeFontSize("terminal", sizes.terminal);
  root.style.setProperty("--content-font-size", `${text}px`);
  root.style.setProperty("--content-font-delta", `${text - FONT_SIZE_SPECS.text.default}px`);
  root.style.setProperty("--content-font-size-secondary", `${secondaryContentFontSize(text)}px`);
  root.style.setProperty("--code-font-size", `${code}px`);
  root.style.setProperty("--terminal-font-size", `${terminal}px`);
}

/** Step every content-area font role (`text`, `code`, `terminal`) by `delta`,
 *  or pass `0` to reset back to defaults. Mirrors dsh `adjustFontSizes`: UI
 *  chrome and the sidebar stay fixed while conversation, code, and terminal
 *  content scale cleanly. */
export function stepFontSizes(current: FontSizes, delta: 1 | -1 | 0): FontSizes {
  if (delta === 0) {
    return {
      text: FONT_SIZE_SPECS.text.default,
      code: FONT_SIZE_SPECS.code.default,
      terminal: FONT_SIZE_SPECS.terminal.default,
    };
  }
  return {
    text: normalizeFontSize("text", current.text + delta),
    code: normalizeFontSize("code", current.code + delta),
    terminal: normalizeFontSize("terminal", current.terminal + delta),
  };
}

export type DesktopShortcutInput = {
  key: string;
  code?: string;
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
  shiftKey: boolean;
  inTerminal?: boolean;
};

export type DesktopShortcutAction =
  | { kind: "block-reload" }
  | { kind: "font-step"; delta: 1 | -1 | 0 };

/** Desktop-app keyboard policy: never let Ctrl+R / Cmd+R / F5 reload the
 *  window (except Ctrl+R inside xterm for shell reverse-i-search), and route
 *  Ctrl/Cmd + +/-/0 to content font scaling instead of full-page zoom. */
export function resolveDesktopShortcut(input: DesktopShortcutInput): DesktopShortcutAction | null {
  const mod = input.ctrlKey || input.metaKey;
  if (!input.altKey && input.key === "F5") {
    return { kind: "block-reload" };
  }
  if (mod && !input.altKey && input.key.toLowerCase() === "r") {
    if (input.inTerminal && input.ctrlKey && !input.metaKey) return null;
    return { kind: "block-reload" };
  }
  if (!mod || input.altKey) return null;
  const code = input.code || "";
  if (input.key === "=" || input.key === "+" || code === "Equal" || code === "NumpadAdd") {
    return { kind: "font-step", delta: 1 };
  }
  if (input.key === "-" || input.key === "_" || code === "Minus" || code === "NumpadSubtract") {
    return { kind: "font-step", delta: -1 };
  }
  if (input.key === "0" || code === "Digit0" || code === "Numpad0") {
    return { kind: "font-step", delta: 0 };
  }
  return null;
}
