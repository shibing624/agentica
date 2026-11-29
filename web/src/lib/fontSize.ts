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
