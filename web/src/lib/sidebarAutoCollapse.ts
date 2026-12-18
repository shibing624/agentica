/**
 * Responsive sidebar: collapse on a narrow window, restore on a wide one.
 *
 * Mirrors deepseek-harness `ui-layout` (`SIDEBAR_AUTO_COLLAPSE = 1024`, see
 * `packages/client/ui-layout/src/client/{AppFrame.tsx,stores.ts}`): a window
 * narrower than the breakpoint auto-collapses the sidebar, and widening it
 * restores the user's own preference. A toggle while narrow is an override
 * only, so squeezing the window never overwrites what the user chose at full
 * width; crossing the breakpoint in either direction drops that override.
 */

export const SIDEBAR_AUTO_COLLAPSE_PX = 1024;

export type SidebarAutoState = {
  /** The user's own preference at a wide window. */
  wideCollapsed: boolean;
  /** Narrow-window override; dropped on every breakpoint crossing. */
  narrowExpanded: boolean;
};

export function isNarrowViewport(width: number): boolean {
  return Number.isFinite(width) && width > 0 && width < SIDEBAR_AUTO_COLLAPSE_PX;
}

export function initialSidebarAutoState(): SidebarAutoState {
  return { wideCollapsed: false, narrowExpanded: false };
}

/** What the shell renders: narrow auto-collapses unless overridden. */
export function sidebarCollapsed(state: SidebarAutoState, narrow: boolean): boolean {
  return narrow ? !state.narrowExpanded : state.wideCollapsed;
}

/** The window crossed the breakpoint (or booted at it): drop the narrow override. */
export function onNarrowChange(state: SidebarAutoState): SidebarAutoState {
  return { wideCollapsed: state.wideCollapsed, narrowExpanded: false };
}

/** The toggle button: narrow flips only the override, wide flips the preference. */
export function toggleSidebarAuto(state: SidebarAutoState, narrow: boolean): SidebarAutoState {
  return narrow
    ? { wideCollapsed: state.wideCollapsed, narrowExpanded: !state.narrowExpanded }
    : { wideCollapsed: !state.wideCollapsed, narrowExpanded: false };
}

/** Dragging the handle past the minimum is an explicit collapse. */
export function collapseSidebarAuto(state: SidebarAutoState, narrow: boolean): SidebarAutoState {
  return narrow
    ? { wideCollapsed: state.wideCollapsed, narrowExpanded: false }
    : { wideCollapsed: true, narrowExpanded: false };
}
