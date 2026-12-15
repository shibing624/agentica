export type SplitDirection = "horizontal" | "vertical";

export type DrawerTerm = {
  id: string;
  ordinal: number;
};

export type TerminalGroup = {
  id: string;
  direction: SplitDirection;
  terminalIds: string[];
};

export type TerminalDrawerState = {
  open: boolean;
  height?: number;
  terms: DrawerTerm[];
  groups: TerminalGroup[];
  activeId: string;
};

export const MAX_TERMINAL_SPLITS = 4;

export function createEmptyDrawerState(): TerminalDrawerState {
  return { open: false, terms: [], groups: [], activeId: "" };
}

/** Add a newly created terminal either as a standalone tab group (`new`) or split into the active group. */
export function addDrawerTerminal(
  state: TerminalDrawerState,
  newId: string,
  mode: "new" | SplitDirection = "new",
  maxSplits = MAX_TERMINAL_SPLITS,
): TerminalDrawerState {
  if (!newId || state.terms.some((t) => t.id === newId)) return state;
  const nextOrd = state.terms.reduce((m, t) => Math.max(m, t.ordinal), 0) + 1;
  const terms: DrawerTerm[] = [...state.terms, { id: newId, ordinal: nextOrd }];

  let groups: TerminalGroup[];
  if (mode === "new" || state.groups.length === 0) {
    groups = [...state.groups, { id: `grp-${newId}`, direction: "horizontal", terminalIds: [newId] }];
  } else {
    const idx = state.groups.findIndex((g) => g.terminalIds.includes(state.activeId));
    const targetIdx = idx >= 0 ? idx : state.groups.length - 1;
    const target = state.groups[targetIdx]!;
    if (target.terminalIds.length >= maxSplits) {
      groups = [...state.groups, { id: `grp-${newId}`, direction: mode, terminalIds: [newId] }];
    } else {
      groups = state.groups.slice();
      groups[targetIdx] = {
        ...target,
        direction: mode,
        terminalIds: [...target.terminalIds, newId],
      };
    }
  }

  return { ...state, terms, groups, activeId: newId };
}

/** Focus an existing terminal (switching the visible split group if it lives in another group). */
export function selectDrawerTerminal(state: TerminalDrawerState, id: string): TerminalDrawerState {
  if (!id || state.activeId === id) return state;
  if (!state.terms.some((t) => t.id === id)) return state;
  return { ...state, activeId: id };
}

/** Remove a terminal and select the nearest sibling (same split group first, then adjacent group). */
export function closeDrawerTerminal(state: TerminalDrawerState, id: string): TerminalDrawerState {
  if (!id || !state.terms.some((t) => t.id === id)) return state;
  const terms = state.terms.filter((t) => t.id !== id);

  let fallbackId = state.activeId;
  if (state.activeId === id) {
    const oldGroup = state.groups.find((g) => g.terminalIds.includes(id));
    if (oldGroup) {
      const idxInGroup = oldGroup.terminalIds.indexOf(id);
      const remainingInGroup = oldGroup.terminalIds.filter((tid) => tid !== id);
      if (remainingInGroup.length > 0) {
        fallbackId = remainingInGroup[Math.min(idxInGroup, remainingInGroup.length - 1)]!;
      } else {
        const gIdx = state.groups.indexOf(oldGroup);
        const nextGroup = state.groups[gIdx + 1] ?? state.groups[gIdx - 1];
        fallbackId = nextGroup?.terminalIds[0] ?? terms[terms.length - 1]?.id ?? "";
      }
    } else {
      fallbackId = terms[terms.length - 1]?.id ?? "";
    }
  }

  const groups = state.groups
    .map((g) => ({ ...g, terminalIds: g.terminalIds.filter((tid) => tid !== id) }))
    .filter((g) => g.terminalIds.length > 0);

  if (!terms.some((t) => t.id === fallbackId)) {
    fallbackId = terms[terms.length - 1]?.id ?? "";
  }

  return { ...state, open: state.open && terms.length > 0, terms, groups, activeId: fallbackId };
}

export type DrawerVisibleLayout = {
  activeGroup: TerminalGroup | null;
  visibleIds: string[];
  splitDir: SplitDirection;
  hasSidebar: boolean;
  splitDisabled: boolean;
};

/** Resolve which split group and terminal panes are visible for the active terminal. */
export function resolveDrawerLayout(
  state: TerminalDrawerState,
  maxSplits = MAX_TERMINAL_SPLITS,
): DrawerVisibleLayout {
  const activeGroup =
    state.groups.find((g) => g.terminalIds.includes(state.activeId))
    ?? state.groups[0]
    ?? null;
  const visibleIds = activeGroup?.terminalIds ?? (state.activeId ? [state.activeId] : []);
  return {
    activeGroup,
    visibleIds,
    splitDir: activeGroup?.direction ?? "horizontal",
    hasSidebar: state.terms.length > 1,
    splitDisabled: visibleIds.length >= maxSplits,
  };
}
