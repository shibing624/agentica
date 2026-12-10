/** Pure layout & ordering helpers shared by sidebar menus and workspace groups. */

export type AnchorRect = {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
};

/**
 * Position a fixed popup menu next to `anchor`, opening downward when there is
 * room and flipping upward near the bottom of the viewport so bottom sidebar
 * items are never clipped.
 */
export function computeFixedMenuPos(
  anchor: AnchorRect,
  menuWidth: number,
  menuHeight: number,
  viewportWidth: number,
  viewportHeight: number,
  margin = 8,
  gap = 4,
): { left: number; top: number; placement: "below" | "above" } {
  const below = anchor.bottom + gap;
  const above = anchor.top - menuHeight - gap;
  const fitsBelow = below + menuHeight <= viewportHeight - margin;
  const fitsAbove = above >= margin;

  let placement: "below" | "above";
  let top: number;
  if (fitsBelow) {
    placement = "below";
    top = below;
  } else if (fitsAbove) {
    placement = "above";
    top = above;
  } else {
    const spaceBelow = viewportHeight - margin - below;
    const spaceAbove = anchor.top - gap - margin;
    placement = spaceAbove >= spaceBelow ? "above" : "below";
    const maxTop = Math.max(margin, viewportHeight - menuHeight - margin);
    top = Math.min(Math.max(margin, placement === "above" ? above : below), maxTop);
  }

  const maxLeft = Math.max(margin, viewportWidth - menuWidth - margin);
  const left = Math.min(Math.max(margin, anchor.left), maxLeft);
  return { left, top, placement };
}

/** Sort sidebar workspace groups: pinned workspaces first, then newest activity first. */
export function sortWorkspaceGroups<T extends { pinned?: boolean }>(
  groups: readonly T[],
  scoreOf: (group: T) => number,
): T[] {
  return [...groups].sort((a, b) =>
    (Number(!!b.pinned) - Number(!!a.pinned)) || (scoreOf(b) - scoreOf(a)),
  );
}
