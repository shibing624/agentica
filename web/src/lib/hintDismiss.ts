/**
 * Global hover-tip dismissal for `.has-hint[data-hint]` elements:
 * clicking a hinted button immediately hides its CSS `::after` tip (even while
 * the cursor remains over the button), and re-arms it once the pointer leaves
 * or focus blurs.
 */
const DISMISS_ATTR = "data-hint-dismissed";

export function dismissHint(el: Element | null) {
  if (!el) return;
  el.setAttribute(DISMISS_ATTR, "1");
}

export function clearDismissedHint(el: Element | null) {
  if (!el) return;
  el.removeAttribute(DISMISS_ATTR);
}

export function installHintDismissOnClick(doc: Document = document): () => void {
  const onPress = (e: Event) => {
    const target = e.target as Element | null;
    const hinted = target?.closest?.(".has-hint");
    if (hinted) dismissHint(hinted);
  };
  const onLeave = (e: Event) => {
    const target = e.target as Element | null;
    if (!target) return;
    if (target.hasAttribute?.(DISMISS_ATTR)) {
      const related = (e as MouseEvent).relatedTarget as Node | null;
      if (!related || !target.contains(related)) clearDismissedHint(target);
      return;
    }
    const hinted = target.closest?.(`[${DISMISS_ATTR}]`);
    if (hinted) {
      const related = (e as MouseEvent).relatedTarget as Node | null;
      if (!related || !hinted.contains(related)) clearDismissedHint(hinted);
    }
  };
  const onBlur = (e: Event) => {
    const target = e.target as Element | null;
    if (target?.hasAttribute?.(DISMISS_ATTR)) clearDismissedHint(target);
  };

  doc.addEventListener("pointerdown", onPress, true);
  doc.addEventListener("click", onPress, true);
  doc.addEventListener("mouseout", onLeave, true);
  doc.addEventListener("blur", onBlur, true);
  return () => {
    doc.removeEventListener("pointerdown", onPress, true);
    doc.removeEventListener("click", onPress, true);
    doc.removeEventListener("mouseout", onLeave, true);
    doc.removeEventListener("blur", onBlur, true);
  };
}
