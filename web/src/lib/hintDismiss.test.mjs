import assert from "node:assert/strict";
import test from "node:test";
import { installHintDismissOnClick } from "./hintDismiss.ts";

class FakeEl {
  constructor(classes = [], attrs = {}) {
    this.classes = new Set(classes);
    this.attrs = new Map(Object.entries(attrs));
    this.parent = null;
  }
  closest(selector) {
    let cur = this;
    while (cur) {
      if (selector === ".has-hint" && cur.classes.has("has-hint")) return cur;
      if (selector === "[data-hint-dismissed]" && cur.attrs.has("data-hint-dismissed")) return cur;
      cur = cur.parent;
    }
    return null;
  }
  setAttribute(k, v) { this.attrs.set(k, String(v)); }
  removeAttribute(k) { this.attrs.delete(k); }
  hasAttribute(k) { return this.attrs.has(k); }
  contains(node) {
    let cur = node;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parent;
    }
    return false;
  }
}

test("installHintDismissOnClick hides hover hint on click and re-arms on pointer leave / blur", () => {
  const listeners = new Map();
  const fakeDoc = {
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      const list = listeners.get(type) || [];
      listeners.set(type, list.filter((f) => f !== fn));
    },
  };
  const dispatch = (type, event) => {
    for (const fn of listeners.get(type) || []) fn(event);
  };

  const btn = new FakeEl(["has-hint"], { "data-hint": "切换终端" });
  const icon = new FakeEl();
  icon.parent = btn;

  const prevDoc = globalThis.document;
  globalThis.document = fakeDoc;
  try {
    const cleanup = installHintDismissOnClick();
    assert.equal(btn.hasAttribute("data-hint-dismissed"), false);

    // Clicking a child icon inside the button dismisses the hint immediately.
    dispatch("pointerdown", { target: icon });
    assert.equal(btn.hasAttribute("data-hint-dismissed"), true);

    // Moving pointer between children inside the same button keeps it dismissed.
    dispatch("mouseout", { target: icon, relatedTarget: btn });
    assert.equal(btn.hasAttribute("data-hint-dismissed"), true);

    // Leaving the button re-arms the hint for next hover.
    dispatch("mouseout", { target: btn, relatedTarget: new FakeEl() });
    assert.equal(btn.hasAttribute("data-hint-dismissed"), false);

    // Keyboard activation via click dismisses, and blur re-arms.
    dispatch("click", { target: btn });
    assert.equal(btn.hasAttribute("data-hint-dismissed"), true);
    dispatch("blur", { target: btn });
    assert.equal(btn.hasAttribute("data-hint-dismissed"), false);

    cleanup();
    assert.equal((listeners.get("pointerdown") || []).length, 0);
  } finally {
    globalThis.document = prevDoc;
  }
});
