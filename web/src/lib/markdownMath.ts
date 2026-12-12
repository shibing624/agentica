import { useEffect, useState } from "react";
import type { PluggableList } from "unified";
import { extractTextWithMathFromDom } from "./pasteMath";

export type MathPlugins = {
  remarkMathCompat: PluggableList[number];
  remarkMath: PluggableList[number];
  rehypeKatex: PluggableList[number];
};

let cached: MathPlugins | null = null;
let inflight: Promise<MathPlugins> | null = null;
let copyHookInstalled = false;

function installMathCopyHook(): void {
  if (copyHookInstalled || typeof document === "undefined") return;
  copyHookInstalled = true;
  document.addEventListener("copy", (event) => {
    const selection = window.getSelection();
    if (!selection || selection.isCollapsed || !selection.rangeCount || !event.clipboardData) return;
    const rawRange = selection.getRangeAt(0);
    const range = rawRange.cloneRange();
    const closestMath = (node: Node): Element | null => {
      const el = node instanceof Element ? node : node.parentElement;
      return el?.closest(".katex-display") ?? el?.closest(".katex") ?? null;
    };
    const startMath = closestMath(range.startContainer);
    if (startMath) range.setStartBefore(startMath);
    const endMath = closestMath(range.endContainer);
    if (endMath) range.setEndAfter(endMath);
    const container = document.createElement("div");
    container.appendChild(range.cloneContents());
    if (!container.querySelector(".katex, .katex-display, annotation")) return;
    const plain = extractTextWithMathFromDom(container);
    if (plain == null) return;
    event.preventDefault();
    event.clipboardData.setData("text/html", container.innerHTML);
    event.clipboardData.setData("text/plain", plain);
  });
}

export function hasMathDelimiters(text: string): boolean {
  return text.includes("$") || text.includes("\\(") || text.includes("\\[");
}

export function loadMathPlugins(): Promise<MathPlugins> {
  if (cached) return Promise.resolve(cached);
  if (!inflight) {
    installMathCopyHook();
    inflight = Promise.all([
      import("./mathCompat"),
      import("remark-math"),
      import("rehype-katex"),
      import("katex/dist/katex.min.css"),
    ]).then(([mc, rm, rk]) => {
      cached = {
        remarkMathCompat: mc.remarkMathCompat as PluggableList[number],
        remarkMath: rm.default as PluggableList[number],
        rehypeKatex: rk.default as PluggableList[number],
      };
      return cached;
    });
  }
  return inflight;
}

export function useMathPlugins(enabled: boolean): MathPlugins | null {
  const [plugins, setPlugins] = useState<MathPlugins | null>(enabled ? cached : null);
  useEffect(() => {
    if (!enabled) return;
    if (cached) {
      setPlugins(cached);
      return;
    }
    let alive = true;
    void loadMathPlugins().then((loaded) => {
      if (alive) setPlugins(loaded);
    });
    return () => {
      alive = false;
    };
  }, [enabled]);
  return enabled ? plugins : null;
}
