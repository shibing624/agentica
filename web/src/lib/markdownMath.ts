import { useEffect, useState } from "react";
import type { PluggableList } from "unified";

export type MathPlugins = {
  remarkMath: PluggableList[number];
  rehypeKatex: PluggableList[number];
};

let cached: MathPlugins | null = null;
let inflight: Promise<MathPlugins> | null = null;

export function hasMathDelimiters(text: string): boolean {
  return text.includes("$") || text.includes("\\(") || text.includes("\\[");
}

export function loadMathPlugins(): Promise<MathPlugins> {
  if (cached) return Promise.resolve(cached);
  if (!inflight) {
    inflight = Promise.all([
      import("remark-math"),
      import("rehype-katex"),
      import("katex/dist/katex.min.css"),
    ]).then(([rm, rk]) => {
      cached = {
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
