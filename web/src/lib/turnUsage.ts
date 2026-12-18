/** Pure parts of the reply footer's token-usage panel (TurnUsagePanel). */
import type { SubagentTurnUsage } from "../store";

const GAP = 8;
const MARGIN = 12;

type Rect = { left: number; top: number; bottom: number };
type Size = { width: number; height: number };

/** Above the trigger; below it when there is no room; clamped inside the
 *  viewport (12px margin) either way, so a footer near an edge cannot push
 *  the panel off screen. */
export function placeAbove(anchor: Rect, panel: Size, viewport: Size): { left: number; top: number } {
  let top = anchor.top - GAP - panel.height;
  if (top < MARGIN) top = Math.min(anchor.bottom + GAP, viewport.height - MARGIN - panel.height);
  const left = Math.min(Math.max(anchor.left, MARGIN), viewport.width - MARGIN - panel.width);
  return { left: Math.max(MARGIN, left), top: Math.max(MARGIN, top) };
}

export type TurnUsageInput = {
  tokIn?: number;
  tokOut?: number;
  cacheRead?: number;
  cacheWrite?: number;
  cacheHitPercent?: number | null;
  cacheCliff?: boolean;
  prefixIntact?: boolean | null;
  prefixDivergedAt?: number | null;
  prefixReuseRatio?: number | null;
  requests?: number;
  model?: string;
  llmMs?: number;
  costUsd?: number;
  subagentUsage?: SubagentTurnUsage[];
};

export type TurnUsageLabels = {
  turnUsageModel: string;
  cacheHitTip: string;
  turnUsageInput: string;
  turnUsageCacheRead: string;
  turnUsageCacheWrite: string;
  ctxOutput: string;
  turnUsageRequests: string;
  turnUsageSpeed: string;
  costUsdTip: string;
  turnUsageCacheCliff?: string;
  turnUsageCacheDiverged?: (idx?: number | null) => string;
  turnUsageCacheProviderMiss?: string;
  turnUsageSubagents?: string;
  turnUsageSubagentCalls?: (n: number) => string;
};

export type TurnUsageRow = { label: string; value: string; mono?: boolean };

const exact = (n: number) => Math.round(n).toLocaleString("en-US");
const tok = (n: number) => `${exact(n)} tok`;

function fmtCost(cost: number) {
  if (cost > 0 && cost < 0.00005) return "<$0.0001";
  if (cost < 0.00995) return `$${cost.toFixed(4)}`;
  return `$${cost.toFixed(2)}`;
}

export function normalizeSubagentUsage(raw: unknown): SubagentTurnUsage[] | undefined {
  if (!Array.isArray(raw) || raw.length === 0) return undefined;
  const out: SubagentTurnUsage[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const r = item as Record<string, unknown>;
    const model = String(r.model || "").trim();
    if (!model) continue;
    const apiCalls = Number(r.apiCalls ?? r.api_calls ?? 0) || 0;
    const inputTokens = Number(r.inputTokens ?? r.input_tokens ?? 0) || 0;
    const outputTokens = Number(r.outputTokens ?? r.output_tokens ?? 0) || 0;
    if (apiCalls <= 0 && inputTokens <= 0 && outputTokens <= 0) continue;
    const cacheReadRaw = r.cacheReadTokens ?? r.cache_read_tokens;
    const cacheWriteRaw = r.cacheWriteTokens ?? r.cache_write_tokens;
    const freshRaw = r.freshInputTokens ?? r.fresh_input_tokens;
    const hitRaw = r.cacheHitPercent ?? r.cache_hit_percent;
    const costRaw = r.costUsd ?? r.cost_usd;
    out.push({
      model,
      apiCalls,
      inputTokens,
      outputTokens,
      ...(freshRaw != null ? { freshInputTokens: Number(freshRaw) || 0 } : {}),
      ...(cacheReadRaw != null ? { cacheReadTokens: Number(cacheReadRaw) || 0 } : {}),
      ...(cacheWriteRaw != null ? { cacheWriteTokens: Number(cacheWriteRaw) || 0 } : {}),
      ...(hitRaw != null ? { cacheHitPercent: Number(hitRaw) } : {}),
      ...(costRaw != null ? { costUsd: Number(costRaw) || 0 } : {}),
    });
  }
  return out.length > 0 ? out : undefined;
}

export type SubagentUsageRow = {
  model: string;
  summary: string;
};

/**
 * Rows for one reply, top to bottom. ``tokIn`` is the whole prompt the model
 * saw (fresh + cache read + cache write), as the CLI footer counts it, so
 * "uncached input" is what is left after the two cache buckets. Rows whose
 * source the provider never reported are left out rather than shown as 0.
 * Subagent usage is returned separately so main-model counts stay unpolluted.
 */
export function turnUsageRows(m: TurnUsageInput, L: TurnUsageLabels): {
  total: string;
  rows: TurnUsageRow[];
  subagents: SubagentUsageRow[];
} {
  const prompt = m.tokIn || 0;
  const output = m.tokOut || 0;
  const cacheRead = m.cacheRead || 0;
  const cacheWrite = m.cacheWrite || 0;
  const rows: TurnUsageRow[] = [];
  if (m.model) rows.push({ label: L.turnUsageModel, value: m.model, mono: true });
  if (m.cacheHitPercent != null) rows.push({ label: L.cacheHitTip, value: `${m.cacheHitPercent.toFixed(1)}%` });
  if (m.cacheCliff && L.turnUsageCacheCliff) {
    const reason = m.prefixIntact === false
      ? (L.turnUsageCacheDiverged ? L.turnUsageCacheDiverged(m.prefixDivergedAt) : "Prefix diverged")
      : (m.prefixIntact === true && L.turnUsageCacheProviderMiss ? L.turnUsageCacheProviderMiss : "Low prefix reuse");
    const pct = m.prefixReuseRatio != null ? ` (${Math.round(m.prefixReuseRatio * 100)}%)` : "";
    rows.push({ label: L.turnUsageCacheCliff, value: `${reason}${pct}` });
  }
  rows.push({ label: L.turnUsageInput, value: tok(Math.max(prompt - cacheRead - cacheWrite, 0)) });
  if (m.cacheRead != null) rows.push({ label: L.turnUsageCacheRead, value: tok(cacheRead) });
  if (cacheWrite) rows.push({ label: L.turnUsageCacheWrite, value: tok(cacheWrite) });
  rows.push({ label: L.ctxOutput, value: tok(output) });
  if (m.requests) rows.push({ label: L.turnUsageRequests, value: String(m.requests) });
  if (m.llmMs && output) rows.push({ label: L.turnUsageSpeed, value: `${(output / (m.llmMs / 1000)).toFixed(1)} tok/s` });
  if ((m.costUsd || 0) > 0) rows.push({ label: L.costUsdTip, value: fmtCost(m.costUsd || 0) });
  const subagents: SubagentUsageRow[] = [];
  for (const sub of m.subagentUsage || []) {
    const parts: string[] = [];
    if (sub.apiCalls > 0) {
      parts.push(L.turnUsageSubagentCalls ? L.turnUsageSubagentCalls(sub.apiCalls) : `${sub.apiCalls}x`);
    }
    parts.push(tok(sub.inputTokens + sub.outputTokens));
    if (sub.cacheHitPercent != null) parts.push(`${sub.cacheHitPercent.toFixed(1)}%`);
    if ((sub.costUsd || 0) > 0) parts.push(fmtCost(sub.costUsd || 0));
    subagents.push({ model: sub.model, summary: parts.join(" · ") });
  }
  return { total: exact(prompt + output), rows, subagents };
}
