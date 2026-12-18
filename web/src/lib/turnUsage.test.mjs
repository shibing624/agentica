import assert from "node:assert/strict";
import test, { after } from "node:test";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const { normalizeSubagentUsage, placeAbove, turnUsageRows } = await vite.ssrLoadModule("/src/lib/turnUsage.ts");
after(() => vite.close());

const L = {
  turnUsageModel: "Model", cacheHitTip: "Cache hit", turnUsageInput: "Input (uncached)",
  turnUsageCacheRead: "Cache read", turnUsageCacheWrite: "Cache write", ctxOutput: "Output",
  turnUsageRequests: "Model calls", turnUsageSpeed: "tok/s", costUsdTip: "Cost",
  turnUsageSubagents: "Subagents", turnUsageSubagentCalls: (n) => `${n} calls`,
};
const view = (m) => {
  const { total, rows, subagents } = turnUsageRows(m, L);
  return { total, rows: Object.fromEntries(rows.map((r) => [r.label, r.value])), order: rows.map((r) => r.label), subagents };
};

test("uncached input is the prompt minus both cache buckets, totals are exact", () => {
  const v = view({ tokIn: 470_000, tokOut: 7_700, cacheRead: 440_000, cacheWrite: 5_000, cacheHitPercent: 93.6 });
  assert.equal(v.total, "477,700");
  assert.equal(v.rows["Input (uncached)"], "25,000 tok");
  assert.equal(v.rows["Cache read"], "440,000 tok");
  assert.equal(v.rows["Cache write"], "5,000 tok");
  assert.equal(v.rows["Cache hit"], "93.6%");
  assert.equal(v.rows.Output, "7,700 tok");
});

test("rows the provider never reported are left out, not shown as 0", () => {
  const v = view({ tokIn: 1200, tokOut: 30 });
  assert.deepEqual(v.order, ["Input (uncached)", "Output"]);
});

test("model, calls, speed and cost appear when known, in a stable order", () => {
  const v = view({ tokIn: 1000, tokOut: 200, cacheRead: 0, cacheHitPercent: 0, model: "deepseek-v4",
    requests: 3, llmMs: 4000, costUsd: 0.0123 });
  assert.deepEqual(v.order, ["Model", "Cache hit", "Input (uncached)", "Cache read", "Output", "Model calls", "tok/s", "Cost"]);
  assert.equal(v.rows["tok/s"], "50.0 tok/s");
  assert.equal(v.rows.Cost, "$0.01");
});

test("panel sits above the trigger and stays inside the viewport", () => {
  const vp = { width: 1000, height: 800 };
  assert.deepEqual(placeAbove({ left: 300, top: 500, bottom: 520 }, { width: 300, height: 200 }, vp), { left: 300, top: 292 });
  // Near the right edge: shifted left to keep the 12px margin.
  assert.deepEqual(placeAbove({ left: 900, top: 500, bottom: 520 }, { width: 300, height: 200 }, vp), { left: 688, top: 292 });
  // No room above (reply at the top of the chat): drops below the trigger.
  assert.deepEqual(placeAbove({ left: 5, top: 100, bottom: 120 }, { width: 300, height: 200 }, vp), { left: 12, top: 128 });
});

test("subagent usage stays separated from main-model rows and normalizes SSE/trace shapes", () => {
  const normalized = normalizeSubagentUsage([
    { model: "gpt-4o-mini", api_calls: 42, input_tokens: 2_984_640, output_tokens: 80_169, cache_hit_percent: 61.5, cost_usd: 1.25 },
    { model: "empty", api_calls: 0, input_tokens: 0, output_tokens: 0 },
  ]);
  assert.equal(normalized.length, 1);
  assert.deepEqual(normalized[0], {
    model: "gpt-4o-mini",
    apiCalls: 42,
    inputTokens: 2_984_640,
    outputTokens: 80_169,
    cacheHitPercent: 61.5,
    costUsd: 1.25,
  });
  const v = view({
    tokIn: 1000,
    tokOut: 200,
    model: "claude-opus-5-5",
    requests: 2,
    subagentUsage: normalized,
  });
  assert.equal(v.total, "1,200");
  assert.equal(v.rows.Model, "claude-opus-5-5");
  assert.equal(v.rows["Model calls"], "2");
  assert.equal(v.subagents.length, 1);
  assert.equal(v.subagents[0].model, "gpt-4o-mini");
  assert.equal(v.subagents[0].summary, "42 calls · 3,064,809 tok · 61.5% · $1.25");
});

test("cacheCliff surfaces local divergence vs provider cache miss attribution", () => {
  const L2 = {
    ...L,
    turnUsageCacheCliff: "Cache cliff",
    turnUsageCacheDiverged: (idx) => `Prefix diverged at msg #${idx}`,
    turnUsageCacheProviderMiss: "Provider cache expired/missed",
  };
  const v1 = turnUsageRows({
    tokIn: 5000, tokOut: 100, cacheCliff: true, prefixIntact: false, prefixDivergedAt: 3, prefixReuseRatio: 0.12,
  }, L2);
  assert.equal(v1.rows.find((r) => r.label === "Cache cliff")?.value, "Prefix diverged at msg #3 (12%)");

  const v2 = turnUsageRows({
    tokIn: 5000, tokOut: 100, cacheCliff: true, prefixIntact: true, prefixReuseRatio: 0.05,
  }, L2);
  assert.equal(v2.rows.find((r) => r.label === "Cache cliff")?.value, "Provider cache expired/missed (5%)");
});
