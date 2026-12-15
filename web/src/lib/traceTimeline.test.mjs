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
const {
  bucketLaneSpans,
  bucketMarks,
  collectSessionModels,
  formatFullModelLabel,
  formatRoundModelBadge,
  maxRoundTotal,
  shortModelName,
} = await vite.ssrLoadModule("/src/lib/traceTimeline.ts");
after(() => vite.close());

test("bucketLaneSpans caps huge traces while keeping errors and clickable representatives", () => {
  const spans = Array.from({ length: 30_000 }, (_, i) => ({
    lane: 2,
    start: i * 10,
    end: i * 10 + (i === 12345 ? 8 : 3),
    call: { index: i, kind: "tool", toolName: "bash", summary: `cmd ${i}`, isError: i === 12345 },
  }));
  const buckets = bucketLaneSpans(spans, 300_000, 360);
  assert.ok(buckets.length <= 360 && buckets.length > 0);
  const errBucket = buckets.find((b) => b.isError);
  assert.ok(errBucket);
  assert.equal(errBucket.call.index, 12345);
  assert.ok(errBucket.count > 1);
});

test("bucketMarks caps huge round mark arrays cleanly", () => {
  const marks = Array.from({ length: 10_000 }, (_, i) => i * 10);
  const kept = bucketMarks(marks, 100_000, 240);
  assert.ok(kept.length <= 240 && kept.length > 0);
});

test("maxRoundTotal handles >70k rounds without call stack overflow", () => {
  const rounds = Array.from({ length: 75_000 }, (_, i) => ({
    durationMs: i === 50_000 ? 9876 : 10,
    llmMs: 5,
    waitMs: 0,
    calls: [],
  }));
  assert.equal(maxRoundTotal(rounds), 9876);
});

test("model helpers format per-round badges and collect distinct session models in order", () => {
  assert.equal(shortModelName("anthropic/claude-sonnet-4-5"), "claude-sonnet-4-5");
  assert.equal(shortModelName("deepseek-chat"), "deepseek-chat");
  assert.equal(formatFullModelLabel("gpt-5.4", "openai"), "openai/gpt-5.4");
  assert.equal(formatFullModelLabel("openai/gpt-5.4", "openai"), "openai/gpt-5.4");
  assert.equal(formatRoundModelBadge({ model: "anthropic/claude-sonnet-4-5" }), "claude-sonnet-4-5");
  assert.equal(
    formatRoundModelBadge({ model: "gpt-4o", models: ["deepseek/deepseek-chat", "openai/gpt-4o"] }),
    "deepseek-chat → gpt-4o",
  );
  assert.deepEqual(
    collectSessionModels("deepseek-chat", [
      { model: "claude-sonnet-4-5" },
      { compaction: true, model: "ignored" },
      { model: "deepseek-chat" },
      { model: "claude-sonnet-4-5" },
    ]),
    ["claude-sonnet-4-5", "deepseek-chat"],
  );
});
