import assert from "node:assert/strict";
import test, { after } from "node:test";
import { fileURLToPath } from "node:url";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.document = { documentElement: { lang: "", dataset: {} } };
globalThis.window = { setTimeout, clearTimeout, localStorage: globalThis.localStorage };

const vite = await createServer({
  root: fileURLToPath(new URL("../..", import.meta.url)),
  configFile: false,
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
const { applySessionUsage, ContextUsageTip } = await vite.ssrLoadModule("/src/components/ContextUsageTip.tsx");
const { setState } = await vite.ssrLoadModule("/src/store.ts");
after(() => vite.close());

test("ContextUsageTip renders subagent usage without crashing when React is not globally defined", () => {
  setState({ lang: "zh" });
  const hadReact = "React" in globalThis;
  const prevReact = globalThis.React;
  delete globalThis.React;
  try {
    applySessionUsage("sess-subagent-1", {
      model: "openai/gpt-6.3-astra",
      window: 200000,
      context_tokens: 42000,
      percent_full: 21,
      messages: 12,
      api_calls: 4,
      cost_usd: 0.1234,
      input_tokens: 30000,
      output_tokens: 12000,
      cache_read_tokens: 20000,
      cache_write_tokens: 0,
      cache_hit_percent: 66.7,
      sections: [
        { label: "System prompt", tokens: 4000, share: 0.1 },
        { label: "Conversation", tokens: 38000, share: 0.9 },
      ],
      stats: {
        rounds: 2,
        steps: 4,
        llm_ms: 4200,
        tool_ms: 800,
        ttft_ms: 350,
        tps: 45,
        uncached_input_tokens: 10000,
        cache_read_tokens: 20000,
        cache_write_tokens: 0,
        output_tokens: 12000,
        cache_hit_percent: 66.7,
        cost_usd: 0.1234,
      },
      subagent_usage: [
        {
          model: "explore-aux",
          api_calls: 3,
          input_tokens: 5000,
          output_tokens: 1200,
          cost_usd: 0.008,
        },
        {
          model: "code-main",
          api_calls: 1,
          input_tokens: 2500,
          output_tokens: 600,
          cost_usd: 0.015,
        },
      ],
      subagent_cost_usd: 0.023,
    });

    setState({ showCost: false });
    const hiddenHtml = renderToStaticMarkup(
      React.createElement(ContextUsageTip, { sessionId: "sess-subagent-1", fallback: null }),
    );
    assert.match(hiddenHtml, /explore-aux/);
    assert.match(hiddenHtml, /code-main/);
    assert.match(hiddenHtml, /21%/);
    assert.match(hiddenHtml, /ctx-subagents/);
    assert.doesNotMatch(hiddenHtml, /\$/);
    assert.doesNotMatch(hiddenHtml, /费用/);
    assert.match(hiddenHtml, /3 次调用/);
    assert.match(hiddenHtml, /6\.2K tok/);

    setState({ showCost: true });
    const html = renderToStaticMarkup(
      React.createElement(ContextUsageTip, { sessionId: "sess-subagent-1", fallback: null }),
    );
    assert.match(html, /explore-aux/);
    assert.match(html, /code-main/);
    assert.match(html, /21%/);
    assert.match(html, /ctx-subagents/);
    assert.match(html, /费用/);
    assert.match(html, /4 次调用 · ~\$0\.02/);
    assert.match(html, /3 次调用/);
    assert.match(html, /6\.2K tok/);
    assert.doesNotMatch(html, /·\s*<\/span>/);
    setState({ showCost: false });
  } finally {
    if (hadReact) globalThis.React = prevReact;
  }
});

test("ContextUsageTip tolerates partial stats and null sections", () => {
  setState({ lang: "en" });
  applySessionUsage("sess-partial-1", {
    model: "test-model",
    window: 128000,
    context_tokens: 1000,
    percent_full: 1,
    messages: 2,
    api_calls: 1,
    cost_usd: 0,
    input_tokens: 800,
    output_tokens: 200,
    cache_read_tokens: 0,
    cache_write_tokens: 0,
    cache_hit_percent: null,
    sections: [],
    stats: {
      rounds: 1,
      steps: 1,
      llm_ms: 500,
      tool_ms: 0,
      ttft_ms: null,
      tps: 0,
      uncached_input_tokens: undefined,
      cache_read_tokens: undefined,
      cache_write_tokens: 0,
      output_tokens: undefined,
      cache_hit_percent: null,
      cost_usd: null,
    },
  });

  const html = renderToStaticMarkup(
    React.createElement(ContextUsageTip, { sessionId: "sess-partial-1", fallback: null }),
  );
  assert.match(html, /0 tok/);
});
