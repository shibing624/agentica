import { Fragment, useEffect, useState } from "react";
import * as api from "../api";
import { useStrings } from "../i18n";
import { fmtCost, fmtN, fmtSpan } from "../lib/format";
import { ringPercent } from "../lib/contextRing";
import { normalizeSubagentUsage } from "../lib/turnUsage";
import { bump, getState, saveSessions, useAppState, type Session } from "../store";

export type UsageSection = {
  label: string;
  tokens: number;
  share: number;
};

/** Read from the session log, so a gateway restart does not zero it. */
export type SessionStats = {
  rounds: number;
  steps: number;
  llm_ms: number;
  tool_ms: number;
  ttft_ms: number | null;
  tps: number;
  uncached_input_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  output_tokens: number;
  cache_hit_percent: number | null;
  cost_usd: number | null;
};

export type SessionUsage = {
  model: string;
  /** The budget occupancy is judged against: the compact cap when set. */
  window: number;
  /** Model's physical context window when larger than the working budget. */
  provider_window?: number;
  context_tokens: number;
  percent_full: number;
  messages: number;
  api_calls: number;
  cost_usd: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  cache_hit_percent: number | null;
  sections: UsageSection[];
  stats?: SessionStats;
  subagent_usage?: unknown[];
  subagent_cost_usd?: number;
};

/** Last full `/usage` answer per session, so the popover opens on it instead
 *  of waiting for a request that scans the whole session log. */
const usageCache = new Map<string, SessionUsage>();
const inflight = new Map<string, Promise<SessionUsage | null>>();
/** Sessions whose usage was asked for and answered (or failed). */
const settled = new Set<string>();

export function cachedSessionUsage(sessionId: string | null): SessionUsage | undefined {
  return sessionId ? usageCache.get(sessionId) : undefined;
}

/** The composer ring for one session: its own occupancy over its own window. */
export function sessionRingPercent(sessionId: string | null, sess: Session | null): number | null {
  return ringPercent({
    usage: cachedSessionUsage(sessionId),
    hasLog: !!sessionId && !!sess && (!!sess.sizeBytes || sess.msgs.length > 0),
    settled: !!sessionId && settled.has(sessionId),
    localTokens: sess?.contextTokens || sess?.lastInputTokens || 0,
    localWindow: sess?.contextWindow || 0,
    fallbackWindow: getState().serverContextWindow,
  });
}

export function applySessionUsage(sessionId: string, usage: SessionUsage) {
  // A turn's `done` usage is measured from the live Agent and has no log
  // stats; keep the last ones until the next full read replaces them.
  const prev = usageCache.get(sessionId);
  usageCache.set(sessionId, { ...usage, stats: usage.stats ?? prev?.stats });
  const sess = getState().sessions[sessionId];
  if (sess) {
    if (usage.context_tokens > 0 || !sess.contextTokens) {
      sess.contextTokens = usage.context_tokens;
    }
    if (usage.window) sess.contextWindow = usage.window;
    const totalCost = (usage.cost_usd || 0) + (usage.subagent_cost_usd || 0);
    if (totalCost > 0 || !sess.costUsd) {
      sess.costUsd = totalCost;
    }
    saveSessions();
  }
  // The ring divides occupancy by this, and occupancy is measured against the
  // working budget — so the working budget is what belongs here. Publishing the
  // provider limit would put the two halves of the ratio in different units.
  if (usage.window) getState().serverContextWindow = usage.window;
  bump();
}

function fetchUsage(sessionId: string): Promise<SessionUsage | null> {
  const running = inflight.get(sessionId);
  if (running) return running;
  const p = api.fetchSessionUsage(sessionId).then(({ ok, data }) => {
    if (!ok || !data) return null;
    applySessionUsage(sessionId, data as SessionUsage);
    return data as SessionUsage;
  }).finally(() => {
    inflight.delete(sessionId);
    if (!settled.has(sessionId)) {
      settled.add(sessionId);
      bump();
    }
  });
  inflight.set(sessionId, p);
  return p;
}

export async function syncSessionUsage(sessionId: string): Promise<SessionUsage | null> {
  const sess = getState().sessions[sessionId];
  if (!sess || (!sess.sizeBytes && !sess.msgs.length && !sess.running)) return null;
  return fetchUsage(sessionId);
}

/** Warm the cache before the popover opens (hover / focus on the ring). */
export function prefetchSessionUsage(sessionId: string | null) {
  if (sessionId && !usageCache.has(sessionId)) void syncSessionUsage(sessionId);
}

export function ContextUsageTip({ sessionId, fallback }: {
  sessionId: string | null;
  fallback: Session | null;
}) {
  const S = useStrings();
  const { showCost } = useAppState();
  const usage = cachedSessionUsage(sessionId) ?? null;
  const [loading, setLoading] = useState(!!sessionId && !usage);

  // Open on the cached answer; refresh it in the background.
  useEffect(() => {
    if (!sessionId) {
      setLoading(false);
      return;
    }
    let cancelled = false;
    setLoading(!usageCache.has(sessionId));
    void fetchUsage(sessionId).then(() => {
      if (!cancelled) setLoading(false);
    });
    return () => { cancelled = true; };
  }, [sessionId]);

  // The ratio is against the working budget (the cap when set), because that
  // is the one that fills and triggers compaction. /config and /usage are
  // where the model's hard limit is spelled out.
  const windowSize = usage?.window || getState().serverContextWindow || 128000;
  const providerWindow = usage?.provider_window && usage.provider_window > windowSize
    ? usage.provider_window
    : 0;
  const contextTokens = usage?.context_tokens ?? fallback?.contextTokens ?? fallback?.lastInputTokens ?? 0;
  const messages = usage?.messages ?? fallback?.msgs?.length ?? 0;
  const apiCalls = usage?.api_calls ?? fallback?.requests ?? 0;
  const cost = usage?.cost_usd ?? fallback?.costUsd ?? 0;
  const inputTokens = usage?.input_tokens ?? fallback?.tokIn ?? 0;
  const outputTokens = usage?.output_tokens ?? fallback?.tokOut ?? 0;
  const sections = Array.isArray(usage?.sections) ? usage.sections.filter((sec) => sec && sec.tokens > 0) : [];
  const pct = Math.min(100, Math.round((contextTokens / windowSize) * 100));
  // Bar length is the occupancy; sections split it in proportion.
  const sectionTotal = sections.reduce((n, sec) => n + sec.tokens, 0);
  const segments = sectionTotal > 0
    ? sections.map((sec, i) => ({ key: sec.label, tint: SECTION_TINTS[i % SECTION_TINTS.length], width: pct * sec.tokens / sectionTotal }))
    : [{ key: "total", tint: undefined, width: pct }];
  const stats = usage?.stats && usage.stats.steps > 0 ? usage.stats : null;
  const tokenTotal = stats
    ? (stats.uncached_input_tokens || 0)
      + (stats.cache_read_tokens || 0)
      + (stats.cache_write_tokens || 0)
      + (stats.output_tokens || 0)
    : 0;
  const subagents = normalizeSubagentUsage(usage?.subagent_usage);
  const tok = (n: number) => `${Math.round(Number(n) || 0).toLocaleString("en-US")} tok`;

  return (
    <div className="ctx-tip" role="dialog" aria-label={S.chat.ctxWindowTitle}>
      <div className="ctx-tip-head">
        <span className="ctx-tip-headline">{S.chat.ctxUsed}</span>
        <span className="ctx-tip-pct">{pct}%</span>
        <span className="ctx-tip-figures">~{fmtN(contextTokens)} / {fmtN(windowSize)}</span>
      </div>
      {providerWindow > 0 && (
        <div className="ctx-tip-limit">({S.chat.ctxModelLimit(fmtN(providerWindow))})</div>
      )}
      <div className="ctx-bar">
        {segments.filter((seg) => seg.width > 0).map((seg) => (
          <div key={seg.key} className="ctx-bar-seg"
               style={{ width: `${seg.width}%`, ...(seg.tint ? { ["--tint" as any]: seg.tint } : {}) }} />
        ))}
      </div>
      {loading && !usage && <div className="ctx-tip-muted">{S.common.loading}</div>}
      {sections.length > 0 && (
        <dl className="ctx-secs">
          {sections.map((sec, i) => (
            <div className="ctx-sec" key={sec.label}>
              <dt className="ctx-sec-label">
                <span className="ctx-swatch" style={{ ["--tint" as any]: SECTION_TINTS[i % SECTION_TINTS.length] }} />
                {S.chat.ctxSection(sec.label)}
              </dt>
              <dd className="ctx-sec-n">~{fmtN(sec.tokens)}</dd>
            </div>
          ))}
        </dl>
      )}
      {stats ? (
        <>
          <div className="ctx-tip-title">
            {S.chat.ctxStats}
            <span className="ctx-tip-sub">{S.chat.ctxCounts(stats.rounds, stats.steps)}</span>
          </div>
          <dl className="ctx-details">
            <dt>{S.chat.ctxLlmTime}</dt><dd>{fmtSpan(stats.llm_ms, S.chat.ctxSpan)}</dd>
            <dt>{S.chat.ctxToolTime}</dt><dd>{fmtSpan(stats.tool_ms, S.chat.ctxSpan)}</dd>
            {stats.ttft_ms != null && (
              <><dt>{S.chat.ctxTtft}</dt><dd>{fmtSpan(stats.ttft_ms, S.chat.ctxSpan)}</dd></>
            )}
            {stats.tps > 0 && <><dt>{S.chat.ctxTps}</dt><dd>{Math.round(stats.tps)} tok/s</dd></>}
          </dl>
          <div className="ctx-tip-title">{S.chat.ctxTokenUsage}</div>
          <dl className="ctx-details">
            <dt>{S.chat.ctxTokenTotal}</dt><dd>{tok(tokenTotal)}</dd>
            {typeof stats.cache_hit_percent === "number" && Number.isFinite(stats.cache_hit_percent) && (
              <><dt>{S.chat.ctxCached}</dt><dd>{stats.cache_hit_percent.toFixed(1)}%</dd></>
            )}
            <dt>{S.chat.ctxUncached}</dt><dd>{tok(stats.uncached_input_tokens)}</dd>
            <dt>{S.chat.ctxCacheRead}</dt><dd>{tok(stats.cache_read_tokens)}</dd>
            {stats.cache_write_tokens > 0 && (
              <><dt>{S.chat.ctxCacheWrite}</dt><dd>{tok(stats.cache_write_tokens)}</dd></>
            )}
            <dt>{S.chat.ctxOutput}</dt><dd>{tok(stats.output_tokens)}</dd>
            {showCost && typeof stats.cost_usd === "number" && Number.isFinite(stats.cost_usd) && (
              <><dt>{S.chat.ctxCost}</dt><dd>~{fmtCost(stats.cost_usd)}</dd></>
            )}
          </dl>
        </>
      ) : loading && !usage ? null : (
        <>
          <div className="ctx-tip-title">{S.chat.ctxSessionUsage}</div>
          <dl className="ctx-details">
            <dt>{S.chat.ctxMessages}</dt><dd>{messages}</dd>
            <dt>{S.chat.ctxApiCalls}</dt><dd>{apiCalls}</dd>
            <dt>{S.chat.ctxInput}</dt><dd>{fmtN(inputTokens)}</dd>
            <dt>{S.chat.ctxOutput}</dt><dd>{fmtN(outputTokens)}</dd>
            {showCost && <><dt>{S.chat.ctxCost}</dt><dd>~{fmtCost(cost)}</dd></>}
          </dl>
        </>
      )}
      {apiCalls === 0 && !stats && !loading && (
        <div className="ctx-tip-muted">{S.chat.ctxNoCalls}</div>
      )}
      {subagents && subagents.length > 0 && (() => {
        const subCalls = subagents.reduce((n, sub) => n + sub.apiCalls, 0);
        const subCost = usage?.subagent_cost_usd ?? subagents.reduce((n, sub) => n + (sub.costUsd || 0), 0);
        return (
          <>
            <div className="ctx-tip-title ctx-tip-title-split">
              <span>{S.chat.turnUsageSubagents}</span>
              <span className="ctx-tip-sub">
                {S.chat.turnUsageSubagentCalls(subCalls)}
                {showCost && subCost > 0 ? ` · ~${fmtCost(subCost)}` : ""}
              </span>
            </div>
            <div className="ctx-subagents">
              {subagents.map((sub) => {
                const totalTokens = sub.inputTokens + sub.outputTokens;
                const hasCost = showCost && (sub.costUsd || 0) > 0;
                return (
                  <div className="ctx-subagent" key={sub.model}>
                    <div className="ctx-subagent-head">
                      <span className="ctx-subagent-model" title={sub.model}>{sub.model}</span>
                      <span className="ctx-subagent-val">
                        {hasCost ? `~${fmtCost(sub.costUsd || 0)}` : `${fmtN(totalTokens)} tok`}
                      </span>
                    </div>
                    <div className="ctx-subagent-meta">
                      <span>{S.chat.turnUsageSubagentCalls(sub.apiCalls)}</span>
                      {hasCost && <span>{fmtN(totalTokens)} tok</span>}
                      {sub.cacheHitPercent != null && Number.isFinite(sub.cacheHitPercent) && (
                        <span>{S.chat.ctxCached} {sub.cacheHitPercent.toFixed(0)}%</span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </>
        );
      })()}
    </div>
  );
}

const SECTION_TINTS = ["#8b9bb4", "#a78bfa", "#f59e0b", "#34d399", "#60a5fa", "#f472b6", "#2dd4bf", "#3b82f6"];
