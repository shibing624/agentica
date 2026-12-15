/** Pure timeline layout & bucketing helpers for TracesPage.
 *  A multi-hour session can accumulate tens of thousands of tool calls;
 *  coalescing sub-pixel spans per lane keeps DOM work bounded without hiding
 *  errors or changing click-to-open navigation. */

export type TimelineCallLike = {
  index: number;
  kind: string;
  toolName?: string;
  summary?: string;
  resultSummary?: string;
  isError?: boolean;
};

export type TimelineSpan<C extends TimelineCallLike = TimelineCallLike> = {
  lane: 0 | 1 | 2;
  start: number;
  end: number;
  call: C;
};

export type BucketedSpan<C extends TimelineCallLike = TimelineCallLike> = {
  start: number;
  end: number;
  call: C;
  isError: boolean;
  count: number;
};

export type RoundTimingLike = {
  durationMs: number;
  llmMs: number;
  waitMs: number;
  calls?: ReadonlyArray<{ kind: string; toolName?: string; durationMs?: number | null }>;
};

const HUMAN_TOOLS = new Set(["ask_user_question"]);

export function splitRounds(rounds: ReadonlyArray<RoundTimingLike>) {
  let input = 0;
  let model = 0;
  let wall = 0;
  for (const r of rounds) {
    if (!r) continue;
    wall += r.durationMs || 0;
    model += r.llmMs || 0;
    input += r.waitMs || 0;
    for (const c of r.calls || []) {
      if (c.kind === "tool" && HUMAN_TOOLS.has(c.toolName || "")) input += c.durationMs || 0;
    }
  }
  const tool = Math.max(0, wall - model - input);
  return { input, model, tool, total: input + model + tool };
}

export function maxRoundTotal(rounds: ReadonlyArray<RoundTimingLike>): number {
  let best = 1;
  for (const r of rounds) {
    const t = splitRounds([r]).total;
    if (t > best) best = t;
  }
  return best;
}

export function bucketLaneSpans<C extends TimelineCallLike>(
  spans: ReadonlyArray<TimelineSpan<C>>,
  total: number,
  maxBuckets = 360,
): BucketedSpan<C>[] {
  if (!spans.length) return [];
  if (spans.length <= maxBuckets || total <= 0) {
    return spans.map((sp) => ({
      start: sp.start,
      end: sp.end,
      call: sp.call,
      isError: !!sp.call.isError,
      count: 1,
    }));
  }
  const buckets = new Map<number, BucketedSpan<C> & { repDur: number }>();
  for (const sp of spans) {
    const idx = Math.min(maxBuckets - 1, Math.max(0, Math.floor((sp.start / total) * maxBuckets)));
    const dur = Math.max(0, sp.end - sp.start);
    const err = !!sp.call.isError;
    const prev = buckets.get(idx);
    if (!prev) {
      buckets.set(idx, { start: sp.start, end: sp.end, call: sp.call, isError: err, count: 1, repDur: dur });
      continue;
    }
    prev.start = Math.min(prev.start, sp.start);
    prev.end = Math.max(prev.end, sp.end);
    prev.count += 1;
    // Prefer an error call over a healthy one, or a longer call within the same error class.
    if ((err && !prev.isError) || (err === prev.isError && dur > prev.repDur)) {
      prev.call = sp.call;
      prev.repDur = dur;
    }
    if (err) prev.isError = true;
  }
  return [...buckets.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, b]) => ({ start: b.start, end: b.end, call: b.call, isError: b.isError, count: b.count }));
}

export function bucketMarks(marks: ReadonlyArray<number>, total: number, maxMarks = 240): number[] {
  if (marks.length <= maxMarks || total <= 0) return [...marks];
  const seen = new Set<number>();
  const out: number[] = [];
  for (const m of marks) {
    const idx = Math.min(maxMarks - 1, Math.max(0, Math.floor((m / total) * maxMarks)));
    if (seen.has(idx)) continue;
    seen.add(idx);
    out.push(m);
  }
  return out;
}

export function shortModelName(model?: string | null): string {
  const raw = (model || "").trim();
  if (!raw) return "";
  const slash = raw.indexOf("/");
  return slash >= 0 && slash < raw.length - 1 ? raw.slice(slash + 1) : raw;
}

export function formatFullModelLabel(model?: string | null, provider?: string | null): string {
  const m = (model || "").trim();
  const p = (provider || "").trim();
  if (!m) return p;
  if (!p || m.includes("/")) return m;
  return `${p}/${m}`;
}

export function formatRoundModelBadge(round: { model?: string | null; models?: ReadonlyArray<string> }): string {
  const list = round.models && round.models.length ? round.models : (round.model ? [round.model] : []);
  if (!list.length) return "";
  const first = shortModelName(list[0]);
  const last = shortModelName(list[list.length - 1]);
  return list.length > 1 && first !== last ? `${first} → ${last}` : last;
}

export function collectSessionModels(
  metaModel?: string | null,
  rounds?: ReadonlyArray<{ compaction?: boolean; model?: string | null; models?: ReadonlyArray<string> }>,
): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const r of rounds || []) {
    if (!r || r.compaction) continue;
    const list = r.models && r.models.length ? r.models : (r.model ? [r.model] : []);
    for (const m of list) {
      const clean = (m || "").trim();
      if (clean && !seen.has(clean)) {
        seen.add(clean);
        out.push(clean);
      }
    }
  }
  if (!out.length && metaModel && metaModel.trim()) {
    out.push(metaModel.trim());
  }
  return out;
}
