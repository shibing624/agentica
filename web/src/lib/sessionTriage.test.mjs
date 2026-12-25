import test from "node:test";
import assert from "node:assert/strict";
import { createServer } from "vite";

const vite = await createServer({ server: { middlewareMode: true }, appType: "custom", logLevel: "silent" });
const mod = await vite.ssrLoadModule("/src/lib/sessionTriage.ts");

test.after(async () => {
  await vite.close();
});

test("resolveTriageState prioritizes live needs_you > working > snoozed > settled > active", () => {
  const now = Date.UTC(2026, 11, 9, 12, 0, 0);
  const future = new Date(now + 3600_000).toISOString();
  const past = new Date(now - 60_000).toISOString();

  assert.equal(mod.resolveTriageState({ settledAt: past, pendingApproval: "execute" }, undefined, now), "needs_you");
  assert.equal(mod.resolveTriageState({ snoozedUntil: future, running: true }, undefined, now), "working");
  assert.equal(mod.resolveTriageState({ snoozedUntil: future, backgroundJobs: 2 }, undefined, now), "working");
  assert.equal(mod.resolveTriageState({ snoozedUntil: future, cliBusy: true }, undefined, now), "working");
  assert.equal(mod.resolveTriageState({ snoozedUntil: future, subagentsRunning: 1 }, undefined, now), "working");
  assert.equal(mod.resolveTriageState({ snoozedUntil: future }, undefined, now), "snoozed");
  assert.equal(mod.resolveTriageState({ snoozedUntil: past }, undefined, now), "active");
  assert.equal(mod.resolveTriageState({ settledAt: past }, undefined, now), "settled");
  assert.equal(mod.resolveTriageState({}, undefined, now), "active");
});

test("computeTriageCounts aggregates buckets and skips archived", () => {
  const now = Date.UTC(2026, 11, 9, 12, 0, 0);
  const future = new Date(now + 7200_000).toISOString();
  const sessions = {
    s1: { title: "A", msgs: [], ts: 1, pendingApproval: "execute" },
    s2: { title: "B", msgs: [], ts: 2, running: true },
    s3: { title: "C", msgs: [], ts: 3 },
    s4: { title: "D", msgs: [], ts: 4, snoozedUntil: future },
    s5: { title: "E", msgs: [], ts: 5, settledAt: new Date(now - 1000).toISOString() },
    s6: { title: "F", msgs: [], ts: 6, archived: true, pendingApproval: "execute" },
  };
  const counts = mod.computeTriageCounts(sessions, {}, now);
  assert.deepEqual(counts, {
    active: 3,
    needs_you: 1,
    working: 1,
    snoozed: 1,
    settled: 1,
  });
});

test("computeSnoozeUntil produces strictly future timestamps for all presets", () => {
  const now = new Date(2026, 11, 9, 14, 0, 0); // Wed 14:00 local
  for (const preset of ["1h", "tonight", "tomorrow", "next_week"]) {
    const iso = mod.computeSnoozeUntil(preset, now);
    assert.ok(Date.parse(iso) > now.getTime(), `${preset} should be > now`);
  }
  const late = new Date(2026, 11, 9, 19, 45, 0);
  const tonightLate = new Date(mod.computeSnoozeUntil("tonight", late));
  assert.equal(tonightLate.getDate(), 10);
  assert.equal(tonightLate.getHours(), 20);
});

test("formatSnoozeRemaining formats compact zh and en spans without seconds", () => {
  const now = Date.UTC(2026, 11, 9, 12, 0, 0);
  // Sub-minute stays at 1 minute (never shows seconds)
  assert.equal(mod.formatSnoozeRemaining(new Date(now + 20_000).toISOString(), now, "zh"), "1分钟");
  assert.equal(mod.formatSnoozeRemaining(new Date(now + 20_000).toISOString(), now, "en"), "1m");
  assert.equal(mod.formatSnoozeRemaining(new Date(now + 45 * 60_000).toISOString(), now, "en"), "45m");
  assert.equal(mod.formatSnoozeRemaining(new Date(now + 45 * 60_000).toISOString(), now, "zh"), "45分钟");
  // Exact 1h (and minor jitter around 1h) must show 1小时 / 1h, never 2时
  assert.equal(mod.formatSnoozeRemaining(new Date(now + 3600_000).toISOString(), now, "zh"), "1小时");
  assert.equal(mod.formatSnoozeRemaining(new Date(now + 3600_000).toISOString(), now, "en"), "1h");
  assert.equal(mod.formatSnoozeRemaining(new Date(now + 3615_000).toISOString(), now, "zh"), "1小时");
  assert.equal(mod.formatSnoozeRemaining(new Date(now + 3585_000).toISOString(), now, "zh"), "1小时");
  // Tomorrow 9am (~19h13m diff) rounds to nearest hour
  assert.equal(mod.formatSnoozeRemaining(new Date(now + (19 * 60 + 13) * 60_000).toISOString(), now, "zh"), "19小时");
  assert.equal(mod.formatSnoozeRemaining(new Date(now + 3 * 3600_000).toISOString(), now, "en"), "3h");
  assert.equal(mod.formatSnoozeRemaining(new Date(now + 72 * 3600_000).toISOString(), now, "zh"), "3天");
});

test("resolveRowLeadingMarks places pin and automation icons on the left without colliding with busy/unread", () => {
  assert.deepEqual(mod.resolveRowLeadingMarks({ side: "idle", pinned: false, automated: false }), {
    gutter: null,
    inlineMarks: [],
  });
  assert.deepEqual(mod.resolveRowLeadingMarks({ side: "idle", pinned: true, automated: false }), {
    gutter: "pinned",
    inlineMarks: [],
  });
  assert.deepEqual(mod.resolveRowLeadingMarks({ side: "idle", pinned: false, automated: true }), {
    gutter: "automated",
    inlineMarks: [],
  });
  assert.deepEqual(mod.resolveRowLeadingMarks({ side: "idle", pinned: true, automated: true }), {
    gutter: "pinned",
    inlineMarks: ["automated"],
  });
  assert.deepEqual(mod.resolveRowLeadingMarks({ side: "busy", pinned: true, automated: true }), {
    gutter: "busy",
    inlineMarks: ["pinned", "automated"],
  });
  assert.deepEqual(mod.resolveRowLeadingMarks({ side: "unread", pinned: false, automated: true }), {
    gutter: "unread",
    inlineMarks: ["automated"],
  });
});

test("hasDraftContent ignores whitespace-only input and detects text or pending files", () => {
  assert.equal(mod.hasDraftContent("", 0), false);
  assert.equal(mod.hasDraftContent("   \n\t ", 0), false);
  assert.equal(mod.hasDraftContent("fix sidebar", 0), true);
  assert.equal(mod.hasDraftContent("", 1), true);
});

test("shouldShowDraftIndicator only highlights inactive sessions with a parked draft", () => {
  assert.equal(mod.shouldShowDraftIndicator("s1", "s1", true), false);
  assert.equal(mod.shouldShowDraftIndicator("s1", "s2", true), true);
  assert.equal(mod.shouldShowDraftIndicator("s1", "s2", false), false);
  assert.equal(mod.shouldShowDraftIndicator("", "s2", true), false);
});

test("archive filter helpers handle hide / all / only modes and archived counting", () => {
  assert.equal(mod.readArchiveFilter(null), "hide");
  assert.equal(mod.readArchiveFilter("invalid"), "hide");
  assert.equal(mod.readArchiveFilter("all"), "all");
  assert.equal(mod.readArchiveFilter("only"), "only");

  assert.equal(mod.matchesArchiveFilter(false, "hide"), true);
  assert.equal(mod.matchesArchiveFilter(true, "hide"), false);
  assert.equal(mod.matchesArchiveFilter(false, "all"), true);
  assert.equal(mod.matchesArchiveFilter(true, "all"), true);
  assert.equal(mod.matchesArchiveFilter(false, "only"), false);
  assert.equal(mod.matchesArchiveFilter(true, "only"), true);

  assert.equal(mod.countArchivedSessions({
    a: { archived: false },
    b: { archived: true },
    c: {},
    d: { archived: true },
  }), 2);
});
