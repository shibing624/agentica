"use strict";

const { test, beforeEach, afterEach } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const {
  supportRoot,
  uvBin,
  venvDir,
  uvInstallPlan,
  UV_UNIX_INSTALL,
  bootstrapBlockedPage,
  managedGatewayBin,
  managedBinDir,
  resolveExistingCommand,
} = require("./runtime");
const {
  keepVisiblePosition, normalizeWindowState, readWindowState, writeWindowState,
} = require("./window-state");

const { shimText, withPathEntry } = require("./cli-shim");
const {
  buildDockMenuTemplate,
  formatSessionLabel,
  selectRecentSessions,
  computeDockBadgeCount,
  collectWokenSnoozedSessions,
  formatSnoozeWakeNotification,
} = require("./dock-menu");
const { TARGETS, parseTargets, sitePackages } = require("./scripts/prepare-runtime");
const { desktopStatePaths, waitForChat } = require("./smoke");

test("the packaged shell includes its native Dock menu", () => {
  assert.ok(require("./package.json").build.files.includes("dock-menu.js"));
});

test("an isolated desktop launch separates its renderer, gateway and runtime state", () => {
  const base = path.resolve("fixture-state");
  assert.deepEqual(desktopStatePaths(base), {
    profile: path.join(base, "electron"),
    home: path.join(base, "gateway"),
    runtime: path.join(base, "runtime"),
  });
});

test("smoke waits for a real composer and reports a login-only timeout", async () => {
  const loading = { composer: false, login: false };
  const ready = { composer: true, login: false, sessions: 1 };
  const snapshots = [loading, loading, ready];
  assert.equal(await waitForChat(async () => snapshots.shift(), 500, 0), ready);
  await assert.rejects(waitForChat(async () => ({ composer: false, login: true }), 0, 0), /login/);
});

const KEYS = [
  "AGENTICA_DESKTOP_BUNDLED_RUNTIME",
  "AGENTICA_DESKTOP_RUNTIME",
  "AGENTICA_GATEWAY_BIN",
  "AGENTICA_DESKTOP_IGNORE_EXISTING",
  "AGENTICA_DESKTOP_NO_BOOTSTRAP",
];

let saved = {};
let tmp = null;

beforeEach(() => {
  saved = {};
  for (const key of KEYS) {
    saved[key] = process.env[key];
    delete process.env[key];
  }
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), "agentica-runtime-"));
  process.env.AGENTICA_DESKTOP_RUNTIME = tmp;
});

afterEach(() => {
  for (const key of KEYS) {
    if (saved[key] === undefined) delete process.env[key];
    else process.env[key] = saved[key];
  }
  fs.rmSync(tmp, { recursive: true, force: true });
});

test("supportRoot honours AGENTICA_DESKTOP_RUNTIME", () => {
  assert.equal(supportRoot(), tmp);
  assert.equal(uvBin(), path.join(tmp, "bin", process.platform === "win32" ? "uv.exe" : "uv"));
  assert.equal(venvDir(), path.join(tmp, "venv"));
});

test("AGENTICA_GATEWAY_BIN wins over everything", () => {
  process.env.AGENTICA_GATEWAY_BIN = "/opt/custom/agentica-gateway";
  process.env.AGENTICA_DESKTOP_IGNORE_EXISTING = "1";
  const got = resolveExistingCommand();
  assert.equal(got.source, "env");
  assert.equal(got.command, "/opt/custom/agentica-gateway");
  assert.deepEqual(got.args, []);
});

function fakeBundledPython() {
  const bundled = path.join(tmp, "resources", "runtime");
  const python = process.platform === "win32"
    ? path.join(bundled, "python", "python.exe")
    : path.join(bundled, "python", "bin", "python3");
  fs.mkdirSync(path.dirname(python), { recursive: true });
  fs.writeFileSync(python, "#!/bin/sh\n");
  fs.chmodSync(python, 0o755);
  process.env.AGENTICA_DESKTOP_BUNDLED_RUNTIME = bundled;
  return python;
}

test("bundled interpreter beats every system gateway", () => {
  const python = fakeBundledPython();
  const got = resolveExistingCommand();
  assert.equal(got.source, "bundled");
  assert.equal(got.command, python);
  assert.deepEqual(got.args.slice(0, 1), ["-c"]);
  assert.match(got.args[1], /agentica_gateway\.main import main/);
  assert.equal(got.env.PYTHONNOUSERSITE, "1");
});

test("AGENTICA_GATEWAY_BIN still overrides the bundled interpreter", () => {
  fakeBundledPython();
  process.env.AGENTICA_GATEWAY_BIN = "/opt/custom/agentica-gateway";
  assert.equal(resolveExistingCommand().source, "env");
});

test("a bundled runtime directory without python is ignored", () => {
  process.env.AGENTICA_DESKTOP_BUNDLED_RUNTIME = path.join(tmp, "empty");
  process.env.AGENTICA_DESKTOP_IGNORE_EXISTING = "1";
  assert.equal(resolveExistingCommand(), null);
});

test("terminal shim runs the bundled python and tags itself", () => {
  const unix = shimText("/Applications/Agentica.app/Contents/Resources/runtime/python/bin/python3", "darwin");
  assert.match(unix, /^#!\/bin\/sh\n# agentica-desktop-shim\n/);
  assert.match(unix, /exec "\/Applications\/.*python3" -c '.*agentica\.cli\.main import main.*' "\$@"/);
  const win = shimText("C:\\Agentica\\python.exe", "win32");
  assert.match(win, /agentica-desktop-shim/);
  assert.match(win, /%\*/);
});

test("PATH entries are appended once", () => {
  assert.equal(withPathEntry("/a:/b", "/c", ":"), "/a:/b:/c");
  assert.equal(withPathEntry("/a:/b", "/b", ":"), "/a:/b");
  assert.equal(withPathEntry("", "/c", ":"), "/c");
});

test("runtime recipes cover every installer target", () => {
  assert.deepEqual(Object.keys(TARGETS).sort(), ["linux-x64", "mac-arm64", "mac-x64", "win-x64"]);
  assert.deepEqual(parseTargets(["--target", "mac-x64", "--target", "win-x64"]), ["mac-x64", "win-x64"]);
  assert.throws(() => parseTargets(["--target", "plan9-mips"]));
  assert.match(sitePackages("/r/win-x64/python", "win-x64"), /Lib[\\/]site-packages$/);
  assert.match(sitePackages("/r/mac-arm64/python", "mac-arm64"), /lib[\\/]python3\.12[\\/]site-packages$/);
});

test("managed venv is used when PATH lookup is skipped", () => {
  process.env.AGENTICA_DESKTOP_IGNORE_EXISTING = "1";
  const bin = managedGatewayBin();
  fs.mkdirSync(path.dirname(bin), { recursive: true });
  fs.writeFileSync(bin, "#!/bin/sh\n");
  fs.chmodSync(bin, 0o755);
  const got = resolveExistingCommand();
  assert.equal(got.source, "managed");
  assert.equal(got.command, bin);
  assert.equal(got.pathPrefix, managedBinDir());
});

test("nothing on the machine returns null (no bootstrap)", () => {
  process.env.AGENTICA_DESKTOP_IGNORE_EXISTING = "1";
  assert.equal(resolveExistingCommand(), null);
});

test("uv install does not treat a failed download as success", () => {
  const plan = uvInstallPlan(tmp);
  assert.equal(plan.dest, uvBin(tmp));
  if (process.platform === "win32") {
    assert.equal(plan.env.UV_INSTALL_DIR, path.dirname(plan.dest));
    return;
  }
  // The installer writes the binary into this directory. UV_INSTALL_DIR
  // would append another /bin.
  assert.equal(plan.env.UV_UNMANAGED_INSTALL, path.dirname(plan.dest));
  assert.equal(plan.env.UV_INSTALL_DIR, undefined);
  assert.equal(plan.args[1], UV_UNIX_INSTALL);
  assert.doesNotMatch(UV_UNIX_INSTALL, /\|/);
  const bin = fs.mkdtempSync(path.join(os.tmpdir(), "agentica-curl-"));
  try {
    fs.writeFileSync(path.join(bin, "curl"), "#!/bin/sh\nexit 7\n");
    fs.chmodSync(path.join(bin, "curl"), 0o755);
    assert.throws(
      () => execFileSync("/bin/sh", ["-c", UV_UNIX_INSTALL], {
        env: { ...process.env, PATH: `${bin}${path.delimiter}${process.env.PATH}` },
        stdio: "pipe",
      }),
    );
  } finally {
    fs.rmSync(bin, { recursive: true, force: true });
  }
});

test("quit-confirmation resolves active/scheduled task prompts and stays single-flight", async () => {
  const {
    QuitConfirmation,
    parseHealthInspection,
    quitDialogOptions,
    resolveQuitPrompt,
  } = require("./quit-confirmation");

  assert.equal(resolveQuitPrompt({ activeTasks: false, scheduledTasks: false }), null);
  assert.equal(resolveQuitPrompt({ activeTasks: true, scheduledTasks: false }), "quitActiveTasks");
  assert.equal(resolveQuitPrompt({ activeTasks: false, scheduledTasks: true }), "quitScheduledTasks");
  assert.equal(resolveQuitPrompt({ activeTasks: true, scheduledTasks: true }), "quitActiveAndScheduledTasks");
  assert.equal(resolveQuitPrompt("unknown"), "quitActiveTasks");

  assert.deepEqual(
    parseHealthInspection({ active_tasks: 0, scheduler: { enabled: true, active_jobs: 2 } }),
    { activeTasks: false, scheduledTasks: true },
  );
  assert.deepEqual(
    parseHealthInspection({ active_tasks: 1, scheduler: { enabled: false, active_jobs: 2 } }),
    { activeTasks: true, scheduledTasks: false },
  );

  const zhOpts = quitDialogOptions({ prompt: "quitScheduledTasks", zh: true, platform: "darwin" });
  assert.equal(zhOpts.title, "Agentica");
  assert.equal(zhOpts.message, "退出 Agentica？");
  assert.equal(zhOpts.detail, "应用关闭期间，定时任务不会运行");
  assert.deepEqual(zhOpts.buttons, ["退出", "取消"]);
  assert.equal(zhOpts.defaultId, 0);
  assert.equal(zhOpts.cancelId, 1);
  assert.equal(zhOpts.type, "warning");

  // Single-flight: second confirm while dialog is open focuses instead of opening a second box
  let resolveDialog;
  let showCalls = 0;
  let focusCalls = 0;
  const qc = new QuitConfirmation({
    isZh: () => true,
    platform: "darwin",
    inspect: () => Promise.resolve({ activeTasks: false, scheduledTasks: true }),
    show: () => {
      showCalls += 1;
      return new Promise((r) => { resolveDialog = r; });
    },
    focus: () => { focusCalls += 1; },
  });
  const p1 = qc.confirm();
  const p2 = qc.confirm();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(showCalls, 1);
  assert.equal(focusCalls, 1);
  resolveDialog({ response: 1 });
  assert.deepEqual(await Promise.all([p1, p2]), [false, false]);

  // Confirming quits (response 0 -> true); unavailable inspection warns instead of silently quitting
  const qcUnknown = new QuitConfirmation({
    isZh: () => false,
    platform: "darwin",
    inspect: () => Promise.reject(new Error("timeout")),
    show: async (opts) => {
      assert.equal(opts.detail, "Running tasks will be interrupted.");
      return { response: 0 };
    },
  });
  assert.equal(await qcUnknown.confirm(), true);

  // No running gateway to inspect -> quits silently without dialog
  let silentShow = 0;
  const qcSilent = new QuitConfirmation({
    isZh: () => true,
    inspect: () => undefined,
    show: async () => { silentShow += 1; return { response: 0 }; },
  });
  assert.equal(await qcSilent.confirm(), true);
  assert.equal(silentShow, 0);
});

// AppImageHub's check-screenshot.sh. A hit on HARD fails the catalog run;
// SOFT is only a warning, and the setup page should not trip that either.
const SCREENSHOT_HARD = /traceback|exception|segmentation fault|fatal|error while loading|glibc|not installed|cannot open display|permission denied|no such file|could not (load|find|open|start|initiali)|failed to (load|start|open|initiali|create)|cannot (load|find|open|execute|configure)|unable to (load|find|open|start)|command not found|core dumped/i;
const SCREENSHOT_SOFT = /error|failed|failure|could not|cannot|unable to|not found/i;

test("offline first-launch page does not look like an error dialog", () => {
  const text = bootstrapBlockedPage().replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
  assert.doesNotMatch(text, SCREENSHOT_HARD);
  assert.doesNotMatch(text, SCREENSHOT_SOFT);
  const words = text.toLowerCase().split(/[^a-z]+/).filter((w) => w.length >= 3);
  assert.ok(words.length >= 5, `expected a readable page, got ${words.length} words`);
});

test("window state validates bounds and maximized flag", () => {
  assert.deepEqual(normalizeWindowState(null), { width: 1360, height: 880, maximized: false });
  assert.deepEqual(normalizeWindowState({ width: 10, height: 9000, maximized: "yes" }), {
    width: 1360, height: 880, maximized: false,
  });
  assert.deepEqual(normalizeWindowState({ x: -40, y: 80, width: 1200, height: 800, maximized: true }), {
    x: -40, y: 80, width: 1200, height: 800, maximized: true,
  });
});

test("window state survives an atomic round trip", () => {
  const file = path.join(tmp, "state", "window.json");
  const state = { x: 120, y: 90, width: 1440, height: 920, maximized: false };
  writeWindowState(file, state);
  assert.deepEqual(readWindowState(file), state);
  assert.equal(fs.existsSync(`${file}.tmp`), false);
});

test("window state recenters a window left on a disconnected display", () => {
  const displays = [{ workArea: { x: 0, y: 0, width: 1440, height: 900 } }];
  const offscreen = { x: -5000, y: 80, width: 1200, height: 800, maximized: false };
  assert.deepEqual(keepVisiblePosition(offscreen, displays), {
    width: 1200, height: 800, maximized: false,
  });
  const visible = { ...offscreen, x: -40 };
  assert.deepEqual(keepVisiblePosition(visible, displays), visible);
});

test("bundled runtime requirements pin both wheels of one build", () => {
  const { requirements } = require("./scripts/prepare-runtime.js");
  const reqs = requirements({ core: "/w/agentica-1.5.1-py3-none-any.whl", gateway: "/w/agentica_gateway-1.5.1-py3-none-any.whl" });
  assert.equal(reqs.length, 2);
  assert.match(reqs[0], /^agentica @ file:\/\/.*agentica-1\.5\.1-/);
  // Feishu ships in the app, as it did in agentica[gateway] before the split.
  assert.match(reqs[1], /^agentica-gateway\[feishu\] @ file:\/\/.*agentica_gateway-1\.5\.1-/);
});

test("dock menu sorts running sessions first, then newest, and drops archived", () => {
  const rows = [
    { session_id: "old", name: "Older chat", last_timestamp: "2026-11-01T10:00:00Z", work_dir: "/Users/me/proj-a" },
    { session_id: "arch", name: "Archived chat", last_timestamp: "2026-11-08T12:00:00Z", archived: true },
    { session_id: "new", name: "Newer chat", last_timestamp: "2026-11-05T10:00:00Z", work_dir: "/Users/me/proj-b" },
    { session_id: "run", name: "Running task", last_timestamp: "2026-11-02T10:00:00Z", running: true, work_dir: "/Users/me/agentica" },
  ];
  const picked = selectRecentSessions(rows, 8);
  assert.deepEqual(picked.map((r) => r.session_id), ["run", "new", "old"]);
  assert.equal(formatSessionLabel(picked[0]), "• Running task — agentica");
});

test("dock menu prioritizes needs_attention, hides settled and active snoozed, and tracks badge & snooze wake", () => {
  const now = Date.UTC(2026, 11, 9, 12, 0, 0);
  const future = new Date(now + 3600_000).toISOString();
  const past = new Date(now - 60_000).toISOString();
  const rows = [
    { session_id: "active", name: "Active chat", last_timestamp: "2026-12-09T11:00:00Z" },
    { session_id: "settled", name: "Done chat", last_timestamp: "2026-12-09T11:30:00Z", settled: true },
    { session_id: "snoozed", name: "Later chat", last_timestamp: "2026-12-09T11:40:00Z", snoozed_until: future },
    { session_id: "woke", name: "Expired snooze", last_timestamp: "2026-12-09T10:00:00Z", snoozed_until: past },
    { session_id: "run", name: "Working chat", last_timestamp: "2026-12-09T09:00:00Z", running: true },
    { session_id: "attn", name: "Approve tool", last_timestamp: "2026-12-09T08:00:00Z", needs_attention: true },
    { session_id: "unread", name: "Manual unread", last_timestamp: "2026-12-09T10:30:00Z", marked_unread: true },
  ];

  const picked = selectRecentSessions(rows, 8, now);
  assert.deepEqual(picked.map((r) => r.session_id), ["attn", "run", "active", "unread", "woke"]);
  assert.equal(formatSessionLabel(picked[0]), "! Approve tool");

  const state = { tracked: new Map(), notified: new Set() };
  // First poll: snoozed is tracked (not woken), woke has past deadline so it fires once
  const firstWoken = collectWokenSnoozedSessions(rows, state, now);
  assert.deepEqual(firstWoken.map((w) => w.sessionId), ["woke"]);
  assert.equal(state.tracked.has("snoozed"), true);

  // Second poll at same time: woke does not fire twice
  const secondWoken = collectWokenSnoozedSessions(rows, state, now);
  assert.equal(secondWoken.length, 0);

  // Later poll after snoozed deadline elapses: snoozed wakes up once
  const laterWoken = collectWokenSnoozedSessions(rows, state, now + 3600_001);
  assert.deepEqual(laterWoken.map((w) => w.sessionId), ["snoozed"]);

  const noteZh = formatSnoozeWakeNotification({ name: "Later chat", lang: "zh-CN" });
  assert.equal(noteZh.title, "稍后处理已到期");
  assert.equal(noteZh.body, "Later chat");
  const noteEn = formatSnoozeWakeNotification({ name: "Later chat", lang: "en" });
  assert.equal(noteEn.title, "Snoozed conversation is ready");

  // Badge counts attn + unread + wokenIds ("woke") = 3
  assert.equal(computeDockBadgeCount(rows, now, new Set(["woke"])), 3);
});

test("dock menu lists recent sessions, checks the open one under its live title, and triggers callbacks", () => {
  const actions = [];
  const recent = [
    { session_id: "s1", name: "Stale server name", last_timestamp: "2026-11-08T10:00:00Z", work_dir: "/Users/me/agentica" },
    { session_id: "s2", name: "Fix search highlight", last_timestamp: "2026-11-07T10:00:00Z", running: true, work_dir: "/Users/me/web" },
  ];
  const tpl = buildDockMenuTemplate({
    current: { id: "s1", title: "Live renamed title", running: false },
    recent,
    lang: "zh-CN",
    onNewChat: () => actions.push("new"),
    onSelectSession: (id) => actions.push(`select:${id}`),
  });

  assert.equal(tpl[0].label, "新建对话");
  tpl[0].click();
  assert.equal(tpl[1].type, "separator");
  assert.equal(tpl[2].label, "最近运行");
  assert.equal(tpl[2].enabled, false);
  assert.equal(tpl.some((item) => String(item.label || "").startsWith("当前打开")), false);

  // Running session s2 sorts first; current session s1 is checked and uses live title
  assert.equal(tpl[3].label, "• Fix search highlight — web");
  assert.equal(tpl[3].checked, false);
  assert.equal(tpl[4].label, "Live renamed title — agentica");
  assert.equal(tpl[4].checked, true);
  tpl[4].click();
  tpl[3].click();

  assert.deepEqual(actions, ["new", "select:s1", "select:s2"]);
});

test("dock menu still checks the open session when it is not on the recent page", () => {
  const tpl = buildDockMenuTemplate({
    current: { id: "s9", title: "Old but open", running: true },
    recent: [{ session_id: "s1", name: "Other", last_timestamp: "2026-11-08T10:00:00Z" }],
    lang: "zh",
    limit: 1,
  });
  const rows = tpl.filter((item) => item.type === "checkbox");
  assert.deepEqual(rows.map((r) => [r.label, r.checked]), [["• Old but open", true]]);
});

test("dock menu template falls back cleanly when no session is open or recent list is empty", () => {
  const tpl = buildDockMenuTemplate({ current: null, recent: [], lang: "en" });
  assert.deepEqual(
    tpl.map((item) => ({ label: item.label, type: item.type, enabled: item.enabled })),
    [
      { label: "New Chat", type: undefined, enabled: undefined },
      { label: undefined, type: "separator", enabled: undefined },
      { label: "Recent Sessions", type: undefined, enabled: false },
      { label: "No Recent Sessions", type: undefined, enabled: false },
    ],
  );
});


test("a browser-tab webview is stripped to a plain sandboxed web page, and only in its own storage", () => {
  const { BROWSER_PARTITION, hardenWebview, isBrowsableUrl } = require("./util");
  const prefs = { preload: "/evil.js", preloadURL: "file:///evil.js", nodeIntegration: true, nodeIntegrationInSubFrames: true, contextIsolation: false, sandbox: false, webSecurity: false };
  assert.equal(hardenWebview(prefs, { src: "https://example.com/", partition: BROWSER_PARTITION }), true);
  assert.deepEqual(prefs, { nodeIntegration: false, nodeIntegrationInSubFrames: false, contextIsolation: true, sandbox: true, webSecurity: true });
  // A blank tab has no src yet.
  assert.equal(hardenWebview({}, { partition: BROWSER_PARTITION }), true);
  // The app's own storage (no partition, or another one) is never shared with a page.
  for (const partition of [undefined, "", "persist:main", "persist:agentica-browser-x"]) {
    assert.equal(hardenWebview({}, { src: "https://example.com/", partition }), false, String(partition));
  }
  for (const src of ["file:///etc/passwd", "javascript:alert(1)", "chrome://gpu", "data:text/html,x", "not a url"]) {
    assert.equal(hardenWebview({}, { src, partition: BROWSER_PARTITION }), false, src);
    assert.equal(isBrowsableUrl(src), false, src);
  }
  assert.equal(isBrowsableUrl("http://localhost:3000/a?b=1"), true);
});

test("turn-finished notification puts status in title and clips the session title in body", () => {
  const { formatTurnNotification } = require("./util");
  assert.deepEqual(
    formatTurnNotification({ sessionTitle: "  修复\n桌面通知标题  ", lang: "zh-CN" }),
    { title: "任务已完成", body: "修复 桌面通知标题" },
  );
  assert.deepEqual(
    formatTurnNotification({ sessionTitle: "Fix page find", lang: "en-US" }),
    { title: "Task finished", body: "Fix page find" },
  );
  assert.deepEqual(
    formatTurnNotification({ sessionTitle: "New Chat", lang: "zh" }),
    { title: "任务已完成", body: "新对话" },
  );
  assert.deepEqual(
    formatTurnNotification({ lang: "zh", isTest: true }),
    { title: "任务已完成", body: "桌面通知测试 · Agentica" },
  );
  const longTitle = "😀".repeat(90);
  const clipped = formatTurnNotification({ sessionTitle: longTitle, lang: "en" });
  assert.equal(clipped.title, "Task finished");
  assert.equal(Array.from(clipped.body).length, 80);
  assert.ok(clipped.body.endsWith("…"));
});

test("cron notifications format status + summary and emit only after baseline", () => {
  const { collectFinishedCronNotifications, formatCronNotification } = require("./util");
  assert.deepEqual(
    formatCronNotification({ jobName: "每日 CI 巡检", status: "ok", preview: "全部通过\n详情略", lang: "zh-CN" }),
    { title: "定时任务已完成", body: "每日 CI 巡检 · 全部通过 详情略" },
  );
  assert.deepEqual(
    formatCronNotification({ jobName: "Daily CI", status: "error", preview: "workflow failed", lang: "en-US" }),
    { title: "Scheduled task failed", body: "Daily CI · workflow failed" },
  );

  const state = { initialized: false, lastRunById: new Map() };
  const initial = [
    { id: "j1", name: "CI", last_run_at_ms: 1000, last_status: "ok", session_id: "s1" },
    { id: "j2", name: "Papers", last_run_at_ms: 2000, last_status: "ok", session_id: "s2" },
  ];
  assert.deepEqual(collectFinishedCronNotifications(initial, state), []);
  assert.equal(state.initialized, true);

  // No change -> empty; j1 advances -> emitted; j2 deleted -> pruned from state.
  assert.deepEqual(collectFinishedCronNotifications(initial, state), []);
  const next = [
    { id: "j1", name: "CI", last_run_at_ms: 1500, last_status: "error", session_id: "s1" },
    { id: "j3", name: "New job", last_run_at_ms: 3000, last_status: "ok", session_id: "" },
  ];
  assert.deepEqual(collectFinishedCronNotifications(next, state), [
    { jobId: "j1", jobName: "CI", status: "error", sessionId: "s1" },
    { jobId: "j3", jobName: "New job", status: "ok", sessionId: "" },
  ]);
  assert.equal(state.lastRunById.has("j2"), false);
});

test("the native close accelerator asks the focused panel before closing the window", async () => {
  const { buildAppMenuTemplate, closeFocusedWindow } = require("./menu");
  const origin = "http://localhost:8881";
  let closed = 0, handled = true;
  const target = {
    isDestroyed: () => false,
    close: () => { closed++; },
    webContents: {
      getURL: () => origin + "/chat",
      executeJavaScript: async () => !handled,
    },
  };
  for (const platform of ["darwin", "win32", "linux"]) {
    const tpl = buildAppMenuTemplate({ platform, lang: "en", handlers: {
      onCloseWindow: () => closeFocusedWindow(target, origin),
    } });
    const item = tpl.find(m => m.label === "File").submenu.find(i => i.label === "Close Window");
    assert.equal(item.accelerator, "CmdOrCtrl+W");
    assert.equal(item.role, undefined);
    handled = true;
    closed = 0;
    await item.click();
    assert.equal(closed, 0);
    handled = false;
    await item.click();
    assert.equal(closed, 1);
  }
});

test("app menu and help menu match expected Agentica layout in Chinese and English", () => {
  const { buildAppMenuTemplate, compareSemver, formatDiagnosticsReport, formatResourceUsageReport } = require("./menu");
  const zhTpl = buildAppMenuTemplate({ platform: "darwin", lang: "zh-CN" });
  assert.equal(zhTpl[0].label, "Agentica");
  assert.deepEqual(
    zhTpl[0].submenu.map((i) => i.label || "---"),
    [
      "关于 Agentica",
      "---",
      "检查更新…",
      "管理 agentica 命令…",
      "---",
      "开发者工具",
      "---",
      "隐藏 Agentica",
      "隐藏其他",
      "显示全部",
      "---",
      "退出 Agentica",
    ],
  );
  const helpMenu = zhTpl.find((m) => m.role === "help");
  assert.equal(helpMenu.label, "帮助");
  assert.deepEqual(
    helpMenu.submenu.map((i) => i.label || "---"),
    [
      "使用文档",
      "诊断工具",
      "资源占用",
      "打开日志文件夹",
      "意见反馈",
      "---",
      "发送测试通知",
    ],
  );

  const enTpl = buildAppMenuTemplate({ platform: "darwin", lang: "en-US" });
  assert.equal(enTpl[0].submenu[0].label, "About Agentica");
  assert.equal(enTpl.find((m) => m.role === "help").label, "Help");

  const viewMenu = zhTpl.find((m) => m.label === "视图");
  assert.ok(viewMenu, "view menu should exist");
  assert.equal(viewMenu.submenu.some((i) => i.role === "reload" || i.role === "forceReload"), false);
  assert.equal(viewMenu.submenu.some((i) => i.role === "zoomIn" || i.role === "zoomOut" || i.role === "resetZoom"), false);
  const devTpl = buildAppMenuTemplate({ platform: "darwin", lang: "zh-CN", packaged: false });
  const devView = devTpl.find((m) => m.label === "视图");
  const devReload = devView.submenu.find((i) => i.label === "重新加载");
  assert.ok(devReload && !devReload.role && !devReload.accelerator);

  assert.equal(compareSemver("1.6.3", "v1.6.4"), -1);
  assert.equal(compareSemver("v1.6.3", "1.6.3"), 0);
  assert.equal(compareSemver("1.7.0", "1.6.9"), 1);

  const diag = formatDiagnosticsReport({
    appVersion: "1.6.3",
    packaged: true,
    electron: "43.4.1",
    node: "22.0.0",
    chrome: "136.0",
    platform: "darwin",
    arch: "arm64",
    signed: true,
    gatewayRunning: true,
    gatewayPort: 8789,
    gatewayPid: 1234,
    gatewaySpawned: true,
    healthOk: true,
    healthMs: 12,
    commandSource: "bundled",
    cliTarget: "/usr/local/bin/agentica",
    cliInstalled: true,
    agenticaHome: "/Users/me/.agentica",
    logsDir: "/Users/me/.agentica/logs",
    userDataDir: "/Users/me/Library/Application Support/agentica-desktop",
  }, "zh");
  assert.match(diag, /1\.6\.3.*打包版/);
  assert.match(diag, /port=8789.*pid=1234/);
  assert.match(diag, /OK \(12ms\)/);

  const res = formatResourceUsageReport(
    [{ pid: 100, type: "Browser", memory: { workingSetSize: 102400 }, cpu: { percentCPUUsage: 1.5 } }],
    [{ pid: 200, label: "Gateway (Python)", rssKb: 204800, cpuPercent: 2.5 }],
    "zh",
  );
  assert.match(res, /总内存占用: 300 MB.*总 CPU: 4\.0%.*进程数: 2/);
  assert.match(res, /PID 100\s+Browser — 100 MB/);
  assert.match(res, /PID 200\s+Gateway \(Python\) — 200 MB/);
});

test("cli-shim inspectCommand and uninstallCommand manage only Agentica Desktop shims", () => {
  const { MARKER, inspectCommand, uninstallCommand } = require("./cli-shim");
  const owned = path.join(tmp, "agentica-owned");
  fs.writeFileSync(owned, `#!/bin/sh\n# ${MARKER}\nexec python\n`);
  const inspected = inspectCommand("darwin", owned);
  assert.equal(inspected.exists, true);
  assert.equal(inspected.managedByApp, true);
  assert.deepEqual(uninstallCommand("darwin", owned), { target: owned, removed: true });
  assert.equal(fs.existsSync(owned), false);

  const foreign = path.join(tmp, "agentica-foreign");
  fs.writeFileSync(foreign, "#!/bin/sh\necho pip\n");
  assert.equal(inspectCommand("darwin", foreign).managedByApp, false);
  assert.throws(() => uninstallCommand("darwin", foreign), /Agentica Desktop/);
  assert.equal(fs.existsSync(foreign), true);
});

test("desktop theme helpers resolve nativeTheme source and opaque window backgrounds", () => {
  const {
    WINDOW_BG_DARK,
    WINDOW_BG_LIGHT,
    resolveNativeThemeSource,
    windowBackgroundColor,
  } = require("./util");
  assert.equal(resolveNativeThemeSource("dark"), "dark");
  assert.equal(resolveNativeThemeSource("DARK"), "dark");
  assert.equal(resolveNativeThemeSource("light"), "light");
  assert.equal(resolveNativeThemeSource("auto"), "system");
  assert.equal(resolveNativeThemeSource("system"), "system");
  assert.equal(resolveNativeThemeSource(""), "system");
  assert.equal(windowBackgroundColor(true), WINDOW_BG_DARK);
  assert.equal(windowBackgroundColor(false), WINDOW_BG_LIGHT);
});

test("dev-bundle-name module loads without mutating on import and runs prestart cleanly", () => {
  const devBundle = require("./scripts/dev-bundle-name");
  assert.equal(devBundle.NAME, "Agentica");
  assert.equal(typeof devBundle.isBundleSigned, "function");
  assert.equal(typeof devBundle.signBundle, "function");
  if (process.platform === "darwin") {
    let electronExe = null;
    try {
      electronExe = require("electron");
    } catch {
      electronExe = null;
    }
    if (electronExe) {
      const bundle = path.resolve(path.dirname(electronExe), "..", "..");
      if (fs.existsSync(bundle)) {
        devBundle.main();
        assert.equal(devBundle.isBundleSigned(bundle), true);
      }
    }
  }
});

test("CUA standalone PiP helpers validate /cua-pip URLs and enforce zero-IPC frameless alwaysOnTop options", () => {
  const {
    isCuaPipUrl, cuaPipWindowOptions, normalizeCuaPipBounds, CUA_PIP_DEFAULT_BOUNDS,
    WINDOW_BG_DARK, WINDOW_BG_LIGHT,
  } = require("./util");
  const origin = "http://127.0.0.1:8787";

  assert.equal(isCuaPipUrl("http://127.0.0.1:8787/cua-pip?session=s1", origin), true);
  assert.equal(isCuaPipUrl("http://127.0.0.1:8787/chat?session=s1", origin), false);
  assert.equal(isCuaPipUrl("http://127.0.0.1:9999/cua-pip?session=s1", origin), false);
  assert.equal(isCuaPipUrl("javascript:alert(1)", origin), false);

  const darkOpts = cuaPipWindowOptions({ shouldUseDarkColors: true });
  assert.equal(darkOpts.frame, false);
  assert.equal(darkOpts.alwaysOnTop, true);
  assert.equal(darkOpts.resizable, true);
  assert.equal(darkOpts.width, 420);
  assert.equal(darkOpts.height, 320);
  assert.equal(darkOpts.backgroundColor, WINDOW_BG_DARK);
  assert.deepEqual(darkOpts.webPreferences, {
    nodeIntegration: false,
    contextIsolation: true,
    sandbox: true,
    webviewTag: false,
  });
  assert.equal("preload" in darkOpts.webPreferences, false);

  const lightOpts = cuaPipWindowOptions({ shouldUseDarkColors: false });
  assert.equal(lightOpts.backgroundColor, WINDOW_BG_LIGHT);

  // A saved rect is reused, so the popup reopens where the user left it.
  const savedOpts = cuaPipWindowOptions({ bounds: { x: 120, y: 80, width: 560, height: 400 } });
  assert.equal(savedOpts.x, 120);
  assert.equal(savedOpts.y, 80);
  assert.equal(savedOpts.width, 560);
  assert.equal(savedOpts.height, 400);
  assert.equal(savedOpts.frame, false);
  assert.equal("preload" in savedOpts.webPreferences, false);

  // Junk and out-of-range sizes fall back to the defaults; a bad x/y is dropped.
  assert.deepEqual(normalizeCuaPipBounds(null), { ...CUA_PIP_DEFAULT_BOUNDS });
  assert.deepEqual(normalizeCuaPipBounds({ width: 10, height: 10 }), { ...CUA_PIP_DEFAULT_BOUNDS });
  assert.deepEqual(normalizeCuaPipBounds({ width: 480, height: 360, x: "a" }), { width: 480, height: 360 });
  const junkOpts = cuaPipWindowOptions({ bounds: { width: 99999, height: -5 } });
  assert.equal(junkOpts.width, CUA_PIP_DEFAULT_BOUNDS.width);
  assert.equal(junkOpts.height, CUA_PIP_DEFAULT_BOUNDS.height);
  assert.equal("x" in junkOpts, false);
});
