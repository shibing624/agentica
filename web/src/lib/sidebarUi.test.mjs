import assert from "node:assert/strict";
import test, { after } from "node:test";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const root = fileURLToPath(new URL("../../..", import.meta.url));
const read = (path) => readFile(new URL(path, `file://${root}`), "utf8");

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
const { SIDEBAR_MIN, SIDEBAR_DEFAULT, resolveSidebarDrag } = await vite.ssrLoadModule("/src/store.ts");
const {
  abbreviateHomePath,
  computeFixedMenuPos,
  computeHoverCardPos,
  formatHoverTimestamp,
  middleTruncate,
  resolveSessionHoverStatus,
  sortWorkspaceGroups,
} = await vite.ssrLoadModule("/src/lib/workspaceUi.ts");
after(() => vite.close());

test("sidebar session rows omit inline relative timestamps, automations count badge, and leading automation clock icon", async () => {
  const [shell, tree, card, css, workGroup, bgJobs] = await Promise.all([
    read("web/src/components/AppShell.tsx"),
    read("web/src/components/SessionTree.tsx"),
    read("web/src/components/SessionHoverCard.tsx"),
    read("web/src/style.css"),
    read("web/src/components/WorkGroup.tsx"),
    read("web/src/components/BackgroundJobs.tsx"),
  ]);
  assert.doesNotMatch(tree, /className="mt"/);
  assert.doesNotMatch(css, /\.s-item \.mt\b/);
  assert.doesNotMatch(shell, /nav-badge|activeAutomations/);
  assert.doesNotMatch(css, /\.nav-badge\b/);
  assert.match(tree, /className="s-auto-mark"/);
  assert.match(tree, /automatedBySession\.has\(id\)/);
  assert.match(tree, /j\.status !== "active" \|\| !j\.enabled/);
  assert.match(tree, /j\.target === "new"/);
  assert.match(tree, /<IconClock \/>/);
  assert.doesNotMatch(css, /\.s-lead\.automated\b/);
  assert.match(css, /\.s-auto-mark\b/);
  assert.match(css, /\.s-item:hover \.s-auto-mark/);
  assert.match(tree, /automationLabel=\{hoverAutomationLabel\}/);
  assert.match(card, /className="s-hover-head"/);
  assert.match(card, /className="s-hover-time"[\s\S]*updatedText/);
  assert.equal((card.match(/<IconClock \/>/g) || []).length, 1);
  assert.match(card, /automationLabel &&[\s\S]*?<IconClock \/>/);
  assert.doesNotMatch(workGroup, /IconClock/);
  assert.doesNotMatch(bgJobs, /IconClock/);
});

test("selected session has a stronger fill than an unselected hover", async () => {
  const css = await read("web/src/style.css");
  assert.match(css, /:root\{[\s\S]*?--selected:[^;]+;/);
  assert.match(css, /\[data-theme="dark"\]\{[\s\S]*?--selected:[^;]+;/);
  assert.match(css, /\.s-item\.active\{[^}]*background:var\(--selected\)/);
  assert.match(css, /\.s-item:hover:not\(\.active\)\{background:var\(--hover\)\}/);
});

test("the active workspace uses an open folder glyph with an accent color", async () => {
  const [css, icons, tree] = await Promise.all([
    read("web/src/style.css"),
    read("web/src/icons.tsx"),
    read("web/src/components/SessionTree.tsx"),
  ]);
  assert.match(css, /\.p-head\.workspace-active \.p-icon\{color:var\(--accent\)\}/);
  assert.match(icons, /export const IconFolderOpen/);
  assert.match(tree, /className=\{"p-head"/);
  assert.match(tree, /workspace-active/);
  assert.match(tree, /<IconFolderOpen \/>/);
  assert.match(tree, /<IconFolder \/>/);
});

test("the workspace menu offers Reveal in Finder on macOS only", async () => {
  const [tree, i18n, store, data, settings] = await Promise.all([
    read("web/src/components/SessionTree.tsx"),
    read("web/src/i18n.ts"),
    read("web/src/store.ts"),
    read("web/src/data.ts"),
    read("gateway/src/agentica_gateway/routes/settings.py"),
  ]);
  assert.match(tree, /serverPlatform === "darwin"/);
  assert.match(tree, /S\.workspace\.revealInFinder/);
  assert.match(tree, /api\.revealPathApi\(g\.dir\)/);
  assert.match(tree, /IconFinder/);
  assert.match(i18n, /revealInFinder: "Show in Finder"/);
  assert.match(i18n, /revealInFinder: "在 Finder 中显示"/);
  assert.match(store, /serverPlatform: string/);
  assert.match(data, /serverPlatform: data\.platform/);
  assert.match(settings, /"platform": sys\.platform/);
});

test("project header constrains title width so long folder names ellipsis cleanly instead of overlapping tools", async () => {
  const css = await read("web/src/style.css");
  assert.match(css, /\.p-main\{[^}]*min-width:0;[^}]*overflow:hidden/);
  assert.match(css, /\.p-title\{[^}]*width:100%;[^}]*min-width:0/);
  assert.match(css, /\.p-title-text\{[^}]*overflow:hidden;[^}]*text-overflow:ellipsis;[^}]*white-space:nowrap/);
});

test("a drag that keeps narrowing past the minimum folds the sidebar away", () => {
  assert.deepEqual(resolveSidebarDrag(300), { width: 300, collapse: false });
  assert.deepEqual(resolveSidebarDrag(SIDEBAR_MIN), { width: SIDEBAR_MIN, collapse: false });
  assert.deepEqual(resolveSidebarDrag(SIDEBAR_MIN - 1), { width: SIDEBAR_MIN, collapse: true });
  assert.deepEqual(resolveSidebarDrag(40), { width: SIDEBAR_MIN, collapse: true });
  assert.deepEqual(resolveSidebarDrag(Number.NaN), { width: SIDEBAR_DEFAULT, collapse: false });
});

test("sidebar omits per-project session counters and the global recent/all scope toggle", async () => {
  const [tree, css, api, sessions] = await Promise.all([
    read("web/src/components/SessionTree.tsx"),
    read("web/src/style.css"),
    read("web/src/api.ts"),
    read("web/src/sessions.ts"),
  ]);
  assert.doesNotMatch(tree, /p-count/);
  assert.doesNotMatch(tree, /session-scope-row/);
  assert.doesNotMatch(css, /\.p-count\b/);
  assert.doesNotMatch(css, /\.session-scope-row\b/);
  // History and search are the full catalog now: a 30-day window silently
  // hid older chats from both.
  assert.match(api, /\/api\/sessions\?scope=all/);
  assert.match(api, /\/api\/sessions\/search\?q=.*&scope=all/);
  assert.doesNotMatch(sessions, /sessionScope/);
});

test("computeFixedMenuPos opens downward when room allows and flips upward near the sidebar bottom", () => {
  const topAnchor = { left: 210, top: 120, right: 232, bottom: 142, width: 22, height: 22 };
  const down = computeFixedMenuPos(topAnchor, 184, 150, 1280, 800);
  assert.equal(down.placement, "below");
  assert.equal(down.top, 146);
  assert.equal(down.left, 210);

  const bottomAnchor = { left: 210, top: 740, right: 232, bottom: 762, width: 22, height: 22 };
  const up = computeFixedMenuPos(bottomAnchor, 184, 150, 1280, 800);
  assert.equal(up.placement, "above");
  assert.equal(up.top, 586);
  assert.equal(up.left, 210);

  const rightEdgeAnchor = { left: 1240, top: 760, right: 1262, bottom: 782, width: 22, height: 22 };
  const clamped = computeFixedMenuPos(rightEdgeAnchor, 184, 150, 1280, 800);
  assert.equal(clamped.placement, "above");
  assert.equal(clamped.left, 1280 - 184 - 8);
});

test("sortWorkspaceGroups keeps pinned workspaces above unpinned ones", () => {
  const groups = [
    { id: "a", pinned: false, ts: 300 },
    { id: "b", pinned: true, ts: 100 },
    { id: "c", pinned: false, ts: 200 },
    { id: "d", pinned: true, ts: 250 },
  ];
  const sorted = sortWorkspaceGroups(groups, (g) => g.ts);
  assert.deepEqual(sorted.map((g) => g.id), ["d", "b", "a", "c"]);
});

test("workspace headers support right-click menu, pin action, and remove-workspace wording", async () => {
  const [tree, i18n, workspaces] = await Promise.all([
    read("web/src/components/SessionTree.tsx"),
    read("web/src/i18n.ts"),
    read("web/src/workspaces.ts"),
  ]);
  assert.match(tree, /className=\{"p-head"[\s\S]*?onContextMenu=/);
  assert.match(tree, /pinWorkspace\(g\.dir, !g\.pinned\)/);
  assert.match(tree, /removeWorkspace\(g\.dir, g\.name\)/);
  assert.match(workspaces, /export async function pinWorkspace/);
  assert.match(workspaces, /export function removeWorkspace/);
  assert.match(i18n, /remove: "移除工作区"/);
  assert.match(i18n, /磁盘上的文件夹和文件将保留/);
  assert.match(i18n, /pin: "置顶工作区"/);
});

test("abbreviateHomePath shortens POSIX and Windows home directories to ~", () => {
  assert.equal(abbreviateHomePath("/Users/xuming/Documents/Codes/agentica"), "~/Documents/Codes/agentica");
  assert.equal(abbreviateHomePath("/home/alice/work"), "~/work");
  assert.equal(abbreviateHomePath("/Users/xuming"), "~");
  assert.equal(abbreviateHomePath("C:\\Users\\bob\\proj"), "~\\proj");
  assert.equal(abbreviateHomePath("/opt/services/api"), "/opt/services/api");
  assert.equal(abbreviateHomePath(""), "");
});

test("middleTruncate keeps both prefix and leaf path intact", () => {
  assert.equal(middleTruncate("~/Codes/agentica", 40), "~/Codes/agentica");
  const longPath = "~/Documents/Codes/agentica/.worktrees/feat-sidebar-redesign";
  const out = middleTruncate(longPath, 34);
  assert.ok(out.length <= 34, `expected <= 34, got ${out.length}: ${out}`);
  assert.ok(out.startsWith("~/Doc"));
  assert.ok(out.endsWith("sidebar-redesign"));
  assert.ok(out.includes("…"));
});

test("formatHoverTimestamp formats a coarse approximate relative age without exact HH:MM clock stamps", () => {
  const now = new Date(2026, 11, 22, 16, 0, 0).getTime();

  assert.equal(formatHoverTimestamp(now - 90_000, "zh", now), "刚刚");
  assert.equal(formatHoverTimestamp(now - 90_000, "en", now), "Just now");
  assert.equal(formatHoverTimestamp(now - 12 * 60_000, "zh", now), "10分钟前");
  assert.equal(formatHoverTimestamp(now - 12 * 60_000, "en", now), "10min ago");
  assert.equal(formatHoverTimestamp(now - 2 * 3_600_000, "zh", now), "2小时前");
  assert.equal(formatHoverTimestamp(now - 2 * 3_600_000, "en", now), "2h ago");
  assert.equal(formatHoverTimestamp(now - 30 * 3_600_000, "zh", now), "1天前");
  assert.equal(formatHoverTimestamp(now - 45 * 86_400_000, "zh", now), "1个月前");
  assert.equal(formatHoverTimestamp(now - 400 * 86_400_000, "zh", now), "1年前");
  assert.equal(formatHoverTimestamp(now - 400 * 86_400_000, "en", now), "1y ago");
  assert.doesNotMatch(formatHoverTimestamp(now - 2 * 3_600_000, "zh", now), /\d{2}:\d{2}/);
  assert.equal(formatHoverTimestamp(0, "zh", now), "");
});

test("computeHoverCardPos places card to the right of sidebar rows and flips left near right edge", () => {
  const row = { left: 8, top: 180, right: 256, bottom: 210, width: 248, height: 30 };
  const rightPos = computeHoverCardPos(row, 280, 140, 1280, 800);
  assert.equal(rightPos.side, "right");
  assert.equal(rightPos.left, 264);
  assert.equal(rightPos.top, 174);

  const bottomRow = { left: 8, top: 760, right: 256, bottom: 790, width: 248, height: 30 };
  const clamped = computeHoverCardPos(bottomRow, 280, 140, 1280, 800);
  assert.equal(clamped.side, "right");
  assert.equal(clamped.top, 800 - 140 - 8);

  const farRightRow = { left: 1020, top: 200, right: 1260, bottom: 230, width: 240, height: 30 };
  const flipped = computeHoverCardPos(farRightRow, 280, 140, 1280, 800);
  assert.equal(flipped.side, "left");
  assert.equal(flipped.left, 1020 - 280 - 8);
});

test("sidebar uses compact borderless new-chat button, per-project pinned ordering, and shared SessionHoverCard", async () => {
  const [shell, tree, card, css] = await Promise.all([
    read("web/src/components/AppShell.tsx"),
    read("web/src/components/SessionTree.tsx"),
    read("web/src/components/SessionHoverCard.tsx"),
    read("web/src/style.css"),
  ]);
  assert.match(shell, /<IconNewChat \/>/);
  assert.match(shell, /className="side-new-kbd"/);
  assert.match(css, /\.side-new\{[^}]*border:none[^}]*background:transparent[^}]*justify-content:flex-start/);
  // Pinned sessions stay inside their own workspace group, sorted first; no separate top Pinned section.
  assert.doesNotMatch(tree, /p-group-pinned|pinnedRows|PINNED_GROUP_ID/);
  assert.match(tree, /Number\(!!\(b\.session\.pinned && !b\.session\.archived\)\) - Number\(!!\(a\.session\.pinned && !a\.session\.archived\)\)/);
  // Pin icon renders inline at the start of the session title, not in the caret-aligned left gutter.
  assert.match(tree, /pinned: false/);
  assert.match(tree, /session\.pinned && !isArchived \? \(\["pinned"\] as const\) : \[\]/);
  assert.match(tree, /<SessionHoverCard/);
  assert.match(card, /IconGitBranch/);
  assert.match(card, /abbreviateHomePath/);
  assert.match(card, /formatHoverTimestamp/);
  assert.doesNotMatch(card, /s-hover-copy/);
  // Streamlined hover actions: active rows get pin + more; archived rows get restore + delete + more.
  const actionsMatch = tree.match(/<div className="s-actions">([\s\S]*?)<\/div>/);
  assert.ok(actionsMatch, "expected .s-actions block");
  assert.match(actionsMatch[1], /<IconRestore \/>/);
  assert.match(actionsMatch[1], /<IconTrash \/>/);
  assert.match(actionsMatch[1], /<IconPin \/>/);
  assert.match(actionsMatch[1], /<IconMore \/>/);
  const actionButtons = actionsMatch[1].match(/<button\b/g) ?? [];
  assert.equal(actionButtons.length, 4);
});

test("sidebar header height matches the 76px chat topbar so New Chat aligns right below the Chat/Trace divider", async () => {
  const css = await read("web/src/style.css");
  assert.match(css, /\.topbar\.chat-topbar\{[^}]*height:76px/);
  assert.match(css, /\.side-head\{[^}]*height:76px/);
  assert.match(css, /html\[data-desktop="mac"\] \.side-head\{[^}]*height:76px/);
});

test("resolveSessionHoverStatus aligns with dsh and T3 Code statuses", () => {
  const labels = {
    waitingApproval: "等待审批",
    waitingAnswer: "等待回答",
    running: "进行中",
    bgCount: (n) => `${n} 个后台任务`,
    unread: "未读",
    snoozed: "稍后处理",
    settled: "已搞定",
    idle: "空闲",
  };
  const base = {
    triageState: "active",
    running: false,
    hasApproval: false,
    hasQuestion: false,
    backgroundJobs: 0,
    unread: false,
    archived: false,
    labels,
  };
  assert.deepEqual(resolveSessionHoverStatus({ ...base, hasApproval: true, running: true }), {
    kind: "attention",
    text: "等待审批",
  });
  assert.deepEqual(resolveSessionHoverStatus({ ...base, hasQuestion: true }), {
    kind: "attention",
    text: "等待回答",
  });
  assert.deepEqual(resolveSessionHoverStatus({ ...base, running: true, triageState: "working" }), {
    kind: "busy",
    text: "进行中",
  });
  assert.deepEqual(resolveSessionHoverStatus({ ...base, backgroundJobs: 2, triageState: "working" }), {
    kind: "bg",
    text: "2 个后台任务",
  });
  assert.deepEqual(resolveSessionHoverStatus({ ...base, unread: true }), {
    kind: "unread",
    text: "未读",
  });
  assert.deepEqual(resolveSessionHoverStatus({ ...base, triageState: "snoozed" }), {
    kind: "snoozed",
    text: "稍后处理",
  });
  assert.deepEqual(resolveSessionHoverStatus({ ...base, triageState: "settled" }), {
    kind: "settled",
    text: "已搞定",
  });
  assert.deepEqual(resolveSessionHoverStatus(base), {
    kind: "idle",
    text: "空闲",
  });
  assert.equal(resolveSessionHoverStatus({ ...base, archived: true, unread: true }), null);
});
