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
const { computeFixedMenuPos, sortWorkspaceGroups } = await vite.ssrLoadModule("/src/lib/workspaceUi.ts");
after(() => vite.close());

test("sidebar timestamp uses dsh's smaller 10px step", async () => {
  const css = await read("web/src/style.css");
  assert.match(css, /\.s-item \.mt\{[^}]*font-size:10px/);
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
