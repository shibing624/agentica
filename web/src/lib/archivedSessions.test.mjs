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
const { filterArchivedSessions, groupArchivedByProject } = await vite.ssrLoadModule("/src/lib/archivedSessions.ts");
after(() => vite.close());

const SESSIONS = {
  active_1: { title: "Active chat", dir: "/tmp/a", archived: false, ts: 900 },
  arch_old: {
    title: "Legacy refactor",
    dir: "/Users/me/projects/legacy",
    archived: true,
    ts: 100,
    msgs: [{ role: "user", ts: 150 }],
  },
  arch_mid: {
    title: "Dark mode resize fix",
    dir: "/Users/me/Codes/agentica",
    archived: true,
    ts: 200,
    msgs: [{ role: "user", ts: 400 }],
  },
  arch_new: {
    title: "Gateway release checklist",
    dir: "/Users/me/Codes/agentica",
    archived: true,
    ts: 500,
  },
};

test("filterArchivedSessions returns only archived sessions sorted newest-first", () => {
  const res = filterArchivedSessions(SESSIONS, "");
  assert.deepEqual(res.map(([id]) => id), ["arch_new", "arch_mid", "arch_old"]);
});

test("filterArchivedSessions matches title, directory, id, and multi-term queries", () => {
  assert.deepEqual(
    filterArchivedSessions(SESSIONS, "DARK").map(([id]) => id),
    ["arch_mid"],
  );
  assert.deepEqual(
    filterArchivedSessions(SESSIONS, "projects/legacy").map(([id]) => id),
    ["arch_old"],
  );
  assert.deepEqual(
    filterArchivedSessions(SESSIONS, "arch_mid").map(([id]) => id),
    ["arch_mid"],
  );
  assert.deepEqual(
    filterArchivedSessions(SESSIONS, "agentica resize").map(([id]) => id),
    ["arch_mid"],
  );
  assert.deepEqual(filterArchivedSessions(SESSIONS, "nonexistent"), []);
});

test("groupArchivedByProject splits rows by project dir and keeps newest-first order", () => {
  const rows = filterArchivedSessions(SESSIONS, "");
  const groups = groupArchivedByProject(
    rows,
    (dir) => (dir.endsWith("/agentica") ? "Agentica" : dir.replace(/^.*\//, "")),
  );
  assert.deepEqual(groups.map((g) => [g.key, g.name, g.rows.map(([id]) => id)]), [
    ["/Users/me/Codes/agentica", "Agentica", ["arch_new", "arch_mid"]],
    ["/Users/me/projects/legacy", "legacy", ["arch_old"]],
  ]);
});

test("groupArchivedByProject honours projectDir over dir and buckets missing dirs together", () => {
  const rows = [
    ["a", { title: "A", dir: "/tmp/worktree", projectDir: "/tmp/project", archived: true, ts: 3 }],
    ["b", { title: "B", dir: "/tmp/elsewhere", archived: true, ts: 2 }],
    ["c", { title: "C", archived: true, ts: 1 }],
  ];
  const groups = groupArchivedByProject(rows, (dir) => dir || "Ungrouped");
  assert.deepEqual(groups.map((g) => [g.key, g.name, g.rows.map(([id]) => id)]), [
    ["/tmp/project", "/tmp/project", ["a"]],
    ["/tmp/elsewhere", "/tmp/elsewhere", ["b"]],
    ["__none__", "Ungrouped", ["c"]],
  ]);
});
