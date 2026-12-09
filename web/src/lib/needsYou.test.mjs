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
const N = await vite.ssrLoadModule("/src/lib/needsYou.ts");
after(() => vite.close());

test("collectNeedsYou merges catalog and live stream state, skips archived, sorts newest first", () => {
  const sessions = {
    s1: { title: "Deploy", msgs: [], ts: 100, lastTs: 200, pendingApproval: "execute", gitBranch: "feat/deploy" },
    s2: { title: "Design", msgs: [], ts: 150, lastTs: 300, gitBranch: "main" },
    s3: { title: "Archived", msgs: [], ts: 500, lastTs: 500, archived: true, pendingApproval: "execute" },
    s4: { title: "Idle", msgs: [], ts: 400, lastTs: 400 },
  };
  const streams = {
    s2: { pendingQuestions: [{ items: [{ header: "Database", prompt: "Pick database" }] }] },
  };
  const items = N.collectNeedsYou(sessions, streams);
  assert.deepEqual(
    items.map((x) => ({ id: x.id, kind: x.kind, detail: x.detail, gitBranch: x.gitBranch })),
    [
      { id: "s2", kind: "question", detail: "Pick database", gitBranch: "main" },
      { id: "s1", kind: "approval", detail: "execute", gitBranch: "feat/deploy" },
    ],
  );
});
