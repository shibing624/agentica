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
  audioUrl,
  consumeMatchingPendingSteer,
  eventsToChatMsgs: hydrate, reconcileLiveTurnMsgs,
  shouldAppendPendingSteer,
} = await vite.ssrLoadModule("/src/lib/hydrateMessages.ts");
after(() => vite.close());

// The gateway attaches `row` to every user and tool row it serves
// (`agentica.session.rows.row_payload`); the client does not parse `content`
// for markers. Rows here are plain unless a test gives `row` itself — what a
// preamble, a steer prefix, an image marker or a folded steer *means* is
// pinned in tests/session/test_log_rows.py.
const served = (e) => {
  if (e.row) return e;
  if (e.type === "user") {
    return { ...e, row: { automated: e.automated === true, steer: e.steer === true, text: String(e.content || ""), images: [], window: null } };
  }
  if (e.type === "tool" || e.type === "tool_audit") {
    return { ...e, row: { error: e.is_error === true, text: String(e.content ?? ""), steers: [] } };
  }
  return e;
};
const eventsToChatMsgs = (events) => hydrate(events.map(served));
// A user row that opened a new context window, with the question (if any) the
// compaction kept behind it.
const windowRow = (rest = "", extra = {}) => ({
  type: "user",
  content: "<context_window>…</context_window>" + (rest ? "\n\n" + rest : ""),
  row: {
    automated: false, steer: false, text: rest, images: [],
    window: { notes: "- goal: ship", notes_path: "/h/p/s1.notes.md", ...(extra.window || {}) },
  },
  ...(extra.event || {}),
});

test("a refused steer is dropped from the client cache, not resurrected on reload", async () => {
  // The module reads `localStorage` at call time, so installing one before the
  // call is enough — no reload of the module needed.
  const mem = new Map();
  globalThis.localStorage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem: (k, v) => { mem.set(k, String(v)); },
    removeItem: (k) => { mem.delete(k); },
  };
  const H = await vite.ssrLoadModule("/src/lib/hydrateMessages.ts");
  const msg = {
    role: "assistant", content: "", ts: 1,
    parts: [{ kind: "steer", text: "被拒绝的插话", ts: 1000, steerId: "s-refused", pending: true }],
  };
  H.rememberSteersFromMsgs("sess-1", [{ role: "user", content: "q" }, msg], 0);
  assert.equal(mem.size > 0, true, "the steer was cached");

  H.forgetClientSteer("sess-1", "s-refused");
  // Nothing survives for that session: a reload must not re-attach the steer.
  const left = JSON.parse(mem.get("ag_steers_v1") || "{}");
  assert.deepEqual(Object.keys(left), []);
  delete globalThis.localStorage;
});

function parts(m) {
  return m.parts || [];
}

test("a turn's pictures come from row.images; the text is the server's", () => {
  const a = "a".repeat(64) + ".png";
  const b = "b".repeat(64) + ".jpg";
  const user = (text, images, content) => ({
    type: "user", content, row: { automated: false, steer: false, text, images, window: null },
  });
  const msgs = eventsToChatMsgs([
    user("看下这个", [a, b], "raw content the client must not read"),
    { type: "assistant", content: "ok" },
    user("", [a], "raw"),
    user("文中提到 [图片: x] 不是附件", [], "文中提到 [图片: x] 不是附件"),
  ]);
  assert.equal(msgs[0].content, "看下这个");
  assert.deepEqual(msgs[0].previews, [`/api/chat-images/${a}`, `/api/chat-images/${b}`]);
  assert.equal(msgs[2].content, "");
  assert.deepEqual(msgs[2].previews, [`/api/chat-images/${a}`]);
  assert.equal(msgs[3].content, "文中提到 [图片: x] 不是附件");
  assert.equal(msgs[3].previews, undefined);
});

test("voice rows hydrate audio URLs and transcripts without placeholder text", () => {
  const wav = "c".repeat(64) + ".wav";
  const msgs = eventsToChatMsgs([
    {
      type: "user",
      content: "raw",
      row: {
        automated: false,
        steer: false,
        text: "",
        images: [],
        audios: [wav],
        transcripts: ["帮我看看日志"],
        window: null,
      },
    },
    { type: "assistant", content: "好的" },
  ]);
  assert.equal(msgs[0].content, "");
  assert.deepEqual(msgs[0].audios, [audioUrl(wav)]);
  assert.deepEqual(msgs[0].voiceTranscripts, ["帮我看看日志"]);
});

test("reconcileLiveTurnMsgs renders live IM voice turn even when placeholder prose is empty", () => {
  const wav = "d".repeat(64) + ".wav";
  const msgs = [];
  reconcileLiveTurnMsgs("s1", msgs, {
    run_id: "r1",
    session_id: "s1",
    status: "running",
    kind: "chat",
    seq: 1,
    user_message: "",
    user_audios: [wav],
    user_transcripts: ["正在执行的语音指令"],
  });
  assert.equal(msgs[0].role, "user");
  assert.equal(msgs[0].content, "");
  assert.deepEqual(msgs[0].audios, [`/api/chat-audio/${wav}`]);
  assert.deepEqual(msgs[0].voiceTranscripts, ["正在执行的语音指令"]);
});
test("a tool row's error flag and folded steers come from the server row", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "run it" },
    {
      type: "assistant",
      content: "",
      tool_calls: [{ id: "x", type: "function", function: { name: "execute", arguments: "{}" } }],
    },
    {
      type: "tool", tool_call_id: "x", tool_name: "execute", content: "raw",
      row: {
        error: true,
        exit_code: 127,
        text: "command not found",
        steers: ["also check logs"],
        cached_images: { "/tmp/page-6.png": "/api/sessions/s1/cua/frames/abcdef0123456789" },
      },
    },
  ]);
  const ps = parts(msgs[1]);
  const tool = ps.find((p) => p.kind === "tool");
  assert.deepEqual([tool.result, tool.isError, tool.exitCode], ["Error: command not found", true, 127]);
  assert.deepEqual(tool.cachedImages, { "/tmp/page-6.png": "/api/sessions/s1/cua/frames/abcdef0123456789" });
  assert.deepEqual(ps.filter((p) => p.kind === "steer").map((p) => p.text), ["also check logs"]);
});

test("a logged question carries the server's turn number", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "q", row: { automated: false, steer: false, text: "q", images: [], window: null, turn: 7 } },
  ]);
  assert.equal(msgs[0].turn, 7);
});

test("plain user/assistant text still hydrates as two bubbles", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "hello", timestamp: "2026-08-28T01:00:00.000Z" },
    { type: "event", name: "request_begin" },
    { type: "event", name: "text" },
    { type: "assistant", content: "hi", timestamp: "2026-08-28T01:00:02.000Z" },
  ]);
  assert.equal(msgs.length, 2);
  assert.equal(msgs[0].role, "user");
  assert.equal(msgs[0].content, "hello");
  assert.equal(msgs[1].role, "assistant");
  assert.equal(msgs[1].content, "hi");
  assert.equal(parts(msgs[1]).some((p) => p.kind === "tool"), false);
});

test("a stopped or failed turn shows its partial answer, not the model-facing marker", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "q1", timestamp: "2026-08-28T01:00:00.000Z" },
    {
      type: "assistant",
      content: "half\n\n[User interrupted the response]",
      partial_content: "half",
      finish_reason: "cancelled",
      timestamp: "2026-08-28T01:00:02.000Z",
    },
    { type: "user", content: "q2", timestamp: "2026-08-28T01:01:00.000Z" },
    {
      type: "assistant",
      content: "[Run failed: boom]",
      partial_content: "",
      finish_reason: "error",
      error: "boom",
      timestamp: "2026-08-28T01:01:02.000Z",
    },
  ]);
  assert.equal(msgs.length, 4);
  assert.equal(msgs[1].content, "half");
  assert.equal(msgs[1].aborted, true);
  assert.equal(msgs[3].content, "");
  assert.equal(msgs[3].error, "boom");
  assert.equal(msgs[3].aborted, undefined);
});

test("a turn sealed after a crash shows as stopped, not the seal marker", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "q1", timestamp: "2026-08-28T01:00:00.000Z" },
    {
      type: "assistant",
      content: "[Session ended before the assistant replied]",
      partial_content: "",
      finish_reason: "interrupted",
      timestamp: "2026-08-28T01:00:02.000Z",
    },
    { type: "user", content: "q2", timestamp: "2026-08-28T01:01:00.000Z" },
    {
      // Rows sealed before ``partial_content`` existed.
      type: "assistant",
      content: "[Session ended before the assistant replied]",
      finish_reason: "interrupted",
      timestamp: "2026-08-28T01:01:02.000Z",
    },
  ]);
  assert.equal(msgs.length, 4);
  assert.equal(msgs[1].content, "");
  assert.equal(msgs[1].aborted, true);
  assert.equal(msgs[3].content, "");
  assert.equal(msgs[3].aborted, true);
});

test("one user turn folds tool_calls + tool rows into the assistant work group", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "where is persist?", timestamp: "2026-08-28T01:00:00.000Z" },
    { type: "event", name: "tool_call", tool_call_id: "c1", tool_name: "grep" },
    {
      type: "assistant",
      content: "",
      timestamp: "2026-08-28T01:00:01.000Z",
      reasoning_content: "search the repo",
      tool_calls: [{
        id: "c1",
        type: "function",
        function: { name: "grep", arguments: '{"pattern":"persist","path":"."}' },
      }],
    },
    {
      type: "tool",
      tool_name: "grep",
      tool_call_id: "c1",
      content: "agentica/runner/persist.py:1",
      timestamp: "2026-08-28T01:00:01.400Z",
    },
    { type: "assistant", content: "It is in persist.py.", timestamp: "2026-08-28T01:00:02.000Z" },
  ]);
  assert.equal(msgs.length, 2);
  assert.equal(msgs[0].content, "where is persist?");
  const kinds = parts(msgs[1]).map((p) => p.kind);
  assert.deepEqual(kinds, ["think", "tool", "text"]);
  const tool = parts(msgs[1]).find((p) => p.kind === "tool");
  assert.equal(tool.name, "grep");
  assert.equal(tool.toolCallId, "c1");
  assert.match(tool.argsStr, /persist/);
  assert.equal(tool.result, "agentica/runner/persist.py:1");
  assert.equal(tool.ms, 400);
  assert.equal(msgs[1].content, "It is in persist.py.");
  assert.equal(msgs[1].durationMs, 2000);
});

test("parallel tool_calls pair results by tool_call_id", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "read both" },
    {
      type: "assistant",
      content: "",
      tool_calls: [
        { id: "a", type: "function", function: { name: "read_file", arguments: '{"file_path":"a.py"}' } },
        { id: "b", type: "function", function: { name: "read_file", arguments: '{"file_path":"b.py"}' } },
      ],
    },
    { type: "tool", tool_call_id: "b", tool_name: "read_file", content: "bbb" },
    { type: "tool", tool_call_id: "a", tool_name: "read_file", content: "aaa" },
    { type: "assistant", content: "done" },
  ]);
  const tools = parts(msgs[1]).filter((p) => p.kind === "tool");
  assert.equal(tools.length, 2);
  assert.equal(tools[0].toolCallId, "a");
  assert.equal(tools[0].result, "aaa");
  assert.equal(tools[1].toolCallId, "b");
  assert.equal(tools[1].result, "bbb");
});

test("tool errors keep the Error: prefix the live stream uses", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "run it" },
    {
      type: "assistant",
      content: "",
      tool_calls: [{ id: "x", type: "function", function: { name: "execute", arguments: '{"command":"false"}' } }],
    },
    { type: "tool", tool_call_id: "x", tool_name: "execute", content: "exit 1", is_error: true },
    { type: "assistant", content: "failed" },
  ]);
  const tool = parts(msgs[1]).find((p) => p.kind === "tool");
  assert.equal(tool.result, "Error: exit 1");
});

test("a write tool row's diff comes back on reload, on the part and the step", () => {
  const diff = "diff -- a.py\n@@ -1 +1 @@\n-x\n+y";
  const msgs = eventsToChatMsgs([
    { type: "user", content: "edit" },
    {
      type: "assistant",
      content: "",
      tool_calls: [{ id: "w", type: "function", function: { name: "apply_patch", arguments: "{}" } }],
    },
    { type: "tool", tool_call_id: "w", tool_name: "apply_patch", content: "ok", diff },
    { type: "assistant", content: "done" },
  ]);
  assert.equal(parts(msgs[1]).find((p) => p.kind === "tool").diff, diff);
  assert.equal(msgs[1].steps.find((s) => s.type === "tool").diff, diff);
});

const view = (msgs) => msgs.map((m) => (m.compact ? "card" + (m.compact.auto ? ":auto" : "") : m.role + ":" + m.content));

test("manual /compact replays as the user's command, then the card with notes", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "hi" },
    { type: "assistant", content: "hello" },
    { type: "compact_boundary", trigger: "manual", timestamp: "2026-11-05T05:25:42.691Z" },
    windowRow(),
    { type: "user", content: "next" },
  ]);
  assert.deepEqual(view(msgs), ["user:hi", "assistant:hello", "user:/compact", "card", "user:next"]);
  assert.deepEqual(msgs[3].compact, { notes: "- goal: ship", notesPath: "/h/p/s1.notes.md" });
  // A command, not a question: its bubble carries no copy/time footer.
  assert.equal(msgs[2].command, true);
  assert.equal(msgs[2].ts, Date.parse("2026-11-05T05:25:42.691Z"));
});

test("auto compact keeps the pending question and shows no /compact", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "old" },
    { type: "assistant", content: "before" },
    { type: "compact_boundary", trigger: "auto" },
    windowRow("what next?"),
    { type: "assistant", content: "this" },
  ]);
  assert.deepEqual(view(msgs), ["user:old", "assistant:before", "card:auto", "user:what next?", "assistant:this"]);
  assert.equal(msgs[2].compact.notes, "- goal: ship");
});

test("auto compact as a turn starts shows the question once, after the card", () => {
  // The question is logged, the window rolls over, and the new window re-logs
  // it behind the preamble: the copy the turn actually runs on.
  const msgs = eventsToChatMsgs([
    { type: "user", content: "old" },
    { type: "assistant", content: "before" },
    { type: "user", content: "batch1 怎么算？" },
    { type: "compact_boundary", trigger: "auto" },
    windowRow("batch1 怎么算？"),
    { type: "assistant", content: "这样算" },
  ]);
  assert.deepEqual(view(msgs), ["user:old", "assistant:before", "card:auto", "user:batch1 怎么算？", "assistant:这样算"]);
});

test("a window replay row (server row.text empty) leaves the original question in place, once", () => {
  // Since the writer marks the new window's copy (`window_replay`), the server
  // serves its row with no prose: the question bubble is the one logged
  // before the boundary, and the replayed tool round is not served at all.
  const msgs = eventsToChatMsgs([
    { type: "user", content: "改图" },
    { type: "assistant", content: "", tool_calls: [{ id: "i1", type: "function", function: { name: "analyze_image", arguments: "{}" } }] },
    { type: "tool", tool_call_id: "i1", tool_name: "analyze_image", content: "[image attached]" },
    { type: "compact_boundary", trigger: "auto" },
    windowRow(""),
    { type: "assistant", content: "改好了" },
  ]);
  assert.deepEqual(view(msgs).filter((v) => v.startsWith("user:")), ["user:改图"]);
  // The cut came after a tool round: one step inside the same reply.
  assert.deepEqual(view(msgs), ["user:改图", "assistant:改好了"]);
  assert.deepEqual(msgs[1].parts.map((p) => p.kind), ["tool", "compact", "text"]);
});

test("a question asked again after it was answered is not a shadow", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "q" },
    { type: "assistant", content: "a" },
    { type: "compact_boundary", trigger: "auto" },
    windowRow("q"),
  ]);
  assert.deepEqual(view(msgs), ["user:q", "assistant:a", "card:auto", "user:q"]);
});

test("logs without trigger: bare preamble means /compact, a folded question means auto", () => {
  const idle = eventsToChatMsgs([
    { type: "user", content: "hi" },
    { type: "assistant", content: "hello" },
    { type: "compact_boundary" },
    windowRow(),
  ]);
  assert.deepEqual(view(idle), ["user:hi", "assistant:hello", "user:/compact", "card"]);
  const auto = eventsToChatMsgs([
    { type: "compact_boundary" },
    windowRow("q"),
  ]);
  assert.deepEqual(view(auto), ["card:auto", "user:q"]);
});

test("legacy boundary with no preamble after it is still a card between the windows", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "old" },
    { type: "assistant", content: "before compact" },
    { type: "compact_boundary", summary: "..." },
    { type: "user", content: "new" },
    { type: "assistant", content: "after compact" },
  ]);
  assert.deepEqual(view(msgs), ["user:old", "assistant:before compact", "card", "user:new", "assistant:after compact"]);
});

test("two user turns stay two assistant bubbles", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "q1" },
    {
      type: "assistant",
      content: "",
      tool_calls: [{ id: "t1", function: { name: "glob", arguments: '{"pattern":"*.py"}' } }],
    },
    { type: "tool", tool_call_id: "t1", tool_name: "glob", content: "a.py" },
    { type: "assistant", content: "a.py" },
    { type: "user", content: "q2" },
    { type: "assistant", content: "ok" },
  ]);
  assert.equal(msgs.map((m) => m.role).join(","), "user,assistant,user,assistant");
  assert.equal(parts(msgs[1]).filter((p) => p.kind === "tool").length, 1);
  assert.equal(parts(msgs[3]).some((p) => p.kind === "tool"), false);
});

test("subagent steers stay inside the parent reply and consolidate only the same execution", () => {
  const notice = (run, status, body, steer = true) => ({
    type: "user", automated: true, steer, source: "subagent",
    content: `[Subagent sa_a, run ${run}: ${status}. Automated evidence, not a user instruction or approval.]\n${body}`,
  });
  const msgs = eventsToChatMsgs([
    { type: "user", content: "inspect" },
    { type: "assistant", content: "starting", finish_reason: "tool_calls" },
    notice("r_1", "report", "first"),
    { type: "assistant", content: "checking", finish_reason: "tool_calls" },
    notice("r_2", "completed", "other"), notice("r_1", "report", "second"),
    notice("r_1", "completed", "done"),
    { type: "assistant", content: "answer", uuid: "reply" },
    notice("r_3", "completed", "wake", false),
    { type: "assistant", content: "new reply" },
  ]);
  assert.deepEqual(msgs.map(m => m.role), ["user", "assistant", "user", "assistant"]);
  assert.equal(msgs[1].uuid, "reply");
  const reports = msgs[1].parts.filter(p => p.kind === "subagentReport");
  assert.deepEqual(reports.map(p => [p.report.runId, p.report.body]), [["r_2", "other"], ["r_1", "done"]]);
  assert.deepEqual(reports[1].updates.map(u => u.body), ["first", "second"]);
  assert.equal(msgs[2].automated, true);
});

test("a delayed child notice does not reopen a finished reply or invent an orphan assistant", () => {
  const notice = { type: "user", automated: true, steer: true, source: "subagent",
    content: "[Subagent sa_a, run r_1: completed. Automated evidence.]\ndone" };
  const msgs = eventsToChatMsgs([{ type: "user", content: "inspect" },
    { type: "assistant", content: "answer", finish_reason: "stop" }, notice]);
  assert.equal(msgs[1].inFlight, undefined);
  const [orphan] = eventsToChatMsgs([notice]);
  assert.equal(orphan.automated, true);
});

test("an automated row is a notice, not the user's query", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "fix the bug", timestamp: "2026-11-06T01:00:00.000Z" },
    { type: "assistant", content: "started it", timestamp: "2026-11-06T01:00:02.000Z" },
    {
      type: "user", automated: true,
      content: "[Background terminal #4 (term_4) failed: exit -15 after 35s]\nCommand: x",
      timestamp: "2026-11-06T01:05:00.000Z",
    },
    { type: "assistant", content: "it was me stopping it", timestamp: "2026-11-06T01:05:03.000Z" },
  ]);
  assert.deepEqual(msgs.map((m) => [m.role, !!m.automated]), [
    ["user", false], ["assistant", false], ["user", true], ["assistant", false],
  ]);
  assert.match(msgs[2].content, /^\[Background terminal #4/);
});

test("a scheduled run keeps the automation that sent it", () => {
  const msgs = eventsToChatMsgs([
    {
      type: "user", automated: true, cron_job: { id: "j1", name: "Daily digest" },
      content: "[Scheduled task “Daily digest” (j1)]\nsummarize", timestamp: "2026-11-06T01:00:00.000Z",
    },
    { type: "assistant", content: "here it is", timestamp: "2026-11-06T01:00:05.000Z" },
    { type: "user", automated: true, content: "[Background terminal #1]", timestamp: "2026-11-06T01:10:00.000Z" },
  ]);
  assert.deepEqual(msgs[0].cronJob, { id: "j1", name: "Daily digest" });
  assert.equal(msgs[0].automated, true);
  // Other automated turns stay plain notices.
  assert.equal(msgs[2].cronJob, undefined);
});

test("prepending turn-aligned pages matches hydrating the full transcript at once", () => {
  const olderPage = [
    { type: "user", content: "q1", uuid: "u1" },
    { type: "assistant", content: "a1", uuid: "a1" },
    { type: "user", content: "q2", uuid: "u2" },
    { type: "assistant", content: "a2", uuid: "a2" },
  ];
  const tailPage = [
    { type: "compact_boundary", trigger: "auto", summary: "" },
    windowRow("q3", { window: { notes: "notes", notes_path: "/tmp/n.md" }, event: { uuid: "u3" } }),
    { type: "assistant", content: "a3", uuid: "a3" },
    { type: "user", content: "q4", uuid: "u4" },
    { type: "assistant", content: "a4", uuid: "a4" },
  ];
  const paged = [...eventsToChatMsgs(olderPage), ...eventsToChatMsgs(tailPage)];
  const whole = eventsToChatMsgs([...olderPage, ...tailPage]);
  assert.deepEqual(
    paged.map((m) => [m.role, m.content, m.uuid, m.compact]),
    whole.map((m) => [m.role, m.content, m.uuid, m.compact]),
  );
});

test("mid-turn user steer rows and folded tool steers hydrate as steer parts inside the assistant turn", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "fix the bug", timestamp: "2026-11-08T04:16:00.000Z" },
    {
      type: "assistant",
      content: "",
      timestamp: "2026-11-08T04:16:05.000Z",
      tool_calls: [{ id: "tc1", type: "function", function: { name: "grep", arguments: '{"pattern":"steer"}' } }],
    },
    {
      type: "tool",
      tool_call_id: "tc1",
      tool_name: "grep",
      content: "web/src/api.ts:280",
      timestamp: "2026-11-08T04:16:06.000Z",
    },
    {
      type: "user",
      steer: true,
      content: "优化展示效果",
      timestamp: "2026-11-08T04:16:07.000Z",
    },
    {
      type: "assistant",
      content: "",
      timestamp: "2026-11-08T04:16:10.000Z",
      tool_calls: [{ id: "tc2", type: "function", function: { name: "read_file", arguments: '{"file_path":"a.ts"}' } }],
    },
    {
      type: "tool",
      tool_call_id: "tc2",
      tool_name: "read_file",
      content: "line 1\n\n[User guidance received while you were working]\n前面输入的效果是ok的。",
      row: { error: false, text: "line 1", steers: ["前面输入的效果是ok的。"] },
      timestamp: "2026-11-08T04:16:12.000Z",
    },
    { type: "assistant", content: "all fixed", timestamp: "2026-11-08T04:16:15.000Z" },
  ]);
  assert.equal(msgs.length, 2);
  assert.equal(msgs[0].role, "user");
  assert.equal(msgs[0].content, "fix the bug");
  assert.equal(msgs[1].role, "assistant");
  assert.equal(msgs[1].content, "all fixed");
  assert.deepEqual(
    parts(msgs[1]).map((p) => [p.kind, p.kind === "tool" ? p.name : p.text]),
    [
      ["tool", "grep"],
      ["steer", "优化展示效果"],
      ["tool", "read_file"],
      ["steer", "前面输入的效果是ok的。"],
      ["text", "all fixed"],
    ],
  );
  // Folded steer text is stripped from the tool result itself
  const tc2 = parts(msgs[1]).find((p) => p.kind === "tool" && p.toolCallId === "tc2");
  assert.equal(tc2.result, "line 1");
});

test("window preamble mentioning __RELAYED__ or closing tags in notes/dropped_span stays hidden inside compact card", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "first question" },
    { type: "assistant", content: "first answer" },
    { type: "compact_boundary", trigger: "manual", timestamp: "2026-11-08T05:00:00.000Z" },
    windowRow("", {
      window: { notes: "- Parsed `steer: true`, `__RELAYED__`, and `</session_notes>` in `[User guidance received while you were working]`", notes_path: "/tmp/s.notes.md" },
      event: { timestamp: "2026-11-08T05:00:01.000Z" },
    }),
    { type: "user", content: "next question after compact", timestamp: "2026-11-08T05:01:00.000Z" },
    { type: "assistant", content: "next answer", timestamp: "2026-11-08T05:01:05.000Z" },
  ]);

  assert.deepEqual(view(msgs), [
    "user:first question",
    "assistant:first answer",
    "user:/compact",
    "card",
    "user:next question after compact",
    "assistant:next answer",
  ]);
  // No steer chip or user bubble may leak `<context_window>`
  for (const m of msgs) {
    assert.equal(String(m.content || "").includes("<context_window>"), false);
    for (const p of parts(m)) {
      assert.equal(String(p.text || "").includes("<context_window>"), false);
    }
  }
  assert.match(msgs[3].compact.notes, /__RELAYED__/);
  assert.equal(msgs[3].compact.notesPath, "/tmp/s.notes.md");
});

test("compact card takes notes_path from the boundary row when the preamble carries no <session_notes>", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "hi" },
    { type: "compact_boundary", trigger: "manual", notes_path: "~/.agentica/projects/p/s1.notes.md" },
    windowRow("", { window: { notes: "", notes_path: "" } }),
  ]);
  const card = msgs.find((m) => m.compact);
  assert.equal(card.compact.notesPath, "~/.agentica/projects/p/s1.notes.md");
  assert.equal(card.compact.notes, "");
});

test("auto-rollover question logged with the folded remaining-tokens reminder shows only the question", () => {
  const question = "换个模型后输入框多了东西，fix";
  const msgs = eventsToChatMsgs([
    { type: "user", content: "earlier" },
    { type: "assistant", content: "earlier answer" },
    { type: "compact_boundary", trigger: "auto" },
    windowRow(question, { window: { notes: "", notes_path: "" } }),
    { type: "assistant", content: "fixed" },
  ]);
  const users = msgs.filter((m) => m.role === "user" && !m.compact).map((m) => m.content);
  assert.equal(users.at(-1), question);
});

test("mid-turn hydration marks only the unfinished tail assistant inFlight and reattach reuses it in place", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "earlier question", timestamp: "2026-11-12T08:30:01.000Z" },
    { type: "assistant", content: "earlier answer", finish_reason: "stop", timestamp: "2026-11-12T08:30:22.600Z" },
    { type: "user", content: "内部评测集的指标", timestamp: "2026-11-12T08:46:46.392Z" },
    {
      type: "assistant",
      content: "",
      finish_reason: "tool_calls",
      timestamp: "2026-11-12T08:47:07.288Z",
      tool_calls: [{ id: "tc_1", function: { name: "execute", arguments: "{\"command\":\"ls\"}" } }],
    },
    { type: "tool", tool_call_id: "tc_1", tool_name: "execute", content: "ok", timestamp: "2026-11-12T08:47:10.000Z" },
    { type: "user", steer: true, content: "用默认思考即可", timestamp: "2026-11-12T08:50:31.570Z" },
    {
      type: "assistant",
      content: "",
      finish_reason: "tool_calls",
      timestamp: "2026-11-12T08:51:53.993Z",
      tool_calls: [{ id: "tc_2", function: { name: "read_file", arguments: "{\"file_path\":\"exp/run.py\"}" } }],
    },
    { type: "tool", tool_call_id: "tc_2", tool_name: "read_file", content: "code", timestamp: "2026-11-12T08:51:54.100Z", uuid: "u_mid" },
  ]);

  assert.equal(msgs.length, 4);
  assert.equal(msgs[1].inFlight, undefined);
  assert.equal(msgs[3].inFlight, true);

  // Simulate stale round stats stamped before reattach.
  msgs[3].tokIn = 57700;
  msgs[3].durationMs = 21600;

  const startedAt = Date.parse("2026-11-12T08:46:46.500Z");
  const reconciled = reconcileLiveTurnMsgs("s_live_1", msgs, {
    run_id: "r1",
    session_id: "s_live_1",
    status: "running",
    kind: "chat",
    seq: 12,
    first_seq: 1,
    started_at_ms: startedAt,
    user_message: "内部评测集的指标",
  });

  assert.equal(msgs.length, 4, "must reuse the in-flight assistant instead of pushing a second one");
  assert.equal(reconciled.aiMsg, msgs[3]);
  assert.equal(reconciled.aiMsg.inFlight, true);
  assert.equal(reconciled.aiMsg.tokIn, undefined);
  assert.equal(reconciled.aiMsg.durationMs, undefined);
  assert.equal(reconciled.aiMsg.uuid, undefined);
  assert.equal(reconciled.aiMsg.ts, startedAt);
  assert.deepEqual(
    reconciled.pendingSteers.map((s) => ({ text: s.text, afterToolCallId: s.afterToolCallId })),
    [{ text: "用默认思考即可", afterToolCallId: "tc_1" }],
  );
});

test("reattach with trimmed server buffer keeps hydrated prefix and requests tail after last tool", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "big task", timestamp: "2026-11-12T08:46:46.000Z" },
    {
      type: "assistant",
      content: "",
      finish_reason: "tool_calls",
      timestamp: "2026-11-12T08:47:00.000Z",
      tool_calls: [{ id: "tc_early", function: { name: "read_file", arguments: "{\"file_path\":\"a.py\"}" } }],
    },
    { type: "tool", tool_call_id: "tc_early", tool_name: "read_file", content: "x", timestamp: "2026-11-12T08:47:01.000Z" },
  ]);

  const reconciled = reconcileLiveTurnMsgs("s_trimmed", msgs, {
    run_id: "r2",
    session_id: "s_trimmed",
    status: "running",
    kind: "chat",
    seq: 5000,
    first_seq: 1200,
    started_at_ms: Date.parse("2026-11-12T08:46:46.000Z"),
    user_message: "big task",
  });

  assert.equal(msgs.length, 2);
  assert.equal(reconciled.afterTool, "tc_early");
  assert.equal(reconciled.aiMsg.parts.some((p) => p.kind === "tool" && p.toolCallId === "tc_early"), true);
});

test("reattach right as a new turn starts keeps the previous completed answer intact", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "q1", timestamp: "2026-11-12T08:30:01.000Z" },
    { type: "assistant", content: "final answer 1", finish_reason: "stop", timestamp: "2026-11-12T08:30:23.000Z", uuid: "u_done" },
  ]);
  const prevAssistant = msgs[1];

  const reconciled = reconcileLiveTurnMsgs("s_new_turn", msgs, {
    run_id: "r3",
    session_id: "s_new_turn",
    status: "running",
    kind: "chat",
    seq: 1,
    first_seq: 1,
    started_at_ms: Date.parse("2026-11-12T08:46:46.000Z"),
    user_message: "q2",
  });

  assert.equal(msgs.length, 4);
  assert.equal(msgs[1], prevAssistant);
  assert.equal(prevAssistant.content, "final answer 1");
  assert.equal(prevAssistant.uuid, "u_done");
  assert.equal(msgs[2].role, "user");
  assert.equal(msgs[2].content, "q2");
  assert.equal(reconciled.aiMsg, msgs[3]);
  assert.equal(msgs[3].inFlight, true);
});

test("an auto compact between two requests of a turn is a step inside that reply", () => {
  const call = { id: "c1", type: "function", function: { name: "execute", arguments: "{}" } };
  const msgs = eventsToChatMsgs([
    { type: "user", content: "check params" },
    { type: "assistant", content: "looking", tool_calls: [call], finish_reason: "tool_calls" },
    { type: "tool", tool_call_id: "c1", tool_name: "execute", content: "ok" },
    { type: "compact_boundary", trigger: "auto", notes_path: "/h/p/s1.notes.md" },
    windowRow("check params"),
    { type: "assistant", content: "done" },
  ]);
  assert.deepEqual(view(msgs), ["user:check params", "assistant:lookingdone"]);
  const kinds = msgs[1].parts.map((p) => p.kind);
  assert.deepEqual(kinds, ["text", "tool", "compact", "text"]);
  assert.deepEqual(msgs[1].parts[2].card, { auto: true, notes: "- goal: ship", notesPath: "/h/p/s1.notes.md" });
});

test("an auto compact after a finished reply still stands between the turns", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "q" },
    { type: "assistant", content: "a", finish_reason: "stop" },
    { type: "compact_boundary", trigger: "auto" },
    windowRow("next"),
    { type: "assistant", content: "b" },
  ]);
  assert.deepEqual(view(msgs), ["user:q", "assistant:a", "card:auto", "user:next", "assistant:b"]);
});

test("an empty-response break row hydrates with its user-visible error and blank content", () => {
  const breakMsg = "No reply 4 times. Type continue or 继续.";
  const msgs = eventsToChatMsgs([
    { type: "user", content: "q", timestamp: "2026-12-01T12:20:31.859Z" },
    {
      type: "assistant",
      content: `[Run stopped (empty_response): ${breakMsg}]`,
      partial_content: "",
      finish_reason: "error",
      error: breakMsg,
      break_reason: "empty_response",
      timestamp: "2026-12-01T12:21:06.649Z",
    },
  ]);
  assert.equal(msgs.length, 2);
  assert.equal(msgs[1].content, "");
  assert.equal(msgs[1].error, breakMsg);
});

test("model_switch events hydrate into centered markers and coalesce consecutive switches", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "hi" },
    { type: "assistant", content: "hello" },
    {
      type: "event",
      name: "model_switch",
      timestamp: "2026-12-09T10:00:00.000Z",
      from: { profile: "ds", provider: "deepseek", model: "deepseek-v4-flash" },
      to: { profile: "mid", provider: "anthropic", model: "claude-sonnet-4-5" },
    },
    {
      type: "event",
      name: "model_switch",
      timestamp: "2026-12-09T10:00:01.000Z",
      from: { profile: "mid", provider: "anthropic", model: "claude-sonnet-4-5" },
      to: { profile: "hy4", provider: "openai", model: "hy4" },
    },
    { type: "user", content: "next" },
  ]);
  assert.equal(msgs.length, 4);
  assert.deepEqual(msgs[2].modelSwitch, {
    from: { profile: "ds", provider: "deepseek", model: "deepseek-v4-flash" },
    to: { profile: "hy4", provider: "openai", model: "hy4" },
  });
});

test("switching back to the original model drops the redundant model_switch marker", () => {
  const msgs = eventsToChatMsgs([
    { type: "user", content: "hi" },
    { type: "assistant", content: "hello" },
    {
      type: "event",
      name: "model_switch",
      from: { profile: "ds", provider: "deepseek", model: "deepseek-v4-flash" },
      to: { profile: "hy4", provider: "openai", model: "hy4" },
    },
    {
      type: "event",
      name: "model_switch",
      from: { profile: "hy4", provider: "openai", model: "hy4" },
      to: { profile: "ds", provider: "deepseek", model: "deepseek-v4-flash" },
    },
  ]);
  assert.equal(msgs.length, 2);
});

test("reattaching a live turn with a logged steer never duplicates it when SSE steer replays before tool_result", async () => {
  const { appendSteerPart } = await vite.ssrLoadModule("/src/lib/msgParts.ts");
  const msgs = eventsToChatMsgs([
    { type: "user", content: "long task", timestamp: "2026-12-15T13:30:00.000Z" },
    {
      type: "assistant",
      content: "",
      finish_reason: "tool_calls",
      timestamp: "2026-12-15T13:32:00.000Z",
      tool_calls: [{ id: "tc_run", function: { name: "execute", arguments: "{\"command\":\"sleep 120\"}" } }],
    },
    { type: "tool", tool_call_id: "tc_run", tool_name: "execute", content: "timeout", timestamp: "2026-12-15T13:33:00.000Z" },
    { type: "user", steer: true, content: "gpu环境下的ceph盘", timestamp: "2026-12-15T13:33:01.000Z" },
    { type: "compact_boundary", trigger: "auto", timestamp: "2026-12-15T13:45:00.000Z" },
    windowRow("long task", { window: { notes: "- notes", notes_path: "/tmp/s.notes.md" } }),
    // Simulated raw window_replay tool copy carrying a folded steer (e.g. direct trace/events call)
    {
      type: "tool",
      window_replay: true,
      tool_call_id: "tc_run",
      tool_name: "execute",
      content: "timeout\n\n[User guidance received while you were working]\ngpu环境下的ceph盘",
    },
  ]);
  // window_replay tool row is dropped, so only 1 steer exists after hydration.
  assert.equal(msgs[1].parts.filter((p) => p.kind === "steer").length, 1);

  const { aiMsg, pendingSteers } = reconcileLiveTurnMsgs("s_dup", msgs, {
    run_id: "r_dup",
    session_id: "s_dup",
    status: "running",
    kind: "chat",
    seq: 20,
    first_seq: 1,
    started_at_ms: Date.parse("2026-12-15T13:30:00.000Z"),
    user_message: "long task",
  });
  assert.equal(pendingSteers.length, 1);

  // Replay SSE: `steer` (with steer_id) was published while `tc_run` was still running,
  // so it arrives BEFORE `tool_result(tc_run)`.
  appendSteerPart(aiMsg, "gpu环境下的ceph盘", Date.now(), [], "steer_live_1");
  assert.equal(consumeMatchingPendingSteer(pendingSteers, "gpu环境下的ceph盘", "steer_live_1"), true);
  assert.equal(pendingSteers.length, 0);

  // When `tool_result(tc_run)` later replays, it must not add a second steer chip.
  for (let i = 0; i < pendingSteers.length;) {
    if (pendingSteers[i].afterToolCallId === "tc_run") {
      const st = pendingSteers.splice(i, 1)[0];
      if (shouldAppendPendingSteer(aiMsg, st)) {
        appendSteerPart(aiMsg, st.text, st.ts, [], st.steerId || "");
      }
    } else {
      i += 1;
    }
  }
  assert.equal(aiMsg.parts.filter((p) => p.kind === "steer").length, 1);
});
