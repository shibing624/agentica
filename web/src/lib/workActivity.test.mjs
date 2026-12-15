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
const A = await vite.ssrLoadModule("/src/lib/workActivity.ts");
// Same shape as i18n's chat strings (i18n.ts itself needs a browser store).
const ZH = {
  actDone: { thinking: "已完成思考", read: "已读取文件", search: "已搜索代码", commands: "执行了命令", webSearch: "已搜索网页", write: "已写入文件" },
  actJoin2: (a, b) => `${a}并${b.replace(/^已/, "")}`,
  actJoinMore: (labels, more) => labels.join("，") + (more ? "等" : ""),
};
const EN = {
  actDone: { read: "Read files", commands: "Ran commands" },
  actJoin2: (a, b) => `${a} and ${b.charAt(0).toLowerCase()}${b.slice(1)}`,
  actJoinMore: (l, more) => l.join(", ") + (more ? ", etc." : ""),
};
const getStrings = (lang) => ({ chat: lang === "zh" ? ZH : EN });
after(() => vite.close());

const tool = (name, extra = {}) => ({ kind: "tool", name, argsStr: "{}", result: "ok", ...extra });

test("tools map to categories; unknown tools are generic", () => {
  assert.equal(A.toolCategory("execute"), "commands");
  assert.equal(A.toolCategory("apply_patch"), "edit");
  assert.equal(A.toolCategory("task"), "subagents");
  assert.equal(A.toolCategory("mcp_foo"), "tools");
});

test("done title names the most used categories, top three, no numbers", () => {
  const S = getStrings("zh").chat;
  const items = [tool("read_file"), tool("execute"), tool("execute"), tool("grep")];
  assert.deepEqual(A.groupCategories(items), ["commands", "read", "search"]);
  assert.equal(A.doneTitle(items, S), "执行了命令，已读取文件，已搜索代码");
  assert.equal(A.doneTitle([tool("execute"), tool("read_file")], S), "执行了命令并读取文件");
  assert.equal(A.doneTitle([...items, tool("web_search"), tool("write_file")], S), "执行了命令，已读取文件，已搜索代码等");
  assert.equal(A.doneTitle([{ kind: "think", text: "x" }], S), "已完成思考");
  const E = getStrings("en").chat;
  assert.equal(A.doneTitle([tool("execute"), tool("read_file")], E), "Ran commands and read files");
});

test("running tool is the newest unfinished one", () => {
  const a = tool("read_file");
  const b = tool("execute", { result: undefined });
  assert.equal(A.runningTool([a, b]), b);
  assert.equal(A.runningTool([a]), null);
});

test("diff stats skip file headers", () => {
  assert.deepEqual(A.diffStats("--- a/x\n+++ b/x\n@@\n-old\n+new\n+more\n ctx"), { added: 2, removed: 1 });
  assert.equal(A.diffStats(""), null);
});

test("task result JSON parses; anything else is null", () => {
  const r = A.parseTaskResult(JSON.stringify({
    success: false, status: "max_turns", error: "stopped", subagent_name: "Code Agent", subagent_type: "code",
    tool_count: 2, tool_calls_summary: [{ name: "glob", info: "*.cs" }], execution_time: 1.25, result: "partial",
  }));
  assert.equal(r.status, "max_turns");
  assert.equal(r.subagentName, "Code Agent");
  assert.equal(r.executionMs, 1250);
  assert.deepEqual(r.steps, [{ name: "glob", info: "*.cs" }]);
  assert.equal(A.parseTaskResult("Error: boom"), null);
  assert.equal(A.parseTaskResult('{"a":1}'), null);
});

test("background receipts and replay keep distinct executions of the same agent", () => {
  const queued = { agent_id: "sa_a", run_id: "r_1", status: "queued", background: true, updated_us: 1 };
  const receipt = A.parseTaskResult(JSON.stringify(queued));
  assert.equal(receipt.agentId, "sa_a");
  assert.equal(receipt.runId, "r_1");
  assert.equal(receipt.status, "queued");
  assert.equal(receipt.background, true);
  const sent = A.parseTaskResult(JSON.stringify({ agent_id: "sa_a", run_id: "r_1", delivery: "steered" }));
  assert.equal(sent.delivery, "steered");
  const progress = A.parseTaskResult(JSON.stringify({
    agent_id: "sa_a", run_id: "r_1", status: "running", latest_report: "found",
    recent_tool_calls: [{ name: "read_file", info: "demo", args: "private" }],
  }));
  assert.equal(progress.latestReport, "found");
  assert.deepEqual(progress.steps, [{ name: "read_file", info: "demo" }]);
  const completed = { ...queued, status: "completed", response: "done", message: "found", updated_us: 3 };
  const resumed = { ...queued, run_id: "r_2", updated_us: 4 };
  const runs = A.updateSubagentRuns([completed], [queued, resumed]);
  assert.deepEqual(runs, [resumed, completed]);
  assert.deepEqual(A.updateSubagentRuns(runs, [completed]), runs);
  assert.equal(A.toolCategory("send_input"), "subagents");
});

test("live child steps survive replay, polling and parallel completions", () => {
  const r = { agent_id: "sa", run_id: "a", status: "running", tool_count: 0 };
  const a = { seq: 1, name: "grep", info: "needle", status: "running" };
  const b = { seq: 2, kind: "message", info: "Found" };
  const done = { ...a, status: "completed" };
  let runs = A.updateSubagentRuns([], [{ ...r, updated_us: 1, step: a }]);
  runs = A.updateSubagentRuns(runs, [{ ...r, updated_us: 2, step: b }]);
  runs = A.updateSubagentRuns(runs, [{ ...r, updated_us: 3, step: done }]);
  runs = A.updateSubagentRuns(runs, [{ ...r, updated_us: 1, step: a }]);
  assert.deepEqual(runs[0].activity, [done, b]);
  const full = { ...r, updated_us: 3, activity: [done, b] };
  const partial = A.updateSubagentRuns([], [{ ...r, updated_us: 3, step: done }]);
  assert.deepEqual(A.updateSubagentRuns(partial, [full], true)[0].activity, [done, b]);
  assert.deepEqual(A.updateSubagentRuns(runs, [{ ...r, updated_us: 4, response: "ok" }])[0].activity, [done, b]);
});

test("live tasks use the parent call id before a receipt and exact run id thereafter", () => {
  const one = { agent_id: "sa", run_id: "one", parent_call_id: "call1" };
  const two = { agent_id: "sa", run_id: "two", parent_call_id: "call2" };
  const runs = [two, one];
  assert.equal(A.taskRunFor(runs, "call1", null), one);
  assert.equal(A.taskRunFor(runs, "call2", { runId: "one", agentId: "sa" }), one);
  assert.equal(A.taskRunFor(runs, "call2", { runId: "missing", agentId: "sa" }), undefined);
  assert.equal(A.taskRunFor(runs, undefined, null), undefined);
});

test("latest todos come from the newest successful write_todos", () => {
  const todos = (list) => ({ kind: "tool", name: "write_todos", argsStr: JSON.stringify({ todos: list }), result: "ok" });
  const msgs = [
    { parts: [todos([{ content: "a", status: "pending" }])] },
    { parts: [todos([{ content: "a", status: "completed" }, { content: "b", status: "in_progress" }]),
              { ...todos([{ content: "bad" }]), result: "Error: x" }] },
  ];
  const got = A.latestTodos(msgs);
  assert.deepEqual(got.map((t) => t.status), ["completed", "in_progress"]);
  assert.deepEqual(A.todoProgress(got), { done: 1, total: 2, active: got[1] });
  assert.deepEqual(A.latestTodos([{ parts: [] }]), []);
});

test("an unfinished plan stays with its turn, not with later questions", () => {
  const todos = (list) => ({ kind: "tool", name: "write_todos", argsStr: JSON.stringify({ todos: list }), result: "ok" });
  const plan = [{ content: "a", status: "in_progress" }, { content: "b", status: "pending" }];
  const interrupted = [
    { role: "user", content: "q1" },
    { role: "assistant", parts: [todos(plan)] },
  ];
  assert.equal(A.latestTodos(interrupted).length, 2);
  assert.deepEqual(A.latestTodos([...interrupted, { role: "user", content: "q2" }, { role: "assistant", parts: [] }]), []);
  // a steer chip or an automated report is not a new question: the plan stays
  assert.equal(A.latestTodos([...interrupted, { role: "user", content: "hurry", steer: true }]).length, 2);
  assert.equal(A.latestTodos([...interrupted, { role: "user", content: "[Background]", automated: true }]).length, 2);
  // a new plan written in the new turn shows
  const next = [...interrupted, { role: "user", content: "q2" }, { role: "assistant", parts: [todos([{ content: "c", status: "pending" }])] }];
  assert.deepEqual(A.latestTodos(next).map((t) => t.content), ["c"]);
});

test("the dock shows the plan only while the turn runs; a finished turn leaves it", () => {
  const todos = (list) => ({ kind: "tool", name: "write_todos", argsStr: JSON.stringify({ todos: list }), result: "ok" });
  // The model finished the work but never wrote the last step as completed.
  const msgs = [
    { role: "user", content: "do it" },
    { role: "assistant", parts: [todos([{ content: "a", status: "completed" }, { content: "b", status: "in_progress" }])] },
  ];
  assert.deepEqual(A.dockTodos(msgs, true).map((t) => t.status), ["completed", "in_progress"]);
  assert.deepEqual(A.dockTodos(msgs, false), []);
});

test("toolResultPreview keeps execute output for inline arrow display and copy/paste", () => {
  const out = "d727b86 benchmarks: adapt runner\n1 file changed, 12 insertions(+)\n[Exit code: 0]";
  assert.equal(A.toolResultPreview("execute", out), "d727b86 benchmarks: adapt runner 1 file changed, 12 insertions(+)");
  assert.equal(A.toolResultPreview("execute", "(no output)\n[Exit code: 0]"), "");
  assert.equal(A.toolResultPreview("execute", "\n[Exit code: 0]"), "");
  assert.deepEqual(A.parseShellOutput("boom\n[Exit code: 2]"), { output: "boom", exitCode: 2 });
  const output = "Error: diagnostic\n[Exit code: 7]";
  assert.deepEqual(A.parseShellOutput(output, false, 0), { output, exitCode: 0 });
  assert.deepEqual(A.parseShellOutput(output + "\n\n[Exit code: 1]", false, 1), { output, exitCode: 1 });
  assert.deepEqual(A.parseShellOutput("Error: timed out", true, null), { output: "timed out", exitCode: null });
  assert.equal(A.toolResultTone(false, 1), "warning");
  assert.equal(A.toolResultTone(true, 127), "error");
  assert.equal(A.toolResultTone(false, 0), "neutral");
  assert.equal(A.toolResultPreview("read_file", "line 1\nline 2"), "");
  assert.equal(A.toolResultPreview("apply_patch", "patched", true), "");
});

test("a full snapshot retires a large finished batch without dropping newer SSE updates", () => {
  const jobs = Array.from({ length: 20 }, (_, i) => ({ run_id: `r_${i}`, updated_us: i + 1 }));
  const recent = jobs.slice(-16).map(r => ({ ...r, updated_us: r.updated_us + 20, response: "done" }));
  const fresh = { run_id: "next", updated_us: 45 };
  assert.equal(A.updateSubagentRuns([], jobs).length, 20);
  const rows = A.updateSubagentRuns([...jobs, fresh], recent, true);
  assert.deepEqual(rows.filter(r => r.response == null), [fresh]);
  assert.equal(rows.length, 17);
  assert.deepEqual(A.updateSubagentRuns(rows, [{ run_id: "old", updated_us: 1, response: "done" }]), rows);
  const wait = A.parseTaskResult(JSON.stringify({
    agent_id: "sa_a", run_id: "r_0", status: "running", reports: ["recall ok", "ranking drift"],
  }));
  assert.equal(wait.latestReport, "recall ok\nranking drift");
});

test("parseTaskResult extracts model and modelTier for trace and chat cards", () => {
  const parsed = A.parseTaskResult(JSON.stringify({
    success: true,
    subagent_type: "code",
    subagent_name: "Code Agent",
    model: "openai/claude-opus-5-5",
    model_tier: "main",
    result: "done",
    execution_time: 3.4,
    tool_count: 2,
  }));
  assert.equal(parsed?.model, "openai/claude-opus-5-5");
  assert.equal(parsed?.modelTier, "main");
});

test("parseTaskResult reads partial elapsed_seconds and child session links", () => {
  const parsed = A.parseTaskResult(JSON.stringify({
    success: false,
    status: "timeout",
    error: "Subagent timed out after 1800 seconds",
    subagent_type: "explore",
    result: "partial",
    tool_count: 61,
    elapsed_seconds: 1800.002,
    run_id: "63e9eaf0",
    child_session_id: "parent.subagent.63e9eaf0",
    transcript_path: "/tmp/child.jsonl",
  }));
  assert.equal(parsed?.executionMs, 1800002);
  assert.equal(parsed?.childSessionId, "parent.subagent.63e9eaf0");
  assert.equal(parsed?.transcriptPath, "/tmp/child.jsonl");
});

test("parseTaskResult drops tool input blobs from display steps", () => {
  const parsed = A.parseTaskResult(JSON.stringify({
    success: true,
    status: "completed",
    result: "done",
    tool_count: 1,
    tool_calls_summary: [{
      name: "execute",
      info: "cd repo && rg ...",
      input: "{\"command\":\"huge command\"}",
      output_path: "/tmp/tool-result.txt",
    }],
  }));
  assert.deepEqual(parsed?.steps, [{ name: "execute", info: "cd repo && rg ..." }]);
});

test("analyzing detail falls back to what just happened when no thinking streams", () => {
  const summarize = (t) => `cmd:${t.name}`;
  // Claude (thinking omitted) / Responses (no summary): only tools, no think text.
  assert.equal(A.analyzingDetail([tool("execute")], summarize), "cmd:execute");
  // The empty placeholder think after the tool does not hide it.
  assert.equal(A.analyzingDetail([tool("execute"), { kind: "think", text: "" }], summarize), "cmd:execute");
  // Intermediate content (GPT / Claude narrate between calls): its last line.
  assert.equal(
    A.analyzingDetail([tool("execute"), { kind: "text", text: "列目录失败。\n**再试 echo**" }], summarize),
    "再试 echo",
  );
});

test("analyzing detail on streaming thinking shows only closed paragraphs", () => {
  const summarize = () => "cmd";
  const streaming = { kind: "think", text: "检查目录\n\n半句还没写完" };
  assert.equal(A.analyzingDetail([tool("execute"), streaming], summarize), "检查目录");
  // A think with no closed line yet falls back to the step before it, not the half line.
  assert.equal(A.analyzingDetail([tool("execute"), { kind: "think", text: "半句" }], summarize), "cmd");
  // An earlier think whose only line never closed still shows that line.
  assert.equal(A.analyzingDetail([{ kind: "think", text: "只有一句" }, { kind: "think", text: "" }], summarize), "只有一句");
});

test("parseTaskResult keeps subagent input task when returned by get_task_result", () => {
  const parsed = A.parseTaskResult(JSON.stringify({
    agent_id: "sa_1",
    run_id: "r_1",
    status: "completed",
    task: "Audit cost.py refresh backoff",
    result: "All good",
  }));
  assert.equal(parsed?.task, "Audit cost.py refresh backoff");
});
