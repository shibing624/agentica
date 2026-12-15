/**
 * What a run of thinking + tool rows did, in words (deepseek-harness style):
 * each tool maps to a category, the folded group header names the top three
 * categories ("Ran commands and read files, searched code"), a running group
 * names what is happening now. Pure, so the chat rows and tests share it.
 */
import type { SubagentRun } from "../api";
import type { MsgPart } from "../store";

export type Category =
  | "thinking" | "read" | "search" | "edit" | "write" | "commands" | "webSearch" | "webFetch"
  | "subagents" | "plan" | "questions" | "tools";

const BY_NAME: Record<string, Category> = {
  read_file: "read", read_image: "read", ls: "read", list_dir: "read",
  glob: "search", grep: "search", search_session: "search", search_files: "search",
  apply_patch: "edit", edit_file: "edit", multi_edit: "edit",
  write_file: "write",
  execute: "commands", shell: "commands", bash: "commands", run_python: "commands", python: "commands",
  web_search: "webSearch", fetch_url: "webFetch", web_fetch: "webFetch",
  task: "subagents", send_input: "subagents", get_task_result: "subagents", stop_task: "subagents",
  write_todos: "plan", goal: "plan",
  ask_user_question: "questions",
};

// Keep in sync with MAX_CONCURRENT_SUBAGENTS in agentica/agent/config.py; the
// gateway's SubagentFeed keeps the same number of finished runs for reconnect.
const MAX_FINISHED_SUBAGENT_RUNS = 16;

export function toolCategory(name: string): Category {
  return BY_NAME[name] || "tools";
}

export type ActivityStrings = {
  /** Running label per category, e.g. "Running commands". */
  actRunning: Record<Category, string>;
  /** Done label per category, e.g. "Ran commands". */
  actDone: Record<Category, string>;
  /** Join two / three labels: "a and b" / "a, b, c" / overflow suffix. */
  actJoin2: (a: string, b: string) => string;
  actJoinMore: (labels: string[], more: boolean) => string;
};

/** Categories this group used, most used first, ties in first-seen order. */
export function groupCategories(items: MsgPart[]): Category[] {
  const count = new Map<Category, number>();
  for (const p of items) {
    if (p.kind !== "tool") continue;
    const c = toolCategory(p.name);
    count.set(c, (count.get(c) || 0) + 1);
  }
  if (!count.size && items.some((p) => p.kind === "think")) return ["thinking"];
  return [...count.entries()].sort((a, b) => b[1] - a[1]).map(([c]) => c);
}

/** Folded header for a finished group: top three done labels, no numbers. */
export function doneTitle(items: MsgPart[], S: ActivityStrings): string {
  const cats = groupCategories(items);
  const labels = cats.slice(0, 3).map((c) => S.actDone[c]);
  if (labels.length <= 1) return labels[0] || S.actDone.thinking;
  if (labels.length === 2 && cats.length === 2) return S.actJoin2(labels[0], labels[1]);
  return S.actJoinMore(labels, cats.length > 3);
}

/** The newest unfinished tool, else null (only thinking is running). */
export function runningTool(items: MsgPart[]): Extract<MsgPart, { kind: "tool" }> | null {
  for (let i = items.length - 1; i >= 0; i--) {
    const p = items[i];
    if (p.kind === "tool" && p.result == null) return p;
  }
  return null;
}

/** First line of the latest paragraph that is already closed by a blank line. */
export function latestCompletedParagraphFirstLine(text: string): string {
  let summary = "";
  let paragraphStart = 0;
  const separator = /\r?\n(?:[\t ]*\r?\n)+/g;
  while (true) {
    const next = separator.exec(text);
    const paragraphEnd = next === null ? text.length : next.index + next[0].indexOf("\n");
    const newline = text.indexOf("\n", paragraphStart);
    if (newline !== -1 && newline <= paragraphEnd) {
      const candidate = text.slice(paragraphStart, newline).trim();
      if (candidate) summary = candidate.replaceAll("**", "");
    }
    if (next === null) return summary;
    paragraphStart = next.index + next[0].length;
  }
}

function lastLine(text: string): string {
  const lines = text.split("\n");
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].replace(/\*\*|__|`/g, "").replace(/^#+\s*/, "").trim();
    if (line) return line;
  }
  return "";
}

/**
 * Detail after "Analyzing request" while the turn waits on the model: the
 * newest step that has something to say. Thinking that is still streaming
 * shows its latest closed paragraph (dsh), so a half-written line never
 * flickers. Models that stream no reasoning between tool calls (Claude with
 * thinking omitted, Responses without a summary) or write `content` there
 * instead still show what just happened: that text, or the command that
 * just finished.
 */
export function analyzingDetail(
  items: MsgPart[],
  summarizeTool: (tool: Extract<MsgPart, { kind: "tool" }>) => string,
): string {
  for (let i = items.length - 1; i >= 0; i--) {
    const p = items[i];
    let detail = "";
    if (p.kind === "think") {
      detail = latestCompletedParagraphFirstLine(p.text);
      if (!detail && i < items.length - 1) detail = lastLine(p.text);
    } else if (p.kind === "text") {
      detail = lastLine(p.text);
    } else if (p.kind === "tool") {
      detail = summarizeTool(p);
    }
    if (detail) return detail;
  }
  return "";
}

/** First non-empty line, markdown emphasis stripped, for one-line previews. */
export function firstLine(text: string): string {
  for (const raw of text.split("\n")) {
    const line = raw.replace(/\*\*|__|`/g, "").replace(/^#+\s*/, "").trim();
    if (line) return line;
  }
  return "";
}

/** Tools whose collapsed chat row already says enough without inline output. */
const QUIET_RESULT_TOOLS = new Set([
  "read_file", "glob", "grep", "write_file", "apply_patch", "edit_file", "multi_edit",
  "write_todos", "task", "ask_user_question",
]);

const SHELL_TOOLS = new Set(["execute", "bash", "shell"]);

/** Old transcripts only have the text trailer; live results carry the actual status separately. */
export function parseShellOutput(raw: string, isError = false, recordedExitCode?: number | null): { output: string; exitCode: number | null } {
  const text = isError && raw.startsWith("Error: ") ? raw.slice("Error: ".length) : raw;
  if (recordedExitCode !== undefined) {
    const trailer = `\n\n[Exit code: ${recordedExitCode}]`;
    const output = recordedExitCode && text.endsWith(trailer) ? text.slice(0, -trailer.length) : text;
    return { output, exitCode: recordedExitCode };
  }
  const m = /\n*\[Exit code:\s*(-?\d+)\]\s*$/i.exec(text);
  if (m) {
    return { output: text.slice(0, m.index).replace(/\n$/, ""), exitCode: Number(m[1]) };
  }
  return { output: text.replace(/\n$/, ""), exitCode: isError ? null : 0 };
}

export function toolResultTone(isError: boolean, exitCode: number | null): "error" | "warning" | "neutral" {
  return isError ? "error" : exitCode !== null && exitCode !== 0 ? "warning" : "neutral";
}

/**
 * Compact one-line result preview for a settled tool row (`command → output`),
 * capped at 512 chars so CSS ellipsis does the visual clipping while copy/paste
 * still captures the text after the ellipsis.
 */
export function toolResultPreview(name: string, resultText: string, hasDiff = false, exitCode?: number | null): string {
  if (!resultText || hasDiff || QUIET_RESULT_TOOLS.has(name)) return "";
  const body = SHELL_TOOLS.has(name) ? parseShellOutput(resultText, false, exitCode).output : resultText;
  const flat = body.replace(/\s+/g, " ").trim();
  if (!flat || (SHELL_TOOLS.has(name) && flat === "(no output)")) return "";
  return flat.length > 512 ? flat.slice(0, 512) + "…" : flat;
}

/** `+added -removed` of a unified diff (file headers excluded). */
export function diffStats(diff: string): { added: number; removed: number } | null {
  if (!diff) return null;
  let added = 0;
  let removed = 0;
  for (const line of diff.split("\n")) {
    if (line.startsWith("+++") || line.startsWith("---")) continue;
    if (line.startsWith("+")) added += 1;
    else if (line.startsWith("-")) removed += 1;
  }
  return added || removed ? { added, removed } : null;
}

/** A replayed SSE event or in-flight poll must not rewind a newer child snapshot. */
export function updateSubagentRuns(current: SubagentRun[] = [], incoming: SubagentRun[], snapshot = false): SubagentRun[] {
  const runs = new Map(current.map(r => [r.run_id, r]));
  if (snapshot) {
    // A poll contains all active runs but only the most recent completions.
    // A large batch can settle between polls and fall out of that window.
    const through = incoming.reduce((t, r) => Math.max(t, r.updated_us), 0);
    const ids = new Set(incoming.map(r => r.run_id));
    for (const row of current) {
      if (!ids.has(row.run_id) && (!incoming.length || row.updated_us <= through)) runs.delete(row.run_id);
    }
  }
  for (const row of incoming) {
    const prev = runs.get(row.run_id);
    if (prev && (prev.updated_us > row.updated_us || (!snapshot && prev.updated_us === row.updated_us))) continue;
    if (snapshot || row.activity || (!row.step && !prev?.activity)) {
      runs.set(row.run_id, row);
      continue;
    }
    const { step, ...next } = row;
    const activity = [...(prev?.activity ?? [])];
    if (step) {
      const index = activity.findIndex(s => s.seq === step.seq);
      if (index === -1) activity.push(step);
      else activity[index] = step;
    }
    runs.set(row.run_id, { ...next, activity: activity.slice(-64) });
  }
  const newest = [...runs.values()].sort((a, b) => b.updated_us - a.updated_us);
  // Match the gateway's reconnect window: one full batch plus every active run.
  return [...newest.filter(r => r.response == null), ...newest.filter(r => r.response != null).slice(0, MAX_FINISHED_SUBAGENT_RUNS)];
}

export type TaskResult = {
  success: boolean;
  status: string;
  subagentName: string;
  subagentType: string;
  model?: string;
  modelTier?: string;
  profile?: string;
  timeout?: number;
  maxTurns?: number;
  unavailableTools?: string[];
  executionMs?: number;
  toolCount: number;
  totalTokens?: number;
  steps: Array<{ name: string; info: string }>;
  stepsTruncated?: number;
  result: string;
  error: string;
  background?: boolean;
  delivery?: string;
  latestReport?: string;
  task?: string;
  agentId?: string;
  runId?: string;
  childSessionId?: string;
  transcriptPath?: string;
};

export function taskModelLabel(model?: string, tier?: string, profile?: string) {
  const source = profile ? `profile: ${profile}` : tier === "auxiliary" ? "aux" : tier;
  return [source, model].filter(Boolean).join(" · ");
}

/** Parallel spawns can have identical descriptions; only the receipt or spawning call identifies a run. */
export function taskRunFor(runs: SubagentRun[] | undefined, callId: string | undefined, receipt: TaskResult | null) {
  if (receipt?.runId) return runs?.find(r => r.run_id === receipt.runId && r.agent_id === receipt.agentId);
  return callId ? runs?.find(r => r.parent_call_id === callId) : undefined;
}

/** The `task` tool's JSON result; null when it is not one (e.g. truncated). */
export function parseTaskResult(text: string | undefined): TaskResult | null {
  if (!text) return null;
  let data: any;
  try { data = JSON.parse(text); } catch { return null; }
  if (!data || typeof data !== "object") return null;
  if (!("success" in data || (data.agent_id && data.run_id && (data.status || data.delivery)))) return null;
  const calls = data.tool_calls_summary ?? data.recent_tool_calls;
  const steps = Array.isArray(calls)
    ? calls.filter((s: any) => s && typeof s === "object")
      .map((s: any) => ({ name: String(s.name || ""), info: String(s.info || "") }))
    : [];
  const elapsedSeconds = typeof data.execution_time === "number"
    ? data.execution_time
    : typeof data.elapsed_seconds === "number"
      ? data.elapsed_seconds
      : undefined;
  return {
    success: data.success ?? (!!data.delivery || data.status === "completed"),
    status: String(data.status || data.delivery || (data.success ? "completed" : "error")),
    subagentName: String(data.subagent_name || data.subagent_type || ""),
    subagentType: String(data.subagent_type || ""),
    model: data.model ? String(data.model) : undefined,
    modelTier: data.model_tier ? String(data.model_tier) : undefined,
    profile: data.profile,
    timeout: data.timeout,
    maxTurns: data.max_turns,
    unavailableTools: data.unavailable_tools,
    executionMs: elapsedSeconds === undefined ? undefined : Math.round(elapsedSeconds * 1000),
    toolCount: Number(data.tool_count || steps.length) || 0,
    totalTokens: data.token_usage ? data.token_usage.input_tokens + data.token_usage.output_tokens : undefined,
    steps,
    result: String(data.result || ""),
    error: String(data.error || ""),
    background: data.background === true,
    delivery: data.delivery,
    latestReport: Array.isArray(data.reports) ? data.reports.join("\n") : data.latest_report,
    task: data.task ? String(data.task) : undefined,
    agentId: data.agent_id ? String(data.agent_id) : undefined,
    runId: data.run_id ? String(data.run_id) : undefined,
    childSessionId: data.child_session_id ? String(data.child_session_id) : undefined,
    transcriptPath: data.transcript_path ? String(data.transcript_path) : undefined,
  };
}

export type Todo = { content: string; status: "pending" | "in_progress" | "completed" };

export function parseTodos(args: Record<string, unknown>): Todo[] {
  const raw = args.todos;
  if (!Array.isArray(raw)) return [];
  return raw.map((t) => {
    if (t && typeof t === "object") {
      const o = t as Record<string, unknown>;
      const st = String(o.status || "pending");
      return {
        content: String(o.content || ""),
        status: st === "completed" ? "completed" : st === "in_progress" ? "in_progress" : "pending",
      } as Todo;
    }
    return { content: String(t), status: "pending" } as Todo;
  });
}

export function todoProgress(todos: Todo[]): { done: number; total: number; active: Todo | null } {
  return {
    done: todos.filter((t) => t.status === "completed").length,
    total: todos.length,
    active: todos.find((t) => t.status === "in_progress") || null,
  };
}

/**
 * The plan of the latest turn: the newest `write_todos` list written after the
 * last real user query (steer chips and automated reports do not start a new
 * question). A plan left unfinished by an interrupted turn stays with that
 * turn instead of riding along under every later question.
 */
export function latestTodos(
  msgs: Array<{ role?: string; steer?: boolean; automated?: boolean; parts?: MsgPart[] }>,
): Todo[] {
  for (let i = msgs.length - 1; i >= 0; i--) {
    const m = msgs[i];
    if (m.role === "user" && !m.steer && !m.automated) break;
    const parts = m.parts || [];
    for (let j = parts.length - 1; j >= 0; j--) {
      const p = parts[j];
      if (p.kind !== "tool" || p.name !== "write_todos") continue;
      if (p.result != null && String(p.result).startsWith("Error: ")) continue;
      try {
        const args = JSON.parse(p.argsStr || "{}");
        if (args && typeof args === "object" && !Array.isArray(args)) return parseTodos(args);
      } catch { /* not JSON yet: still streaming */ }
    }
  }
  return [];
}

/**
 * The plan above the composer: only while a turn is running, as dsh clears
 * its dock when the next turn starts. A finished turn's plan, often left with
 * its last step `in_progress` because the model answered instead of writing
 * the list once more, stays in the transcript's task card and leaves the dock.
 */
export function dockTodos(
  msgs: Array<{ role?: string; steer?: boolean; automated?: boolean; parts?: MsgPart[] }>,
  running: boolean,
): Todo[] {
  return running ? latestTodos(msgs) : [];
}
