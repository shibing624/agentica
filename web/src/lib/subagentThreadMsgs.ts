import type { SubagentThread, SubagentThreadTurn, SubagentTraceItem } from "../api";
import type { ChatMsg, MsgPart } from "../store";

function traceItemToMsgPart(item: Exclude<SubagentTraceItem, { kind: "input" }>): MsgPart {
  if (item.kind === "thinking") {
    return { kind: "think", text: item.text };
  }
  if (item.kind === "assistant") {
    return { kind: "text", text: item.text };
  }
  const running = item.status === "running";
  return {
    kind: "tool",
    name: item.name,
    argsStr: item.args,
    result: running ? undefined : (item.result ?? ""),
    diff: item.diff ?? undefined,
    ms: item.elapsed_ms ?? undefined,
    toolCallId: item.call_id,
    isError: item.status === "error",
    exitCode: item.exit_code,
  };
}

function assistantContent(parts: MsgPart[], response: string): string {
  for (let i = parts.length - 1; i >= 0; i -= 1) {
    const part = parts[i];
    if (part.kind === "text" && part.text.trim()) return part.text;
  }
  return response;
}

/** Flatten a subagent thread into the same ChatMsg list the main share dock reads. */
export function subagentThreadToChatMsgs(thread: SubagentThread): ChatMsg[] {
  const msgs: ChatMsg[] = [];
  for (const turn of thread.turns) {
    appendTurn(msgs, turn);
  }
  return msgs;
}

function appendTurn(msgs: ChatMsg[], turn: SubagentThreadTurn) {
  const prompt = (turn.task_input || turn.task || "").trim();
  if (prompt) {
    msgs.push({
      role: "user",
      content: prompt,
      ts: turn.started_ms ?? undefined,
      uuid: turn.user_uuid || `user:${turn.run_id}`,
    });
  }
  let parts: MsgPart[] = [];
  const flush = () => {
    if (!parts.length && !(turn.response || "").trim() && !turn.error) return;
    const content = assistantContent(parts, turn.response || "");
    msgs.push({
      role: "assistant",
      content,
      ts: turn.ended_ms ?? turn.started_ms ?? undefined,
      uuid: `asst:${turn.run_id}:${msgs.length}`,
      parts: parts.length ? parts : (content ? [{ kind: "text", text: content }] : []),
      durationMs: turn.started_ms && turn.ended_ms ? turn.ended_ms - turn.started_ms : undefined,
      error: turn.status === "error" ? turn.error : undefined,
      feedback: turn.feedback?.rating
        ? { rating: turn.feedback.rating, comment: turn.feedback.comment, tags: turn.feedback.tags }
        : undefined,
    });
    parts = [];
  };
  for (const item of turn.items) {
    if (item.kind === "input") {
      flush();
      if (item.text.trim()) {
        msgs.push({
          role: "user",
          content: item.text,
          ts: turn.started_ms ?? undefined,
          uuid: `input:${turn.run_id}:${msgs.length}`,
        });
      }
    } else {
      parts.push(traceItemToMsgPart(item));
    }
  }
  const resp = (turn.response || "").trim();
  if (resp && assistantContent(parts, "") !== resp) {
    parts.push({ kind: "text", text: resp });
  }
  flush();
  if (turn.reply_uuid) {
    for (let i = msgs.length - 1; i >= 0; i -= 1) {
      if (msgs[i].role === "assistant") {
        msgs[i] = { ...msgs[i], uuid: turn.reply_uuid };
        break;
      }
      if (msgs[i].role === "user") break;
    }
  }
}
