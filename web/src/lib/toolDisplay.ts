/** CLI-aligned one-liner / brief for a tool call. Port of
 *  ``agentica.cli.display.tool_format.format_tool_display``. Trace pages keep
 *  raw JSON; the chat row is what users read. */

export function parseToolArgs(argsStr: string): Record<string, unknown> {
  if (!argsStr) return {};
  try {
    const parsed = JSON.parse(argsStr);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch { /* raw text */ }
  return {};
}

export type ToolDisplayLayout = {
  header: string;
  body: string;
  bodyKind: "args" | "call";
};

const BODY_ONLY_DISPLAYS = new Set(["write_todos", "ask_user_question"]);

export function layoutToolDisplay(name: string, display: string): ToolDisplayLayout {
  if (name === "execute") {
    return { header: "", body: display, bodyKind: "call" };
  }
  if (BODY_ONLY_DISPLAYS.has(name)) {
    return { header: "", body: display, bodyKind: "args" };
  }
  const [header = "", ...rest] = display.split("\n");
  return { header, body: rest.join("\n"), bodyKind: "args" };
}

export function formatToolDisplay(name: string, args: Record<string, unknown>, cwd = ""): string {
  if (name === "read_file") {
    const filePath = String(args.file_path ?? "");
    if (args.tail != null) return `${shortenPath(filePath, cwd)} (tail ${Number(args.tail)})`;
    const offset = Number(args.offset ?? 0) || 0;
    const limit = args.limit == null ? 500 : Number(args.limit) || 500;
    return `${shortenPath(filePath, cwd)} (${lineRange(offset, limit)})`;
  }
  if (name === "write_file" || name === "edit_file") {
    return shortenPath(String(args.file_path ?? ""), cwd);
  }
  if (name === "apply_patch") {
    const patch = String(args.patch ?? "");
    const paths = [...patch.matchAll(/^\*\*\*\s*(?:Add|Update|Delete)\s+File:\s*(.+?)\s*$/gim)]
      .map((m) => shortenPath(m[1].trim(), cwd))
      .filter(Boolean);
    return paths.join(", ");
  }
  if (name === "execute") {
    return shortenPathsInCommand(String(args.command ?? ""), cwd);
  }
  if (name === "write_todos") {
    const todos = args.todos;
    if (Array.isArray(todos) && todos.length) {
      return todos.map((todo) => {
        if (todo && typeof todo === "object") {
          const item = todo as Record<string, unknown>;
          const status = String(item.status ?? "pending");
          const icon = status === "completed" ? "✓" : status === "pending" ? "○" : "◐";
          return `${icon} ${String(item.content ?? "")}`;
        }
        return `○ ${String(todo)}`;
      }).join("\n    ");
    }
    return Array.isArray(todos) ? `${todos.length} items` : "";
  }
  if (name === "web_search") {
    const queries = args.queries;
    if (Array.isArray(queries)) {
      return queries.map((q) => collapseInline(String(q))).join(", ");
    }
    return collapseInline(String(queries ?? ""));
  }
  if (name === "fetch_url") {
    return collapseInline(String(args.url ?? ""));
  }
  if (name === "analyze_image") {
    const imgs = toolImageSources(name, args);
    if (imgs.length) {
      const shown = imgs.slice(0, 3).map((s) => (/^https?:\/\//i.test(s) ? collapseInline(s, 60) : shortenPath(s, cwd)));
      return imgs.length > 3 ? `${shown.join(", ")} +${imgs.length - 3}` : shown.join(", ");
    }
  }
  if (name === "glob") {
    const pattern = String(args.pattern ?? "*");
    const path = String(args.path ?? ".");
    return `${pattern} in ${shortenPath(path, cwd)}`;
  }
  if (name === "grep") {
    const pattern = collapseInline(String(args.pattern ?? ""));
    const path = String(args.path ?? ".");
    return `'${pattern}' in ${shortenPath(path, cwd)}`;
  }
  if (name === "task") {
    // No ``model=`` label here, unlike the CLI. It is resolved from the live
    // session (``Agent.describe_tool_model``) and the chat row has no agent to
    // ask: the arguments alone cannot say which model a subagent runs, so the
    // raw ``model`` argument is the only honest thing this formatter can show.
    return formatHandoff(args, "prompt", ["description", "subagent_type", "background", "timeout", "max_turns"]);
  }
  if (name === "ask_user_question") {
    return "";
  }

  const brief: string[] = [];
  for (const [key, value] of Object.entries(args)) {
    if (typeof value === "string") {
      brief.push(`${key}=${reprStr(collapseInline(value, 200))}`);
    } else if (typeof value === "number" || typeof value === "boolean") {
      brief.push(`${key}=${value}`);
    } else if (Array.isArray(value)) {
      brief.push(`${key}=[${value.length} items]`);
    } else if (value && typeof value === "object") {
      brief.push(`${key}={...}`);
    }
  }
  const shown = brief.slice(0, 3).join(", ");
  return brief.length > 3 ? shown + ", ..." : shown;
}

function formatHandoff(args: Record<string, unknown>, bodyKey: string, metaKeys: string[]): string {
  const body = String(args[bodyKey] ?? "");
  const meta: string[] = [];
  for (const key of metaKeys) {
    const value = args[key];
    if (value == null || value === "") continue;
    meta.push(typeof value === "string" ? `${key}=${reprStr(value)}` : `${key}=${value}`);
  }
  if (body) {
    const indented = body.split("\n").join("\n    ");
    return meta.length ? meta.join(", ") + "\n    " + indented : indented;
  }
  return meta.join(", ");
}

function reprStr(value: string): string {
  return `'${value.replace(/\\/g, "\\\\").replace(/'/g, "\\'")}'`;
}

function collapseInline(value: string, cap = 512): string {
  const flat = value.replace(/\s+/g, " ").trim();
  return flat.length > cap ? flat.slice(0, cap) + "…" : flat;
}

function lineRange(offset: number, limit: number): string {
  if (offset < 0) {
    const keep = Math.abs(offset);
    const take = limit || keep;
    return take >= keep ? `last ${keep}` : `oldest ${take} of last ${keep}`;
  }
  const start = offset ? offset + 1 : 1;
  const end = start + (limit || 500) - 1;
  return `L${start}-${end}`;
}

function shortenPath(filePath: string, cwd: string): string {
  if (!filePath || filePath === ".") return ".";
  const cwdN = cwd.replace(/\\/g, "/").replace(/\/$/, "");
  const p = filePath.replace(/\\/g, "/");
  if (cwdN && (p === cwdN || p.startsWith(cwdN + "/"))) {
    return p === cwdN ? "." : p.slice(cwdN.length + 1);
  }
  return p;
}

function shortenPathsInCommand(command: string, cwd: string): string {
  if (!cwd) return command;
  const cwdN = cwd.replace(/\\/g, "/").replace(/\/$/, "");
  if (cwdN && command.includes(cwdN)) {
    return command.split(cwdN + "/").join("").split(cwdN).join(".");
  }
  return command;
}

/** Image paths/URLs a tool call looks at (deduped, preserving order), or `[]`
 *  for any other call. Used for both expanded tool rows and the folded
 *  WorkGroup thumbnail strip. */
export function toolImageSources(name: string, args: Record<string, unknown>): string[] {
  if (name !== "analyze_image") return [];
  const raw = args.images;
  const items = typeof raw === "string" ? [raw] : (Array.isArray(raw) ? raw : []);
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of items) {
    if (typeof item !== "string") continue;
    const trimmed = item.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
  }
  return out;
}

/** Human-readable one-line summary for a subagent tool call (matches outer chat tools). */
export function formatSubagentToolSummary(
  name: string,
  args: Record<string, unknown>,
  fallbackInfo = "",
  cwd = "",
): string {
  if (name === "execute" || name === "bash" || name === "shell") {
    const desc = typeof args.description === "string" ? args.description.trim() : "";
    if (desc) return desc;
    const cmd = typeof args.command === "string" ? args.command.trim() : "";
    if (cmd) return shortenPathsInCommand(cmd, cwd).replace(/\s+/g, " ");
    return fallbackInfo;
  }
  const formatted = formatToolDisplay(name, args, cwd).replace(/\s+/g, " ").trim();
  return formatted || fallbackInfo;
}

/** Clean up a trace row's tool summary when it contains raw JSON (preferring `execute.description`). */
export function formatTraceToolSummary(toolName: string, rawSummary: string): string {
  const name = toolName || "";
  const stripped = name && rawSummary.startsWith(name + " ")
    ? rawSummary.slice(name.length + 1)
    : rawSummary;
  if (!stripped.startsWith("{")) return stripped;
  const args = parseToolArgs(stripped);
  if (!Object.keys(args).length) return stripped;
  if (name === "execute" || name === "bash" || name === "shell") {
    const desc = typeof args.description === "string" ? args.description.trim() : "";
    if (desc) return desc;
    const cmd = typeof args.command === "string" ? args.command.trim() : "";
    if (cmd) return cmd.replace(/\s+/g, " ");
  }
  return stripped;
}

/** Synthesize a unified diff for `edit_file` / `apply_patch` when the log has no precomputed diff. */
export function synthesizeToolDiff(name: string, args: Record<string, unknown>): string | null {
  if (name === "edit_file") {
    const path = typeof args.file_path === "string" ? args.file_path.trim() : "";
    const oldStr = typeof args.old_string === "string" ? args.old_string : null;
    const newStr = typeof args.new_string === "string" ? args.new_string : null;
    if (!path || (oldStr === null && newStr === null)) return null;
    const oldLines = oldStr ? oldStr.split("\n") : [];
    const newLines = newStr ? newStr.split("\n") : [];
    const body = [
      ...oldLines.map((l) => `-${l}`),
      ...newLines.map((l) => `+${l}`),
    ].join("\n");
    return `diff -- ${path}\n@@ -1,${oldLines.length} +1,${newLines.length} @@\n${body}`;
  }
  if (name === "apply_patch") {
    const patch = typeof args.patch === "string" ? args.patch : "";
    if (!patch.trim()) return null;
    const out: string[] = [];
    const lines = patch.split("\n");
    let curPath = "";
    let curHunk: string[] = [];
    const flushHunk = () => {
      if (!curPath || !curHunk.length) return;
      let oldCount = 0;
      let newCount = 0;
      for (const l of curHunk) {
        if (l.startsWith("-")) oldCount++;
        else if (l.startsWith("+")) newCount++;
        else { oldCount++; newCount++; }
      }
      out.push(`@@ -1,${oldCount} +1,${newCount} @@`, ...curHunk);
      curHunk = [];
    };
    for (const raw of lines) {
      const hdr = /^\*\*\* (Add|Update|Delete) File:\s*(.+?)\s*$/.exec(raw);
      if (hdr) {
        flushHunk();
        curPath = hdr[2].trim();
        out.push(`diff -- ${curPath}`);
        continue;
      }
      if (raw.startsWith("*** ")) continue;
      if (raw.startsWith("@@")) {
        flushHunk();
        continue;
      }
      if (curPath && (raw.startsWith("+") || raw.startsWith("-") || raw.startsWith(" "))) {
        curHunk.push(raw);
      }
    }
    flushHunk();
    return out.length ? out.join("\n") : null;
  }
  return null;
}
