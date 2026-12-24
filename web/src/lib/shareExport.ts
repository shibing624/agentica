import type { ChatMsg, MsgPart } from "../store";
import { formatToolDisplay, parseToolArgs } from "./toolDisplay";
import { firstLine, toolCategory, type Category } from "./workActivity";

export const AGENTICA_REPO_URL = "https://github.com/shibing624/agentica";
export const AGENTICA_REPO_SHORT = "github.com/shibing624/agentica";
export const AGENTICA_REPO_QR_VIEWBOX = 33;
/** ISO/IEC 18004 QR code (ECC M, quiet zone 2) for https://github.com/shibing624/agentica */
export const AGENTICA_REPO_QR_PATH =
  "M2,2h7v1h-7zM15,2h2v1h-2zM19,2h2v1h-2zM24,2h7v1h-7zM2,3h1v1h-1zM8,3h1v1h-1zM10,3h1v1h-1zM15,3h1v1h-1zM18,3h3v1h-3zM22,3h1v1h-1zM24,3h1v1h-1zM30,3h1v1h-1zM2,4h1v1h-1zM4,4h3v1h-3zM8,4h1v1h-1zM10,4h1v1h-1zM12,4h1v1h-1zM14,4h1v1h-1zM16,4h2v1h-2zM20,4h1v1h-1zM24,4h1v1h-1zM26,4h3v1h-3zM30,4h1v1h-1zM2,5h1v1h-1zM4,5h3v1h-3zM8,5h1v1h-1zM10,5h3v1h-3zM15,5h1v1h-1zM17,5h3v1h-3zM21,5h2v1h-2zM24,5h1v1h-1zM26,5h3v1h-3zM30,5h1v1h-1zM2,6h1v1h-1zM4,6h3v1h-3zM8,6h1v1h-1zM12,6h2v1h-2zM18,6h5v1h-5zM24,6h1v1h-1zM26,6h3v1h-3zM30,6h1v1h-1zM2,7h1v1h-1zM8,7h1v1h-1zM20,7h1v1h-1zM24,7h1v1h-1zM30,7h1v1h-1zM2,8h7v1h-7zM10,8h1v1h-1zM12,8h1v1h-1zM14,8h1v1h-1zM16,8h1v1h-1zM18,8h1v1h-1zM20,8h1v1h-1zM22,8h1v1h-1zM24,8h7v1h-7zM10,9h1v1h-1zM12,9h1v1h-1zM16,9h1v1h-1zM18,9h1v1h-1zM2,10h1v1h-1zM8,10h1v1h-1zM10,10h1v1h-1zM12,10h3v1h-3zM17,10h3v1h-3zM21,10h1v1h-1zM23,10h2v1h-2zM27,10h3v1h-3zM2,11h1v1h-1zM4,11h2v1h-2zM9,11h2v1h-2zM13,11h2v1h-2zM16,11h2v1h-2zM19,11h3v1h-3zM23,11h1v1h-1zM25,11h2v1h-2zM28,11h2v1h-2zM2,12h1v1h-1zM4,12h1v1h-1zM6,12h5v1h-5zM12,12h1v1h-1zM17,12h1v1h-1zM19,12h1v1h-1zM22,12h1v1h-1zM26,12h1v1h-1zM2,13h4v1h-4zM7,13h1v1h-1zM9,13h1v1h-1zM11,13h2v1h-2zM17,13h2v1h-2zM20,13h2v1h-2zM23,13h1v1h-1zM27,13h1v1h-1zM2,14h2v1h-2zM6,14h8v1h-8zM15,14h2v1h-2zM18,14h1v1h-1zM21,14h1v1h-1zM24,14h2v1h-2zM30,14h1v1h-1zM4,15h1v1h-1zM6,15h1v1h-1zM13,15h3v1h-3zM17,15h2v1h-2zM20,15h3v1h-3zM24,15h3v1h-3zM29,15h2v1h-2zM3,16h9v1h-9zM13,16h1v1h-1zM15,16h5v1h-5zM22,16h2v1h-2zM26,16h3v1h-3zM5,17h1v1h-1zM9,17h1v1h-1zM11,17h2v1h-2zM15,17h2v1h-2zM21,17h1v1h-1zM25,17h2v1h-2zM28,17h1v1h-1zM30,17h1v1h-1zM6,18h3v1h-3zM13,18h2v1h-2zM16,18h2v1h-2zM19,18h3v1h-3zM23,18h1v1h-1zM25,18h1v1h-1zM27,18h2v1h-2zM2,19h1v1h-1zM4,19h1v1h-1zM7,19h1v1h-1zM13,19h2v1h-2zM17,19h2v1h-2zM21,19h1v1h-1zM24,19h3v1h-3zM28,19h3v1h-3zM2,20h4v1h-4zM8,20h5v1h-5zM14,20h4v1h-4zM21,20h1v1h-1zM26,20h2v1h-2zM30,20h1v1h-1zM2,21h1v1h-1zM4,21h3v1h-3zM11,21h1v1h-1zM13,21h1v1h-1zM16,21h3v1h-3zM20,21h1v1h-1zM22,21h1v1h-1zM24,21h1v1h-1zM2,22h1v1h-1zM4,22h1v1h-1zM6,22h1v1h-1zM8,22h3v1h-3zM12,22h2v1h-2zM17,22h1v1h-1zM19,22h8v1h-8zM28,22h3v1h-3zM10,23h6v1h-6zM17,23h1v1h-1zM22,23h1v1h-1zM26,23h2v1h-2zM2,24h7v1h-7zM11,24h1v1h-1zM14,24h9v1h-9zM24,24h1v1h-1zM26,24h3v1h-3zM2,25h1v1h-1zM8,25h1v1h-1zM11,25h1v1h-1zM13,25h1v1h-1zM15,25h1v1h-1zM20,25h3v1h-3zM26,25h1v1h-1zM30,25h1v1h-1zM2,26h1v1h-1zM4,26h3v1h-3zM8,26h1v1h-1zM13,26h3v1h-3zM17,26h2v1h-2zM20,26h8v1h-8zM30,26h1v1h-1zM2,27h1v1h-1zM4,27h3v1h-3zM8,27h1v1h-1zM13,27h1v1h-1zM15,27h1v1h-1zM17,27h2v1h-2zM21,27h3v1h-3zM27,27h2v1h-2zM30,27h1v1h-1zM2,28h1v1h-1zM4,28h3v1h-3zM8,28h1v1h-1zM11,28h1v1h-1zM13,28h2v1h-2zM17,28h2v1h-2zM21,28h9v1h-9zM2,29h1v1h-1zM8,29h1v1h-1zM11,29h4v1h-4zM16,29h2v1h-2zM20,29h1v1h-1zM24,29h2v1h-2zM27,29h2v1h-2zM30,29h1v1h-1zM2,30h7v1h-7zM10,30h1v1h-1zM12,30h1v1h-1zM14,30h1v1h-1zM19,30h3v1h-3zM24,30h3v1h-3zM28,30h1v1h-1z";

export const MAX_PNG_CANVAS_HEIGHT = 15000;

export type ShareFormat = "png" | "html" | "markdown";
export type ShareScope = "turn" | "answer_only" | "up_to_turn" | "session";
export type ShareTheme = "auto" | "light" | "dark";
export type ShareWidthPreset = "mobile" | "desktop";

export type ShareToolStep = {
  name: string;
  category: Category;
  summary: string;
  isError: boolean;
  exitCode?: number | null;
};

export type ShareTurn = {
  id: string;
  index: number;
  userMsgIdx?: number;
  assistantMsgIdx?: number;
  userText?: string;
  assistantText: string;
  thinking?: string;
  tools: ShareToolStep[];
  model?: string;
  durationMs?: number;
  ts?: number;
};

export type ShareDocument = {
  title: string;
  turns: ShareTurn[];
  model?: string;
  generatedAt: number;
};

export type ShareRenderOptions = {
  includeProcess: boolean;
  sanitize: boolean;
  showBrand: boolean;
  theme: ShareTheme;
  workspaceDir?: string;
  /** BCP-47 tag for the exported page's `<html lang>` (the UI language). */
  lang?: string;
};

export type ShareLabels = {
  user: string;
  assistant: string;
  processTitle: (toolCount: number, hasThinking: boolean) => string;
  thinkingLabel: string;
  brandTagline: string;
  scanRepo: string;
  copyCode: string;
  copiedCode: string;
};

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Stable identity of one message while the loaded window shifts underneath an
 *  open share dock (older pages prepended, re-hydration replacing the array).
 *  The row uuid when the server gave one, else a content signature — never the
 *  array index, which points at a different message after a prepend. */
export function shareTurnKey(m: ChatMsg | undefined): string {
  if (!m) return "";
  if (m.uuid) return `uuid:${m.uuid}`;
  return `sig:${m.role}|${m.ts ?? ""}|${(m.content || "").slice(0, 80)}`;
}

/** Mask local workspace/home paths and common high-confidence credentials. */
export function sanitizeShareText(text: string, workspaceDir?: string): string {
  if (!text) return "";
  let out = text;
  const ws = (workspaceDir || "").trim().replace(/[/\\]+$/, "");
  // A very short directory ("/a") would otherwise rewrite that substring
  // everywhere, so require a real path and match it only on path boundaries
  // (`<workspace>/src` yes, `proj-old` no).
  if (ws.length >= 4) {
    out = out.replace(new RegExp(String.raw`(?<![\w/\\-])${escapeRegExp(ws)}(?![\w-])`, "g"), "<workspace>");
  }
  out = out
    .replace(/\/Users\/[^/\s"'`<>)]+/g, "~")
    .replace(/\/home\/[^/\s"'`<>)]+/g, "~")
    .replace(/[A-Za-z]:\\Users\\[^\\\s"'`<>)]+/g, "~")
    .replace(/-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g, "***REDACTED_PRIVATE_KEY***")
    .replace(/\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g, "***REDACTED_JWT***")
    .replace(/\b(Bearer\s+)[A-Za-z0-9._~+/=-]{20,}\b/gi, "$1***REDACTED***")
    .replace(/\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}\b/g, "sk-***REDACTED***")
    .replace(/\b(gh[pousr]_|github_pat_)[A-Za-z0-9_]{16,}\b/g, "$1***REDACTED***")
    .replace(/\bAKIA[0-9A-Z]{16}\b/g, "AKIA***REDACTED***")
    .replace(
      /\b([A-Z][A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_KEY|AUTH_TOKEN|PRIVATE_KEY|PASSWORD)\s*[:=]\s*["']?)([^\s"'`,;]{12,})(["']?)/g,
      "$1***REDACTED***$3",
    );
  return out;
}

function summarizeAssistantMessage(m: ChatMsg, workspaceDir?: string): {
  text: string;
  thinking?: string;
  tools: ShareToolStep[];
} {
  const parts: MsgPart[] = m.parts || [];
  const textParts: string[] = [];
  const thinkParts: string[] = [];
  const tools: ShareToolStep[] = [];

  for (const p of parts) {
    if (p.kind === "text") {
      if (p.text.trim()) textParts.push(p.text.trim());
    } else if (p.kind === "think") {
      if (p.text.trim()) thinkParts.push(p.text.trim());
    } else if (p.kind === "tool") {
      const args = parseToolArgs(p.argsStr);
      const explicitDesc = (p.name === "execute" || p.name === "bash" || p.name === "shell")
        ? firstLine(String(args.description ?? ""))
        : "";
      const summary = explicitDesc || firstLine(formatToolDisplay(p.name, args, workspaceDir || ""));
      tools.push({
        name: p.name,
        category: toolCategory(p.name),
        summary,
        isError: Boolean(p.isError),
        exitCode: p.exitCode,
      });
    }
  }

  let text = textParts.length ? textParts.join("\n\n") : (m.content || "").trim();
  if (m.error) {
    const errLine = `Error: ${m.error}`;
    text = text ? `${text}\n\n${errLine}` : errLine;
  }
  const thinking = thinkParts.length ? thinkParts.join("\n\n") : undefined;
  return { text, thinking, tools };
}

function userDisplayText(m: ChatMsg): string {
  if (m.skill) {
    return m.skill.args ? `/${m.skill.name} ${m.skill.args}` : `/${m.skill.name}`;
  }
  return (m.content || "").trim();
}

/** Group flat session ChatMsgs into clean, shareable user/assistant turns. */
export function extractShareTurns(msgs: ChatMsg[], workspaceDir?: string): ShareTurn[] {
  const turns: ShareTurn[] = [];
  let pendingUser: { idx: number; text: string; ts?: number } | null = null;

  for (let i = 0; i < msgs.length; i++) {
    const m = msgs[i];
    if (m.command || m.modelSwitch || m.compact) continue;

    if (m.role === "user") {
      if (m.steer || m.automated) continue;
      const text = userDisplayText(m);
      if (!text) continue;
      if (pendingUser) {
        turns.push({
          id: `turn-${turns.length}`,
          index: turns.length + 1,
          userMsgIdx: pendingUser.idx,
          userText: pendingUser.text,
          assistantText: "",
          tools: [],
          ts: pendingUser.ts,
        });
      }
      pendingUser = { idx: i, text, ts: m.ts };
      continue;
    }

    if (m.role === "assistant") {
      const { text, thinking, tools } = summarizeAssistantMessage(m, workspaceDir);
      if (!text && !thinking && !tools.length) continue;
      const durationMs = m.durationMs ?? (m.durationSec ? m.durationSec * 1000 : undefined);
      turns.push({
        id: `turn-${turns.length}`,
        index: turns.length + 1,
        userMsgIdx: pendingUser?.idx,
        assistantMsgIdx: i,
        userText: pendingUser?.text,
        assistantText: text,
        thinking,
        tools,
        model: m.model,
        durationMs,
        ts: m.ts ?? pendingUser?.ts,
      });
      pendingUser = null;
    }
  }

  if (pendingUser) {
    turns.push({
      id: `turn-${turns.length}`,
      index: turns.length + 1,
      userMsgIdx: pendingUser.idx,
      userText: pendingUser.text,
      assistantText: "",
      tools: [],
      ts: pendingUser.ts,
    });
  }

  return turns;
}

export function selectShareTurns(
  allTurns: ShareTurn[],
  scope: ShareScope,
  anchorMsgIdx?: number,
  selectedIds?: ReadonlySet<string>,
): ShareTurn[] {
  if (!allTurns.length) return [];
  const anchorPos = anchorMsgIdx != null
    ? allTurns.findIndex((t) => t.assistantMsgIdx === anchorMsgIdx || t.userMsgIdx === anchorMsgIdx)
    : -1;
  const resolvedPos = anchorPos >= 0 ? anchorPos : allTurns.length - 1;

  if (scope === "turn") {
    return [allTurns[resolvedPos]];
  }
  if (scope === "answer_only") {
    const t = allTurns[resolvedPos];
    return [{ ...t, userText: undefined }];
  }
  if (scope === "up_to_turn") {
    return allTurns.slice(0, resolvedPos + 1);
  }
  if (selectedIds) {
    return allTurns.filter((t) => selectedIds.has(t.id));
  }
  return allTurns;
}

export function applyShareSanitization(turns: ShareTurn[], sanitize: boolean, workspaceDir?: string): ShareTurn[] {
  if (!sanitize) return turns;
  const clean = (s?: string) => (s ? sanitizeShareText(s, workspaceDir) : s);
  return turns.map((t) => ({
    ...t,
    userText: clean(t.userText),
    assistantText: sanitizeShareText(t.assistantText, workspaceDir),
    thinking: clean(t.thinking),
    tools: t.tools.map((step) => ({
      ...step,
      summary: sanitizeShareText(step.summary, workspaceDir),
    })),
  }));
}

export function primaryShareModel(turns: ShareTurn[], fallback?: string): string | undefined {
  for (let i = turns.length - 1; i >= 0; i--) {
    if (turns[i].model) return turns[i].model;
  }
  return fallback || undefined;
}

export function resolvePngPixelRatio(cardHeightPx: number): { ratio: number; tooTall: boolean } {
  if (cardHeightPx <= 0) return { ratio: 2, tooTall: false };
  if (cardHeightPx * 2 <= MAX_PNG_CANVAS_HEIGHT) return { ratio: 2, tooTall: false };
  if (cardHeightPx * 1.5 <= MAX_PNG_CANVAS_HEIGHT) return { ratio: 1.5, tooTall: false };
  if (cardHeightPx <= MAX_PNG_CANVAS_HEIGHT) return { ratio: 1, tooTall: false };
  return { ratio: 1, tooTall: true };
}

export function shareFilename(title: string, ext: "png" | "html" | "md"): string {
  const slug = (title || "")
    .trim()
    .replace(/[\\/:*?"<>|]+/g, "-")
    .replace(/\s+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 60);
  return `agentica-${slug || "share"}.${ext}`;
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatStamp(ts: number): string {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return "";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

/** Render a clean GitHub-Flavored Markdown document for copy / .md download. */
export function renderShareMarkdown(
  doc: ShareDocument,
  opts: ShareRenderOptions,
  labels: ShareLabels,
): string {
  const title = opts.sanitize ? sanitizeShareText(doc.title, opts.workspaceDir) : doc.title;
  const turns = applyShareSanitization(doc.turns, opts.sanitize, opts.workspaceDir);
  const lines: string[] = [`# ${title || "Agentica"}`];
  const meta: string[] = [];
  if (doc.model) meta.push(doc.model);
  const stamp = formatStamp(doc.generatedAt);
  if (stamp) meta.push(stamp);
  if (meta.length) lines.push("", `> ${meta.join(" · ")}`);

  for (const turn of turns) {
    lines.push("");
    if (turn.userText) {
      lines.push(`## ${labels.user}`, "", turn.userText, "");
    }
    if (turn.assistantText || (opts.includeProcess && (turn.thinking || turn.tools.length))) {
      lines.push(`## ${labels.assistant}`, "");
      if (opts.includeProcess && (turn.thinking || turn.tools.length)) {
        const summary = labels.processTitle(turn.tools.length, Boolean(turn.thinking));
        lines.push("<details>", `<summary>${summary}</summary>`, "");
        if (turn.thinking) {
          lines.push(`**${labels.thinkingLabel}**`, "", turn.thinking, "");
        }
        if (turn.tools.length) {
          for (const step of turn.tools) {
            const suffix = step.isError
              ? " *(failed)*"
              : step.exitCode != null && step.exitCode !== 0
                ? ` *(exit ${step.exitCode})*`
                : "";
            const detail = step.summary ? ` \`${step.summary.replace(/`/g, "'")}\`` : "";
            lines.push(`- **${step.name}**${detail}${suffix}`);
          }
          lines.push("");
        }
        lines.push("</details>", "");
      }
      if (turn.assistantText) {
        lines.push(turn.assistantText);
      }
    }
  }

  if (opts.showBrand) {
    lines.push("", "---", "", `*${labels.brandTagline} · [${AGENTICA_REPO_SHORT}](${AGENTICA_REPO_URL})*`);
  }
  return lines.join("\n").trim() + "\n";
}

/** Lightweight safe fallback converter when live DOM markdown HTML isn't passed. */
export function fallbackMarkdownToHtml(md: string): string {
  if (!md) return "";
  const blocks: string[] = [];
  const fenceRe = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;
  let last = 0;
  let match: RegExpExecArray | null;
  const renderProse = (chunk: string) => {
    const trimmed = chunk.trim();
    if (!trimmed) return;
    for (const para of trimmed.split(/\n{2,}/)) {
      const p = para.trim();
      if (!p) continue;
      const heading = /^(#{1,6})\s+(.+)$/.exec(p);
      if (heading) {
        const level = heading[1].length;
        blocks.push(`<h${level}>${inlineMd(heading[2])}</h${level}>`);
        continue;
      }
      blocks.push(`<p>${inlineMd(p).replace(/\n/g, "<br>")}</p>`);
    }
  };
  const inlineMd = (s: string) =>
    escapeHtml(s)
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

  while ((match = fenceRe.exec(md)) !== null) {
    renderProse(md.slice(last, match.index));
    const lang = match[1] ? ` class="language-${escapeHtml(match[1])}"` : "";
    blocks.push(`<pre><code${lang}>${escapeHtml(match[2].replace(/\n$/, ""))}</code></pre>`);
    last = match.index + match[0].length;
  }
  renderProse(md.slice(last));
  return blocks.join("\n");
}

const STANDALONE_SHARE_CSS = `
:root{--bg:#f8f9fb;--card:#ffffff;--bg2:#f3f5f8;--bg3:#ebeef3;--fg:#181b20;--fg2:#4b5563;--fg3:#6b7280;--border:#e5e7eb;--accent:#2563eb;--user-bg:#eff6ff;--user-border:#dbeafe;--code-bg:#f4f6f9;--mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;--sans:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif}
:root[data-theme="dark"]{--bg:#0d1117;--card:#161b22;--bg2:#1c2128;--bg3:#262c36;--fg:#e6edf3;--fg2:#b1bac4;--fg3:#8b949e;--border:#30363d;--accent:#58a6ff;--user-bg:#13233a;--user-border:#1f3a5f;--code-bg:#0d1117}
@media(prefers-color-scheme:dark){:root[data-theme="auto"]{--bg:#0d1117;--card:#161b22;--bg2:#1c2128;--bg3:#262c36;--fg:#e6edf3;--fg2:#b1bac4;--fg3:#8b949e;--border:#30363d;--accent:#58a6ff;--user-bg:#13233a;--user-border:#1f3a5f;--code-bg:#0d1117}}
*{box-sizing:border-box}
body{margin:0;padding:28px 16px 56px;background:var(--bg);color:var(--fg);font:15px/1.7 var(--sans);-webkit-font-smoothing:antialiased}
.sheet{max-width:780px;margin:0 auto;background:var(--card);border:1px solid var(--border);border-radius:16px;overflow:hidden;box-shadow:0 8px 30px rgba(0,0,0,.06)}
.sheet-head{padding:22px 26px 18px;border-bottom:1px solid var(--border);display:flex;align-items:flex-start;justify-content:space-between;gap:16px;flex-wrap:wrap}
.sheet-title{margin:0;font-size:20px;line-height:1.35;font-weight:700;letter-spacing:-.01em}
.sheet-meta{margin-top:6px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:12.5px;color:var(--fg3)}
.sheet-pill{display:inline-flex;align-items:center;padding:2px 9px;border-radius:999px;background:var(--bg2);border:1px solid var(--border);color:var(--fg2);font-family:var(--mono);font-size:11.5px}
.sheet-body{padding:20px 26px 26px;display:flex;flex-direction:column;gap:22px}
.turn{display:flex;flex-direction:column;gap:14px}
.turn+.turn{padding-top:20px;border-top:1px solid var(--border)}
.user-box{align-self:flex-end;max-width:88%;padding:12px 16px;border-radius:14px 14px 4px 14px;background:var(--user-bg);border:1px solid var(--user-border);color:var(--fg);white-space:pre-wrap;word-break:break-word;font-size:14.5px;line-height:1.65}
.asst-box{min-width:0}
.asst-head{display:flex;align-items:center;gap:8px;margin-bottom:8px;font-size:12px;color:var(--fg3)}
.asst-badge{font-weight:600;color:var(--fg2)}
.proc{margin:0 0 12px;border:1px solid var(--border);border-radius:10px;background:var(--bg2);overflow:hidden}
.proc>summary{cursor:pointer;padding:8px 12px;font-size:12.5px;color:var(--fg2);font-weight:500;user-select:none}
.proc-body{padding:10px 12px 12px;border-top:1px solid var(--border);font-size:12.5px;color:var(--fg2);display:flex;flex-direction:column;gap:8px}
.proc-think{white-space:pre-wrap;color:var(--fg3);max-height:240px;overflow:auto;margin:0;font:12.5px/1.6 var(--sans)}
.proc-list{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:4px}
.proc-item{display:flex;align-items:baseline;gap:8px;font-family:var(--mono);font-size:12px}
.proc-name{color:var(--fg);font-weight:600;flex:none}
.proc-sum{color:var(--fg3);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.proc-err{color:#dc2626;font-size:11px;flex:none}
.md{min-width:0;overflow-wrap:anywhere}
.md>:first-child{margin-top:0}.md>:last-child{margin-bottom:0}
.md h1,.md h2,.md h3,.md h4{line-height:1.35;margin:1.25em 0 .5em;font-weight:650}
.md h1{font-size:1.38em}.md h2{font-size:1.2em}.md h3{font-size:1.06em}
.md p{margin:.65em 0}
.md ul,.md ol{margin:.55em 0;padding-left:1.5em}
.md li{margin:.25em 0}
.md blockquote{margin:.75em 0;padding:2px 14px;border-left:3px solid var(--border);color:var(--fg2)}
.md a{color:var(--accent);text-decoration:none}.md a:hover{text-decoration:underline}
.md code{font-family:var(--mono);font-size:.88em}
.md :not(pre)>code{background:var(--bg2);padding:1px 5px;border-radius:4px;border:1px solid var(--border)}
.md pre,.md .code-frame{margin:.85em 0;border-radius:10px;background:var(--code-bg);border:1px solid var(--border);overflow:hidden}
.md pre{padding:12px 14px;overflow-x:auto;font:13px/1.55 var(--mono)}
.md .code-frame pre{margin:0;border:none;border-radius:0}
.md .code-frame-bar{display:flex;align-items:center;justify-content:space-between;padding:6px 12px;border-bottom:1px solid var(--border);background:var(--bg2);font:11.5px/1.4 var(--mono);color:var(--fg3)}
.md .code-copy-btn{border:1px solid var(--border);background:var(--card);color:var(--fg2);border-radius:6px;padding:2px 8px;font:11.5px var(--sans);cursor:pointer}
.md .code-copy-btn:hover{color:var(--fg);border-color:var(--fg3)}
.md .md-table{overflow-x:auto;margin:.85em 0}
.md table{border-collapse:collapse;width:100%;font-size:13.5px}
.md th,.md td{border:1px solid var(--border);padding:7px 11px;text-align:left}
.md th{background:var(--bg2);font-weight:600}
.md img{max-width:100%;border-radius:8px}
.md hr{border:none;border-top:1px solid var(--border);margin:1.2em 0}
.katex-mathml{position:absolute;clip:rect(1px,1px,1px,1px);padding:0;border:0;height:1px;width:1px;overflow:hidden}
.katex-display{margin:1em 0;overflow-x:auto;overflow-y:hidden}
.hljs-keyword,.hljs-selector-tag{color:#cf222e}.hljs-string,.hljs-attr{color:#0a3069}.hljs-comment{color:#6e7781;font-style:italic}.hljs-number,.hljs-literal{color:#0550ae}.hljs-title,.hljs-function{color:#8250df}
:root[data-theme="dark"] .hljs-keyword,:root[data-theme="dark"] .hljs-selector-tag{color:#ff7b72}
:root[data-theme="dark"] .hljs-string,:root[data-theme="dark"] .hljs-attr{color:#a5d6ff}
:root[data-theme="dark"] .hljs-comment{color:#8b949e}
:root[data-theme="dark"] .hljs-number,:root[data-theme="dark"] .hljs-literal{color:#79c0ff}
:root[data-theme="dark"] .hljs-title,:root[data-theme="dark"] .hljs-function{color:#d2a8ff}
.sheet-foot{padding:16px 26px;border-top:1px solid var(--border);background:var(--bg2);display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.brand{display:flex;flex-direction:column;gap:3px}
.brand-name{font-weight:700;font-size:14px;color:var(--fg);letter-spacing:-.01em}
.brand-sub{font-size:12px;color:var(--fg3)}
.brand-link{font-family:var(--mono);font-size:12px;color:var(--accent);text-decoration:none}
.brand-link:hover{text-decoration:underline}
.qr-wrap{display:flex;align-items:center;gap:10px}
.qr-cap{font-size:11.5px;color:var(--fg3);text-align:right;line-height:1.35}
.qr-box{width:56px;height:56px;padding:3px;border-radius:8px;background:#fff;border:1px solid var(--border);display:flex;align-items:center;justify-content:center;flex:none}
.qr-box svg{width:100%;height:100%;display:block}
@media(max-width:600px){body{padding:12px 8px 36px}.sheet-head,.sheet-body,.sheet-foot{padding-left:16px;padding-right:16px}.user-box{max-width:96%}}
`.trim();

/** Render a standalone, zero-dependency, offline-openable HTML share document. */
export function renderShareHtml(
  doc: ShareDocument,
  opts: ShareRenderOptions,
  labels: ShareLabels,
  renderedAssistantHtmlByTurnId?: ReadonlyMap<string, string>,
  extraCss?: string,
): string {
  const title = opts.sanitize ? sanitizeShareText(doc.title, opts.workspaceDir) : doc.title;
  const turns = applyShareSanitization(doc.turns, opts.sanitize, opts.workspaceDir);
  const stamp = formatStamp(doc.generatedAt);

  const turnsHtml = turns.map((turn) => {
    const userBlock = turn.userText
      ? `<div class="user-box">${escapeHtml(turn.userText)}</div>`
      : "";

    let processBlock = "";
    if (opts.includeProcess && (turn.thinking || turn.tools.length)) {
      const summary = escapeHtml(labels.processTitle(turn.tools.length, Boolean(turn.thinking)));
      const thinkHtml = turn.thinking
        ? `<pre class="proc-think">${escapeHtml(turn.thinking)}</pre>`
        : "";
      const toolsHtml = turn.tools.length
        ? `<ul class="proc-list">${turn.tools.map((step) => {
          const badge = step.isError
            ? `<span class="proc-err">error</span>`
            : step.exitCode != null && step.exitCode !== 0
              ? `<span class="proc-sum">exit ${step.exitCode}</span>`
              : "";
          return `<li class="proc-item"><span class="proc-name">${escapeHtml(step.name)}</span><span class="proc-sum">${escapeHtml(step.summary)}</span>${badge}</li>`;
        }).join("")}</ul>`
        : "";
      processBlock = `<details class="proc"><summary>${summary}</summary><div class="proc-body">${thinkHtml}${toolsHtml}</div></details>`;
    }

    const answerHtml = renderedAssistantHtmlByTurnId?.get(turn.id) ?? fallbackMarkdownToHtml(turn.assistantText);
    const asstBlock = (answerHtml || processBlock)
      ? `<div class="asst-box">
          <div class="asst-head"><span class="asst-badge">${escapeHtml(labels.assistant)}</span>${turn.model ? `<span class="sheet-pill">${escapeHtml(turn.model)}</span>` : ""}</div>
          ${processBlock}
          ${answerHtml ? `<div class="md">${answerHtml}</div>` : ""}
        </div>`
      : "";

    return `<section class="turn">${userBlock}${asstBlock}</section>`;
  }).join("\n");

  const metaParts: string[] = [];
  if (doc.model) metaParts.push(`<span class="sheet-pill">${escapeHtml(doc.model)}</span>`);
  if (stamp) metaParts.push(`<span>${escapeHtml(stamp)}</span>`);

  const qrSvg = `<svg viewBox="0 0 ${AGENTICA_REPO_QR_VIEWBOX} ${AGENTICA_REPO_QR_VIEWBOX}" xmlns="http://www.w3.org/2000/svg" shape-rendering="crispEdges" role="img" aria-label="${escapeHtml(AGENTICA_REPO_URL)}"><rect width="${AGENTICA_REPO_QR_VIEWBOX}" height="${AGENTICA_REPO_QR_VIEWBOX}" fill="#fff"/><path d="${AGENTICA_REPO_QR_PATH}" fill="#111827"/></svg>`;

  const footerHtml = opts.showBrand
    ? `<footer class="sheet-foot">
        <div class="brand">
          <span class="brand-name">Agentica</span>
          <span class="brand-sub">${escapeHtml(labels.brandTagline)}</span>
          <a class="brand-link" href="${AGENTICA_REPO_URL}" target="_blank" rel="noopener noreferrer">${AGENTICA_REPO_SHORT}</a>
        </div>
        <div class="qr-wrap">
          <span class="qr-cap">${escapeHtml(labels.scanRepo)}</span>
          <a class="qr-box" href="${AGENTICA_REPO_URL}" target="_blank" rel="noopener noreferrer" title="${AGENTICA_REPO_URL}">${qrSvg}</a>
        </div>
      </footer>`
    : "";

  const copyScript = `<script>
(function(){
  document.querySelectorAll('.md pre').forEach(function(pre){
    // App-rendered code blocks already carry a .code-frame (its React copy
    // button is stripped from the clone), so reuse that frame and only add the
    // standalone button; a bare <pre> (fallback renderer) gets a frame built
    // around it.
    var frame = pre.closest('.code-frame');
    var bar = frame ? frame.querySelector('.code-frame-bar') : null;
    if (bar && bar.querySelector('.code-copy-btn')) return;
    var code = pre.querySelector('code');
    var lang = ((code && code.className) || '').replace(/.*language-([\\w+-]+).*/, '$1');
    if (lang === ((code && code.className) || '')) lang = '';
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'code-copy-btn';
    btn.textContent = ${JSON.stringify(labels.copyCode)};
    btn.onclick = function(){
      var text = (code ? code.textContent : pre.textContent) || '';
      if (navigator.clipboard) {
        navigator.clipboard.writeText(text).then(function(){
          btn.textContent = ${JSON.stringify(labels.copiedCode)};
          setTimeout(function(){ btn.textContent = ${JSON.stringify(labels.copyCode)}; }, 1500);
        });
      }
    };
    if (bar) {
      bar.appendChild(btn);
      return;
    }
    var wrap = document.createElement('div');
    wrap.className = 'code-frame';
    bar = document.createElement('div');
    bar.className = 'code-frame-bar';
    var label = document.createElement('span');
    label.textContent = lang || 'code';
    bar.appendChild(label);
    bar.appendChild(btn);
    pre.parentNode.insertBefore(wrap, pre);
    wrap.appendChild(bar);
    wrap.appendChild(pre);
  });
})();
</script>`;

  return `<!doctype html>
<html lang="${escapeHtml(opts.lang || "en")}" data-theme="${opts.theme}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${escapeHtml(title || "Agentica Share")}</title>
<style>${STANDALONE_SHARE_CSS}</style>
${extraCss ? `<style>${extraCss}</style>` : ""}
</head>
<body>
<article class="sheet">
  <header class="sheet-head">
    <div>
      <h1 class="sheet-title">${escapeHtml(title || "Agentica")}</h1>
      ${metaParts.length ? `<div class="sheet-meta">${metaParts.join("")}</div>` : ""}
    </div>
  </header>
  <main class="sheet-body">
    ${turnsHtml}
  </main>
  ${footerHtml}
</article>
${copyScript}
</body>
</html>`;
}
