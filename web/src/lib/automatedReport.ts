/** A finished background job's report, as `background_processes.py` renders it.
 *
 *  The report is one text block for the model: a bracketed header, `Command:`
 *  and `Log:` lines, an optional watch note, an output tail, and a tagged
 *  `<automatic_report>` paragraph that is guidance for the model alone. A
 *  client shows the facts and drops that paragraph. Anything that does not
 *  parse returns null and the caller keeps its plain first-line + fold look.
 */

export type AutomatedJob = {
  num: string;
  id: string;
  status: string;
  detail: string;
  elapsed: string;
  description: string;
  command: string;
  log: string;
  note: string;
  tail: string;
  supervision?: string;
};

export type AutomatedReport = { jobs: AutomatedJob[] };

export type SubagentNoticeReport = {
  agentId: string;
  runId: string;
  status: string;
  body: string;
};

const GUIDANCE = /<automatic_report>\n([\s\S]*?)\n<\/automatic_report>/;
const SINGLE = /^\[Background terminal #(\d+) \(([^)]+)\) (.+?): (.+?) after (.+)\]$/;
const BATCH = /^\[(\d+) background terminals finished\]$/;
const BATCH_JOB = /^- #(\d+) \(([^)]+)\) (.+?): (.+?) after (.+?) — (.*)$/;
const TAIL = /^Output tail(?: \(last \d+ lines\))?:$/;
const BATCH_TAIL = /^ {2}Output tail \(#(\d+)(?:, last \d+ lines)?\):$/;
const BATCH_LOG = /^ {2}Log: (.*)$/;
const BATCH_DESC = /^ {2}Description: (.*)$/;
const BATCH_SV = /^ {2}Supervision: (.*)$/;
const SUBAGENT = /^\[Subagent ([^,\]]+), run ([^:\]]+): ([^.\]]+)\.[^\]\n]*\]$/;
const SV_ID_RE = /\b(sv_[0-9a-f]{12})\b/;

export function extractSupervisionId(text?: string | null): string | null {
  if (!text) return null;
  const match = SV_ID_RE.exec(text);
  return match ? match[1] : null;
}

function emptyJob(): AutomatedJob {
  return { num: "", id: "", status: "", detail: "", elapsed: "", description: "", command: "", log: "", note: "", tail: "" };
}

function parseSingle(lines: string[]): AutomatedJob | null {
  const header = SINGLE.exec(lines[0] ?? "");
  if (!header) return null;
  const job: AutomatedJob = {
    ...emptyJob(),
    num: header[1],
    id: header[2],
    status: header[3],
    detail: header[4],
    elapsed: header[5],
  };
  const tail: string[] = [];
  const note: string[] = [];
  const commandLines: string[] = [];
  let section: "before" | "command" | "postLog" | "tail" = "before";
  for (const raw of lines.slice(1)) {
    if (TAIL.test(raw)) {
      section = "tail";
      continue;
    }
    if (section === "tail") {
      tail.push(raw);
      continue;
    }
    if (section === "before" && raw.startsWith("Description: ")) {
      job.description = raw.slice("Description: ".length).trim();
      continue;
    }
    if (raw.startsWith("Command: ")) {
      section = "command";
      commandLines.push(raw.slice("Command: ".length));
      continue;
    }
    if (raw.startsWith("Log: ")) {
      section = "postLog";
      job.log = raw.slice("Log: ".length);
      continue;
    }
    if (section === "postLog" && raw.startsWith("Supervision: ")) {
      job.supervision = raw.slice("Supervision: ".length).trim();
      continue;
    }
    if (section === "command") commandLines.push(raw);
    else if (raw) note.push(raw);
  }
  job.command = commandLines.join("\n").trimEnd();
  job.tail = tail.join("\n").trim();
  job.note = note.join("\n").trim();
  return job;
}

function parseBatch(lines: string[]): AutomatedJob[] | null {
  if (!BATCH.test(lines[0] ?? "")) return null;
  const jobs: AutomatedJob[] = [];
  let current: AutomatedJob | null = null;
  let tail: string[] = [];
  let inCommand = false;
  let inTail = false;
  const flush = () => {
    if (!current) return;
    current.command = current.command.trimEnd();
    current.tail = tail.join("\n").trim();
    jobs.push(current);
    current = null;
    tail = [];
    inCommand = false;
    inTail = false;
  };
  for (const raw of lines.slice(1)) {
    const job = BATCH_JOB.exec(raw);
    if (job) {
      flush();
      current = {
        ...emptyJob(),
        num: job[1],
        id: job[2],
        status: job[3],
        detail: job[4],
        elapsed: job[5],
        command: job[6],
      };
      inCommand = true;
      continue;
    }
    if (!current) continue;
    const batchTail = BATCH_TAIL.exec(raw);
    if (batchTail) {
      inCommand = false;
      inTail = true;
      continue;
    }
    const log = BATCH_LOG.exec(raw);
    if (log) {
      current.log = log[1];
      inCommand = false;
      inTail = false;
      continue;
    }
    if (!inCommand && !inTail) {
      const desc = BATCH_DESC.exec(raw);
      if (desc) {
        current.description = desc[1].trim();
        continue;
      }
      const sv = BATCH_SV.exec(raw);
      if (sv) {
        current.supervision = sv[1].trim();
        continue;
      }
    }
    if (inCommand) {
      current.command += "\n" + raw;
    } else if (inTail) {
      // `read_log_tail` lines are not indented in `render_batch_report`; accept
      // unindented lines as well as legacy two-space-indented ones.
      tail.push(raw.startsWith("  ") ? raw.slice(2) : raw);
    }
  }
  flush();
  return jobs.length ? jobs : null;
}

export function parseAutomatedReport(text: string): AutomatedReport | null {
  const body = text.replace(GUIDANCE, "").trim();
  if (!body) return null;
  const lines = body.split("\n");
  const single = parseSingle(lines);
  if (single) return { jobs: [single] };
  const batch = parseBatch(lines);
  return batch ? { jobs: batch } : null;
}

export function parseSubagentReport(text: string): SubagentNoticeReport | null {
  const clean = text.replace(GUIDANCE, "").trim();
  if (!clean) return null;
  const lines = clean.split("\n");
  const match = SUBAGENT.exec((lines[0] ?? "").trim());
  if (!match) return null;
  return {
    agentId: match[1].trim(),
    runId: match[2].trim(),
    status: match[3].trim(),
    body: lines.slice(1).join("\n").trim(),
  };
}