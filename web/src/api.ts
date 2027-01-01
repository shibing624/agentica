export type ApiResult<T = any> = { ok: boolean; status: number; data: T | null; error?: unknown };

import type { SubagentTurnUsage } from "./store";

/** The header that lets a multipart write through the CSRF check (see
 *  `gateway/auth.py::_csrf_ok`). A cross-site form can forge the body type but
 *  not a custom header. */
export const CLIENT_HEADER = "X-Agentica-Client";

/** Where to send a browser whose session has gone. Set by the app so `api.ts`
 *  does not have to know about the router. */
let onUnauthorized: (() => void) | null = null;
export function setUnauthorizedHandler(fn: () => void) { onUnauthorized = fn; }

async function request<T = any>(url: string, options: RequestInit = {}): Promise<ApiResult<T>> {
  try {
    const r = await fetch(url, options);
    // One place, because a 401 can come back from any of ~40 calls: the
    // session expired or the gateway restarted without one, and every caller's
    // correct reaction is the same.
    if (r.status === 401 && !url.startsWith("/api/auth/")) onUnauthorized?.();
    let data: T | null = null;
    try { data = await r.json(); } catch { /* no body */ }
    return { ok: r.ok, status: r.status, data };
  } catch (e) {
    return { ok: false, status: 0, data: null, error: e };
  }
}

function postJson<T = any>(url: string, body: unknown) {
  return request<T>(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}
function putJson<T = any>(url: string, body: unknown) {
  return request<T>(url, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

export const fetchStatus = () => request("/api/status");
export const fetchHealth = () => request<{ status: string; version: string }>("/api/health");
export const fetchUpdateCheck = (force = false) =>
  request<{ current_version: string; latest_version: string | null; update_available: boolean }>(
    `/api/update/check${force ? "?force=true" : ""}`,
  );
export const applyUpdateApi = () =>
  postJson<{ status: string; previous_version: string; version: string; restarting: boolean; output: string }>(
    "/api/update/apply", {},
  );
export const fetchChannels = () => request("/api/channels");
export const fetchPrefs = () => request("/api/prefs");
export const savePrefsApi = (body: {
  theme?: string; lang?: string; approval_mode?: string; last_session_id?: string | null;
  auto_extract_memory?: boolean;
  show_cli_sessions?: boolean;
  show_cost?: boolean;
  font_size?: number;
  code_font_size?: number;
  terminal_font_size?: number;
  workspaces?: Array<{ dir: string; name?: string; pinned?: boolean }>;
}) => putJson("/api/prefs", body);
export const fetchProfiles = () => request("/api/profiles");
export const fetchProviders = () => request("/api/providers");
export const fetchProfileDetail = (name: string) => request(`/api/profile/${encodeURIComponent(name)}`);
export const switchProfileApi = (name: string) => postJson("/api/profile/switch", { name });
export const fetchDirHistory = () => request("/api/config/dir_history");
export const deleteDirHistoryApi = (path?: string) =>
  request(`/api/config/dir_history${path ? "?path=" + encodeURIComponent(path) : ""}`, { method: "DELETE" });
export const openPathApi = (path: string, app: string) => postJson("/api/open", { path, app });
export type OpenApp = { id: string; name: string; kind: "files" | "editor" | "terminal" };
/** Apps installed on the gateway's machine that a folder can open in. */
export const fetchOpenApps = () => request<{ apps: OpenApp[] }>("/api/open/apps");
export const openAppIconUrl = (id: string) => `/api/open/apps/${encodeURIComponent(id)}/icon`;
export const cuaAppIconUrl = (name: string) => `/api/app-icon?name=${encodeURIComponent(name)}`;
export type CuaAppEntry = { name: string; status: string; last_ts: number; count: number };
export type CuaActivity = {
  session_id: string;
  status: "idle" | "running" | "done" | "error";
  app_name: string;
  step: string;
  frame_url: string;
  frame_id?: string;
  ts: number;
  count: number;
  apps: CuaAppEntry[];
};
export const fetchCuaActivity = (sessionId: string) =>
  request<CuaActivity>(`/api/sessions/${encodeURIComponent(sessionId)}/cua/activity`);
export const openUrlApi = (url: string) => postJson("/api/open", { url, app: "finder" });
/** Select the file in Finder / Explorer (Linux: open its folder). */
export const revealPathApi = (path: string) => postJson("/api/open", { path, app: "reveal" });
export const startWechatQrApi = () => postJson<{
  status: string; qrcode?: string; png?: string; expires_in?: number; detail?: string;
}>("/api/channels/wechat/qr", {});
export const pollWechatQrApi = (id: string) =>
  request<{ status: string }>(`/api/channels/wechat/qr?id=${encodeURIComponent(id)}`);
/** Open the OS folder dialog on the gateway's machine (only answers for a local client). */
export const pickDirectoryApi = () => request<{ path: string | null }>("/api/fs/pick", { method: "POST" });
export const fetchFsBrowse = (path: string) => request(`/api/fs/browse${path ? "?path=" + encodeURIComponent(path) : ""}`);
export const fetchSessions = (signal?: AbortSignal) =>
  request("/api/sessions?scope=all", { signal });
export type SessionContentHit = {
  turn: number;
  role: "user" | "assistant";
  kind?: "title" | "user" | "assistant" | "thinking" | "tool";
  snippet: string;
};
export const searchSessionsApi = (
  q: string,
  signal?: AbortSignal,
  only?: { sessionId: string; perSession: number },
  archived: "hide" | "all" | "only" = "hide",
) =>
  request<{ results: Record<string, SessionContentHit[]> }>(
    `/api/sessions/search?q=${encodeURIComponent(q)}&scope=all&archived=${archived}`
      + (only ? `&session_id=${encodeURIComponent(only.sessionId)}&per_session=${only.perSession}` : ""),
    { signal },
  );
export const deleteSessionApi = (id: string) => request(`/api/sessions/${id}`, { method: "DELETE" });
export const archiveSessionApi = (id: string) => request(`/api/sessions/${id}/archive`, { method: "POST" });
export const pinSessionApi = (id: string, pinned: boolean) => postJson(`/api/sessions/${id}/pin`, { pinned });
export type OrganizeAction =
  | "settle" | "unsettle"
  | "snooze" | "unsnooze"
  | "mark_unread" | "mark_read"
  | "pin" | "unpin"
  | "archive" | "unarchive";
export const organizeSessionApi = (id: string, action: OrganizeAction, snoozedUntil?: string) =>
  postJson(`/api/sessions/${id}/organize`, snoozedUntil ? { action, snoozed_until: snoozedUntil } : { action });
/** The model one chat runs on (its own pick, else its project's default). */
export type PendingModelSwitch = {
  from: { profile: string; provider: string; model: string; effort?: string };
  to: { profile: string; provider: string; model: string; effort?: string };
};
export type SessionModel = {
  session_id: string; profile: string; source: "session" | "project" | "default";
  model_provider: string; model_name: string; reasoning_effort: string;
  supports_images?: boolean;
  reasoning_effort_override: string | null;
  reasoning_effort_options: string[];
  applies_on?: "immediate" | "next_turn";
  pending_switch?: PendingModelSwitch | null;
  detail?: string;
};
const workDirQuery = (workDir: string) => (workDir ? `?work_dir=${encodeURIComponent(workDir)}` : "");
export const fetchSessionModel = (id: string, workDir: string) =>
  request<SessionModel>(`/api/sessions/${encodeURIComponent(id)}/model${workDirQuery(workDir)}`);
export const setSessionModelApi = (id: string, profile: string, workDir: string, reasoningEffortOverride?: string | null) =>
  postJson<SessionModel>(`/api/sessions/${encodeURIComponent(id)}/model${workDirQuery(workDir)}`, {
    profile, reasoning_effort_override: reasoningEffortOverride,
  });
export const cancelPendingSessionModelApi = (id: string, workDir: string) =>
  request<SessionModel>(`/api/sessions/${encodeURIComponent(id)}/model/pending${workDirQuery(workDir)}`, {
    method: "DELETE",
  });
export const unarchiveSessionApi = (id: string) => request(`/api/sessions/${id}/unarchive`, { method: "POST" });
export const renameSessionApi = (id: string, name: string) => postJson(`/api/sessions/${id}/rename`, { name });
export type BackgroundJob = {
  id: string;
  num: number;
  pid?: number;
  kind: string;
  label: string;
  command?: string;
  cwd?: string;
  log_path?: string;
  progress?: string;
  status: "running" | "unwatched" | "stop_unknown" | "completed" | "failed" | "stopped" | "killed" | "lost" | "stalled" | "unknown";
  telemetry?: { completed?: number; total?: number; eta_seconds?: number; heartbeat?: number; health?: "running" | "stalled" | "unreachable" };
  exit_code: number | null;
  started_at_ms: number;
  finished_at_ms: number | null;
  supervision_task_id?: string;
};
export type SupervisionEvent = { id: string; kind: string; at_ms: number; monitor_id?: string; summary?: string; payload?: Record<string, unknown> };
export type SupervisionTask = {
  id: string;
  name: string;
  goal: string;
  status: "running" | "paused" | "blocked" | "completed" | "failed" | "stopped" | "killed";
  notify: string;
  session_id: string;
  monitors: { id: string; kind: string; session_id?: string; label?: string; attached_at_ms?: number }[];
  monitor_status: Partial<Record<string, "completed" | "failed" | "stopped" | "killed" | "paused">>;
  events: SupervisionEvent[];
  total_events?: number;
  created_at_ms: number;
  updated_at_ms: number;
  next_review_at_ms: number;
};
export type SubagentStep = {
  seq: number;
  kind: "tool" | "input" | "message";
  call_id?: string;
  name?: string;
  info: string;
  status?: "running" | "completed" | "error";
  elapsed_ms?: number;
};
export type SubagentDetail = {
  subagent_type?: string;
  model_tier?: string;
  profile?: string;
  timeout?: number;
  max_turns?: number;
  unavailable_tools?: string[];
  agent_id: string;
  run_id: string;
  parent_run_id: string;
  label?: string;
  started_ms?: number;
  ended_ms?: number;
  total_tokens?: number | null;
  activity?: SubagentStep[];
  omitted?: number;
  preview?: boolean;
  status: string;
  agent_name?: string;
  model_id?: string;
  tool_count: number;
  tool_name?: string;
  info?: string;
  task?: string;
  input_message?: string;
  message?: string;
  response?: string;
  delivery?: string;
};
export type SubagentRun = SubagentDetail & {
  background: boolean;
  updated_us: number;
  parent_call_id?: string | null;
  step?: SubagentStep;
};
export const fetchSubagentHistory = (id: string, agent: string, run: string, signal: AbortSignal) =>
  request<SubagentDetail>(`/api/sessions/${encodeURIComponent(id)}/subagents/${encodeURIComponent(agent)}/runs/${encodeURIComponent(run)}`, { signal });

export type SubagentTraceItem =
  | { kind: "input"; source?: "parent" | "user"; text: string; truncated?: boolean }
  | { kind: "thinking"; text: string; truncated?: boolean }
  | { kind: "assistant"; text: string; truncated?: boolean }
  | {
      kind: "tool";
      call_id?: string;
      name: string;
      args: string;
      args_truncated?: boolean;
      status: string;
      result: string | null;
      result_truncated?: boolean;
      diff?: string | null;
      exit_code?: number | null;
      elapsed_ms?: number | null;
    };

export type SubagentTrace = {
  agent_id: string;
  run_id: string;
  child_session_id: string;
  subagent_type?: string;
  model_id?: string;
  status: string;
  task: string;
  response: string;
  started_ms?: number;
  ended_ms?: number | null;
  items: SubagentTraceItem[];
};

export const fetchSubagentTrace = (id: string, agent: string, run: string, signal?: AbortSignal) =>
  request<SubagentTrace>(
    `/api/sessions/${encodeURIComponent(id)}/subagents/${encodeURIComponent(agent)}/runs/${encodeURIComponent(run)}/trace`,
    signal ? { signal } : undefined,
  );

export type SubagentRunSummary = {
  run_id: string;
  parent_run_id?: string;
  continued_by_run_id?: string | null;
  status: string;
  task: string;
  started_ms?: number | null;
  ended_ms?: number | null;
  tool_count: number;
  total_tokens?: number | null;
  response_preview?: string;
};

export type SubagentThreadSummary = {
  agent_id: string;
  child_session_id: string;
  parent_agent_id?: string;
  subagent_type?: string;
  model_id?: string;
  model_tier?: string;
  profile?: string | null;
  timeout?: number | null;
  max_turns?: number | null;
  status: string;
  live: boolean;
  label: string;
  run_count: number;
  tool_count: number;
  total_tokens?: number | null;
  started_ms?: number | null;
  ended_ms?: number | null;
  updated_ms?: number;
  latest_message?: string;
  children?: SubagentThreadSummary[];
  runs?: SubagentRunSummary[];
};

export type SubagentThreadTurn = {
  run_id: string;
  parent_run_id?: string;
  continued_from?: string | null;
  continued_by_run_id?: string | null;
  source?: "parent" | "user";
  status: string;
  started_ms?: number | null;
  ended_ms?: number | null;
  task: string;
  task_input: string;
  response: string;
  error?: string;
  latest_report?: string;
  tool_count: number;
  total_tokens?: number | null;
  unavailable_tools?: string[];
  user_uuid?: string | null;
  reply_uuid?: string | null;
  feedback?: MsgFeedback | null;
  items: SubagentTraceItem[];
};

export type SubagentThread = {
  agent_id: string;
  child_session_id: string;
  subagent_type?: string;
  model_id?: string;
  model_tier?: string;
  profile?: string | null;
  timeout?: number | null;
  max_turns?: number | null;
  status: string;
  live: boolean;
  label: string;
  run_count: number;
  tool_count: number;
  total_tokens?: number | null;
  started_ms?: number | null;
  ended_ms?: number | null;
  children?: SubagentThreadSummary[];
  turns: SubagentThreadTurn[];
};

export const fetchSubagentThreads = (id: string, signal?: AbortSignal) =>
  request<{ subagents: SubagentThreadSummary[] }>(
    `/api/sessions/${encodeURIComponent(id)}/subagents`,
    signal ? { signal } : undefined,
  );

export const fetchSubagentThread = (id: string, agent: string, signal?: AbortSignal) =>
  request<SubagentThread>(
    `/api/sessions/${encodeURIComponent(id)}/subagents/${encodeURIComponent(agent)}`,
    signal ? { signal } : undefined,
  );

export type SubagentInputReceipt = {
  agent_id: string;
  run_id?: string;
  message_id?: string;
  delivery?: string;
  status?: string;
  error?: string;
};

export const sendSubagentInput = (id: string, agent: string, message: string) =>
  request<SubagentInputReceipt>(
    `/api/sessions/${encodeURIComponent(id)}/subagents/${encodeURIComponent(agent)}/input`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    },
  );

export const forkSubagentThread = (id: string, agent: string, at_uuid?: string | null) =>
  postJson<{ session_id: string }>(
    `/api/sessions/${encodeURIComponent(id)}/subagents/${encodeURIComponent(agent)}/fork`,
    { at_uuid: at_uuid || null },
  );

export const setSubagentFeedbackApi = (
  id: string, agent: string, uuid: string, rating: "up" | "down" | null, comment = "", tags: string[] = [],
) =>
  postJson<{ feedback: Record<string, MsgFeedback> }>(
    `/api/sessions/${encodeURIComponent(id)}/subagents/${encodeURIComponent(agent)}/feedback`,
    { uuid, rating, comment, tags },
  );

export const stopSubagent = (id: string, agent: string, runId?: string | null) =>
  request<{ found: boolean; agent_id: string; run_id?: string; status?: string }>(
    `/api/sessions/${encodeURIComponent(id)}/subagents/${encodeURIComponent(agent)}/stop`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(runId ? { run_id: runId } : {}),
    },
  );

export const saveDownloadApi = (blob: Blob, filename: string) =>
  request<{ path: string; filename: string }>(
    `/api/downloads/save?filename=${encodeURIComponent(filename)}`,
    {
      method: "POST",
      body: blob,
      headers: {
        "Content-Type": blob.type || "application/octet-stream",
        [CLIENT_HEADER]: "web",
      },
    },
  );
export const fetchBackgroundJobs = (id: string, signal?: AbortSignal) =>
  request<{ jobs: BackgroundJob[]; subagents: SubagentRun[] }>(`/api/sessions/${id}/background`, { signal });
export const fetchSupervisionTasks = (id: string, signal?: AbortSignal) =>
  request<{ tasks: SupervisionTask[] }>(`/api/sessions/${id}/supervision`, { signal });
export const fetchBackgroundJobOutput = (id: string, jobId: string) =>
  request<BackgroundJob & { output: string; log_path: string }>(`/api/sessions/${id}/background/${jobId}/output`);
export const stopBackgroundJobApi = (id: string, jobId: string) =>
  request<BackgroundJob>(`/api/sessions/${id}/background/${jobId}/stop`, { method: "POST" });
export const markSessionReadApi = (id: string) => request(`/api/sessions/${id}/read`, { method: "POST" });
export const forkSessionApi = (id: string, at_uuid?: string) =>
  postJson<{ session_id: string }>(`/api/sessions/${id}/fork`, { at_uuid: at_uuid || null });
export type MsgFeedback = { rating: "up" | "down" | null; comment?: string; tags?: string[]; at?: string };
export const fetchFeedbackApi = (id: string) =>
  request<{ feedback: Record<string, MsgFeedback> }>(`/api/sessions/${id}/feedback`);
export const setFeedbackApi = (
  id: string, uuid: string, rating: "up" | "down" | null, comment = "", tags: string[] = [],
) =>
  postJson<{ feedback: Record<string, MsgFeedback> }>(`/api/sessions/${id}/feedback`, { uuid, rating, comment, tags });

export async function uploadFileApi(file: File, targetDir?: string) {
  const fd = new FormData();
  fd.append("file", file);
  if (targetDir) fd.append("target_dir", targetDir);
  return request("/api/upload", {
    method: "POST",
    body: fd,
    headers: { [CLIENT_HEADER]: "web" },
  });
}

export const fetchAuthStatus = () => request("/api/auth/status");
export const loginApi = (username: string, password: string) =>
  postJson("/api/auth/login", { username, password });
export const logoutApi = () => postJson("/api/auth/logout", {});
export const setPasswordApi = (password: string, old_password?: string) =>
  postJson("/api/auth/password", old_password ? { password, old_password } : { password });

/** One scheduled job as the gateway reports it (routes/scheduler.py::_job_payload). */
export type ScheduleSpec =
  | { kind: "cron"; expression: string; timezone: string }
  | { kind: "every"; seconds: number }
  | { kind: "at"; at_ms: number };
export type AutomationTarget = "session" | "new_once" | "new";
export type Automation = {
  id: string; name: string; prompt: string;
  schedule: string; schedule_expr: string; schedule_spec: ScheduleSpec | { kind: "unknown" }; timezone: string;
  status: "active" | "paused" | "completed" | "failed"; enabled: boolean;
  next_run_at_ms: number; last_run_at_ms: number; last_status: string | null; run_count: number;
  timeout_seconds: number; max_retries: number;
  permission_mode: string; work_dir: string | null; paused_reason: string;
  target: AutomationTarget; session_id: string; running: boolean; created_at_ms: number;
  profile?: string; model_role?: "" | "main" | "auxiliary"; model_valid?: boolean;
};
export type AutomationRun = {
  job_id: string; status: string; started_at_ms: number; ended_at_ms: number;
  duration_ms: number; result_preview: string | null; result_full: string; error: string | null;
  session_id: string; usage: Record<string, number> | null;
};
/** What "run now" answers: queued (with the conversation it lands in) or busy. */
export type AutomationRunStart = { status: string; session_id?: string; error?: string };
export type AutomationWrite = {
  name?: string; prompt?: string; schedule?: string; timezone?: string;
  target?: AutomationTarget; session_id?: string; work_dir?: string;
  profile?: string; model_role?: "" | "main" | "auxiliary";
  timeout_seconds?: number; max_retries?: number;
};

export const fetchCronJobs = () => request<{ jobs: Automation[]; total: number }>("/api/scheduler/jobs");
export const fetchSchedulerStatus = () => request<{ enabled: boolean; interval_s: number }>("/api/scheduler/status");
export const createCronJobApi = (body: AutomationWrite & { validate_run?: boolean }) =>
  postJson<{ success: boolean; job?: Automation; validation_run?: AutomationRunStart; detail?: string }>(
    "/api/scheduler/jobs", body);
export const updateCronJobApi = (id: string, body: AutomationWrite) =>
  putJson<{ success: boolean; job?: Automation; error?: string; detail?: string }>(`/api/scheduler/jobs/${id}`, body);
export const deleteCronJobApi = (id: string) => request(`/api/scheduler/jobs/${id}`, { method: "DELETE" });
export const pauseCronJobApi = (id: string) => request<{ job: Automation }>(`/api/scheduler/jobs/${id}/pause`, { method: "POST" });
export const resumeCronJobApi = (id: string) => request<{ job: Automation }>(`/api/scheduler/jobs/${id}/resume`, { method: "POST" });
export const triggerCronJobApi = (id: string) =>
  request<{ success: boolean; run: AutomationRunStart; job: Automation; detail?: string }>(`/api/scheduler/jobs/${id}/trigger`, { method: "POST" });
export const fetchCronRuns = (id: string, limit = 50) =>
  request<{ runs: AutomationRun[]; total: number }>(`/api/scheduler/jobs/${id}/runs?limit=${limit}`);
export const setSchedulerEnabledApi = (enabled: boolean) =>
  putJson<{ enabled: boolean; interval_s: number }>("/api/scheduler/status", { enabled });
export const clearEndedCronJobsApi = () => postJson<{ deleted: number }>("/api/scheduler/jobs/clear_completed", {});
export const polishPromptApi = (draft: string) => postJson<{ prompt: string; detail?: string }>("/api/scheduler/polish_prompt", { draft });
export const fetchTools = () => request("/api/tools");
export const fetchMcpServers = () => request("/api/mcp/servers");
export const createMcpServerApi = (body: unknown) => postJson("/api/mcp/servers", body);
export const updateMcpServerApi = (name: string, body: Record<string, unknown>) =>
  putJson(`/api/mcp/servers/${encodeURIComponent(name)}`, body);
export const previewMcpImportApi = () =>
  request<{ target_path: string; sources: any[]; servers: any[]; errors: any[] }>("/api/mcp/import/preview");
export const importMcpServersApi = (body: { sources?: string[]; names?: string[]; overwrite?: boolean; defer_loading?: boolean }) =>
  postJson<{ imported: any[]; skipped: any[]; errors: any[] }>("/api/mcp/import", body);
export const deleteMcpServerApi = (name: string) => request(`/api/mcp/servers/${encodeURIComponent(name)}`, { method: "DELETE" });
export const fetchSkills = () => request("/api/skills");
export const fetchSkillDetail = (name: string) => request(`/api/skills/${encodeURIComponent(name)}`);
export const createSkillApi = (body: unknown) => postJson("/api/skills", body);
export const updateSkillApi = (name: string, body: unknown) => putJson(`/api/skills/${encodeURIComponent(name)}`, body);
export const deleteSkillApi = (name: string) => request(`/api/skills/${encodeURIComponent(name)}`, { method: "DELETE" });
export type SkillHubItem = {
  name: string; description: string; source: string; identifier: string;
  trust_level: string; repo?: string | null; path?: string | null; tags?: string[];
};
export const searchSkillHubApi = (q: string) =>
  request<{ results: SkillHubItem[]; total: number }>(
    `/api/skills/hub/search?q=${encodeURIComponent(q)}`,
  );
export const installHubSkillApi = (identifier: string, force = false) =>
  postJson<{ status: string; identifier: string; message?: string }>(
    "/api/skills/hub/install", { identifier, force },
  );
export const uploadSkillZipApi = (file: File) => {
  const fd = new FormData();
  fd.append("file", file);
  return request<{ status: string; name: string; slug: string; files: string[] }>(
    "/api/skills/upload", { method: "POST", headers: { [CLIENT_HEADER]: "web" }, body: fd },
  );
};
export const fetchCliTools = () => request("/api/cli-tools");
export const createCliToolApi = (body: unknown) => postJson("/api/cli-tools", body);
export const updateCliToolApi = (name: string, body: unknown) =>
  putJson(`/api/cli-tools/${encodeURIComponent(name)}`, body);
export const deleteCliToolApi = (name: string) =>
  request(`/api/cli-tools/${encodeURIComponent(name)}`, { method: "DELETE" });
export function streamGoal(payload: unknown, signal?: AbortSignal) {
  return fetch("/api/goal", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}
export const compactSessionApi = (session_id: string, instructions = "") =>
  postJson(`/api/sessions/${encodeURIComponent(session_id)}/compact`, { instructions });
export const makeTempDirApi = () => postJson<{ path: string }>("/api/fs/temp", {});
export const createProfileApi = (body: unknown) => postJson("/api/profile", body);
export const updateProfileApi = (name: string, body: unknown) => putJson(`/api/profile/${encodeURIComponent(name)}`, body);
export const deleteProfileApi = (name: string) => request(`/api/profile/${encodeURIComponent(name)}`, { method: "DELETE" });
/** Lite: rounds, calls and numbers, no bodies (`fetchTraceCallBody` loads one). */
export const fetchTraceAnalysis = (sessionId: string, recentRounds?: number) =>
  request(`/api/sessions/${sessionId}/trace/analysis?lite=true${recentRounds ? `&recent_rounds=${recentRounds}` : ""}`);
/** Round totals only (time, tokens, cost): what a reply's footer needs. The call
 *  lists are most of the payload on a long session and the chat never shows them. */
export type TraceRound = {
  /** uuid of the last log row of the reply bubble this round produced. */
  replyUuid: string;
  compaction?: boolean;
  inFlight?: boolean;
  model?: string | null;
  provider?: string | null;
  models?: string[];
  durationMs: number;
  llmMs: number;
  requests?: number;
  tokens: {
    prompt: number;
    output: number;
    cacheRead: number;
    cacheWrite?: number;
    cacheHitPercent: number | null;
  };
  costUsd: number | null;
  subagentUsage?: SubagentTurnUsage[];
};
export const fetchTraceRounds = (sessionId: string, recentRounds = 80) =>
  request<{ rounds: TraceRound[]; meta?: { model?: unknown } }>(
    `/api/sessions/${sessionId}/trace/analysis?lite=true&calls=false${recentRounds ? `&recent_rounds=${recentRounds}` : ""}`,
  );
export const fetchTraceCallBody = (sessionId: string, index: number, signal?: AbortSignal) =>
  request(`/api/sessions/${sessionId}/trace/calls/${index}`, { signal });
export const searchTraceCalls = (sessionId: string, q: string, signal?: AbortSignal) =>
  request<{ indices: number[] }>(`/api/sessions/${sessionId}/trace/search?q=${encodeURIComponent(q)}`, { signal });
export const fetchSessionUsage = (sessionId: string) => request(`/api/sessions/${sessionId}/usage`);
export type TraceEventsPage = {
  session_id: string;
  offset: number;
  limit: number;
  total: number;
  events: any[];
  has_more?: boolean;
  next_before?: number;
  has_newer?: boolean;
  next_after?: number;
  older_turns?: number;
  interrupted?: boolean;
};
export const fetchTraceEvents = (sessionId: string, offset = 0, limit = 200) =>
  request<TraceEventsPage>(`/api/sessions/${sessionId}/trace/events?offset=${offset}&limit=${limit}`);
export const fetchTraceTurnPage = (sessionId: string, turns: number, before?: number, includeTurn?: number) =>
  request<TraceEventsPage>(
    `/api/sessions/${sessionId}/trace/events?turns=${turns}&projected=true${before != null ? `&before=${before}` : ""}`
      + (includeTurn != null ? `&include_turn=${includeTurn}` : ""),
  );
export const fetchTraceTurnPageAfter = (sessionId: string, turns: number, after: number) =>
  request<TraceEventsPage>(
    `/api/sessions/${sessionId}/trace/events?turns=${turns}&projected=true&after=${after}`,
  );
export const fetchTraceTurnWindow = (sessionId: string, turns: number, aroundTurn: number) =>
  request<TraceEventsPage>(
    `/api/sessions/${sessionId}/trace/events?turns=${turns}&projected=true&around_turn=${aroundTurn}`,
  );
export type TurnOutlineItem = {
  turn: number;
  query: string;
  answer: string;
};
export const fetchTraceOutline = (sessionId: string) =>
  request<{ session_id: string; turns: TurnOutlineItem[] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/trace/outline`,
  );
export type ShareCapabilities = {
  cos_enabled: boolean;
  pages_open_in_browser: boolean;
};
export type SharePublishResult = {
  url: string;
  title: string;
  pages_open_in_browser: boolean;
};
export const fetchShareCapabilities = () =>
  request<ShareCapabilities>("/api/share/capabilities");
export const publishShareHtml = (html: string, title: string) =>
  postJson<SharePublishResult>("/api/share/publish", { html, title });

export type WorkspaceScope = { root: string; session_id: string; binding: string };
export type WorkspaceTarget = string | WorkspaceScope;

function workspaceParams(target: WorkspaceTarget): Record<string, string> {
  return typeof target === "string" ? { root: target } : { session_id: target.session_id, binding: target.binding };
}

const workspaceScopeFlights = new Map<string, Promise<ApiResult<WorkspaceScope>>>();
export function fetchWorkspaceScope(session_id: string) {
  const existing = workspaceScopeFlights.get(session_id);
  if (existing) return existing;
  const flight = request<WorkspaceScope>(`/api/workspace/scope?${new URLSearchParams({ session_id })}`)
    .finally(() => { workspaceScopeFlights.delete(session_id); });
  workspaceScopeFlights.set(session_id, flight);
  return flight;
}
export const bindWorkspaceDraft = (session_id: string, root: string) =>
  postJson<WorkspaceScope>("/api/workspace/scope", { session_id, root });

export function workspaceContentUrl(target: WorkspaceTarget, path: string, download = false) {
  const q = new URLSearchParams({ ...workspaceParams(target), path });
  if (download) q.set("download", "1");
  return `/api/workspace/content?${q.toString()}`;
}

export const fetchWorkspaceFiles = (target: WorkspaceTarget, path: string, signal?: AbortSignal) =>
  request(`/api/workspace/files?${new URLSearchParams({ ...workspaceParams(target), path })}`, { signal });

export const searchWorkspaceFiles = (scope: WorkspaceScope, q: string, signal: AbortSignal) =>
  request<{ paths: string[]; truncated: boolean }>(
    `/api/workspace/search?${new URLSearchParams({ ...workspaceParams(scope), q })}`, { signal },
  );

export type WorkspacePreviewData = {
  name: string;
  content: string;
  truncated: boolean;
  limit: number;
  mtime_ns?: string;
};

export const fetchWorkspacePreview = (target: WorkspaceTarget, path: string) =>
  request<WorkspacePreviewData>(`${workspaceContentUrl(target, path)}&preview=1`, { cache: "no-store" });

export type WorkspaceSaveData = {
  status: string;
  path: string;
  size: number;
  mtime_ns: string;
};

export const saveWorkspaceFile = (
  target: WorkspaceTarget,
  path: string,
  content: string,
  expectedMtimeNs?: string,
) =>
  putJson<WorkspaceSaveData>("/api/workspace/content", {
    ...workspaceParams(target),
    path,
    content,
    ...(expectedMtimeNs !== undefined ? { expected_mtime_ns: expectedMtimeNs } : {}),
  });

export type TerminalInfo = {
  id: string; session_id: string; cwd: string; shell: string;
  cols: number; rows: number; created_at: number; exited: boolean; exit_code: number | null;
};
export const fetchTerminals = () => request<{ terminals: TerminalInfo[] }>("/api/terminals");
export const createTerminal = (body: { cwd: string; session_id: string; cols?: number; rows?: number }) =>
  postJson<TerminalInfo>("/api/terminals", body);
export const closeTerminal = (id: string) =>
  request(`/api/terminals/${encodeURIComponent(id)}`, { method: "DELETE" });

export const statWorkspaceFiles = (target: WorkspaceTarget, paths: string[]) =>
  postJson<{ existing: string[] }>("/api/workspace/stat", { ...workspaceParams(target), paths });

export const resolveWorkspacePath = (target: WorkspaceTarget, path: string) => {
  const params = new URLSearchParams({ path });
  for (const [k, v] of Object.entries(workspaceParams(target))) {
    if (v !== undefined) params.set(k, v);
  }
  return request<{ resolved: string | null; candidates: string[] }>(`/api/workspace/resolve?${params.toString()}`);
};

export async function uploadWorkspaceFile(file: File, target: WorkspaceTarget, dir: string) {
  const fd = new FormData();
  fd.append("file", file);
  for (const [key, value] of Object.entries(workspaceParams(target))) {
    if (value !== undefined) fd.append(key, value);
  }
  fd.append("path", dir);
  return request("/api/workspace/upload", {
    method: "POST",
    body: fd,
    headers: { [CLIENT_HEADER]: "web" },
  });
}

export function streamChat(payload: unknown, signal?: AbortSignal) {
  return fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

export const createChatRunApi = (body: unknown) =>
  postJson<{ run_id: string; session_id: string; status: string; kind: string; seq: number }>(
    "/api/chat/runs", body,
  );

export function runEvents(runId: string, after = 0, signal?: AbortSignal, afterTool = "") {
  const qs = new URLSearchParams({ after: String(after) });
  if (afterTool) qs.set("after_tool", afterTool);
  return fetch(
    `/api/chat/runs/${encodeURIComponent(runId)}/events?${qs.toString()}`,
    { signal },
  );
}

export type ActiveRunInfo = {
  run_id: string;
  session_id: string;
  status: string;
  kind: string;
  seq: number;
  first_seq?: number;
  started_at_ms?: number;
  /** What the person typed (image markers already cut by the gateway). */
  user_message?: string;
  /** Stored picture names sent with the turn. */
  user_images?: string[];
  /** Stored voice recording names sent with the turn. */
  user_audios?: string[];
  /** Voice-to-text transcripts attached to the turn. */
  user_transcripts?: string[];
  cron_job?: { id: string; name: string };
  automated_message?: string;
};

export const fetchActiveRun = (sessionId: string) =>
  request<{ run: ActiveRunInfo | null }>(
    `/api/chat/runs/active?session_id=${encodeURIComponent(sessionId)}`,
  );

export const fetchSessionsPulse = () =>
  request<{ ver: number }>("/api/sessions/pulse");

export const cancelRunApi = (runId: string) =>
  postJson<{ status: string; cancelled: boolean; run_id?: string }>(
    `/api/chat/runs/${encodeURIComponent(runId)}/cancel`, {},
  );

export function attachChatStream(sessionId: string, signal?: AbortSignal, after = 0) {
  return fetch(
    `/api/chat/stream/${encodeURIComponent(sessionId)}?after=${after}`,
    { signal },
  );
}

export const setSessionApprovalMode = (
  sessionId: string,
  approval_mode: "read-only" | "auto" | "allow-all",
) =>
  postJson<{ session_id: string; approval_mode: string }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/approval_mode`,
    { approval_mode },
  );

export const postSessionApproval = (
  sessionId: string,
  toolCallId: string,
  decision: "allow" | "allow_prefix" | "deny" | "deny_prefix",
) =>
  postJson<{ ok?: boolean; tool_call_id?: string; decision?: string }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/approvals/${encodeURIComponent(toolCallId)}`,
    { decision },
  );

const sessionQuestionUrl = (sessionId: string, questionId: string) =>
  `/api/sessions/${encodeURIComponent(sessionId)}/questions/${encodeURIComponent(questionId)}`;

export const postSessionAnswer = (sessionId: string, questionId: string, answer: import("./lib/questionComposer").QuestionAnswer) =>
  postJson<{ status?: string }>(
    sessionQuestionUrl(sessionId, questionId),
    { answer },
  );

export const engageSessionQuestion = (sessionId: string, questionId: string) =>
  postJson<{ status?: string }>(`${sessionQuestionUrl(sessionId, questionId)}/engage`, {});

export const cancelChatApi = (session_id: string) =>
  postJson<{ status?: string; cancelled: boolean }>("/api/chat/cancel", { session_id, message: "" });

export const steerChatApi = (
  session_id: string,
  message: string,
  images: { mime: string; data: string }[] = [],
  steer_id = "",
) => postJson<{ accepted: boolean }>("/api/chat/steer", { session_id, message, images, steer_id });

export const takeSteerApi = (session_id: string) =>
  postJson<{ messages: string[] }>("/api/chat/steer/take", { session_id, message: "" });

export type AgentsMdDoc = {
  content: string;
  path: string;
  empty_template: boolean;
  user_id: string;
};

export type MemoryEntry = {
  title: string;
  filename: string;
  hook: string;
};

export type MemoryIndexDoc = {
  builtin_memory?: boolean;
  auto_extract: boolean;
  index_path: string;
  entries: MemoryEntry[];
  user_id: string;
};

export type MemoryEntryDoc = {
  filename: string;
  title: string;
  hook: string;
  content: string;
  origin_work_dir: string;
  path: string;
  user_id: string;
};

export const fetchUserAgentsMd = () => request<AgentsMdDoc>("/api/user_agents_md");
export const saveUserAgentsMd = (content: string) =>
  putJson<AgentsMdDoc>("/api/user_agents_md", { content });
export const fetchMemoryIndex = () => request<MemoryIndexDoc>("/api/memory");
export const fetchMemoryEntry = (filename: string) =>
  request<MemoryEntryDoc>(`/api/memory/entry?filename=${encodeURIComponent(filename)}`);

export type GitFileChange = { path: string; status: string; added: number; removed: number };
export type GitStatus = {
  root: string;
  branch: string;
  upstream: string;
  ahead: number;
  behind: number;
  changed: string[];
  ignored: string[];
  changes?: GitFileChange[];
};
export type GitBranchEntry = { name: string; current: boolean };
export type GitBranchesResult = {
  root: string;
  current: string;
  defaultBranch: string;
  branches: GitBranchEntry[];
};
export const gitStatusApi = (cwd: string, files: string[]) => postJson<GitStatus>("/api/git/status", { cwd, files });
export const gitDiffApi = (cwd: string, files: string[] = []) =>
  postJson<{ root: string; diff: string }>("/api/git/diff", { cwd, files });
export const gitBranchesApi = (cwd: string) => postJson<GitBranchesResult>("/api/git/branches", { cwd });
export const gitCheckoutApi = (cwd: string, branch: string) =>
  postJson<{ root: string; branch: string }>("/api/git/checkout", { cwd, branch });
export const gitBranchDiffApi = (cwd: string, branch = "", base = "") =>
  postJson<{ root: string; branch: string; base: string; diff: string }>("/api/git/branch_diff", { cwd, branch, base });
export const gitMessageApi = (cwd: string, files: string[]) => postJson<{ message: string }>("/api/git/message", { cwd, files });
export const gitCommitApi = (cwd: string, files: string[], message: string, push: boolean) =>
  postJson<{ sha: string; files: string[]; pushed: boolean; pushError?: string }>("/api/git/commit", { cwd, files, message, push });

export type GitPrStatus = {
  root: string;
  branch: string;
  base: string;
  upstream: string;
  ahead: number;
  ghInstalled: boolean;
  hasTemplate: boolean;
  existingPr: { url: string; number?: number; title: string; state: string } | null;
};
export type GitPrDraft = { title: string; body: string; base: string; branch: string; hasTemplate: boolean };
export type GitPrCreateResult = { url: string; branch: string; base: string; draft: boolean };
export const gitPrStatusApi = (cwd: string) => postJson<GitPrStatus>("/api/git/pr/status", { cwd });
export const gitPrDraftApi = (cwd: string, base = "") => postJson<GitPrDraft>("/api/git/pr/draft", { cwd, base });
export const gitPrCreateApi = (cwd: string, title: string, body: string, base = "", draft = false) =>
  postJson<GitPrCreateResult>("/api/git/pr/create", { cwd, title, body, base, draft });

export type WorktreeEntry = {
  name: string;
  path: string;
  branch: string;
  head: string;
  is_main: boolean;
  exists: boolean;
  locked: boolean;
  lock_reason: string;
  describe: string;
};

export type WorktreeState = {
  work_dir: string;
  worktrees: WorktreeEntry[];
  status: string;
  output?: string;
};

export const getWorktrees = (sessionId: string, workDir?: string) => {
  const params = new URLSearchParams({ session_id: sessionId });
  if (workDir) params.set("work_dir", workDir);
  return request<WorktreeState>(`/api/worktrees?${params.toString()}`);
};

export const postWorktree = (
  sessionId: string,
  action: "status" | "new" | "bind" | "merge" | "remove",
  name = "",
  base = "",
  workDir = "",
) => postJson<{ ok: boolean; output: string; work_dir: string }>("/api/worktrees", {
  session_id: sessionId,
  action,
  name,
  base,
  work_dir: workDir,
});
