import * as api from "./api";
import { normalizeApprovalMode } from "./lib/approvalMode";
import { applyLang, getStrings } from "./i18n";
import { FONT_SIZE_SPECS, normalizeFontSize } from "./lib/fontSize";
import { applyFontSizes, applyTheme, getState, setState, showToast, writeLastSessionId } from "./store";

/** Server-owned state loaders, shared by the chat page and every panel so a
 *  mutation can refresh its own list without reaching into a component. */

export async function loadStatus() {
  const { ok, data } = await api.fetchStatus();
  if (!ok || !data) return;
  setState({
    serverModel: data.model || "-",
    serverModelName: data.model_name || "",
    serverProvider: data.model_provider || "",
    serverDir: data.base_dir || "",
    serverHome: data.home_dir || "",
    serverPlatform: data.platform || "",
    serverVersion: data.version || "",
    serverConfigPath: data.config_path || "",
    serverProfile: data.active_profile || "",
    serverReasoningEffort: (data.tuning?.wire_api === "responses" ? data.tuning.reasoning : data.tuning?.reasoning_effort) || "",
    serverContextWindow: data.context_window || getState().serverContextWindow,
    serverSupportsImages: !!data.supports_images,
    serverMediaModel: data.media_model || "",
  });
}

export async function loadUpdateCheck(force = false) {
  const { ok, data } = await api.fetchUpdateCheck(force);
  if (!ok || !data) return;
  setState({
    serverVersion: data.current_version || getState().serverVersion,
    latestVersion: data.latest_version || "",
    updateAvailable: !!data.update_available,
  });
}

export async function triggerUpdateOrCheck() {
  const s = getState();
  if (s.updateBusy !== "idle") return;
  const S = getStrings();
  if (!s.updateAvailable) {
    setState({ updateBusy: "checking" });
    await loadUpdateCheck(true);
    setState({ updateBusy: "idle" });
    const next = getState();
    if (next.updateAvailable && next.latestVersion) {
      showToast(S.nav.updateFound(next.latestVersion), 3000);
    } else {
      showToast(S.nav.alreadyLatest(next.serverVersion || "-"), 2200);
    }
    return;
  }
  setState({ updateBusy: "updating" });
  const { ok, data } = await api.applyUpdateApi();
  if (!ok || !data) {
    setState({ updateBusy: "idle" });
    showToast((data as any)?.detail || S.nav.updateFailed, 3500);
    return;
  }
  if (data.restarting) {
    showToast(S.nav.updateRestarting(data.version), 6000);
    await new Promise((r) => setTimeout(r, 900));
    let seenDown = false;
    const deadline = Date.now() + 45_000;
    while (Date.now() < deadline) {
      const h = await api.fetchHealth();
      if (h.ok) {
        const newVer = h.data?.version;
        const versionChanged = Boolean(data.version && newVer && newVer === data.version && data.version !== data.previous_version);
        if (seenDown || versionChanged) {
          window.location.reload();
          return;
        }
      } else {
        seenDown = true;
      }
      await new Promise((r) => setTimeout(r, 800));
    }
    setState({ updateBusy: "idle" });
    window.location.reload();
    return;
  }
  setState({
    serverVersion: data.version || s.serverVersion,
    updateAvailable: false,
    updateBusy: "idle",
  });
  showToast(S.nav.updateDone(data.version || s.latestVersion), 3000);
}

export async function loadAuthStatus() {
  const { ok, data } = await api.fetchAuthStatus();
  if (!ok || !data) return;
  setState({
    passwordSet: !!data.password_set,
    passwordIsInitial: !!data.password_is_initial,
    accountId: data.user_id || data.default_account_id || "default",
    defaultAccountId: data.default_account_id || "default",
    sessionVia: data.via || "",
    // The server owns the minimum: a number hardcoded here would go stale the
    // day it moves and the only symptom is a form that rejects what the API
    // accepts (or worse, the reverse).
    minPasswordLength: data.min_password_length || 6,
  });
}

export async function loadPrefs() {
  const { ok, data } = await api.fetchPrefs();
  if (!ok || !data) return;
  if (data.theme) {
    localStorage.setItem("ag_theme", data.theme);
    applyTheme(data.theme);
    setState({ theme: data.theme });
  }
  if (data.lang === "zh" || data.lang === "en") {
    localStorage.setItem("ag_lang", data.lang);
    applyLang(data.lang);
    setState({ lang: data.lang });
  }
  if (data.approval_mode) {
    const mode = normalizeApprovalMode(data.approval_mode);
    localStorage.setItem("ag_approval", mode);
    setState({ selectedApprovalMode: mode });
  }
  if (data.last_session_id) writeLastSessionId(data.last_session_id, false);
  if (typeof data.font_size === "number") {
    const px = normalizeFontSize("text", data.font_size);
    localStorage.setItem(FONT_SIZE_SPECS.text.storageKey, String(px));
    setState({ fontSize: px });
  }
  if (typeof data.code_font_size === "number") {
    const px = normalizeFontSize("code", data.code_font_size);
    localStorage.setItem(FONT_SIZE_SPECS.code.storageKey, String(px));
    setState({ codeFontSize: px });
  }
  if (typeof data.terminal_font_size === "number") {
    const px = normalizeFontSize("terminal", data.terminal_font_size);
    localStorage.setItem(FONT_SIZE_SPECS.terminal.storageKey, String(px));
    setState({ terminalFontSize: px });
  }
  applyFontSizes();
  setState({ showCliSessions: data.show_cli_sessions !== false });
  if (typeof data.show_cost === "boolean") {
    localStorage.setItem("ag_show_cost", data.show_cost ? "1" : "0");
    setState({ showCost: data.show_cost });
  }
  setState({ workspaces: Array.isArray(data.workspaces) ? data.workspaces : [] });
}

export async function loadProfiles() {
  const { ok, data } = await api.fetchProfiles();
  if (ok && data) setState({ profilesData: data });
}

export async function loadProviders() {
  const { ok, data } = await api.fetchProviders();
  if (ok && data?.providers) setState({ providers: data.providers });
}

let pluginsFlight: Promise<void> | null = null;

export async function loadPlugins() {
  if (pluginsFlight) return pluginsFlight;
  pluginsFlight = (async () => {
    const [tools, skills, mcp, cli] = await Promise.all([
      api.fetchTools(), api.fetchSkills(), api.fetchMcpServers(), api.fetchCliTools(),
    ]);
    setState({
      pluginsData: {
        tools: tools.data?.tools || [],
        skills: skills.data?.skills || [],
        mcpServers: mcp.data?.servers || [],
        cliTools: cli.data?.tools || [],
      },
    });
  })().finally(() => {
    pluginsFlight = null;
  });
  return pluginsFlight;
}

export async function loadCronJobs() {
  const { ok, data } = await api.fetchCronJobs();
  if (ok && data) setState({ cronJobs: data.jobs || [] });
}

export async function loadDirHistory() {
  const { ok, data } = await api.fetchDirHistory();
  if (ok && data?.history) setState({ dirHistory: data.history });
}

export async function browseDir(path: string) {
  const { ok, data } = await api.fetchFsBrowse(path);
  if (!ok || !data) return false;
  setState({ dirBrowse: { open: true, path: data.path, parent: data.parent, dirs: data.dirs || [] } });
  return true;
}
