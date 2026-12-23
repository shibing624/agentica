import { useEffect, useRef, useState } from "react";
import * as api from "../api";
import { loadPlugins } from "../data";
import { getStrings, useStrings, type Strings } from "../i18n";
import { IconClose, IconPlug } from "../icons";
import {
  askConfirm, emptyMcpForm, emptySkillForm, getState, setState, showToast,
  useAppState, type McpForm, type SkillForm,
} from "../store";

const TABS: Array<[string, (S: Strings) => string]> = [
  ["skills", (S) => S.plugins.tabSkills],
  ["tools", (S) => S.plugins.tabTools],
];

const SKILL_GROUPS: Array<[string, (S: Strings) => string]> = [
  ["bundled", (S) => S.plugins.groupBundled],
  ["project", (S) => S.plugins.groupProject],
  ["user", (S) => S.plugins.groupUser],
];

function patchSkill(p: Partial<SkillForm>) {
  const f = getState().skillForm;
  if (f) setState({ skillForm: { ...f, ...p } });
}

function patchMcp(p: Partial<McpForm>) {
  const f = getState().mcpForm;
  if (f) setState({ mcpForm: { ...f, ...p } });
}

async function editSkill(name: string) {
  const { ok, data } = await api.fetchSkillDetail(name);
  if (!ok || !data) { showToast(getStrings().plugins.readSkillFailed, 2500); return; }
  setState({
    skillForm: {
      name: (data as any).name || name,
      editing: true,
      description: (data as any).description || "",
      trigger: (data as any).trigger || "",
      content: (data as any).content || "",
    },
  });
}

async function saveSkill() {
  const f = getState().skillForm;
  if (!f) return;
  const S = getStrings();
  if (!f.name.trim() || !f.description.trim()) {
    showToast(S.plugins.skillRequired, 2500);
    return;
  }
  const body = {
    name: f.name.trim(),
    description: f.description.trim(),
    trigger: f.trigger.trim() || undefined,
    content: f.content,
  };
  const res = f.editing
    ? await api.updateSkillApi(f.name.trim(), { description: body.description, trigger: body.trigger, content: body.content })
    : await api.createSkillApi(body);
  if (!res.ok) { showToast((res.data as any)?.detail || S.common.saveFailed, 3000); return; }
  setState({ skillForm: null });
  await loadPlugins();
  showToast(f.editing ? S.plugins.skillUpdated : S.plugins.skillCreated);
}

function removeSkill(name: string) {
  const S = getStrings();
  askConfirm({
    title: S.plugins.removeSkill,
    msg: S.plugins.removeSkillMsg(name),
    onOk: async () => {
      const { ok, data } = await api.deleteSkillApi(name);
      if (!ok) { showToast((data as any)?.detail || S.common.deleteFailed, 3000); return; }
      await loadPlugins();
      showToast(S.plugins.skillDeleted);
    },
  });
}

async function saveMcp() {
  const f = getState().mcpForm;
  if (!f) return;
  const S = getStrings();
  const name = f.name.trim();
  if (!name) { showToast(S.plugins.mcpNameRequired, 2500); return; }
  if (f.kind === "stdio" && !f.command.trim()) { showToast(S.plugins.mcpNeedsCommand, 2500); return; }
  if (f.kind === "sse" && !f.url.trim()) { showToast(S.plugins.mcpNeedsUrl, 2500); return; }
  const env: Record<string, string> = {};
  for (const row of f.envRows) if (row.key.trim()) env[row.key.trim()] = row.value;
  const body: Record<string, unknown> = { name };
  if (f.kind === "stdio") {
    body.command = f.command.trim();
    body.args = f.args.trim() ? f.args.trim().split(/\s+/) : [];
  } else {
    body.url = f.url.trim();
  }
  if (Object.keys(env).length) body.env = env;
  if (f.deferLoading) body.defer_loading = true;
  const { ok, data } = await api.createMcpServerApi(body);
  if (!ok) { showToast((data as any)?.detail || S.plugins.addFailed, 3000); return; }
  setState({ mcpForm: null });
  await loadPlugins();
  showToast(S.plugins.mcpAdded);
}

function removeMcp(name: string) {
  const S = getStrings();
  askConfirm({
    title: S.plugins.removeMcp,
    msg: S.plugins.removeMcpMsg(name),
    okLabel: S.common.remove,
    onOk: async () => {
      const { ok, data } = await api.deleteMcpServerApi(name);
      if (!ok) { showToast((data as any)?.detail || S.plugins.removeFailed, 3000); return; }
      await loadPlugins();
      showToast(S.plugins.removed);
    },
  });
}

function sourceLabel(source: string) {
  if (source === "claude-code") return "Claude Code";
  if (source === "codex") return "Codex";
  return source;
}

export function PluginsPanel() {
  const s = useAppState();
  const S = useStrings();
  const q = s.pluginsSearch.trim().toLowerCase();
  const activeTab = s.pluginsTab === "skills" ? "skills" : "tools";
  const [importOpen, setImportOpen] = useState(false);
  const [importLoading, setImportLoading] = useState(false);
  const [importPreview, setImportPreview] = useState<{ servers: any[]; errors: any[] } | null>(null);
  const [importSelected, setImportSelected] = useState<string[]>([]);
  const [importDefer, setImportDefer] = useState(false);

  // Skill Hub install panel
  const [hubOpen, setHubOpen] = useState(false);
  const [hubQuery, setHubQuery] = useState("");
  const [hubLoading, setHubLoading] = useState(false);
  const [hubResults, setHubResults] = useState<api.SkillHubItem[] | null>(null);
  const [hubBusyId, setHubBusyId] = useState("");
  // ZIP upload
  const zipInputRef = useRef<HTMLInputElement | null>(null);
  const [zipBusy, setZipBusy] = useState(false);

  const openImportPreview = async () => {
    setImportOpen(true);
    setImportLoading(true);
    const { ok, data } = await api.previewMcpImportApi();
    setImportLoading(false);
    if (!ok || !data) { showToast(S.plugins.mcpImportFailed, 2500); return; }
    const srvs = data.servers || [];
    setImportPreview({ servers: srvs, errors: data.errors || [] });
    const seenNames = new Set<string>();
    const freshKeys: string[] = [];
    for (const srv of srvs) {
      if (srv.already_exists || seenNames.has(srv.name)) continue;
      seenNames.add(srv.name);
      freshKeys.push(`${srv.source}:${srv.name}`);
    }
    setImportSelected(freshKeys);
    setImportDefer(freshKeys.length >= 3);
  };

  useEffect(() => {
    const onToggle = () => {
      if (importOpen) setImportOpen(false);
      else void openImportPreview();
    };
    window.addEventListener("ag:mcp-import-toggle", onToggle);
    return () => window.removeEventListener("ag:mcp-import-toggle", onToggle);
  }, [importOpen]);

  const runImport = async () => {
    if (!importSelected.length) return;
    setImportLoading(true);
    const bySource = new Map<string, string[]>();
    for (const key of importSelected) {
      const idx = key.indexOf(":");
      const src = idx > 0 ? key.slice(0, idx) : "";
      const name = idx > 0 ? key.slice(idx + 1) : key;
      if (!src || !name) continue;
      const list = bySource.get(src) || [];
      list.push(name);
      bySource.set(src, list);
    }
    let totalImported = 0;
    for (const [src, names] of bySource.entries()) {
      const { ok, data } = await api.importMcpServersApi({
        sources: [src],
        names,
        defer_loading: importDefer,
      });
      if (!ok || !data) {
        setImportLoading(false);
        showToast(S.plugins.mcpImportFailed, 2500);
        return;
      }
      totalImported += (data.imported || []).length;
    }
    setImportLoading(false);
    setImportOpen(false);
    await loadPlugins();
    showToast(S.plugins.mcpImportedCount(totalImported));
  };

  const toggleMcpDefer = async (name: string, next: boolean) => {
    const { ok, data } = await api.updateMcpServerApi(name, { defer_loading: next });
    if (!ok) { showToast((data as any)?.detail || S.common.saveFailed, 2500); return; }
    await loadPlugins();
    showToast(S.plugins.mcpDeferUpdated);
  };

  const runHubSearch = async () => {
    const text = hubQuery.trim();
    if (!text) { setHubResults([]); return; }
    setHubLoading(true);
    const { ok, data } = await api.searchSkillHubApi(text);
    setHubLoading(false);
    if (!ok || !data) { showToast(S.plugins.hubSearchFailed, 2500); return; }
    setHubResults(data.results || []);
  };

  const installHubSkill = async (item: api.SkillHubItem) => {
    setHubBusyId(item.identifier);
    const { ok, data } = await api.installHubSkillApi(item.identifier);
    setHubBusyId("");
    if (!ok) {
      const detail = String((data as any)?.detail || S.plugins.hubInstallFailed);
      if (detail.includes("Dangerous patterns")) {
        askConfirm({
          title: S.plugins.hubInstall,
          msg: detail,
          okLabel: S.plugins.hubInstall,
          onOk: async () => {
            const forced = await api.installHubSkillApi(item.identifier, true);
            if (!forced.ok) { showToast((forced.data as any)?.detail || S.plugins.hubInstallFailed, 3500); return; }
            await loadPlugins();
            showToast(S.plugins.hubInstalled(item.name));
          },
        });
        return;
      }
      showToast(detail, 3500);
      return;
    }
    await loadPlugins();
    showToast(S.plugins.hubInstalled(item.name));
  };

  const onZipPicked = async (file: File | null) => {
    if (!file) return;
    setZipBusy(true);
    const { ok, data } = await api.uploadSkillZipApi(file);
    setZipBusy(false);
    if (zipInputRef.current) zipInputRef.current.value = "";
    if (!ok || !data) {
      showToast((data as any)?.detail || S.plugins.zipUploadFailed, 3500);
      return;
    }
    await loadPlugins();
    showToast(S.plugins.zipUploaded(data.name || file.name));
  };

  const match = (t: any) =>
    !q || (t.name || "").toLowerCase().includes(q) || (t.description || "").toLowerCase().includes(q);
  const skills = (s.pluginsData.skills || []).filter(match);
  const tools = (s.pluginsData.tools || []).filter(match);
  const servers = (s.pluginsData.mcpServers || []).filter(match);
  const cliTools = (s.pluginsData.cliTools || []).filter(match);
  const countFor = (id: string) => id === "skills"
    ? (s.pluginsData.skills || []).length
    : (s.pluginsData.tools || []).length + (s.pluginsData.mcpServers || []).length + (s.pluginsData.cliTools || []).length;

  const groupedSkills = SKILL_GROUPS.map(([group, label]) => ({
    group,
    label: label(S),
    rows: skills.filter((t: any) => (t.group || (t.location === "bundled" ? "bundled" : "user")) === group),
  })).filter((g) => g.rows.length > 0);

  return (
    <div className="plugins-panel">
      <div className="plugins-tabs">
        {TABS.map(([id, label]) => (
          <button
            key={id}
            className={"plugins-tab" + (activeTab === id ? " active" : "")}
            onClick={() => setState({ pluginsTab: id })}
          >
            {label(S)}
            <span className="plugin-badge">{countFor(id)}</span>
          </button>
        ))}
        <input
          className="plugins-search"
          placeholder={S.plugins.searchPlaceholder}
          value={s.pluginsSearch}
          onChange={(e) => setState({ pluginsSearch: e.target.value })}
        />
      </div>
      <div className="plugins-body">
        {activeTab === "skills" && (
          <>
            <div className="plugins-actions">
              <button className="dp-btn" onClick={() => setHubOpen((v) => !v)}>{S.plugins.skillHub}</button>
              <button className="dp-btn" disabled={zipBusy} onClick={() => zipInputRef.current?.click()}>
                {zipBusy ? S.common.loading : S.plugins.uploadZip}
              </button>
              <button className="settings-new-btn" onClick={() => setState({ skillForm: emptySkillForm() })}>
                {S.plugins.newSkill}
              </button>
              <input
                ref={zipInputRef}
                type="file"
                accept=".zip,application/zip"
                hidden
                onChange={(e) => void onZipPicked(e.target.files?.[0] || null)}
              />
            </div>
            {hubOpen && (
              <div className="settings-form hub-box">
                <div className="hub-search-row">
                  <input
                    className="pf-input"
                    placeholder={S.plugins.hubPlaceholder}
                    value={hubQuery}
                    onChange={(e) => setHubQuery(e.target.value)}
                    onKeyDown={(e) => { if (e.key === "Enter") void runHubSearch(); }}
                  />
                  <button className="dp-btn primary" disabled={hubLoading} onClick={() => void runHubSearch()}>
                    {hubLoading ? S.common.loading : S.plugins.hubSearch}
                  </button>
                </div>
                {hubResults === null && <div className="settings-empty">{S.plugins.hubSearchEmpty}</div>}
                {hubResults !== null && !hubLoading && !hubResults.length && (
                  <div className="settings-empty">{S.plugins.hubNoResults}</div>
                )}
                {hubResults && hubResults.length > 0 && (
                  <div className="plugin-list hub-list">
                    {hubResults.map((item) => (
                      <div className="plugin-row" key={item.identifier}>
                        <div className="plugin-row-main">
                          <div className="plugin-row-title">
                            {item.name}
                            <span className="plugin-badge loc">{item.source}</span>
                            {item.trust_level && <span className="plugin-badge">{item.trust_level}</span>}
                          </div>
                          <div className="plugin-row-desc">{item.description}</div>
                        </div>
                        <div className="plugin-row-actions">
                          <button
                            className="cron-act"
                            disabled={hubBusyId === item.identifier}
                            onClick={() => void installHubSkill(item)}
                          >
                            {hubBusyId === item.identifier ? S.plugins.hubInstalling : S.plugins.hubInstall}
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
            {s.skillForm && <SkillFormView />}
            {!skills.length && <div className="settings-empty">{S.plugins.noSkills}</div>}
            {groupedSkills.map(({ group, label, rows }) => (
              <div className="plugins-group" key={group}>
                <div className="plugins-subhead">
                  {label}
                  <span className="plugin-badge">{rows.length}</span>
                </div>
                <div className="plugin-list">
                  {rows.map((t: any) => (
                    <div key={t.name} className="plugin-row">
                      <div className="plugin-row-main">
                        <div className="plugin-row-title">
                          {t.name}
                          {t.trigger && <code className="plugin-trigger">{t.trigger}</code>}
                          {group === "bundled" && <span className="plugin-badge">{S.plugins.bundledBadge}</span>}
                          <span className="plugin-loc">{t.location}</span>
                        </div>
                        <div className="plugin-row-desc">{t.description}</div>
                      </div>
                      <div className="plugin-row-actions">
                        {t.editable ? (
                          <>
                            <button className="cron-act" onClick={() => void editSkill(t.name)}>{S.common.edit}</button>
                            <button className="cron-act danger" onClick={() => removeSkill(t.name)}>{S.common.delete}</button>
                          </>
                        ) : group === "bundled" ? (
                          <span className="plugin-readonly">{S.plugins.readOnly}</span>
                        ) : (
                          <span className="plugin-readonly">{S.plugins.readOnly}</span>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </>
        )}

        {activeTab === "tools" && (
          <>
            <div className="plugins-group">
              <div className="plugins-subhead">
                {S.plugins.sectionBuiltinTools}
                <span className="plugin-badge">{tools.length}</span>
                <span className="plugins-subhead-hint">{S.plugins.sectionBuiltinToolsHint}</span>
              </div>
              <div className="plugin-list">
                {!tools.length && <div className="settings-empty">{S.plugins.noTools}</div>}
                {tools.map((t: any) => (
                  <div key={t.name} className="plugin-row readonly">
                    <div className="plugin-row-main">
                      <div className="plugin-row-title">
                        {t.name}
                        {t.tool_group && <span className="plugin-loc">{t.tool_group}</span>}
                        {t.is_read_only && <span className="plugin-loc ro">{S.plugins.readOnly}</span>}
                      </div>
                      <div className="plugin-row-desc">{t.description}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="plugins-group">
              <div className="plugins-subhead">
                {S.plugins.sectionMcp}
                <span className="plugin-badge">{servers.length}</span>
                <div className="plugins-subhead-actions">
                  <button className="cron-act" onClick={() => window.dispatchEvent(new CustomEvent("ag:mcp-import-toggle"))}>
                    {S.plugins.importMcp}
                  </button>
                  <button className="cron-act" onClick={() => setState({ mcpForm: emptyMcpForm() })}>
                    {S.plugins.addServer}
                  </button>
                </div>
              </div>
              {s.mcpForm && <McpFormView />}
              {importOpen && (
                <div className="settings-form mcp-import-box">
                  <div className="mcp-import-head">
                    <span className="mcp-import-title">
                      <IconPlug />
                      {S.plugins.importMcpTitle}
                    </span>
                    {importPreview && importPreview.servers.length > 0 && (
                      <span className="mcp-import-count">{importSelected.length} / {importPreview.servers.length}</span>
                    )}
                  </div>
                  {importLoading && !importPreview && <div className="settings-empty">{S.common.loading}</div>}
                  {importPreview && (
                    <>
                      {importPreview.servers.length === 0 ? (
                        <div className="settings-empty">{S.plugins.mcpImportEmpty}</div>
                      ) : (
                        <div className="plugin-list mcp-import-list">
                          {importPreview.servers.map((srv: any) => {
                            const rowKey = `${srv.source}:${srv.name}`;
                            const checked = importSelected.includes(rowKey);
                            return (
                              <label
                                key={rowKey}
                                className={"plugin-row mcp-import-row" + (checked ? " on" : "") + (srv.already_exists ? " disabled" : "")}
                              >
                                <input
                                  type="checkbox"
                                  checked={checked}
                                  disabled={srv.already_exists}
                                  onChange={(e) => setImportSelected((prev) =>
                                    e.target.checked ? [...prev, rowKey] : prev.filter((x) => x !== rowKey),
                                  )}
                                />
                                <div className="plugin-row-main">
                                  <div className="plugin-row-title">
                                    {srv.name}
                                    <span className="plugin-badge loc">{sourceLabel(srv.source)}</span>
                                    <span className="plugin-badge">{srv.type}</span>
                                    {srv.already_exists && <span className="plugin-readonly">{S.plugins.mcpAlreadyExists}</span>}
                                  </div>
                                  <div className="plugin-row-desc">
                                    {srv.command ? `${srv.command} ${(srv.args || []).join(" ")}` : srv.url}
                                  </div>
                                </div>
                              </label>
                            );
                          })}
                        </div>
                      )}
                      <div className="mcp-import-foot">
                        <label className="mcp-defer-check">
                          <input type="checkbox" checked={importDefer} onChange={(e) => setImportDefer(e.target.checked)} />
                          <span>{S.plugins.mcpDeferLabel}</span>
                        </label>
                        <div className="pf-actions">
                          <button className="dp-btn" onClick={() => setImportOpen(false)}>{S.common.cancel}</button>
                          <button className="dp-btn primary" disabled={importLoading || !importSelected.length} onClick={() => void runImport()}>
                            {S.plugins.mcpImportRun(importSelected.length)}
                          </button>
                        </div>
                      </div>
                    </>
                  )}
                </div>
              )}
              <div className="plugin-list">
                {!servers.length && <div className="settings-empty">{S.plugins.noServers}</div>}
                {servers.map((t: any) => (
                  <div key={t.name} className="plugin-row">
                    <div className="plugin-row-main">
                      <div className="plugin-row-title">
                        {t.name}
                        <span className="plugin-loc">{t.type}</span>
                        {t.defer_loading && <span className="plugin-loc ro">{S.plugins.mcpDeferBadge}</span>}
                      </div>
                      <div className="plugin-row-desc">
                        {t.command ? `${t.command} ${(t.args || []).join(" ")}` : t.url}
                        {(t.env_keys || []).length ? ` · env: ${(t.env_keys || []).join(", ")}` : ""}
                      </div>
                      {(t.tools || []).length > 0 && (
                        <div className="plugin-row-tools" title={(t.tools || []).join(", ")}>
                          {(t.tools || []).slice(0, 8).join(", ")}
                          {(t.tools || []).length > 8 ? ` +${t.tools.length - 8}` : ""}
                        </div>
                      )}
                    </div>
                    <div className="plugin-row-actions">
                      <button className="cron-act" onClick={() => void toggleMcpDefer(t.name, !t.defer_loading)}>
                        {t.defer_loading ? S.plugins.mcpSetEager : S.plugins.mcpSetDefer}
                      </button>
                      <button className="cron-act danger" onClick={() => removeMcp(t.name)}>{S.common.remove}</button>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <CliToolsSection cliTools={cliTools} />
          </>
        )}
      </div>
    </div>
  );
}

function CliToolsSection({ cliTools }: { cliTools: any[] }) {
  const S = useStrings();
  const [formOpen, setFormOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [command, setCommand] = useState("");
  const [args, setArgs] = useState("");
  const [cliTimeout, setCliTimeout] = useState("");
  const [envRows, setEnvRows] = useState<{ key: string; value: string }[]>([]);

  const reset = () => {
    setFormOpen(false);
    setName(""); setDescription(""); setCommand(""); setArgs(""); setCliTimeout(""); setEnvRows([]);
  };

  const save = async () => {
    if (!name.trim() || !command.trim()) { showToast(S.plugins.cliNameRequired, 2500); return; }
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(name.trim())) { showToast(S.plugins.cliNameInvalid, 2500); return; }
    const env: Record<string, string> = {};
    for (const row of envRows) if (row.key.trim()) env[row.key.trim()] = row.value;
    const body: Record<string, unknown> = {
      name: name.trim(),
      description: description.trim(),
      command: command.trim(),
    };
    if (args.trim()) body.args = args.trim().split(/\s+/);
    if (cliTimeout.trim() && Number(cliTimeout) > 0) body.timeout = Number(cliTimeout);
    if (Object.keys(env).length) body.env = env;
    setBusy(true);
    const { ok, data } = await api.createCliToolApi(body);
    setBusy(false);
    if (!ok) { showToast((data as any)?.detail || S.plugins.addFailed, 3000); return; }
    reset();
    await loadPlugins();
    showToast(S.plugins.cliAdded);
  };

  const remove = (toolName: string) => {
    askConfirm({
      title: S.plugins.removeCli,
      msg: S.plugins.removeCliMsg(toolName),
      okLabel: S.common.remove,
      onOk: async () => {
        const { ok, data } = await api.deleteCliToolApi(toolName);
        if (!ok) { showToast((data as any)?.detail || S.plugins.removeFailed, 3000); return; }
        await loadPlugins();
        showToast(S.plugins.cliRemoved);
      },
    });
  };

  return (
    <div className="plugins-group">
      <div className="plugins-subhead">
        {S.plugins.sectionCli}
        <span className="plugin-badge">{cliTools.length}</span>
        <div className="plugins-subhead-actions">
          <button className="cron-act" onClick={() => setFormOpen(true)}>{S.plugins.addCli}</button>
        </div>
      </div>
      {formOpen && (
        <div className="settings-form cli-form">
          <h4>{S.plugins.addCliTitle}</h4>
          <input className="pf-input" placeholder={S.plugins.cliName} value={name} onChange={(e) => setName(e.target.value)} />
          <input className="pf-input" placeholder={S.plugins.cliDescription} value={description} onChange={(e) => setDescription(e.target.value)} />
          <input className="pf-input" placeholder={S.plugins.cliCommand} value={command} onChange={(e) => setCommand(e.target.value)} />
          <input className="pf-input" placeholder={S.plugins.cliArgs} value={args} onChange={(e) => setArgs(e.target.value)} />
          <input className="pf-input" placeholder={S.plugins.cliTimeout} value={cliTimeout} onChange={(e) => setCliTimeout(e.target.value)} />
          <div className="pf-section">{S.plugins.cliEnv}</div>
          {envRows.map((row, i) => (
            <div className="pf-env-row" key={i}>
              <input className="pf-input pf-env-k" placeholder="KEY" value={row.key} onChange={(e) => {
                const next = envRows.slice();
                next[i] = { ...row, key: e.target.value };
                setEnvRows(next);
              }} />
              <input className="pf-input pf-env-v" placeholder="value" value={row.value} onChange={(e) => {
                const next = envRows.slice();
                next[i] = { ...row, value: e.target.value };
                setEnvRows(next);
              }} />
              <button className="pf-env-del" onClick={() => setEnvRows(envRows.filter((_, j) => j !== i))}><IconClose /></button>
            </div>
          ))}
          <button className="pf-add-env" onClick={() => setEnvRows([...envRows, { key: "", value: "" }])}>{S.common.addVar}</button>
          <div className="pf-actions">
            <button className="dp-btn" onClick={reset}>{S.common.cancel}</button>
            <button className="dp-btn primary" disabled={busy} onClick={() => void save()}>{S.common.add}</button>
          </div>
        </div>
      )}
      <div className="plugin-list">
        {!cliTools.length && <div className="settings-empty">{S.plugins.noCliTools}</div>}
        {cliTools.map((t: any) => (
          <div key={t.name} className="plugin-row">
            <div className="plugin-row-main">
              <div className="plugin-row-title">
                {t.name}
                <span className="plugin-loc">CLI</span>
              </div>
              <div className="plugin-row-desc">
                {t.description ? `${t.description} · ` : ""}{t.command} {(t.args || []).join(" ")}
                {(t.env_keys || []).length ? ` · env: ${(t.env_keys || []).join(", ")}` : ""}
              </div>
            </div>
            <div className="plugin-row-actions">
              <button className="cron-act danger" onClick={() => remove(t.name)}>{S.common.remove}</button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function SkillFormView() {
  const f = useAppState().skillForm!;
  const S = useStrings();
  return (
    <div className="settings-form skill-form">
      <h4>{f.editing ? S.plugins.editSkill(f.name) : S.plugins.newSkillTitle}</h4>
      <input className="pf-input" placeholder={S.plugins.skillNamePlaceholder} value={f.name} disabled={f.editing}
             onChange={(e) => patchSkill({ name: e.target.value })} />
      <input className="pf-input" placeholder={S.plugins.skillDescPlaceholder} value={f.description}
             onChange={(e) => patchSkill({ description: e.target.value })} />
      <input className="pf-input" placeholder={S.plugins.skillTriggerPlaceholder} value={f.trigger}
             onChange={(e) => patchSkill({ trigger: e.target.value })} />
      <textarea className="pf-input pf-textarea" rows={10} placeholder={S.plugins.skillBodyPlaceholder} value={f.content}
                onChange={(e) => patchSkill({ content: e.target.value })} />
      <div className="pf-actions">
        <button className="dp-btn" onClick={() => setState({ skillForm: null })}>{S.common.cancel}</button>
        <button className="dp-btn primary" onClick={() => void saveSkill()}>{f.editing ? S.common.save : S.common.create}</button>
      </div>
    </div>
  );
}

function McpFormView() {
  const f = useAppState().mcpForm!;
  const S = useStrings();
  return (
    <div className="settings-form mcp-form">
      <h4>{S.plugins.addMcp}</h4>
      <input className="pf-input" placeholder={S.plugins.mcpName} value={f.name} onChange={(e) => patchMcp({ name: e.target.value })} />
      <div className="pf-toggle">
        {(["stdio", "sse"] as const).map((k) => (
          <button key={k} className={"pf-toggle-btn" + (f.kind === k ? " active" : "")} onClick={() => patchMcp({ kind: k })}>
            {k === "stdio" ? S.plugins.mcpStdio : S.plugins.mcpSse}
          </button>
        ))}
      </div>
      {f.kind === "stdio" ? (
        <>
          <input className="pf-input" placeholder={S.plugins.mcpCommandPlaceholder} value={f.command} onChange={(e) => patchMcp({ command: e.target.value })} />
          <input className="pf-input" placeholder={S.plugins.mcpArgsPlaceholder} value={f.args} onChange={(e) => patchMcp({ args: e.target.value })} />
        </>
      ) : (
        <input className="pf-input" placeholder="url" value={f.url} onChange={(e) => patchMcp({ url: e.target.value })} />
      )}
      <div className="pf-section">{S.plugins.mcpEnv}</div>
      {f.envRows.map((row, i) => (
        <div className="pf-env-row" key={i}>
          <input className="pf-input pf-env-k" placeholder="KEY" value={row.key} onChange={(e) => {
            const envRows = f.envRows.slice();
            envRows[i] = { ...row, key: e.target.value };
            patchMcp({ envRows });
          }} />
          <input className="pf-input pf-env-v" placeholder="value" value={row.value} onChange={(e) => {
            const envRows = f.envRows.slice();
            envRows[i] = { ...row, value: e.target.value };
            patchMcp({ envRows });
          }} />
          <button className="pf-env-del" onClick={() => patchMcp({ envRows: f.envRows.filter((_, j) => j !== i) })}><IconClose /></button>
        </div>
      ))}
      <button className="pf-add-env" onClick={() => patchMcp({ envRows: [...f.envRows, { key: "", value: "" }] })}>{S.common.addVar}</button>
      <label className="mcp-defer-check">
        <input type="checkbox" checked={f.deferLoading} onChange={(e) => patchMcp({ deferLoading: e.target.checked })} />
        <span>{S.plugins.mcpDeferLabel}</span>
      </label>
      <div className="pf-actions">
        <button className="dp-btn" onClick={() => setState({ mcpForm: null })}>{S.common.cancel}</button>
        <button className="dp-btn primary" onClick={() => void saveMcp()}>{S.common.add}</button>
      </div>
    </div>
  );
}
