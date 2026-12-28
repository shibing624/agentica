import { useEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import * as api from "../api";
import { loadPlugins } from "../data";
import { getStrings, useStrings, type Strings } from "../i18n";
import { IconClose, IconPencil, IconPlug, IconTrash } from "../icons";
import { shortenPath } from "../lib/format";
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

/** A field keeps its name on screen: a placeholder disappears as soon as a
 *  value is typed, and then "60" says nothing about which limit it is. */
function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="pf-field">
      <span className="pf-label">{label}</span>
      {children}
    </label>
  );
}

/** Editors open over the list instead of inside it. An inline form pushed the
 *  rows down, so the next click landed on whatever slid under the cursor —
 *  a different server's row, or a control of the form that had just opened. */
function EditorDialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const S = useStrings();
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef(onClose);
  useEffect(() => { closeRef.current = onClose; }, [onClose]);

  useEffect(() => {
    const previouslyFocused = document.activeElement as HTMLElement | null;
    const focusables = () => Array.from(dialogRef.current?.querySelectorAll<HTMLElement>(
      "input:not([disabled]), textarea:not([disabled]), select:not([disabled]), button:not([disabled])",
    ) ?? []);
    // The first field, not the close button that comes first in the DOM.
    const firstField = dialogRef.current?.querySelector<HTMLElement>(
      "input:not([disabled]), textarea:not([disabled]), select:not([disabled])",
    );
    (firstField ?? focusables()[0])?.focus({ preventScroll: true });

    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (e.isComposing || getState().confirm.open) return;
        // Escape inside a field stays a no-op (as it was before the editor
        // became a dialog): closing here would throw away whatever was typed.
        if ((e.target as HTMLElement | null)?.closest?.("input, textarea, select")) return;
        // window capture: runs before the settings modal's document listener, so
        // Escape closes this editor and not the whole settings window.
        e.stopPropagation();
        closeRef.current();
        return;
      }
      if (e.key !== "Tab") return;
      const items = focusables();
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      previouslyFocused?.focus?.({ preventScroll: true });
    };
  }, []);

  // Portalled to <body>: the settings modal animates with a transform, which
  // would otherwise make it the containing block of this fixed overlay.
  return createPortal(
    <div className="pf-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div ref={dialogRef} className="settings-form pf-dialog" role="dialog" aria-modal="true" aria-label={title}>
        <button type="button" className="pf-dialog-close" onClick={onClose} aria-label={S.common.close}>
          <IconClose />
        </button>
        {children}
      </div>
    </div>,
    document.body,
  );
}

async function editSkill(name: string) {
  const { ok, data } = await api.fetchSkillDetail(name);
  if (!ok || !data) { showToast(getStrings().plugins.readSkillFailed, 2500); return; }
  const d = data as any;
  setState({
    skillForm: {
      name: d.name || name,
      editing: true,
      description: d.description || "",
      content: d.content || "",
      sourcePath: d.path || "",
      writeMode: d.write_mode || "in_place",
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
    content: f.content,
  };
  const res = f.editing
    ? await api.updateSkillApi(f.name.trim(), { description: body.description, content: body.content })
    : await api.createSkillApi(body);
  if (!res.ok) { showToast((res.data as any)?.detail || S.common.saveFailed, 3000); return; }
  setState({ skillForm: null });
  await loadPlugins();
  const writeMode = (res.data as any)?.write_mode;
  showToast(
    f.editing
      ? (writeMode === "copy_to_home"
        ? S.plugins.skillSavedToHome
        : writeMode === "copy_in_place"
          ? S.plugins.skillCopiedInPlace
          : S.plugins.skillUpdated)
      : S.plugins.skillCreated,
  );
}

function removeSkill(skill: { name: string; is_symlink?: boolean }) {
  const S = getStrings();
  askConfirm({
    title: S.plugins.removeSkill,
    msg: skill.is_symlink ? S.plugins.removeSkillSymlinkMsg(skill.name) : S.plugins.removeSkillMsg(skill.name),
    onOk: async () => {
      const { ok, data } = await api.deleteSkillApi(skill.name);
      if (!ok) { showToast((data as any)?.detail || S.common.deleteFailed, 3000); return; }
      await loadPlugins();
      showToast(S.plugins.skillDeleted);
    },
  });
}

function openEditMcp(srv: any) {
  const existingEnvKeys: string[] = Array.isArray(srv.env_keys) ? srv.env_keys : [];
  setState({
    mcpForm: {
      name: srv.name || "",
      editing: true,
      kind: srv.type === "sse" ? "sse" : "stdio",
      command: srv.command || "",
      args: Array.isArray(srv.args) ? srv.args.join(" ") : "",
      url: srv.url || "",
      timeout: srv.timeout ? String(srv.timeout) : "",
      deferLoading: Boolean(srv.defer_loading),
      envRows: existingEnvKeys.map((key) => ({ key, value: "" })),
      existingEnvKeys,
    },
  });
}

function buildEnvPayload(
  envRows: { key: string; value: string }[],
  existingKeys: string[],
  editing: boolean,
): { env?: Record<string, string>; unset_env?: string[] } {
  const env: Record<string, string> = {};
  const keptKeys = new Set<string>();
  const existingSet = new Set(existingKeys);
  for (const row of envRows) {
    const k = row.key.trim();
    if (!k) continue;
    keptKeys.add(k);
    if (editing && existingSet.has(k) && row.value === "") continue;
    env[k] = row.value;
  }
  const unset = editing ? existingKeys.filter((k) => !keptKeys.has(k)) : [];
  const out: { env?: Record<string, string>; unset_env?: string[] } = {};
  if (Object.keys(env).length) out.env = env;
  if (unset.length) out.unset_env = unset;
  return out;
}

async function saveMcp() {
  const f = getState().mcpForm;
  if (!f) return;
  const S = getStrings();
  const name = f.name.trim();
  if (!name) { showToast(S.plugins.mcpNameRequired, 2500); return; }
  if (f.kind === "stdio" && !f.command.trim()) { showToast(S.plugins.mcpNeedsCommand, 2500); return; }
  if (f.kind === "sse" && !f.url.trim()) { showToast(S.plugins.mcpNeedsUrl, 2500); return; }
  const envPayload = buildEnvPayload(f.envRows, f.existingEnvKeys || [], f.editing);
  const body: Record<string, unknown> = { ...envPayload };
  if (f.kind === "stdio") {
    body.command = f.command.trim();
    body.args = f.args.trim() ? f.args.trim().split(/\s+/) : [];
  } else {
    body.url = f.url.trim();
  }
  if (f.timeout.trim() && Number(f.timeout) > 0) body.timeout = Number(f.timeout);
  else if (f.editing) body.timeout = 0;
  body.defer_loading = Boolean(f.deferLoading);
  if (!f.editing) body.name = name;
  const { ok, data } = f.editing
    ? await api.updateMcpServerApi(name, body)
    : await api.createMcpServerApi(body);
  if (!ok) { showToast((data as any)?.detail || (f.editing ? S.common.saveFailed : S.plugins.addFailed), 3000); return; }
  setState({ mcpForm: null });
  await loadPlugins();
  showToast(f.editing ? S.plugins.mcpUpdated : S.plugins.mcpAdded);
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
  if (source === "kimi-code") return "Kimi Code";
  if (source === "zcode") return "ZCode";
  if (source === "antigravity") return "Antigravity";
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
            {s.skillForm && <SkillFormView onClose={() => setState({ skillForm: null })} />}
            {!skills.length && <div className="settings-empty">{S.plugins.noSkills}</div>}
            {groupedSkills.map(({ group, label, rows }) => (
              <div className="plugins-group" key={group}>
                <div className="plugins-subhead">
                  {label}
                  <span className="plugin-badge">{rows.length}</span>
                </div>
                <div className="plugin-list">
                  {rows.map((t: any) => (
                    <div key={t.name} className={"plugin-row" + (group === "bundled" ? " readonly" : "")}>
                      <div className="plugin-row-main">
                        <div className="plugin-row-title">
                          {t.name}
                          {group === "bundled" && <span className="plugin-badge">{S.plugins.bundledBadge}</span>}
                          {group !== "bundled" && t.location && <span className="plugin-loc">{t.location}</span>}
                        </div>
                        <div className="plugin-row-desc">{t.description}</div>
                      </div>
                      {t.editable && (
                        <div className="plugin-row-actions">
                          <button type="button" className="cron-act icon-btn" title={S.common.edit} aria-label={S.common.edit} onClick={() => void editSkill(t.name)}><IconPencil /></button>
                          <button type="button" className="cron-act icon-btn danger" title={S.common.delete} aria-label={S.common.delete} onClick={() => removeSkill(t)}><IconTrash /></button>
                        </div>
                      )}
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
              </div>
              <div className="plugin-list">
                {!tools.length && <div className="settings-empty">{S.plugins.noTools}</div>}
                {tools.map((t: any) => (
                  <div key={t.name} className="plugin-row readonly">
                    <div className="plugin-row-main">
                      <div className="plugin-row-title">
                        {t.name}
                        {t.tool_group && <span className="plugin-loc">{t.tool_group}</span>}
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
              {s.mcpForm && <McpFormView onClose={() => setState({ mcpForm: null })} />}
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
                      <button type="button" className="cron-act icon-btn" title={S.common.edit} aria-label={S.common.edit} onClick={() => openEditMcp(t)}><IconPencil /></button>
                      <button className="cron-act" onClick={() => void toggleMcpDefer(t.name, !t.defer_loading)}>
                        {t.defer_loading ? S.plugins.mcpSetEager : S.plugins.mcpSetDefer}
                      </button>
                      <button type="button" className="cron-act icon-btn danger" title={S.common.remove} aria-label={S.common.remove} onClick={() => removeMcp(t.name)}><IconTrash /></button>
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
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [command, setCommand] = useState("");
  const [args, setArgs] = useState("");
  const [cliTimeout, setCliTimeout] = useState("");
  const [envRows, setEnvRows] = useState<{ key: string; value: string }[]>([]);
  const [existingEnvKeys, setExistingEnvKeys] = useState<string[]>([]);

  const reset = () => {
    setFormOpen(false);
    setEditing(false);
    setName(""); setDescription(""); setCommand(""); setArgs(""); setCliTimeout("");
    setEnvRows([]); setExistingEnvKeys([]);
  };

  const openAdd = () => {
    reset();
    setFormOpen(true);
  };

  const openEdit = (t: any) => {
    const keys: string[] = Array.isArray(t.env_keys) ? t.env_keys : [];
    setEditing(true);
    setName(t.name || "");
    setDescription(t.description || "");
    setCommand(t.command || "");
    setArgs(Array.isArray(t.args) ? t.args.join(" ") : "");
    setCliTimeout(t.timeout ? String(t.timeout) : "");
    setEnvRows(keys.map((key) => ({ key, value: "" })));
    setExistingEnvKeys(keys);
    setFormOpen(true);
  };

  const save = async () => {
    if (!name.trim() || !command.trim()) { showToast(S.plugins.cliNameRequired, 2500); return; }
    if (!editing && !/^[A-Za-z0-9_-]{1,64}$/.test(name.trim())) { showToast(S.plugins.cliNameInvalid, 2500); return; }
    const envPayload = buildEnvPayload(envRows, existingEnvKeys, editing);
    const body: Record<string, unknown> = {
      description: description.trim(),
      command: command.trim(),
      args: args.trim() ? args.trim().split(/\s+/) : [],
      ...envPayload,
    };
    if (cliTimeout.trim() && Number(cliTimeout) > 0) body.timeout = Number(cliTimeout);
    else if (editing) body.timeout = 0;
    if (!editing) body.name = name.trim();
    setBusy(true);
    const { ok, data } = editing
      ? await api.updateCliToolApi(name.trim(), body)
      : await api.createCliToolApi(body);
    setBusy(false);
    if (!ok) { showToast((data as any)?.detail || (editing ? S.common.saveFailed : S.plugins.addFailed), 3000); return; }
    const wasEditing = editing;
    reset();
    await loadPlugins();
    showToast(wasEditing ? S.plugins.cliUpdated : S.plugins.cliAdded);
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

  const existingSet = new Set(existingEnvKeys);

  return (
    <div className="plugins-group">
      <div className="plugins-subhead">
        {S.plugins.sectionCli}
        <span className="plugin-badge">{cliTools.length}</span>
        <div className="plugins-subhead-actions">
          <button className="cron-act" onClick={openAdd}>{S.plugins.addCli}</button>
        </div>
      </div>
      {formOpen && (
        <EditorDialog title={editing ? S.plugins.editCliTitle(name) : S.plugins.addCliTitle} onClose={reset}>
        <div className="cli-form">
          <h4>{editing ? S.plugins.editCliTitle(name) : S.plugins.addCliTitle}</h4>
          <Field label={S.plugins.cliNameLabel}>
            <input className="pf-input" placeholder={S.plugins.cliName} value={name} disabled={editing}
                   onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label={S.plugins.cliDescriptionLabel}>
            <input className="pf-input" placeholder={S.plugins.cliDescription} value={description} onChange={(e) => setDescription(e.target.value)} />
          </Field>
          <Field label={S.plugins.cliCommandLabel}>
            <input className="pf-input" placeholder={S.plugins.cliCommand} value={command} onChange={(e) => setCommand(e.target.value)} />
          </Field>
          <Field label={S.plugins.cliArgsLabel}>
            <input className="pf-input" placeholder={S.plugins.cliArgs} value={args} onChange={(e) => setArgs(e.target.value)} />
          </Field>
          <Field label={S.plugins.cliTimeoutLabel}>
            <input className="pf-input" placeholder={S.plugins.cliTimeout} value={cliTimeout} onChange={(e) => setCliTimeout(e.target.value)} />
          </Field>
          <div className="pf-section">{S.plugins.cliEnv}</div>
          {envRows.map((row, i) => (
            <div className="pf-env-row" key={i}>
              <input className="pf-input pf-env-k" placeholder="KEY" value={row.key} onChange={(e) => {
                const next = envRows.slice();
                next[i] = { ...row, key: e.target.value };
                setEnvRows(next);
              }} />
              <input
                className="pf-input pf-env-v"
                placeholder={editing && existingSet.has(row.key.trim()) ? S.plugins.envKeepPlaceholder : "value"}
                value={row.value}
                onChange={(e) => {
                  const next = envRows.slice();
                  next[i] = { ...row, value: e.target.value };
                  setEnvRows(next);
                }}
              />
              <button className="pf-env-del" onClick={() => setEnvRows(envRows.filter((_, j) => j !== i))}><IconClose /></button>
            </div>
          ))}
          <button className="pf-add-env" onClick={() => setEnvRows([...envRows, { key: "", value: "" }])}>{S.common.addVar}</button>
          <div className="pf-actions">
            <button className="dp-btn" onClick={reset}>{S.common.cancel}</button>
            <button className="dp-btn primary" disabled={busy} onClick={() => void save()}>
              {editing ? S.common.save : S.common.add}
            </button>
          </div>
        </div>
        </EditorDialog>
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
              <button type="button" className="cron-act icon-btn" title={S.common.edit} aria-label={S.common.edit} onClick={() => openEdit(t)}><IconPencil /></button>
              <button type="button" className="cron-act icon-btn danger" title={S.common.remove} aria-label={S.common.remove} onClick={() => remove(t.name)}><IconTrash /></button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function SkillFormView({ onClose }: { onClose: () => void }) {
  const f = useAppState().skillForm!;
  const S = useStrings();
  const title = f.editing ? S.plugins.editSkill(f.name) : S.plugins.newSkillTitle;
  return (
    <EditorDialog title={title} onClose={onClose}>
      <div className="skill-form">
        <h4>{title}</h4>
        {f.editing && f.writeMode === "copy_to_home" && f.sourcePath && (
          <div className="dm-desc">{S.plugins.skillCopyOnWriteHint(shortenPath(f.sourcePath))}</div>
        )}
        {f.editing && f.writeMode === "copy_in_place" && f.sourcePath && (
          <div className="dm-desc">{S.plugins.skillCopyInPlaceHint(shortenPath(f.sourcePath))}</div>
        )}
        <Field label={S.plugins.skillNameLabel}>
          <input className="pf-input" placeholder={S.plugins.skillNamePlaceholder} value={f.name} disabled={f.editing}
                 onChange={(e) => patchSkill({ name: e.target.value })} />
        </Field>
        <Field label={S.plugins.skillDescLabel}>
          <input className="pf-input" placeholder={S.plugins.skillDescPlaceholder} value={f.description}
                 onChange={(e) => patchSkill({ description: e.target.value })} />
        </Field>
        <Field label={S.plugins.skillBodyLabel}>
          <textarea className="pf-input pf-textarea" rows={10} placeholder={S.plugins.skillBodyPlaceholder} value={f.content}
                    onChange={(e) => patchSkill({ content: e.target.value })} />
        </Field>
        <div className="pf-actions">
          <button className="dp-btn" onClick={onClose}>{S.common.cancel}</button>
          <button className="dp-btn primary" onClick={() => void saveSkill()}>{f.editing ? S.common.save : S.common.create}</button>
        </div>
      </div>
    </EditorDialog>
  );
}

function McpFormView({ onClose }: { onClose: () => void }) {
  const f = useAppState().mcpForm!;
  const S = useStrings();
  const existingSet = new Set(f.existingEnvKeys || []);
  const title = f.editing ? S.plugins.editMcp(f.name) : S.plugins.addMcp;
  return (
    <EditorDialog title={title} onClose={onClose}>
      <div className="mcp-form">
        <h4>{title}</h4>
        <Field label={S.plugins.mcpNameLabel}>
          <input className="pf-input" placeholder={S.plugins.mcpName} value={f.name} disabled={f.editing}
                 onChange={(e) => patchMcp({ name: e.target.value })} />
        </Field>
        <div className="pf-toggle">
          {(["stdio", "sse"] as const).map((k) => (
            <button key={k} className={"pf-toggle-btn" + (f.kind === k ? " active" : "")} onClick={() => patchMcp({ kind: k })}>
              {k === "stdio" ? S.plugins.mcpStdio : S.plugins.mcpSse}
            </button>
          ))}
        </div>
        {f.kind === "stdio" ? (
          <>
            <Field label={S.plugins.mcpCommandLabel}>
              <input className="pf-input" placeholder={S.plugins.mcpCommandPlaceholder} value={f.command} onChange={(e) => patchMcp({ command: e.target.value })} />
            </Field>
            <Field label={S.plugins.mcpArgsLabel}>
              <input className="pf-input" placeholder={S.plugins.mcpArgsPlaceholder} value={f.args} onChange={(e) => patchMcp({ args: e.target.value })} />
            </Field>
          </>
        ) : (
          <Field label={S.plugins.mcpUrlLabel}>
            <input className="pf-input" placeholder={S.plugins.mcpUrlPlaceholder} value={f.url} onChange={(e) => patchMcp({ url: e.target.value })} />
          </Field>
        )}
        <Field label={S.plugins.mcpTimeoutLabel}>
          <input className="pf-input" placeholder={S.plugins.mcpTimeoutPlaceholder} value={f.timeout} onChange={(e) => patchMcp({ timeout: e.target.value })} />
        </Field>
        <div className="pf-section">{S.plugins.mcpEnv}</div>
        {f.envRows.map((row, i) => (
          <div className="pf-env-row" key={i}>
            <input className="pf-input pf-env-k" placeholder="KEY" value={row.key} onChange={(e) => {
              const envRows = f.envRows.slice();
              envRows[i] = { ...row, key: e.target.value };
              patchMcp({ envRows });
            }} />
            <input
              className="pf-input pf-env-v"
              placeholder={f.editing && existingSet.has(row.key.trim()) ? S.plugins.envKeepPlaceholder : "value"}
              value={row.value}
              onChange={(e) => {
                const envRows = f.envRows.slice();
                envRows[i] = { ...row, value: e.target.value };
                patchMcp({ envRows });
              }}
            />
            <button className="pf-env-del" onClick={() => patchMcp({ envRows: f.envRows.filter((_, j) => j !== i) })}><IconClose /></button>
          </div>
        ))}
        <button className="pf-add-env" onClick={() => patchMcp({ envRows: [...f.envRows, { key: "", value: "" }] })}>{S.common.addVar}</button>
        <label className="mcp-defer-check">
          <input type="checkbox" checked={f.deferLoading} onChange={(e) => patchMcp({ deferLoading: e.target.checked })} />
          <span>{S.plugins.mcpDeferLabel}</span>
        </label>
        <div className="pf-actions">
          <button className="dp-btn" onClick={onClose}>{S.common.cancel}</button>
          <button className="dp-btn primary" onClick={() => void saveMcp()}>{f.editing ? S.common.save : S.common.add}</button>
        </div>
      </div>
    </EditorDialog>
  );
}
