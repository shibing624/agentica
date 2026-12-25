import { useEffect, useId, useRef, useState } from "react";
import type { ReactNode } from "react";
import * as api from "../api";
import { loadPlugins, loadProfiles, loadProviders, loadStatus } from "../data";
import { openPasswordDialog } from "../components/ChangePasswordDialog";
import { CopyIconButton } from "../components/CopyButton";
import { getStrings, LANGS, setLang, useStrings, type Strings } from "../i18n";
import {
  IconArchive, IconChat, IconChevronDown, IconChevronRight, IconChevronUp, IconClose, IconDatabase,
  IconExpand, IconGear, IconPencil, IconPlug, IconProfiles, IconRestore, IconSearch, IconTrash, DefaultAvatar,
} from "../icons";
import { filterArchivedSessions, groupArchivedByProject } from "../lib/archivedSessions";
import { agoStr, lastQueryTs, shortenPath } from "../lib/format";
import { FONT_SIZE_SPECS, type FontRole } from "../lib/fontSize";
import { unarchiveSession, deleteSession, loadSessions } from "../sessions";
import {
  askConfirm, emptyProfileForm, getState, normDir, projectNameForDir, setBusyEnter, setFoldedReplies, setFontSize,
  setShowCost, setState, setTheme, showToast, useAppState, type ProfileForm,
} from "../store";
import { PluginsPanel } from "./PluginsPanel";
import { AssistantPanel } from "../pages/AssistantPage";

type SettingsTabRow = [id: string, label: (S: Strings) => string, icon: () => ReactNode];

/** All settings and administration panels live inside this unified modal. */
const TABS: SettingsTabRow[] = [
  ["settings", (S) => S.settings.tabGeneral, () => <IconGear />],
  ["profiles", (S) => S.nav.profile, () => <IconProfiles />],
  ["memory", (S) => S.nav.memory, () => <IconDatabase />],
  ["plugins", (S) => S.nav.plugins, () => <IconPlug />],
  ["assistant", (S) => S.nav.assistant, () => <IconChat />],
  ["archived", (S) => S.settings.tabArchived, () => <IconArchive />],
];

function patch(p: Partial<ProfileForm>) {
  const f = getState().profileForm;
  if (f) setState({ profileForm: { ...f, ...p } });
}

/** Editing loads the full profile so tuning/aux fields aren't silently wiped by
 *  a save built from an empty form. api_key comes back masked, so it stays
 *  blank here — empty means "keep existing" on the PUT. */
async function editProfile(name: string) {
  const { ok, data } = await api.fetchProfileDetail(name);
  if (!ok || !data) { showToast(getStrings().settings.readFailed, 2500); return; }
  const d = data as any;
  const aux = d.auxiliary_model || {};
  setState({
    profileForm: {
      name: d.name || name,
      editing: true,
      model_provider: d.model_provider || "",
      model_name: d.model_name || "",
      base_url: d.base_url || "",
      api_key: "",
      reasoning_effort: d.reasoning_effort || "",
      reasoning_effort_options: (d.reasoning_effort_options || []).join(", "),
      max_tokens: d.max_tokens ? String(d.max_tokens) : "",
      context_window: d.context_window ? String(d.context_window) : "",
      compact_token_limit: d.compact_token_limit ? String(d.compact_token_limit) : "",
      temperature: d.temperature != null ? String(d.temperature) : "",
      top_p: d.top_p != null ? String(d.top_p) : "",
      enable_cache_control: Boolean(d.enable_cache_control),
      cache_control_session_header: d.cache_control_session_header || "",
      aux_provider: aux.model_provider || "",
      aux_model: aux.model_name || "",
      aux_base_url: aux.base_url || "",
      aux_api_key: "",
      envRows: Object.entries(d.env || {}).map(([key, value]) => ({ key, value: String(value) })),
    },
  });
}

async function saveProfile() {
  const f = getState().profileForm;
  if (!f) return;
  const S = getStrings();
  const name = f.name.trim();
  if (!name || !f.model_provider.trim() || !f.model_name.trim()) {
    showToast(S.settings.required, 2500);
    return;
  }
  const aux = (f.aux_provider.trim() || f.aux_model.trim()) ? {
    model_provider: f.aux_provider.trim(),
    model_name: f.aux_model.trim(),
    base_url: f.aux_base_url.trim(),
    api_key: f.aux_api_key || undefined,
  } : undefined;
  const env: Record<string, string> = {};
  for (const row of f.envRows) if (row.key.trim()) env[row.key.trim()] = row.value;
  const body = {
    name,
    model_provider: f.model_provider.trim(),
    model_name: f.model_name.trim(),
    base_url: f.base_url.trim(),
    api_key: f.api_key || undefined,
    reasoning_effort: f.reasoning_effort.trim() || undefined,
    reasoning_effort_options: f.reasoning_effort_options.split(",").map((value) => value.trim()).filter(Boolean),
    max_tokens: parseInt(f.max_tokens, 10) || undefined,
    context_window: parseInt(f.context_window, 10) || undefined,
    compact_token_limit: parseInt(f.compact_token_limit, 10) || undefined,
    temperature: f.temperature.trim() ? parseFloat(f.temperature) : undefined,
    top_p: f.top_p.trim() ? parseFloat(f.top_p) : undefined,
    enable_cache_control: f.enable_cache_control,
    cache_control_session_header: f.cache_control_session_header.trim(),
    auxiliary_model: aux,
    env: Object.keys(env).length ? env : undefined,
  };
  const res = f.editing ? await api.updateProfileApi(name, body) : await api.createProfileApi(body);
  if (!res.ok) { showToast((res.data as any)?.detail || S.common.saveFailed, 3000); return; }
  setState({ profileForm: null });
  await loadProfiles();
  if (f.editing && name === (getState().serverProfile || getState().profilesData.active)) {
    // The live agent still holds the old settings; re-switching reloads them.
    await api.switchProfileApi(name);
    await loadStatus();
  }
  showToast(f.editing ? S.settings.profileUpdated : S.settings.profileCreated);
}

export async function switchProfile(name: string) {
  const st = getState();
  if (!name || name === (st.serverProfile || st.profilesData.active)) {
    setState({ modelDDOpen: false });
    return;
  }
  const S = getStrings();
  const { ok, data } = await api.switchProfileApi(name);
  if (!ok) { showToast((data as any)?.detail || S.settings.switchFailed, 3000); return; }
  setState({ modelDDOpen: false });
  await loadStatus();
  await loadProfiles();
  showToast(S.settings.switchedTo(name));
}

function removeProfile(name: string) {
  const S = getStrings();
  askConfirm({
    title: S.settings.removeProfile,
    msg: S.settings.removeProfileMsg(name),
    onOk: async () => {
      const { ok, data } = await api.deleteProfileApi(name);
      if (!ok) { showToast((data as any)?.detail || S.common.deleteFailed, 3000); return; }
      await loadProfiles();
      showToast(S.settings.profileDeleted);
    },
  });
}

/** Change the web password.
 *
 *  Worth having here as well as in `agentica-gateway --set-password`: that one
 *  is the only way in on a headless box, this one is the only way for somebody
 *  who is not at that terminal — which includes every desktop-shell user, since
 *  the shell signs itself in and shows no terminal at all. */
function AccessBlock() {
  const s = useAppState();
  const S = useStrings();
  return (
    <div className="settings-block">
      <div className="settings-block-title">{S.settings.access}</div>
      <div className="settings-account-card">
        <span className="account-avatar"><DefaultAvatar /></span>
        <div className="settings-account-meta">
          <span className="settings-account-name">{s.accountId}</span>
        </div>
      </div>
      <div className="settings-row-hint access-hint">
        {s.passwordIsInitial
          ? S.settings.accessInitial
          : s.passwordSet ? S.settings.accessSet : S.settings.accessNone}
      </div>
      <div className="pf-row access-actions">
        <button className="dp-btn primary" onClick={() => openPasswordDialog()}>
          {s.passwordSet ? S.settings.changePassword : S.settings.setPassword}
        </button>
        {s.passwordSet && (
          <button className="dp-btn" onClick={() => void logout()}>{S.settings.logout}</button>
        )}
      </div>
    </div>
  );
}

async function logout() {
  await api.logoutApi();
  window.location.href = "/login";
}

export function SettingsModal() {
  const s = useAppState();
  const S = useStrings();
  const visibleTabs = TABS;
  const activeTab = visibleTabs.some(([id]) => id === s.settingsTab) ? s.settingsTab : visibleTabs[0][0];
  const close = () => setState({
    settingsModal: { open: false },
    profileForm: null,
    skillForm: null,
    mcpForm: null,
  });
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if (getState().confirm.open || getState().passwordDialog.open || document.querySelector(".dlg-overlay.open")) return;
      // An open editor (skill, MCP, cron, profile) would be thrown away with
      // no way back; Escape from inside it does not close the whole modal.
      const st = getState();
      const editing = st.skillForm || st.mcpForm || st.profileForm;
      const t = e.target as HTMLElement | null;
      if (editing && t?.closest?.("input, textarea, select")) return;
      close();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);
  // Close on a click that both starts and ends on the backdrop. Dragging a
  // text selection out of a field ends on the backdrop too, and used to
  // close the modal and drop the form.
  const downOnBackdrop = useRef(false);
  return (
    <div className="settings-overlay open"
         onMouseDown={(e) => { downOnBackdrop.current = e.target === e.currentTarget; }}
         onClick={(e) => { if (downOnBackdrop.current && e.target === e.currentTarget) close(); }}>
      <div className="settings-modal two-pane" role="dialog" aria-modal="true" onClick={(e) => e.stopPropagation()}>
        <nav className="settings-nav" aria-label={S.settings.title}>
          <div className="settings-nav-title">{S.settings.title}</div>
          {visibleTabs.map(([id, label, icon]) => (
            <button key={id} className={"settings-nav-item" + (activeTab === id ? " active" : "")}
                    onClick={() => setState({ settingsTab: id })}>
              <span className="nav-icon">{icon()}</span>
              <span>{label(S)}</span>
            </button>
          ))}
          <div className="settings-nav-foot">{s.serverVersion ? "Agentica v" + s.serverVersion : ""}</div>
        </nav>
        <div className="settings-main">
        <div className="settings-head">
          <h3>{visibleTabs.find((t) => t[0] === activeTab)?.[1](S) || S.settings.title}</h3>
          <div className="settings-head-actions">
            {activeTab === "profiles" && (
              <button className="settings-new-btn" onClick={() => setState({ profileForm: emptyProfileForm() })}>{S.common.newItem}</button>
            )}
            {activeTab === "plugins" && (
              <button className="dp-btn" onClick={() => void loadPlugins()}>{S.common.refresh}</button>
            )}
            <button className="ib" onClick={close} title={S.common.close}><IconClose /></button>
          </div>
        </div>
        <div className="settings-body">
          {activeTab === "settings" && <GeneralTab />}
          {activeTab === "assistant" && <div className="asst-body"><AssistantPanel /></div>}
          {activeTab === "memory" && <MemoryTab />}
          {activeTab === "profiles" && <ProfilesTab />}
          {activeTab === "plugins" && <PluginsPanel />}
          {activeTab === "archived" && <ArchivedTab />}
        </div>
        </div>
      </div>
    </div>
  );
}

function ArchivedTab() {
  const s = useAppState();
  const S = useStrings();
  const [query, setQuery] = useState("");
  const [openGroups, setOpenGroups] = useState<Record<string, boolean>>({});
  const allArchived = filterArchivedSessions(s.sessions, "");
  const searching = Boolean(query.trim());
  const filtered = searching ? filterArchivedSessions(s.sessions, query) : allArchived;
  const nameForDir = (dir: string) => {
    if (!dir) return S.settings.ungroupedProject;
    const key = normDir(dir);
    const matched = (s.workspaces || []).find((w) => normDir(w.dir) === key);
    return matched?.name || projectNameForDir(dir) || dir;
  };
  const groups = groupArchivedByProject(filtered, nameForDir);
  const toggleGroup = (key: string) => {
    setOpenGroups((prev) => ({ ...prev, [key]: !prev[key] }));
  };
  return (
    <div className="settings-list">
      {allArchived.length > 0 && (
        <div className="settings-search-row">
          <div className="settings-search">
            <IconSearch />
            <input
              type="text"
              aria-label={S.settings.searchArchived}
              placeholder={S.settings.searchArchived}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape" && query) {
                  e.preventDefault();
                  e.stopPropagation();
                  setQuery("");
                }
              }}
            />
            {query && (
              <button
                type="button"
                className="search-clear"
                aria-label={S.common.close}
                onClick={() => setQuery("")}
              >
                <IconClose />
              </button>
            )}
          </div>
          <span className="settings-search-count">
            {searching ? `${filtered.length} / ${allArchived.length}` : String(allArchived.length)}
          </span>
        </div>
      )}
      {!allArchived.length && <div className="settings-empty">{S.settings.noArchived}</div>}
      {allArchived.length > 0 && !filtered.length && (
        <div className="settings-empty">{S.settings.noArchivedMatch}</div>
      )}
      {groups.map((group) => {
        const expanded = searching || Boolean(openGroups[group.key]);
        return (
          <div key={group.key} className="archived-group">
            <button
              type="button"
              className={"archived-group-head" + (expanded ? " open" : "")}
              aria-expanded={expanded}
              onClick={() => toggleGroup(group.key)}
            >
              <span className="archived-group-caret"><IconChevronRight /></span>
              <span className="archived-group-name" title={group.dir}>{group.name}</span>
              <span className="plugin-badge">{group.rows.length}</span>
            </button>
            {expanded && (
              <div className="archived-group-rows">
                {group.rows.map(([id, sess]) => (
                  <div key={id} className="settings-item">
                    <div className="settings-item-head">
                      <span className="settings-name">{sess.title}</span>
                      <div className="settings-item-actions">
                        <button
                          type="button"
                          className="cron-act icon-btn"
                          title={S.common.restore}
                          aria-label={S.common.restore}
                          onClick={() => unarchiveSession(id)}
                        >
                          <IconRestore />
                        </button>
                        <button
                          type="button"
                          className="cron-act icon-btn danger"
                          title={S.common.delete}
                          aria-label={S.common.delete}
                          onClick={() => deleteSession(id)}
                        >
                          <IconTrash />
                        </button>
                      </div>
                    </div>
                    <div className="settings-item-meta">{shortenPath(sess.dir)} · {agoStr(lastQueryTs(sess), S.chat)}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

function MemoryTab() {
  const S = useStrings();
  const M = S.settings.memory;
  const [content, setContent] = useState("");
  const [draft, setDraft] = useState("");
  const [path, setPath] = useState("");
  const [emptyTemplate, setEmptyTemplate] = useState(true);
  const [builtinMemory, setBuiltinMemory] = useState(true);
  const [autoExtract, setAutoExtract] = useState(true);
  const [entries, setEntries] = useState<api.MemoryEntry[]>([]);
  const [indexPath, setIndexPath] = useState("");
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [openEntry, setOpenEntry] = useState<string | null>(null);
  const [entryDocs, setEntryDocs] = useState<Record<string, api.MemoryEntryDoc | "loading" | "error" | "notfound">>({});

  const applyAgents = (data: api.AgentsMdDoc) => {
    setContent(data.content || "");
    setPath(data.path || "");
    setEmptyTemplate(!!data.empty_template);
  };

  const applyIndex = (data: api.MemoryIndexDoc) => {
    setBuiltinMemory(data.builtin_memory !== false);
    setAutoExtract(data.auto_extract !== false);
    setEntries(Array.isArray(data.entries) ? data.entries : []);
    setIndexPath(data.index_path || "");
  };

  useEffect(() => {
    let cancelled = false;
    void Promise.all([api.fetchUserAgentsMd(), api.fetchMemoryIndex()]).then(([agents, mem]) => {
      if (cancelled) return;
      if (!agents.ok || !agents.data) { showToast(M.loadFailed, 2500); return; }
      applyAgents(agents.data);
      if (mem.ok && mem.data) applyIndex(mem.data);
    });
    return () => { cancelled = true; };
  }, [M.loadFailed]);

  const openEdit = () => {
    setDraft(content);
    setEditing(true);
  };

  const save = async () => {
    setBusy(true);
    const { ok, data } = await api.saveUserAgentsMd(draft);
    setBusy(false);
    if (!ok || !data) {
      showToast((data as any)?.detail || M.loadFailed, 3000);
      return;
    }
    applyAgents(data);
    setEditing(false);
    showToast(M.saved, 2500);
  };

  const toggleExtract = async () => {
    if (!builtinMemory) return;
    const next = !autoExtract;
    setAutoExtract(next);
    const { ok } = await api.savePrefsApi({ auto_extract_memory: next });
    if (!ok) {
      setAutoExtract(!next);
      showToast(S.settings.setFailed, 2500);
    }
  };

  /** Entries are MEMORY.md links to real .md files. Load the body lazily so
   *  the settings page stays cheap even with a long index. */
  const toggleEntry = async (filename: string) => {
    if (openEntry === filename) { setOpenEntry(null); return; }
    setOpenEntry(filename);
    const cached = entryDocs[filename];
    if (cached && cached !== "error" && cached !== "notfound") return;
    setEntryDocs((d) => ({ ...d, [filename]: "loading" }));
    const { ok, status, data } = await api.fetchMemoryEntry(filename);
    // 404 from a gateway started before this route existed is a version skew,
    // not a broken memory file — say so instead of blaming the file.
    const state = ok && data ? data : status === 404 ? "notfound" : "error";
    setEntryDocs((d) => ({ ...d, [filename]: state }));
  };

  if (editing) {
    return (
      <div className="mem-page">
        <div className="settings-block-title">{M.editTitle}</div>
        <textarea className="pf-input pf-textarea mem-editor" value={draft}
                  onChange={(e) => setDraft(e.target.value)} spellCheck={false} />
        {path ? <div className="settings-item-meta">{path}</div> : null}
        <div className="pf-actions">
          <button className="dp-btn" onClick={() => setEditing(false)} disabled={busy}>{S.common.cancel}</button>
          <button className="dp-btn primary" onClick={() => void save()} disabled={busy}>{S.common.save}</button>
        </div>
      </div>
    );
  }

  return (
    <div className="mem-page">
      <div className="mem-section">
        <div className="settings-block-title">{M.rulesTitle}</div>
        <div className="mem-source-head">
          <span>{M.sourceLabel}</span>
          <div className="mem-source-actions">
            {!!content.trim() && (
              <CopyIconButton className="mem-src-btn" title={M.copySource} text={content}
                               onError={() => showToast(S.settings.setFailed, 2500)} />
            )}
            <button type="button" className="mem-src-btn" title={M.openFile}
                    disabled={!path} onClick={() => void api.openPathApi(path, "finder")}><IconExpand /></button>
          </div>
        </div>
        <div className="mem-preview" role="button" tabIndex={0}
             onClick={openEdit}
             onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openEdit(); } }}>
          {emptyTemplate || !content.trim() ? (
            <span className="mem-preview-empty">{M.empty}</span>
          ) : (
            <pre className="mem-source">{content}</pre>
          )}
          <span className="mem-preview-expand" title={M.previewLabel}><IconExpand /></span>
        </div>
      </div>

      <div className="mem-section">
        <div className="mem-section-head">
          <div className="settings-block-title" style={{ marginBottom: 0 }}>{M.extractTitle}</div>
          <button type="button" className={"mem-switch" + (autoExtract ? " on" : "")}
                  role="switch" aria-checked={autoExtract} disabled={!builtinMemory}
                  onClick={() => void toggleExtract()}>
            <i />
          </button>
        </div>
        {!builtinMemory && <p className="mem-hint">{M.builtinDisabledHint}</p>}
        {entries.length === 0 ? (
          <div className="mem-preview-empty">{M.extractEmpty}</div>
        ) : (
          <div className="mem-list">
            {entries.map((entry) => {
              const expanded = openEntry === entry.filename;
              const doc = entryDocs[entry.filename];
              return (
                <div className={"mem-entry" + (expanded ? " open" : "")} key={entry.filename}>
                  <button type="button" className="mem-entry-head" aria-expanded={expanded}
                          onClick={() => void toggleEntry(entry.filename)}>
                    <span className={"mem-entry-caret" + (expanded ? " open" : "")}><IconChevronRight /></span>
                    <span className="mem-entry-text">
                      <span className="mem-entry-title">{entry.title}</span>
                      {entry.hook ? <span className="mem-entry-hook">{entry.hook}</span> : null}
                    </span>
                    <span className="mem-entry-file">{entry.filename}</span>
                  </button>
                  {expanded && (
                    <div className="mem-entry-body">
                      {doc === "loading" ? <div className="mem-preview-empty">{S.common.loading}</div>
                        : doc === "notfound" ? <div className="mem-preview-empty mem-entry-warn">{M.entryNotFound}</div>
                          : doc === "error" || !doc ? <div className="mem-preview-empty">{M.entryFailed}</div>
                          : <>
                              <div className="mem-entry-toolbar">
                                <span className="mem-entry-path" title={doc.path}>{doc.path}</span>
                                <CopyIconButton className="mem-src-btn" title={M.copySource} text={doc.content}
                                                 onError={() => showToast(S.settings.setFailed, 2500)} />
                                <button type="button" className="mem-src-btn" title={M.openFile}
                                        onClick={() => void api.openPathApi(doc.path, "finder")}><IconExpand /></button>
                              </div>
                              {doc.content.trim()
                                ? <pre className="mem-source">{doc.content}</pre>
                                : <div className="mem-preview-empty">{M.entryEmpty}</div>}
                              {doc.origin_work_dir && (
                                <div className="mem-preview-label">{M.originDir}: {doc.origin_work_dir}</div>
                              )}
                            </>}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
        {indexPath ? <div className="mem-preview-label">{indexPath}</div> : null}
      </div>
    </div>
  );
}

/** Account pref; the server filters the list, so reload it after the change. */
async function toggleCliSessions() {
  const next = !getState().showCliSessions;
  setState({ showCliSessions: next });
  const { ok } = await api.savePrefsApi({ show_cli_sessions: next });
  if (!ok) {
    setState({ showCliSessions: !next });
    showToast(getStrings().settings.setFailed, 2500);
    return;
  }
  await loadSessions();
}

function FontSizeRow({
  role, title, hint, value, unit, increaseLabel, decreaseLabel, expander,
}: {
  role: FontRole;
  title: string;
  hint: string;
  value: number;
  unit: string;
  increaseLabel: string;
  decreaseLabel: string;
  expander?: { open: boolean; controls: string; label: string; onToggle: () => void };
}) {
  const { min, max } = FONT_SIZE_SPECS[role];
  return (
    <div className="settings-row">
      <div className="settings-row-text">
        <div className="settings-row-title">{title}</div>
        <div className="settings-row-hint">{hint}</div>
      </div>
      <div className="fs-control">
        <div className="fs-stepper">
          <span className="fs-value">{value}</span>
          <span className="fs-arrows">
            <button
              type="button"
              className="fs-arrow"
              aria-label={increaseLabel}
              disabled={value >= max}
              onClick={() => setFontSize(role, value + 1)}
            >
              <IconChevronUp />
            </button>
            <button
              type="button"
              className="fs-arrow"
              aria-label={decreaseLabel}
              disabled={value <= min}
              onClick={() => setFontSize(role, value - 1)}
            >
              <IconChevronDown />
            </button>
          </span>
        </div>
        <span className="fs-unit">{unit}</span>
        {expander && (
          <button
            type="button"
            className="fs-expander"
            aria-label={expander.label}
            title={expander.label}
            aria-expanded={expander.open}
            aria-controls={expander.controls}
            onClick={expander.onToggle}
          >
            <IconChevronDown />
          </button>
        )}
      </div>
    </div>
  );
}

function GeneralTab() {
  const s = useAppState();
  const S = useStrings();
  const [fontOpen, setFontOpen] = useState(false);
  const fontMoreId = useId();
  return (
    <div className="settings-list">
      <div className="settings-group">
        <div className="settings-row">
          <div className="settings-row-text">
            <div className="settings-row-title">{S.settings.theme}</div>
          </div>
          <div className="seg">
            {([["auto", S.settings.themeAuto], ["light", S.settings.themeLight], ["dark", S.settings.themeDark]] as const).map(([v, label]) => (
              <button key={v} className={"seg-btn" + (s.theme === v ? " active" : "")} onClick={() => setTheme(v)}>{label}</button>
            ))}
          </div>
        </div>

        {/* Each language is labelled in itself, so it is readable to someone who
            landed in the wrong one and cannot read the current UI. */}
        <div className="settings-row">
          <div className="settings-row-text">
            <div className="settings-row-title">{S.settings.language}</div>
          </div>
          <div className="seg">
            {LANGS.map(({ id, label }) => (
              <button key={id} className={"seg-btn" + (s.lang === id ? " active" : "")}
                      onClick={() => setLang(id)}>{label}</button>
            ))}
          </div>
        </div>

        <FontSizeRow
          role="text"
          title={S.settings.fontSize}
          hint={S.settings.fontSizeHint}
          value={s.fontSize}
          unit={S.settings.fontSizeUnit}
          increaseLabel={S.settings.fontSizeIncrease}
          decreaseLabel={S.settings.fontSizeDecrease}
          expander={{
            open: fontOpen,
            controls: fontMoreId,
            label: S.settings.fontSizeMore,
            onToggle: () => setFontOpen((v) => !v),
          }}
        />
        {fontOpen && (
          <div id={fontMoreId} className="fs-more-group">
            <FontSizeRow
              role="code"
              title={S.settings.codeFontSize}
              hint={S.settings.codeFontSizeHint}
              value={s.codeFontSize}
              unit={S.settings.fontSizeUnit}
              increaseLabel={S.settings.codeFontSizeIncrease}
              decreaseLabel={S.settings.codeFontSizeDecrease}
            />
            <FontSizeRow
              role="terminal"
              title={S.settings.terminalFontSize}
              hint={S.settings.terminalFontSizeHint}
              value={s.terminalFontSize}
              unit={S.settings.fontSizeUnit}
              increaseLabel={S.settings.terminalFontSizeIncrease}
              decreaseLabel={S.settings.terminalFontSizeDecrease}
            />
          </div>
        )}

        <div className="settings-row">
          <div className="settings-row-text">
            <div className="settings-row-title">{S.settings.showCliSessions}</div>
          </div>
          <button type="button" className={"mem-switch" + (s.showCliSessions ? " on" : "")}
                  role="switch" aria-checked={s.showCliSessions} aria-label={S.settings.showCliSessions}
                  onClick={() => void toggleCliSessions()}>
            <i />
          </button>
        </div>

        <div className="settings-row">
          <div className="settings-row-text">
            <div className="settings-row-title">{S.settings.showCost}</div>
          </div>
          <button type="button" className={"mem-switch" + (s.showCost ? " on" : "")}
                  role="switch" aria-checked={s.showCost} aria-label={S.settings.showCost}
                  onClick={() => setShowCost(!s.showCost)}>
            <i />
          </button>
        </div>

        {/* Rendering, not behaviour: it decides what survives collapsing a turn's
            process line. Default is "all replies" — a reply between tool calls is
            the model reporting to the reader, and folding it hides the only
            progress anchor a long turn has. */}
        <div className="settings-row">
          <div className="settings-row-text">
            <div className="settings-row-title">{S.settings.foldedReplies}</div>
          </div>
          <div className="seg">
            {([["all", S.settings.foldedRepliesAll], ["final", S.settings.foldedRepliesFinal]] as const).map(([v, label]) => (
              <button key={v} className={"seg-btn" + (s.foldedReplies === v ? " active" : "")}
                      onClick={() => setFoldedReplies(v)}>{label}</button>
            ))}
          </div>
        </div>

        {/* dsh `busyEnter`: what plain Enter does to a turn that is still
            running. Queue is the default because a long turn that is going the
            right way should not be interrupted by the next thought; the chord
            always delivers the other one, so this is a default, not a limit. */}
        <div className="settings-row">
          <div className="settings-row-text">
            <div className="settings-row-title">{S.settings.busyEnter}</div>
          </div>
          <div className="seg">
            {([["queue", S.settings.busyEnterQueue], ["steer", S.settings.busyEnterSteer]] as const).map(([v, label]) => (
              <button key={v} className={"seg-btn" + (s.busyEnter === v ? " active" : "")}
                      onClick={() => setBusyEnter(v)}>{label}</button>
            ))}
          </div>
        </div>
      </div>

      <AccessBlock />
    </div>
  );
}

function ConfigFileBlock() {
  const s = useAppState();
  const S = useStrings();
  const path = s.serverConfigPath || "~/.agentica/config.yaml";
  const [before, after] = S.settings.localConfigHint.split("{path}");
  const open = async () => {
    if (!s.serverConfigPath) return;
    const { ok, data } = await api.openPathApi(s.serverConfigPath, "finder");
    if (!ok) showToast((data as any)?.detail || S.settings.openFailed, 3000);
  };
  return (
    <div className="settings-block">
      <div className="settings-block-title">{S.settings.localConfig}</div>
      <p className="settings-item-meta">
        {before}
        <button type="button" className="config-path-link" onClick={() => void open()} title={path}>
          {path}
        </button>
        {after}
      </p>
    </div>
  );
}

function ProfilesTab() {
  const s = useAppState();
  const S = useStrings();
  const active = s.serverProfile || s.profilesData.active;
  const [query, setQuery] = useState("");
  const allProfiles = (s.profilesData.profiles || []) as any[];
  const q = query.trim().toLowerCase();
  const filtered = q
    ? allProfiles.filter((p) =>
      [p.name, p.model_provider, p.model_name, p.base_url]
        .some((v) => String(v || "").toLowerCase().includes(q)))
    : allProfiles;
  return (
    <>
      {s.profileForm && !s.profileForm.editing && <ProfileForm />}
      <div className="settings-list">
        <ConfigFileBlock />
        {allProfiles.length > 0 && (
          <div className="settings-profile-search">
            <input
              type="search"
              className="pf-input"
              placeholder={S.chat.pickerSearchModel}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Escape" && query) { e.stopPropagation(); setQuery(""); } }}
            />
          </div>
        )}
        {!allProfiles.length && <div className="settings-empty">{S.settings.noProfiles}</div>}
        {allProfiles.length > 0 && !filtered.length && <div className="settings-empty">{S.chat.pickerNoMatch}</div>}
        {filtered.map((p: any) => (
          <div key={p.name} className={"settings-item" + (p.name === active ? " active" : "")}>
            <div className="settings-item-head">
              <span className="settings-name">
                {p.name}{p.name === active && <span className="settings-active"> ● {S.settings.inUse}</span>}
              </span>
              <div className="settings-item-actions">
                {p.name !== active && <button className="cron-act" onClick={() => void switchProfile(p.name)}>{S.settings.switch}</button>}
                <button type="button" className="cron-act icon-btn" title={S.common.edit} aria-label={S.common.edit} onClick={() => void editProfile(p.name)}><IconPencil /></button>
                <button type="button" className="cron-act icon-btn danger" title={S.common.delete} aria-label={S.common.delete} onClick={() => removeProfile(p.name)}><IconTrash /></button>
              </div>
            </div>
            <div className="settings-item-meta">
              {p.model_provider || "?"}/{p.model_name || "?"}{p.base_url ? " · " + p.base_url : ""}
              {p.has_api_key ? ` · key ${p.api_key_masked}` : ` · ${S.settings.noKey}`}
            </div>
            {p.tuning?.length ? <div className="settings-item-tuning">{p.tuning.join(" · ")}</div> : null}
            {p.auxiliary ? <div className="settings-item-aux">aux: {p.auxiliary.model_provider || "?"}/{p.auxiliary.model_name || "?"}</div> : null}
            {/* Edited in place, under the profile it changes: a form at the top
                of a long list was off screen and looked unrelated to the row. */}
            {s.profileForm?.editing && s.profileForm.name === p.name && <ProfileForm />}
          </div>
        ))}
      </div>
    </>
  );
}


/** A field keeps its name on screen: a placeholder disappears as soon as a
 *  value is typed, and then "200000" says nothing about which limit it is. */
function Field({ label, children, wide }: { label: string; children: ReactNode; wide?: boolean }) {
  return (
    <label className={"pf-field" + (wide ? " wide" : "")}>
      <span className="pf-label">{label}</span>
      {children}
    </label>
  );
}

function ProfileForm() {
  const s = useAppState();
  const S = useStrings();
  const f = s.profileForm!;
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    ref.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    ref.current?.querySelector<HTMLInputElement>("input:not([disabled])")?.focus({ preventScroll: true });
  }, [f.editing, f.name]);
  const num = (key: "max_tokens" | "context_window" | "compact_token_limit" | "temperature" | "top_p", step?: string) => (
    <Field label={key}>
      <input className="pf-input" type="number" step={step} value={f[key]} onChange={(e) => patch({ [key]: e.target.value })} />
    </Field>
  );
  return (
    <div className="settings-form" ref={ref} onClick={(e) => e.stopPropagation()}>
      <h4>{f.editing ? S.settings.editProfile(f.name) : S.settings.newProfile}</h4>
      {!f.editing && (
        <Field label="name" wide>
          <input className="pf-input" placeholder={S.settings.profileName} value={f.name}
                 onChange={(e) => patch({ name: e.target.value })} />
        </Field>
      )}
      <div className="pf-section">{S.settings.mainModel}</div>
      <div className="pf-grid">
        <Field label="model_provider">
          <input className="pf-input" list="provider-list" placeholder={S.settings.providerPlaceholder}
                 value={f.model_provider} onChange={(e) => patch({ model_provider: e.target.value })} />
        </Field>
        <datalist id="provider-list">{s.providers.map((p) => <option key={p} value={p} />)}</datalist>
        <Field label="model_name">
          <input className="pf-input" value={f.model_name} onChange={(e) => patch({ model_name: e.target.value })} />
        </Field>
        <Field label="base_url" wide>
          <input className="pf-input" placeholder={S.settings.baseUrlOptional} value={f.base_url} onChange={(e) => patch({ base_url: e.target.value })} />
        </Field>
        <Field label="api_key" wide>
          <input className="pf-input" placeholder={f.editing ? S.settings.apiKeyKeep : ""}
                 value={f.api_key} onChange={(e) => patch({ api_key: e.target.value })} />
        </Field>
      </div>
      <div className="pf-section">{S.settings.tuning}</div>
      <div className="pf-grid">
        <Field label="reasoning_effort">
          <input className="pf-input" placeholder="max / high / …" value={f.reasoning_effort} onChange={(e) => patch({ reasoning_effort: e.target.value })} />
        </Field>
        <Field label={S.settings.effortOptions} wide>
          <input className="pf-input" placeholder={S.settings.effortOptionsHint} value={f.reasoning_effort_options}
                 onChange={(e) => patch({ reasoning_effort_options: e.target.value })} />
        </Field>
        {num("max_tokens")}
        {num("context_window")}
        {num("compact_token_limit")}
        {num("temperature", "0.1")}
        {num("top_p", "0.05")}
        <label className="pf-check wide">
          <input type="checkbox" checked={f.enable_cache_control} onChange={(e) => patch({ enable_cache_control: e.target.checked })} />
          <span>{S.settings.enableCacheControl}</span>
        </label>
        <Field label="cache_control_session_header" wide>
          <input className="pf-input" placeholder={S.settings.cacheSessionHeader} value={f.cache_control_session_header} onChange={(e) => patch({ cache_control_session_header: e.target.value })} />
        </Field>
      </div>
      <div className="pf-section">{S.settings.auxModel}</div>
      <div className="pf-grid">
        <Field label="aux model_provider">
          <input className="pf-input" value={f.aux_provider} onChange={(e) => patch({ aux_provider: e.target.value })} />
        </Field>
        <Field label="aux model_name">
          <input className="pf-input" value={f.aux_model} onChange={(e) => patch({ aux_model: e.target.value })} />
        </Field>
        <Field label="aux base_url" wide>
          <input className="pf-input" placeholder={S.settings.auxBaseUrl} value={f.aux_base_url} onChange={(e) => patch({ aux_base_url: e.target.value })} />
        </Field>
        <Field label="aux api_key" wide>
          <input className="pf-input" placeholder={S.settings.auxApiKey} value={f.aux_api_key} onChange={(e) => patch({ aux_api_key: e.target.value })} />
        </Field>
      </div>
      <div className="pf-section">{S.settings.envBlock}</div>
      <div className="pf-env">
        {f.envRows.map((row, i) => (
          <div className="pf-env-row" key={i}>
            <input className="pf-input pf-env-k" placeholder="KEY" value={row.key} onChange={(e) => {
              const envRows = f.envRows.slice();
              envRows[i] = { ...row, key: e.target.value };
              patch({ envRows });
            }} />
            <input className="pf-input pf-env-v" placeholder="value" value={row.value} onChange={(e) => {
              const envRows = f.envRows.slice();
              envRows[i] = { ...row, value: e.target.value };
              patch({ envRows });
            }} />
            <button className="pf-env-del" onClick={() => patch({ envRows: f.envRows.filter((_, j) => j !== i) })}><IconClose /></button>
          </div>
        ))}
      </div>
      <button className="pf-add-env" onClick={() => patch({ envRows: [...f.envRows, { key: "", value: "" }] })}>{S.common.addVar}</button>
      <div className="pf-actions">
        <button className="dp-btn" onClick={() => setState({ profileForm: null })}>{S.common.cancel}</button>
        <button className="dp-btn primary" onClick={() => void saveProfile()}>{f.editing ? S.common.save : S.common.create}</button>
      </div>
    </div>
  );
}

