/**
 * Each chat has its own model. The gateway resolves it (the chat's own pick,
 * else its project's default, else config.yaml's) and remembers a pick in the
 * session sidecar, so reopening the chat, another tab, or the desktop app all
 * see the same model. Picking one here never touches another chat.
 */
import * as api from "./api";
import { getStrings } from "./i18n";
import { bump, getState, saveSessions, setState, showToast, type ModelSwitchEndpoint } from "./store";

type View = NonNullable<ReturnType<typeof getState>["sessionModel"]>;

function toEndpoint(v: Pick<View, "profile" | "provider" | "model" | "effort" | "effortOverride">): ModelSwitchEndpoint {
  const effort = v.effortOverride || v.effort || "";
  return {
    profile: v.profile || "",
    provider: v.provider || "",
    model: v.model || "",
    ...(effort ? { effort } : {}),
  };
}

function sameEndpoint(a: ModelSwitchEndpoint, b: ModelSwitchEndpoint): boolean {
  return a.profile === b.profile && a.provider === b.provider && a.model === b.model && (a.effort || "") === (b.effort || "");
}

function pushModelSwitchDivider(id: string, from: ModelSwitchEndpoint, to: ModelSwitchEndpoint) {
  const sess = getState().sessions[id];
  if (!sess) return;
  if (!sess.msgs.length && !(sess.sizeBytes || 0)) return;
  if (sameEndpoint(from, to)) return;
  const tail = sess.msgs[sess.msgs.length - 1];
  if (tail?.modelSwitch) {
    if (sameEndpoint(tail.modelSwitch.from, to)) {
      sess.msgs.pop();
    } else {
      tail.modelSwitch = { from: tail.modelSwitch.from, to };
      tail.ts = Date.now();
    }
  } else {
    sess.msgs.push({
      role: "assistant",
      content: "",
      ts: Date.now(),
      modelSwitch: { from, to },
    });
  }
  saveSessions();
  bump();
}

function recordLiveModelSwitch(id: string, prev: View | null | undefined, next: View) {
  if (!prev || prev.id !== id) return;
  pushModelSwitchDivider(id, toEndpoint(prev), toEndpoint(next));
}

function view(id: string, m: api.SessionModel): View {
  return {
    id, profile: m.profile, source: m.source,
    provider: m.model_provider, model: m.model_name, effort: m.reasoning_effort,
    effortOptions: m.reasoning_effort_options, effortOverride: m.reasoning_effort_override,
    supportsImages: m.supports_images,
    appliesOn: m.applies_on ?? (m.pending_switch ? "next_turn" : "immediate"),
    pendingSwitch: m.pending_switch ?? null,
  };
}

function workDirOf(id: string): string {
  const st = getState();
  return st.sessions[id]?.dir || st.pendingNewChatDir || st.serverDir || "";
}

let seq = 0;
let effortWrite: Promise<unknown> | null = null;
/** Last known model per chat, so switching back shows it at once instead of
 *  the gateway default until the request returns. */
const known = new Map<string, View>();
/** Chats whose model was asked for and answered, even if the answer failed. */
const settled = new Set<string>();

export function cachedSessionModel(id: string | null): View | null {
  return id ? known.get(id) ?? null : null;
}

/** Whether the composer can name this chat's model without guessing. */
export function sessionModelKnown(id: string | null): boolean {
  return !id || known.has(id) || settled.has(id);
}

function remember(id: string, m: api.SessionModel): View {
  const v = view(id, m);
  known.set(id, v);
  return v;
}

/** Load the open chat's model (call on every chat switch). */
export async function loadSessionModel(id: string | null) {
  const nonce = ++seq;
  if (!id) { setState({ sessionModel: null }); return; }
  const cached = known.get(id);
  if (cached && getState().sessionModel !== cached) setState({ sessionModel: cached });
  if (getState().sessionModelSaving === id) return;
  const { ok, data } = await api.fetchSessionModel(id, workDirOf(id));
  settled.add(id);
  if (nonce !== seq || getState().curSess !== id) return;
  if (ok && data) setState({ sessionModel: remember(id, data) });
  else setState({ sessionModel: cached ?? null });
}

/** Pick a profile for the open chat; a new-chat screen holds it until the
 *  chat exists (see {@link applyPendingModel}). */
export async function pickSessionModel(profile: string) {
  const st = getState();
  const S = getStrings();
  if (st.sessionModelSaving === st.curSess && st.curSess) return;
  setState({ modelDDOpen: false });
  const id = st.curSess;
  if (!id) { setState({ pendingModel: profile }); return; }
  if (st.sessionModel?.id === id && st.sessionModel.source === "session" && st.sessionModel.profile === profile) return;
  const prev = (st.sessionModel?.id === id ? st.sessionModel : null) ?? known.get(id);
  const nonce = ++seq;
  setState({ sessionModelSaving: id });
  try {
    const { ok, data } = await api.setSessionModelApi(id, profile, workDirOf(id));
    if (!ok || !data) { showToast((data as any)?.detail || S.settings.switchFailed, 3000); return; }
    const picked = remember(id, data);
    if (nonce === seq && getState().curSess === id) setState({ sessionModel: picked });
    if (picked.pendingSwitch) {
      const curName = picked.pendingSwitch.from.model || picked.pendingSwitch.from.profile;
      const nextName = picked.pendingSwitch.to.model || picked.pendingSwitch.to.profile || profile;
      showToast(S.chat.modelSwitchPendingToast(nextName, curName), 3000);
    } else if (prev?.pendingSwitch) {
      showToast(S.chat.modelSwitchRevertedToast(picked.model || picked.profile));
    } else {
      recordLiveModelSwitch(id, prev, picked);
      showToast(S.settings.switchedTo(profile));
    }
  } finally {
    if (getState().sessionModelSaving === id) setState({ sessionModelSaving: null });
  }
}

export async function pickSessionEffort(id: string, profile: string, effort: string | null) {
  if (effortWrite || getState().curSess !== id) return;
  const S = getStrings();
  const prev = (getState().sessionModel?.id === id ? getState().sessionModel : null) ?? known.get(id);
  ++seq;
  setState({ sessionModelSaving: id });
  const request = api.setSessionModelApi(id, profile, workDirOf(id), effort);
  effortWrite = request;
  let profileChanged = false;
  try {
    const { ok, data, status } = await request;
    if (!ok || !data) {
      profileChanged = status === 409;
      showToast(data?.detail || S.chat.effortFailed, 3000);
      return;
    }
    const picked = remember(id, data);
    if (getState().curSess === id) setState({ sessionModel: picked });
    if (picked.pendingSwitch) {
      const curName = picked.pendingSwitch.from.model || picked.pendingSwitch.from.profile;
      const nextName = picked.pendingSwitch.to.model || picked.pendingSwitch.to.profile || profile;
      showToast(S.chat.modelSwitchPendingToast(nextName, curName), 3000);
    } else if (prev?.pendingSwitch) {
      showToast(S.chat.modelSwitchRevertedToast(picked.model || picked.profile));
    } else {
      recordLiveModelSwitch(id, prev, picked);
    }
  } finally {
    effortWrite = null;
    setState({ sessionModelSaving: null });
    if (profileChanged && getState().curSess === id) void loadSessionModel(id);
  }
}

/** Undo a queued mid-run model switch before the current turn finishes. */
export async function cancelPendingSessionModel(id: string) {
  const S = getStrings();
  if (getState().sessionModelSaving === id) return;
  const nonce = ++seq;
  setState({ sessionModelSaving: id });
  try {
    const { ok, data, status } = await api.cancelPendingSessionModelApi(id, workDirOf(id));
    if (!ok || !data) {
      showToast(status === 409 ? S.chat.modelSwitchUndoUnavailable : ((data as any)?.detail || S.settings.switchFailed), 3000);
      if (status === 409 && getState().curSess === id) void loadSessionModel(id);
      return;
    }
    const restored = remember(id, data);
    if (nonce === seq && getState().curSess === id) setState({ sessionModel: restored });
    showToast(S.chat.modelSwitchRevertedToast(restored.model || restored.profile));
  } finally {
    setState({ sessionModelSaving: null });
  }
}

/** Commit a flushed mid-run model switch pushed by the backend at turn end. */
export function applyFlushedModelSwitch(id: string, payload: { from?: ModelSwitchEndpoint; to?: ModelSwitchEndpoint }) {
  if (!payload?.from || !payload?.to) return;
  const cur = known.get(id);
  if (cur) {
    const updated: View = { ...cur, appliesOn: "immediate", pendingSwitch: null };
    known.set(id, updated);
    if (getState().curSess === id) setState({ sessionModel: updated });
  }
  pushModelSwitchDivider(id, payload.from, payload.to);
}

/** The first message of a new chat: record the model picked before it existed. */
export async function applyPendingModel(id: string) {
  if (getState().sessionModelSaving === id) await effortWrite;
  const profile = getState().pendingModel;
  if (!profile) return;
  setState({ pendingModel: "" });
  const nonce = ++seq;
  const { ok, data } = await api.setSessionModelApi(id, profile, workDirOf(id));
  if (!ok || !data) return;
  const picked = remember(id, data);
  if (nonce === seq && getState().curSess === id) setState({ sessionModel: picked });
}
