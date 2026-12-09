/** Monogram and deterministic accent tint helpers for project and provider badges (t3code style). */

const PROJECT_TONE_COLORS = [
  "#4f46e5", // indigo
  "#0284c7", // sky
  "#059669", // emerald
  "#d97706", // amber
  "#9333ea", // purple
  "#e11d48", // rose
] as const;

const PROVIDER_CODES: Record<string, { code: string; color: string }> = {
  deepseek: { code: "DS", color: "#3b82f6" },
  openai: { code: "OA", color: "#10a37f" },
  anthropic: { code: "AN", color: "#d97757" },
  claude: { code: "AN", color: "#d97757" },
  openrouter: { code: "OR", color: "#6366f1" },
  ollama: { code: "OL", color: "#64748b" },
  google: { code: "GG", color: "#2563eb" },
  gemini: { code: "GG", color: "#2563eb" },
  qwen: { code: "QW", color: "#7c3aed" },
  dashscope: { code: "QW", color: "#7c3aed" },
  hunyuan: { code: "HY", color: "#0284c7" },
  moonshot: { code: "KM", color: "#0f766e" },
  kimi: { code: "KM", color: "#0f766e" },
  zhipu: { code: "ZP", color: "#2563eb" },
  glm: { code: "ZP", color: "#2563eb" },
  agentica: { code: "AG", color: "#4f46e5" },
};

/** Extract a 1–2 character monogram from a project name (e.g. "agentica" -> "AG", "my-app" -> "MA"). */
export function projectMonogram(name: string): string {
  const clean = (name || "").normalize("NFKC").trim();
  if (!clean) return "AG";
  const words = clean.split(/[\s\-_./]+/).filter(Boolean);
  if (words.length >= 2) {
    const first = Array.from(words[0])[0] || "";
    const second = Array.from(words[1])[0] || "";
    return (first + second).toUpperCase();
  }
  const chars = Array.from(words[0] || clean);
  return chars.slice(0, 2).join("").toUpperCase();
}

/** Deterministic accent hex color for a project name. */
export function projectToneColor(name: string): string {
  const seed = (name || "project").normalize("NFKC").trim().toLocaleLowerCase("en-US") || "project";
  let hash = 0;
  for (const ch of seed) {
    hash = (hash * 31 + (ch.codePointAt(0) ?? 0)) % PROJECT_TONE_COLORS.length;
  }
  return PROJECT_TONE_COLORS[hash] ?? PROJECT_TONE_COLORS[0];
}

export type ProviderEndpointPresentation = {
  code: string;
  color: string;
  label: string;
};

/** Format a model-switch endpoint with a compact provider badge and readable label. */
export function formatModelSwitchEndpoint(ep: {
  profile?: string;
  provider?: string;
  model?: string;
  effort?: string;
}): ProviderEndpointPresentation {
  const profile = (ep.profile || "").trim();
  const provider = (ep.provider || "").trim();
  const model = (ep.model || "").trim();
  const effort = (ep.effort || "").trim();
  const pKey = provider.toLowerCase();

  let meta = PROVIDER_CODES[pKey];
  if (!meta) {
    for (const [k, v] of Object.entries(PROVIDER_CODES)) {
      if (pKey.includes(k)) {
        meta = v;
        break;
      }
    }
  }
  const code = meta?.code || projectMonogram(provider || profile || model || "AG");
  const color = meta?.color || projectToneColor(provider || profile || model);

  let base = model || profile || provider || "—";
  if (profile && model && profile !== model) {
    base = provider ? `${profile} (${provider}/${model})` : `${profile} (${model})`;
  } else if (provider && model && !model.toLowerCase().includes(pKey)) {
    base = `${model} (${provider}/${model})`;
  }
  const label = effort ? `${base} · ${effort}` : base;
  return { code, color, label };
}
