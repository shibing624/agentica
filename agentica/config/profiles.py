# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Unified, hand-editable configuration shared by the SDK and the CLI.

A single hand-editable file — ``~/.agentica/config.yaml`` — is the source of
truth for both the SDK and the CLI. It is **YAML** (not JSON) so users can add
comments and read it easily. Named profiles (e.g. ``default``, ``gpt``,
``local``) let a user keep several provider/model setups and switch the active
one at runtime (``/model profile <name>``).

Design principles
-----------------
* **SDK contract is preserved.** The SDK keeps reading plain environment
  variables. On import, :func:`apply_global_config` projects the *active*
  profile's ``api_key`` (and any free-form ``env`` block) into ``os.environ``.
  No model class or tool needs to change.
* **Shell env always wins.** Values are injected with ``setdefault`` semantics
  (we never override a variable that is already present in the process
  environment). This matches 12-factor / dotenv conventions and avoids the
  "stale key in a file silently shadows my shell export" footgun.
* **``.env`` stays supported.** ``~/.agentica/.env`` is still loaded (for users
  who maintain it by hand, MCP tools, CI, etc.). Precedence, highest first:
  shell env  >  .env  >  config.yaml.
* **Hand-editable + comments preserved.** The file is plain YAML with a stable
  schema; ``agentica setup`` writes it, but users may edit it directly and add
  comments. Programmatic writes (onboarding, ``/model profile``) use
  ``ruamel.yaml`` round-tripping so user comments are NOT lost.

Two model concepts
------------------
The SDK has two model roles: the **main model** (user-facing turns) and the
**auxiliary model** (background LLM calls: memory extraction, context
compression, user-correction classification, goal judging, skill upgrade — and
the ``task`` subagent tool). The CLI config follows this: each profile has the
main model fields at the top, plus an optional ``auxiliary_model`` sub-block for a
cheaper/faster model. When ``auxiliary_model`` is omitted, the auxiliary role reuses the
main model.

Schema (``~/.agentica/config.yaml``)::

    # Active profile name; switch at runtime with: /model profile <name>
    active_profile: default

    profiles:
      default:
        # --- main model (user-facing turns) ---
        model_provider: deepseek
        model_name: deepseek-v4-flash
        base_url: https://api.deepseek.com
        api_key: sk-...

        # optional model tuning (omit to use model/factory defaults)
        # wire_api: responses        # OpenAI only; omit for Chat Completions
        # reasoning: high            # Responses API: none|minimal|low|medium|high|xhigh|max
        # reasoning_effort: max      # Chat Completions: any string, passed through
        # reasoning_effort_options: [high, max]  # Confirmed endpoint values for conversation overrides
        # `off` disables thinking locally only for native Claude Opus 5;
        # elsewhere declare it only if the endpoint accepts it as an effort value.
        # max_tokens: 8192           # output token limit
        # context_window: 1000000    # context limit; overrides catalog value
        # temperature: 0.7
        # top_p: 0.95
        # extra_body / extra_headers: raw passthrough dicts, hand-edit only
        # (no setup wizard prompt) for endpoints whose tuning knobs don't map
        # to a standard OpenAI param, e.g. Hunyuan's taiji gateway wants
        # reasoning_effort inside extra_body.chat_template_kwargs:
        # extra_body:
        #   chat_template_kwargs:
        #     reasoning_effort: high
        # extra_headers:
        #   X-Custom-Header: value

        # --- optional auxiliary model (background calls + `task` subagent tool) ---
        # Omit the whole block to reuse the main model for auxiliary work. When auxiliary
        # shares the main provider, any field may be omitted and inherits from
        # the main model. When it uses a different provider, base_url defaults
        # to that provider's preset and api_key must be set here or available
        # via the provider env var.
        # auxiliary_model:
        #   model_provider: zhipuai
        #   model_name: glm-4.7-flash
        #   base_url: https://open.bigmodel.cn/api/paas/v4
        #   api_key: sk-...
        #   # extra_body / extra_headers work the same as the main model's,
        #   # but are NEVER inherited from it (different endpoint/deployment).

        # --- optional cross-provider fallback chain (resilience) ---
        # Tried in order after the main model exhausts ``max_api_retry``
        # attempts on a retryable error, or immediately on a hard outage
        # (connection / 502 / 503) / provider-side content filter. Use a
        # DIFFERENT provider than the main model — the same provider often
        # shares the outage or moderation layer, defeating the fallback.
        # fallback_models:
        #   - model_provider: zhipuai
        #     model_name: glm-4.7-flash
        #     base_url: https://open.bigmodel.cn/api/paas/v4
        #     api_key: sk-...

        # max_api_retry: 2           # Runner-level API attempts per model
        #                            # (main model first, then each fallback).
        #                            # Default 1 (no same-model retry) in the
        #                            # SDK; the CLI defaults to 2.

    # Free-form env block: arbitrary keys injected into os.environ (tool API
    # keys, tracing, etc.). Shell/env-file values still win over these.
    env:
      SERPER_API_KEY: "..."

The file is written with ``chmod 0o600`` because profiles hold secrets.
"""

import copy
import logging
import os
from typing import Dict, Optional, Any, List, Tuple

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

logger = logging.getLogger(__name__)

# Map a provider slug to the environment variable its model factory reads for
# the API key. Kept in sync with the provider factories in agentica/__init__.py
# and model/defaults.py. A profile's ``api_key`` is injected into this env var
# so the existing env-based SDK key resolution just works.
PROVIDER_API_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "google": "GEMINI_API_KEY",
    "zhipuai": "ZAI_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "kimi": "KIMI_API_KEY",
    "ark": "ARK_API_KEY",
    "yi": "YI_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
    "together": "TOGETHER_API_KEY",
    "xai": "XAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "fireworks": "FIREWORKS_API_KEY",
    "sambanova": "SAMBANOVA_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
    "internlm": "INTERNLM_API_KEY",
    "azure": "AZURE_OPENAI_API_KEY",
}

# The base_url env var used by the OpenAI-compatible base client. Injecting this
# lets a custom endpoint defined purely in config.yaml work without flags.
OPENAI_BASE_URL_ENV = "OPENAI_BASE_URL"

DEFAULT_PROFILE_NAME = "default"

_yaml = YAML()
_yaml.preserve_quotes = True
_yaml.indent(mapping=2, sequence=4, offset=2)


def global_config_path() -> str:
    """Return the path to ``config.yaml`` (honours ``AGENTICA_HOME``).

    Resolved lazily (not import-time-frozen) so tests can point
    ``AGENTICA_HOME`` elsewhere.
    """
    home = os.path.expanduser(os.getenv("AGENTICA_HOME", "~/.agentica"))
    return os.path.join(home, "config.yaml")


def provider_api_key_env(provider: str) -> str:
    """Return the env var a provider reads for its API key (OPENAI fallback)."""
    return PROVIDER_API_KEY_ENV.get(provider, "OPENAI_API_KEY")


def _load_commented() -> CommentedMap:
    """Load config.yaml as a ruamel CommentedMap (preserves comments).

    Returns an empty CommentedMap when the file is missing or invalid.
    """
    path = global_config_path()
    if not os.path.exists(path):
        return CommentedMap()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = _yaml.load(f)
    except Exception:
        return CommentedMap()
    return data if isinstance(data, CommentedMap) else CommentedMap()


def _to_plain(obj: Any) -> Any:
    """Recursively convert ruamel containers to plain dict/list for read API."""
    if isinstance(obj, CommentedMap):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain(v) for v in obj]
    return obj


def _to_commented(obj: Any) -> Any:
    """Recursively convert plain dict/list to ruamel containers."""
    if isinstance(obj, dict):
        cm = CommentedMap()
        for k, v in obj.items():
            cm[k] = _to_commented(v)
        return cm
    if isinstance(obj, list):
        return [_to_commented(v) for v in obj]
    return obj


# Parsed config.yaml keyed by (path, mtime_ns, size). A round-trip ruamel parse
# costs ~20 ms and startup reads the file a dozen-plus times (profile, every
# get_setting), so the CLI spent ~0.3 s re-parsing an unchanged file. Any write
# -- ours via _save_commented, or an editor's -- changes the key.
_plain_cache: Optional[Tuple[Tuple[str, int, int], Dict[str, Any]]] = None


def load_global_config() -> Dict[str, Any]:
    """Load ``config.yaml`` as a plain dict, or an empty dict if missing/invalid.

    Returns a fresh copy each call; callers may mutate it.
    """
    global _plain_cache
    path = global_config_path()
    try:
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
    except OSError:
        key = None
    if key is not None and _plain_cache is not None and _plain_cache[0] == key:
        return copy.deepcopy(_plain_cache[1])
    data = _to_plain(_load_commented())
    _plain_cache = (key, copy.deepcopy(data)) if key is not None else None
    return data


def _save_commented(data: CommentedMap) -> None:
    """Persist a CommentedMap to config.yaml with ``0o600`` perms (holds secrets)."""
    global _plain_cache
    path = global_config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _plain_cache = None
    with open(path, "w", encoding="utf-8") as f:
        _yaml.dump(data, f)
    try:
        os.chmod(path, 0o600)
    except OSError:
        # Non-fatal on platforms where chmod has no effect; contents are saved.
        pass


def save_global_config(config: Dict[str, Any]) -> None:
    """Persist a plain dict to config.yaml with ``0o600`` perms.

    Note: this performs a fresh dump from a plain dict, so any comments that
    existed in the file are lost. For comment-preserving writes use
    :func:`upsert_profile` / :func:`set_active_profile`, which round-trip the
    existing file. This function is kept for tests and ad-hoc callers that
    build a config dict from scratch.
    """
    _save_commented(_to_commented(config))


def get_active_profile_name(config: Optional[Dict[str, Any]] = None) -> str:
    """Return the active profile name, defaulting to ``default``."""
    data = load_global_config() if config is None else config
    return data.get("active_profile") or DEFAULT_PROFILE_NAME


def get_profiles(config: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """Return the ``profiles`` map, or an empty dict."""
    data = load_global_config() if config is None else config
    profiles = data.get("profiles")
    return profiles if isinstance(profiles, dict) else {}


def get_profile(name: Optional[str] = None, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return a single profile dict (the active one if ``name`` is None)."""
    data = load_global_config() if config is None else config
    profiles = get_profiles(data)
    if name is None:
        name = get_active_profile_name(data)
    profile = profiles.get(name)
    return profile if isinstance(profile, dict) else {}


def resolve_cron_profile_spec(profile_name: str, model_role: str = "") -> tuple[str, str, bool]:
    """Check whether a job's ``(profile, model_role)`` is currently configured.

    Returns ``(effective_profile, effective_role, is_valid)``. An empty
    ``profile_name`` means "follow default" and is always valid.
    """
    name = (profile_name or "").strip()
    role = (model_role or "").strip()
    if not name:
        return ("", "", True)
    prof = get_profile(name)
    if not prof or not prof.get("model_provider"):
        return ("", "", False)
    if role == "auxiliary":
        aux = prof.get("auxiliary_model")
        if not isinstance(aux, dict) or not aux.get("model_name"):
            return ("", "", False)
        return (name, "auxiliary", True)
    return (name, "main" if role == "main" else "", True)


RESPONSES_REASONING_CHOICES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def reasoning_effort_field(config: Dict[str, Any]) -> str:
    return "reasoning" if config.get("wire_api") == "responses" else "reasoning_effort"


def reasoning_effort_options(profile: Dict[str, Any], effective: Dict[str, Any]) -> List[str]:
    """Use the endpoint's declared values, not a model-name capability guess."""
    if any(profile.get(key) != effective.get(key) for key in ("model_provider", "model_name")):
        return []
    if reasoning_effort_field(profile) != reasoning_effort_field(effective):
        return []
    if profile.get("base_url") and profile["base_url"].rstrip("/") != (effective.get("base_url") or "").rstrip("/"):
        return []
    # The native Kimi adapter uses a thinking budget, not the effort field.
    if effective.get("model_provider") == "kimi":
        return []
    field = reasoning_effort_field(effective)
    if field in (effective.get("extra_body") or {}):
        return []
    options = profile.get("reasoning_effort_options")
    if not isinstance(options, list):
        return []
    declared = dict.fromkeys(option.strip() for option in options if isinstance(option, str) and option.strip())
    if field == "reasoning":
        return [option for option in declared if option in RESPONSES_REASONING_CHOICES]
    return list(declared)


def session_reasoning_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the profile defaults intact so a new session never inherits an override."""
    result = {key: config.get(key) for key in ("reasoning", "reasoning_effort")}
    if effort := config.get("reasoning_effort_override"):
        result[reasoning_effort_field(config)] = effort
    return result


def set_active_profile(name: str) -> bool:
    """Mark ``name`` as the active profile. Returns False if it does not exist.

    Round-trips the YAML file so user comments are preserved.
    """
    data = _load_commented()
    profiles = data.get("profiles")
    if not isinstance(profiles, CommentedMap) or name not in profiles:
        return False
    data["active_profile"] = name
    _save_commented(data)
    return True


# ---------- Project-scoped profile override ----------
#
# Active profile has two layers:
#   1. Project override: ~/.agentica/projects/<user>/<key>/project.json
#      field ``active_profile`` (this section)
#   2. Global default:   config.yaml -> active_profile
#
# Shares the same project directory as SessionLog / tool-result spill files
# via :mod:`agentica.config.project`. Deliberately keyed by work_dir (not git
# toplevel) so it aligns with Workspace / AGENTICA_HOME and works for
# non-git directories with zero fallback logic.

def _project_meta_path(work_dir: str) -> str:
    from agentica.config.project import project_base_dir, project_file_path

    return str(project_file_path(project_base_dir(work_dir)))


def get_project_profile(work_dir: Optional[str]) -> Optional[str]:
    """Return the project-scoped active profile name, or None if not set."""
    if not work_dir:
        return None
    from agentica.config.project import get_project_active_profile, project_base_dir

    return get_project_active_profile(project_base_dir(work_dir))


def set_project_profile(work_dir: str, name: str) -> None:
    """Persist the project-scoped active profile. Does NOT touch config.yaml."""
    from agentica.config.project import (
        ensure_project_work_dir,
        project_base_dir,
        set_project_active_profile,
    )

    base = project_base_dir(work_dir)
    ensure_project_work_dir(base, work_dir)
    set_project_active_profile(base, name)


def clear_project_profile(work_dir: str) -> bool:
    """Remove project-scoped override. Returns True if a profile was cleared."""
    if not work_dir:
        return False
    from agentica.config.project import clear_project_active_profile, project_base_dir

    return clear_project_active_profile(project_base_dir(work_dir))


def resolve_active_profile_name(
    work_dir: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Resolve the effective profile name and its source.

    Precedence:
      1. project override (returns source="project")
      2. config.yaml active_profile (returns source="global")
      3. DEFAULT_PROFILE_NAME (returns source="default")

    If a project override points to a non-existent profile, it is ignored
    with a warning and we fall back to the global default.
    """
    data = load_global_config() if config is None else config
    profiles = get_profiles(data)

    project_name = get_project_profile(work_dir)
    if project_name:
        if not profiles or project_name in profiles:
            return project_name, "project"
        logger.warning(
            "Project profile override '%s' does not exist in config.yaml, "
            "falling back to global default.",
            project_name,
        )

    global_name = data.get("active_profile")
    if global_name and (not profiles or global_name in profiles):
        return global_name, "global"

    return DEFAULT_PROFILE_NAME, "default"


def upsert_profile(name: str, profile: Dict[str, Any], make_active: bool = True) -> None:
    """Create or update a named profile and optionally make it active.

    Round-trips the YAML file so user comments are preserved. ``None`` values
    are dropped so the stored profile stays clean / hand-editable.
    """
    data = _load_commented()
    profiles = data.get("profiles")
    if not isinstance(profiles, CommentedMap):
        profiles = CommentedMap()
        data["profiles"] = profiles
    profiles[name] = CommentedMap(
        (k, _to_commented(v)) for k, v in profile.items() if v is not None
    )
    if make_active or "active_profile" not in data:
        data["active_profile"] = name
    _save_commented(data)


def delete_profile(name: str) -> bool:
    """Delete a named profile. Returns False if it does not exist.

    If the active profile is deleted, fall back to the first remaining profile
    (or the default profile name if none remain). Round-trips YAML so user
    comments are preserved.
    """
    data = _load_commented()
    profiles = data.get("profiles")
    if not isinstance(profiles, CommentedMap) or name not in profiles:
        return False
    profiles.pop(name)
    if data.get("active_profile") == name:
        remaining = list(profiles.keys())
        data["active_profile"] = remaining[0] if remaining else DEFAULT_PROFILE_NAME
    _save_commented(data)
    return True


def get_setting(key: str, default: Any = None, config: Optional[Dict[str, Any]] = None) -> Any:
    """Read a value from the top-level ``settings`` block of config.yaml.

    The ``settings`` block holds CLI behaviour toggles (e.g. cron / markdown)
    that are not tied to a model profile. Returns ``default`` when missing.
    """
    data = load_global_config() if config is None else config
    settings = data.get("settings")
    if not isinstance(settings, dict):
        return default
    return settings.get(key, default)


# Seconds to wait on a person (an approval card, an agent's question) before
# moving on. Long enough to read and answer, short enough that stepping away
# does not leave a turn idle for hours.
DEFAULT_HUMAN_WAIT_TIMEOUT = 300


def human_wait_timeout() -> float:
    """``settings.human_wait_timeout`` for every surface; 0 means wait forever."""
    return float(get_setting("human_wait_timeout", DEFAULT_HUMAN_WAIT_TIMEOUT) or 0)


def set_setting(key: str, value: Any) -> None:
    """Upsert a key in the top-level ``settings`` block (comment-preserving).

    Round-trips the YAML file so user comments are kept. ``None`` deletes the key.
    """
    data = _load_commented()
    settings = data.get("settings")
    if not isinstance(settings, CommentedMap):
        settings = CommentedMap()
        data["settings"] = settings
    if value is None:
        settings.pop(key, None)
    else:
        settings[key] = _to_commented(value)
    _save_commented(data)


def find_profile_for_provider(provider: str, base_url: Optional[str] = None) -> Dict[str, Any]:
    """Return the first profile matching ``provider`` (and ``base_url`` if given).

    Profiles are the key store now that cli_config.json is gone, so this is how
    a previously-saved key for a different provider is looked up (e.g. when the
    user switches providers in ``/model``, or when the auxiliary model uses a
    different provider whose key lives in another profile).
    """
    for p in get_profiles().values():
        if p.get("model_provider") == provider:
            if base_url is None:
                return p
            p_base = (p.get("base_url") or "").rstrip("/")
            if p_base == base_url.rstrip("/"):
                return p
    return {}


def _inject_env(key: str, value: Optional[str]) -> None:
    """Set ``os.environ[key] = value`` only if not already set (shell wins)."""
    if value and not os.environ.get(key):
        os.environ[key] = str(value)


def apply_global_config() -> Dict[str, Any]:
    """Project the active profile + free-form ``env`` block into ``os.environ``.

    Called once at import time from :mod:`agentica.config`, *after* ``.env`` has
    been loaded, so the precedence (highest first) is::

        shell env  >  .env  >  config.yaml

    Injection uses ``setdefault`` semantics — an already-present env var is
    never overwritten. Returns the active profile dict (possibly empty) so
    callers can reuse the resolved model config without re-reading the file.
    """
    config = load_global_config()
    if not config:
        return {}

    # 1. Free-form env block (arbitrary keys: tool API keys, tracing, etc.).
    env_block = config.get("env")
    if isinstance(env_block, dict):
        for k, v in env_block.items():
            _inject_env(str(k), v if v is None else str(v))

    # 2. Active profile -> provider-specific env vars.
    profile = get_profile(config=config)
    if profile:
        provider = profile.get("model_provider")
        api_key = profile.get("api_key")
        base_url = profile.get("base_url")
        if provider and api_key:
            _inject_env(provider_api_key_env(provider), api_key)
        # For OpenAI-compatible custom endpoints, also seed OPENAI_BASE_URL so a
        # base_url defined purely in config.yaml takes effect without a flag.
        if provider in ("openai",) and base_url:
            _inject_env(OPENAI_BASE_URL_ENV, base_url)
    return profile


def write_commented_template(path: Optional[str] = None) -> None:
    """Write a fresh, fully-commented config.yaml template (first-run onboarding).

    Overwrites ``path`` (defaults to :func:`global_config_path`) with the
    documented schema and ``0o600`` perms. Intended only when no config.yaml
    exists yet, so we never clobber a user's hand-edited file.
    """
    target = path or global_config_path()
    os.makedirs(os.path.dirname(target), exist_ok=True)
    template = _CONFIG_TEMPLATE
    with open(target, "w", encoding="utf-8") as f:
        f.write(template)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass


_CONFIG_TEMPLATE = """\
# Agentica configuration — shared by the SDK and the CLI.
# Hand-edit freely; comments are preserved on programmatic writes.
# Switch the active profile at runtime with: /model profile <name>

active_profile: default

# Named model profiles — add one per provider/endpoint you use. Example:
#   default:
#     # --- main model (user-facing turns) ---
#     model_provider: deepseek
#     model_name: deepseek-v4-flash
#     base_url: https://api.deepseek.com
#     api_key: sk-...
#     # optional tuning (omit to use model/factory defaults):
#     #   wire_api: responses        # OpenAI only; omit for Chat Completions
#     #   reasoning: high            # OpenAI Responses API
#     #   reasoning_effort: max      # Chat Completions: any string, passed through
#     #   max_tokens: 8192           # output token limit
#     #   context_window: 1000000    # context limit; overrides catalog value
#     #   temperature: 0.7
#     #   top_p: 0.95
#     #   extra_body / extra_headers: raw passthrough dicts, hand-edit only,
#     #     for endpoints whose tuning knobs don't map to a standard OpenAI
#     #     param (e.g. extra_body: {chat_template_kwargs: {reasoning_effort: high}})
#     # optional prompt caching for OpenAI-compatible proxies fronting Claude:
#     #   enable_cache_control, cache_control_messages,
#     #   cache_control_session_header (sticky-routing header for cache hits).
#     # --- optional auxiliary model (background calls + `task` subagent tool) ---
#     # A cheaper/faster model here saves cost on memory extraction, context
#     # compression, and delegated subtasks. Omit to reuse the main model.
#     # auxiliary_model:
#     #   model_provider: zhipuai
#     #   model_name: glm-4.7-flash
#     #   base_url: https://open.bigmodel.cn/api/paas/v4
#     #   api_key: sk-...
#     # --- optional cross-provider fallback chain (resilience) ---
#     # Tried after the main model exhausts max_api_retry (or on a hard
#     # outage / content filter). Use a DIFFERENT provider than the main.
#     # fallback_models:
#     #   - model_provider: zhipuai
#     #     model_name: glm-4.7-flash
#     #     base_url: https://open.bigmodel.cn/api/paas/v4
#     #     api_key: sk-...
#     # max_api_retry: 2        # API attempts per model (CLI default: 2)
profiles:

# Free-form env block: arbitrary keys injected into os.environ.
# Shell / .env values still win over these (setdefault semantics).
# Common keys you may want here (uncomment / fill in what you need; the
# equivalent .env.example keys still work too, this is just the recommended
# home for them going forward):
env: {}
#   # --- search / web tools ---
#   JINA_API_KEY:               # read_url_content(reader) via Jina
#   SERPER_API_KEY:             # Google search via serper.dev
#   EXA_API_KEY:                # Exa search
#   BOCHA_API_KEY:              # Bocha search
#   # --- shell tool safety (execute/run_shell_command) ---
#   SHELL_COMMAND_CONTROL: denylist   # allowlist|denylist (default: denylist)
#   SHELL_DENYLIST: "sudo,su"         # used when SHELL_COMMAND_CONTROL=denylist
#   SHELL_ALLOWLIST: ""               # used when SHELL_COMMAND_CONTROL=allowlist
#   # --- huggingface (IMAGE_PROVIDER=huggingface) ---
#   HUGGINGFACE_IMAGE_MODEL: CompVis/stable-diffusion-v1-4
#   HUGGINGFACE_API_TOKEN:
#   # --- logging ---
#   AGENTICA_LOG_LEVEL: INFO
#   AGENTICA_LOG_FILE: ""
#   # --- Langfuse tracing (https://langfuse.com/docs) ---
#   LANGFUSE_SECRET_KEY:
#   LANGFUSE_PUBLIC_KEY:
#   LANGFUSE_BASE_URL: "https://cloud.langfuse.com"
#   LANGFUSE_TIMEOUT: 300

# SDK-wide behavior defaults (not tied to a model profile) — the CLI, the
# gateway (web), and any SDK-created Agent/DeepAgent inherit these unless a
# caller passes the equivalent constructor argument explicitly.
settings:
#  cli_markdown: auto        # off|auto|on — Markdown the assistant reply; complete blocks stream live
#  builtin_memory: true      # false disables built-in save/search/forget_memory, MEMORY.md,
#                            # and auto-extract (e.g. when using an external MCP memory hub);
#                            # AGENTS.md and search_session/session_recall stay enabled
#                            # (takes effect on new agents / gateway restart).
#  num_history_turns:        # cap on replayed turns; unset = whole context window
#  max_concurrent_subagents: 8  # integer 1–16 per parent session; takes effect on new agents
#  enable_evict: true        # Layer 1: prune old tool results at the compaction line
#  enable_auto_compact: true # Layer 2: open an empty window when full
#                            # (/compact still works when this is false)
#  compact_token_limit:      # optional working cap (absolute tokens). Does
#                            # not rewrite the model's context_window. Layer 2
#                            # fires at min(this, window×0.95). Unset = 95% of
#                            # the provider window. Prefer the same field on a
#                            # profile when only one model needs a smaller cap.
#  resume_cwd: ask           # ask|session|current — directory to use when /resume
#                            # picks a session started in another directory
#  human_wait_timeout: 300   # seconds the CLI and the gateway (Web / Desktop /
#                            # IM) wait on the agent's question or approval
#                            # card. A question then lets the agent go on
#                            # without an answer; an approval is not granted.
#                            # 0 = wait forever.
#  media_model:              # gateway: Gemini used to describe/transcribe
#                            # inbound image/voice/video the base model cannot
#                            # take natively. model_name defaults to
#                            # gemini-3.6-flash when omitted; provider or
#                            # base_url is required (no guessed endpoint).
#    model_provider: openai
#    model_name: gemini-3.6-flash
#    base_url: https://generativelanguage.googleapis.com/v1beta/openai
#    api_key: ...
"""
