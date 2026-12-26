# -*- coding: utf-8 -*-
"""
Default model resolution for callers that did not pass an explicit model.
"""
from os import getenv
from typing import Any, Dict, List, Optional, Tuple

from agentica.model.base import Model


# Provider key → (primary env var, optional fallback env var)
_PROVIDER_ENV_VARS: dict[str, Tuple[str, Optional[str]]] = {
    "openai": ("OPENAI_API_KEY", None),
    "anthropic": ("ANTHROPIC_API_KEY", None),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "deepseek": ("DEEPSEEK_API_KEY", None),
    "ark": ("ARK_API_KEY", None),
    "zhipuai": ("ZAI_API_KEY", "ZHIPUAI_API_KEY"),
    "qwen": ("DASHSCOPE_API_KEY", None),
    "moonshot": ("MOONSHOT_API_KEY", None),
    "yi": ("YI_API_KEY", None),
    "xai": ("XAI_API_KEY", None),
    "openrouter": ("OPENROUTER_API_KEY", None),
    "together": ("TOGETHER_API_KEY", None),
    "fireworks": ("FIREWORKS_API_KEY", None),
    "sambanova": ("SAMBANOVA_API_KEY", None),
    "nvidia": ("NVIDIA_API_KEY", None),
    "internlm": ("INTERNLM_API_KEY", None),
}

DEFAULT_PROVIDER_ORDER = tuple(_PROVIDER_ENV_VARS.keys())


def _configured_api_key(provider_key: str) -> Optional[str]:
    primary, fallback = _PROVIDER_ENV_VARS[provider_key]
    value = getenv(primary)
    if value is None and fallback:
        value = getenv(fallback)
    return value


def provider_env_var(provider_key: str) -> Optional[str]:
    """Primary env var that holds this provider's API key, or None if unknown.

    Each provider's model client reads its own variable.
    """
    pair = _PROVIDER_ENV_VARS.get(provider_key)
    return pair[0] if pair else None


# Model class name → provider key. Only the base classes appear: OpenAI-compatible
# providers created via agentica.llm.create_model(...) return plain OpenAIChat
# instances (with their own base_url), so every OpenAI-compatible provider lands
# on "openai". AzureOpenAIChat subclasses OpenAIChat but stands
# EARLIER in the MRO, so it is detected first. A third-party Model class
# agentica does not know maps to nothing.
_MODEL_CLASS_PROVIDERS = {
    "OpenAIChat": "openai",
    "AzureOpenAIChat": "azure",
    "Claude": "anthropic",
    "Gemini": "gemini",
}


def provider_for_model(model: Model) -> Optional[str]:
    """The provider key a Model instance belongs to, or None if unrecognized."""
    for klass in type(model).__mro__:
        provider = _MODEL_CLASS_PROVIDERS.get(klass.__name__)
        if provider:
            return provider
    return None


def model_display_label(model: Optional[Model]) -> Optional[str]:
    """Short ``provider/id`` label for a Model, or None when there is none.

    Used where the user needs to see which model is about to run rather than a
    Model object: ``task`` prints the subagent's tier model on the call line.
    An id that already carries a slash (a proxy-style ``openai/glm-5``) is left
    whole instead of gaining a second provider prefix.
    """
    if model is None:
        return None
    model_id = str(getattr(model, "id", "") or "").strip()
    if not model_id or model_id == "not-provided":
        return None
    provider = provider_for_model(model)
    if provider and "/" not in model_id:
        return f"{provider}/{model_id}"
    return model_id


_DEFAULT_PROVIDER_MODEL_IDS: dict[str, Tuple[str, Optional[str]]] = {
    # provider_key -> (default_model_id, optional env_var override)
    "deepseek": ("deepseek-v4-flash", "DEEPSEEK_MODEL_NAME"),
    "ark": ("doubao-1.5-pro-32k", "ARK_MODEL_NAME"),
    "zhipuai": ("glm-4.7-flash", None),
    "zai": ("glm-4.7-flash", None),
    "qwen": ("qwen-max", None),
    "moonshot": ("kimi-k2.5", None),
    "yi": ("yi-lightning", None),
    "xai": ("grok-beta", None),
    "grok": ("grok-beta", None),
    "openrouter": ("gpt-4o", None),
    "together": ("meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", None),
    "fireworks": ("accounts/fireworks/models/firefunction-v2", None),
    "sambanova": ("Meta-Llama-3.1-8B-Instruct", None),
    "nvidia": ("deepseek-ai/deepseek-v4-flash", "NVIDIA_MODEL_NAME"),
    "internlm": ("internlm2.5-latest", None),
}


def default_model_id_for_provider(provider_key: str) -> str:
    """Return the default model ID for an OpenAI-compatible provider key."""
    normalized = provider_key.strip().lower()
    pair = _DEFAULT_PROVIDER_MODEL_IDS.get(normalized)
    if pair is None:
        known = ", ".join(sorted(_DEFAULT_PROVIDER_MODEL_IDS))
        raise ValueError(
            f"Unknown OpenAI-compatible provider {provider_key!r}; expected one of: {known}"
        )
    default_id, env_var = pair
    return (getenv(env_var) or default_id) if env_var else default_id


def _create_model(provider_key: str) -> Model:
    if provider_key == "openai":
        from agentica.model.openai import OpenAIChat
        return OpenAIChat(api_key=getenv("OPENAI_API_KEY"))
    if provider_key == "anthropic":
        from agentica.model.anthropic.claude import Claude
        return Claude(api_key=getenv("ANTHROPIC_API_KEY"))
    if provider_key == "gemini":
        from agentica.model.google.gemini import Gemini
        return Gemini(api_key=getenv("GEMINI_API_KEY") or getenv("GOOGLE_API_KEY"))
    from agentica.llm.factory import create_model
    return create_model(f"{provider_key}:{default_model_id_for_provider(provider_key)}")


def create_default_model() -> Model:
    """Create a default model from configured provider credentials.

    Preserve the historical OpenAI default when ``OPENAI_API_KEY`` is present,
    then fall through to other configured providers in a deterministic order.
    """
    for provider_key in DEFAULT_PROVIDER_ORDER:
        if _configured_api_key(provider_key):
            return _create_model(provider_key)

    env_names = []
    for provider_key in DEFAULT_PROVIDER_ORDER:
        primary, fallback = _PROVIDER_ENV_VARS[provider_key]
        env_names.append(primary)
        if fallback:
            env_names.append(fallback)

    raise RuntimeError(
        "No default LLM provider is configured. Pass model=... explicitly or set "
        f"one of: {', '.join(env_names)}."
    )


def create_profile_model_bundle(
    profile_name: Optional[str] = None,
    work_dir: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Build ``model``, ``auxiliary_model``, ``fallback_models``, ``max_api_retry``,
    and ``compact_token_limit`` from a ``config.yaml`` profile using the same
    factory rules as the CLI (including ``enable_cache_control``,
    ``cache_control_messages``, ``cache_control_session_header``,
    ``extra_body``, ``extra_headers``, ``default_headers``).
    """
    from agentica.cli.runtime import (
        _build_fallback_models,
        _build_sibling_model,
        _resolve_compact_token_limit,
        get_model,
    )
    from agentica.cli.setup import resolve_named_profile_config
    from agentica.config.profiles import get_profile, resolve_active_profile_name

    name = profile_name
    if not name:
        name, _ = resolve_active_profile_name(work_dir=work_dir)
    if not name or not get_profile(name):
        return None
    cfg = resolve_named_profile_config(name)
    if not cfg.get("model_provider") or not cfg.get("model_name"):
        return None
    model = get_model(
        model_provider=cfg["model_provider"],
        model_name=cfg["model_name"],
        base_url=cfg.get("base_url"),
        api_key=cfg.get("api_key"),
        wire_api=cfg.get("wire_api"),
        max_tokens=cfg.get("max_tokens"),
        temperature=cfg.get("temperature"),
        reasoning_effort=cfg.get("reasoning_effort"),
        reasoning=cfg.get("reasoning"),
        top_p=cfg.get("top_p"),
        context_window=cfg.get("context_window"),
        enable_cache_control=cfg.get("enable_cache_control"),
        cache_control_messages=cfg.get("cache_control_messages"),
        cache_control_session_header=cfg.get("cache_control_session_header"),
        extra_body=cfg.get("extra_body"),
        extra_headers=cfg.get("extra_headers"),
        default_headers=cfg.get("default_headers"),
    )
    auxiliary_model = _build_sibling_model(cfg, "auxiliary")
    fallback_models: List[Model] = _build_fallback_models(cfg)
    max_api_retry = cfg.get("max_api_retry")
    return {
        "profile_name": name,
        "model": model,
        "auxiliary_model": auxiliary_model,
        "fallback_models": fallback_models,
        "max_api_retry": int(max_api_retry) if max_api_retry is not None else 2,
        "compact_token_limit": _resolve_compact_token_limit(cfg),
    }
