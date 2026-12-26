# -*- encoding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Pure stateless LLM model factory and clean constructor wrappers.

Zero coupling to Agent or Runner. Every provider SDK is imported lazily on
model construction so ``import agentica.llm`` stays fast and dependency-light.
"""
from __future__ import annotations

import inspect
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from agentica.model.base import Model


_UNSET = object()


@dataclass(frozen=True)
class _OpenAICompatPreset:
    """Declarative metadata for an OpenAI-compatible provider endpoint.

    Supplies only endpoint / metadata / API-key env-var fallbacks; callers
    always provide ``<model_id>`` explicitly (no stale hardcoded model names).
    Per-model capabilities such as ``context_window`` and ``supports_images``
    are resolved from the central catalog in ``agentica.model.cost`` via
    ``Model.__post_init__`` (e.g. DeepSeek models resolve their catalog window
    automatically) unless explicitly overridden by caller kwargs.
    """

    name: str
    provider: str
    base_url: str
    api_key_envs: Tuple[str, ...]


_OPENAI_COMPAT_PRESETS: Dict[str, _OpenAICompatPreset] = {
    "deepseek": _OpenAICompatPreset(
        name="DeepSeek",
        provider="DeepSeek",
        base_url="https://api.deepseek.com",
        api_key_envs=("DEEPSEEK_API_KEY",),
    ),
    "moonshot": _OpenAICompatPreset(
        name="MoonShot",
        provider="MoonShot",
        base_url="https://api.moonshot.cn/v1",
        api_key_envs=("MOONSHOT_API_KEY",),
    ),
    "ark": _OpenAICompatPreset(
        name="Ark",
        provider="ByteDance Volcengine Ark",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        api_key_envs=("ARK_API_KEY",),
    ),
    "together": _OpenAICompatPreset(
        name="Together",
        provider="Together",
        base_url="https://api.together.xyz/v1",
        api_key_envs=("TOGETHER_API_KEY",),
    ),
    "xai": _OpenAICompatPreset(
        name="Grok",
        provider="xAI",
        base_url="https://api.x.ai/v1",
        api_key_envs=("XAI_API_KEY",),
    ),
    "grok": _OpenAICompatPreset(
        name="Grok",
        provider="xAI",
        base_url="https://api.x.ai/v1",
        api_key_envs=("XAI_API_KEY",),
    ),
    "yi": _OpenAICompatPreset(
        name="Yi",
        provider="01.ai",
        base_url="https://api.lingyiwanwu.com/v1",
        api_key_envs=("YI_API_KEY",),
    ),
    "qwen": _OpenAICompatPreset(
        name="Qwen",
        provider="Alibaba",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key_envs=("DASHSCOPE_API_KEY",),
    ),
    "zhipuai": _OpenAICompatPreset(
        name="ZhipuAI",
        provider="ZhipuAI",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        api_key_envs=("ZAI_API_KEY", "ZHIPUAI_API_KEY"),
    ),
    "zai": _OpenAICompatPreset(
        name="ZhipuAI",
        provider="ZhipuAI",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        api_key_envs=("ZAI_API_KEY", "ZHIPUAI_API_KEY"),
    ),
    "nvidia": _OpenAICompatPreset(
        name="Nvidia",
        provider="Nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key_envs=("NVIDIA_API_KEY",),
    ),
    "sambanova": _OpenAICompatPreset(
        name="Sambanova",
        provider="Sambanova",
        base_url="https://api.sambanova.ai/v1",
        api_key_envs=("SAMBANOVA_API_KEY",),
    ),
    "openrouter": _OpenAICompatPreset(
        name="OpenRouter",
        provider="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        api_key_envs=("OPENROUTER_API_KEY",),
    ),
    "fireworks": _OpenAICompatPreset(
        name="Fireworks",
        provider="Fireworks",
        base_url="https://api.fireworks.ai/inference/v1",
        api_key_envs=("FIREWORKS_API_KEY",),
    ),
    "internlm": _OpenAICompatPreset(
        name="InternLM",
        provider="InternLM",
        base_url="https://internlm-chat.intern-ai.org.cn/puyu/api/v1/chat/completions",
        api_key_envs=("INTERNLM_API_KEY",),
    ),
}


def _make_openai(model_id: str, **kwargs: Any) -> Model:
    from agentica.model.openai.chat import OpenAIChat

    return OpenAIChat(id=model_id, **kwargs)


def _make_openai_responses(model_id: str, **kwargs: Any) -> Model:
    from agentica.model.openai.responses import OpenAIResponses

    return OpenAIResponses(id=model_id, **kwargs)


def _make_anthropic(model_id: str, **kwargs: Any) -> Model:
    from agentica.model.anthropic.claude import Claude

    return Claude(id=model_id, **kwargs)


def _make_ollama(model_id: str, **kwargs: Any) -> Model:
    from agentica.model.ollama.chat import Ollama

    return Ollama(id=model_id, **kwargs)


def _make_litellm(model_id: str, **kwargs: Any) -> Model:
    from agentica.model.litellm.chat import LiteLLMChat

    return LiteLLMChat(id=model_id, **kwargs)


def _make_azure(model_id: str, **kwargs: Any) -> Model:
    from agentica.model.azure.openai_chat import AzureOpenAIChat

    return AzureOpenAIChat(id=model_id, **kwargs)


def _make_kimi(model_id: str, **kwargs: Any) -> Model:
    from agentica.model.kimi.chat import KimiChat

    return KimiChat(id=model_id, **kwargs)


def _make_gemini(model_id: str, **kwargs: Any) -> Model:
    from agentica.model.google.gemini import Gemini

    return Gemini(id=model_id, **kwargs)


_BUILTIN_PROVIDERS: Dict[str, Callable[..., Model]] = {
    "openai": _make_openai,
    "openai-responses": _make_openai_responses,
    "anthropic": _make_anthropic,
    "gemini": _make_gemini,
    "google": _make_gemini,
    "ollama": _make_ollama,
    "litellm": _make_litellm,
    "azure": _make_azure,
    "kimi": _make_kimi,
}

_CUSTOM_PROVIDERS: Dict[str, Callable[..., Model]] = {}
_REGISTRY_LOCK = threading.RLock()


def list_llm_providers() -> List[str]:
    """Return sorted list of all supported provider slugs."""
    with _REGISTRY_LOCK:
        names = (
            set(_BUILTIN_PROVIDERS)
            | set(_OPENAI_COMPAT_PRESETS)
            | set(_CUSTOM_PROVIDERS)
        )
    return sorted(names)


def register_llm_provider(
    name: str,
    factory: Callable[..., Model],
    *,
    overwrite: bool = False,
) -> Callable[..., Model]:
    """Register a custom LLM provider factory for ``create_model("name:model_id")``.

    Args:
        name: Provider slug (case-insensitive), e.g. ``"mycorp"``.
        factory: Callable returning a ``Model``. Preferred signature is
            ``factory(model_id: str, **kwargs) -> Model``; keyword-only
            ``factory(**kwargs)`` factories (receiving ``id=model_id``) are
            also supported.
        overwrite: Allow replacing an existing provider registration.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Provider name must be a non-empty string.")
    if not callable(factory):
        raise ValueError("Provider factory must be callable.")
    slug = name.strip().lower()
    with _REGISTRY_LOCK:
        exists = (
            slug in _CUSTOM_PROVIDERS
            or slug in _BUILTIN_PROVIDERS
            or slug in _OPENAI_COMPAT_PRESETS
        )
        if exists and not overwrite:
            raise ValueError(
                f"LLM provider {slug!r} is already registered "
                "(pass overwrite=True to replace)."
            )
        _CUSTOM_PROVIDERS[slug] = factory
    return factory


def unregister_llm_provider(name: str) -> bool:
    """Remove a custom LLM provider registration. Returns True if it existed."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Provider name must be a non-empty string.")
    slug = name.strip().lower()
    with _REGISTRY_LOCK:
        return _CUSTOM_PROVIDERS.pop(slug, None) is not None


def _invoke_custom_factory(
    factory: Callable[..., Model], model_id: str, kwargs: Dict[str, Any]
) -> Model:
    """Call a custom provider factory with ``(model_id, **kwargs)`` or ``(id=model_id, **kwargs)``."""
    try:
        sig = inspect.signature(factory)
        params = list(sig.parameters.values())
    except (TypeError, ValueError):
        return factory(model_id, **kwargs)

    accepts_positional = any(
        p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in params
    )
    if accepts_positional:
        return factory(model_id, **kwargs)
    if "model" in sig.parameters:
        return factory(model=model_id, **kwargs)
    return factory(id=model_id, **kwargs)


def _instantiate_openai_compat(
    preset: _OpenAICompatPreset, model_id: str, kwargs: Dict[str, Any]
) -> Model:
    params = dict(kwargs)
    params.setdefault("name", preset.name)
    params.setdefault("provider", preset.provider)
    params.setdefault("base_url", preset.base_url)
    if not params.get("api_key"):
        for env_name in preset.api_key_envs:
            val = os.getenv(env_name)
            if val:
                params["api_key"] = val
                break
    return _make_openai(model_id, **params)


def _providers_help() -> str:
    return ", ".join(list_llm_providers())


def create_model(spec: Union[str, Model], **kwargs: Any) -> Model:
    """Create a ``Model`` from a ``"provider:model_id"`` spec, or pass through a ``Model``.

    Examples::

        create_model("openai:gpt-4o")
        create_model("anthropic:claude-sonnet-4-6", max_tokens=4096)
        create_model("deepseek:deepseek-chat", temperature=0.2)
        create_model("zhipuai:glm-4.7-flash")
        create_model(existing_model)  # returns existing_model unchanged

    Raises:
        ValueError: If ``spec`` is a ``Model`` and ``kwargs`` are also passed,
            if ``spec`` is missing ``provider:model_id``, or if the provider
            is unknown.
    """
    if isinstance(spec, Model):
        if kwargs:
            raise ValueError(
                f"create_model() received an already-constructed {type(spec).__name__} "
                f"instance together with extra keyword arguments {sorted(kwargs)}. "
                "Pass options when constructing the Model, or pass a 'provider:model_id' string."
            )
        return spec

    if not isinstance(spec, str):
        raise ValueError(
            f"create_model() expected a 'provider:model_id' string or Model instance, "
            f"got {type(spec).__name__}. Example: 'openai:gpt-4o'."
        )

    if "id" in kwargs or "model" in kwargs:
        raise ValueError(
            "Do not pass 'id' or 'model' in kwargs when 'spec' already specifies "
            "'provider:model_id'."
        )

    if ":" not in spec:
        raise ValueError(
            f"Invalid model spec {spec!r}: expected 'provider:model_id' "
            f"(example: 'openai:gpt-4o'). Supported providers: {_providers_help()}."
        )

    raw_provider, raw_model_id = spec.split(":", 1)
    provider = raw_provider.strip().lower()
    model_id = raw_model_id.strip()

    if not provider or not model_id:
        raise ValueError(
            f"Invalid model spec {spec!r}: both provider and model_id must be non-empty "
            f"(example: 'openai:gpt-4o'). Supported providers: {_providers_help()}."
        )

    with _REGISTRY_LOCK:
        custom_factory = _CUSTOM_PROVIDERS.get(provider)
    if custom_factory is not None:
        return _invoke_custom_factory(custom_factory, model_id, kwargs)

    builtin_factory = _BUILTIN_PROVIDERS.get(provider)
    if builtin_factory is not None:
        return builtin_factory(model_id, **kwargs)

    preset = _OPENAI_COMPAT_PRESETS.get(provider)
    if preset is not None:
        return _instantiate_openai_compat(preset, model_id, kwargs)

    raise ValueError(
        f"Unknown LLM provider {provider!r} in model spec {spec!r}. "
        f"Supported providers: {_providers_help()}. Example: 'openai:gpt-4o'."
    )


# ── Explicit clean constructor wrappers (model= primary, id= compat) ─────────

def _resolve_model_arg(
    model: Any,
    kwargs: Dict[str, Any],
    *,
    default: Optional[str],
    cls_name: str,
) -> str:
    has_id = "id" in kwargs
    id_val = kwargs.pop("id", None)
    if model is not _UNSET and has_id:
        if model != id_val:
            raise ValueError(
                f"{cls_name}() received conflicting 'model' ({model!r}) and 'id' ({id_val!r}); "
                "pass only 'model'."
            )
        resolved = model
    elif model is not _UNSET:
        resolved = model
    elif has_id:
        resolved = id_val
    elif default is not None:
        resolved = default
    else:
        raise ValueError(
            f"{cls_name}() requires a non-empty 'model' name (e.g. {cls_name}(model='...'))."
        )
    if not isinstance(resolved, str) or not resolved.strip():
        raise ValueError(
            f"{cls_name}() requires a non-empty string 'model', got {resolved!r}."
        )
    return resolved.strip()


def OpenAIModel(model: Any = _UNSET, **kwargs: Any) -> Model:
    """Create an OpenAI Chat Completions model (defaults to ``'gpt-4o'``)."""
    model_id = _resolve_model_arg(model, kwargs, default="gpt-4o", cls_name="OpenAIModel")
    return _make_openai(model_id, **kwargs)


def OpenAIResponsesModel(model: Any = _UNSET, **kwargs: Any) -> Model:
    """Create an OpenAI Responses API model (defaults to ``'gpt-4o'``)."""
    model_id = _resolve_model_arg(
        model, kwargs, default="gpt-4o", cls_name="OpenAIResponsesModel"
    )
    return _make_openai_responses(model_id, **kwargs)


def AnthropicModel(model: Any = _UNSET, **kwargs: Any) -> Model:
    """Create an Anthropic Claude model (defaults to ``'claude-sonnet-4-6'``)."""
    model_id = _resolve_model_arg(
        model, kwargs, default="claude-sonnet-4-6", cls_name="AnthropicModel"
    )
    return _make_anthropic(model_id, **kwargs)


def OllamaModel(model: Any = _UNSET, **kwargs: Any) -> Model:
    """Create a local Ollama model (defaults to ``'llama3.2'``)."""
    model_id = _resolve_model_arg(
        model, kwargs, default="llama3.2", cls_name="OllamaModel"
    )
    return _make_ollama(model_id, **kwargs)


def LiteLLMModel(model: Any = _UNSET, **kwargs: Any) -> Model:
    """Create a LiteLLM universal model (``model`` is required, e.g. ``'openai/gpt-4o'``)."""
    model_id = _resolve_model_arg(
        model, kwargs, default=None, cls_name="LiteLLMModel"
    )
    return _make_litellm(model_id, **kwargs)


def KimiModel(model: Any = _UNSET, **kwargs: Any) -> Model:
    """Create a Kimi model (defaults to ``'k2p5'``)."""
    model_id = _resolve_model_arg(
        model, kwargs, default="k2p5", cls_name="KimiModel"
    )
    return _make_kimi(model_id, **kwargs)


def GeminiModel(model: Any = _UNSET, **kwargs: Any) -> Model:
    """Create a native Google Gemini model (defaults to ``'gemini-2.5-flash'``)."""
    model_id = _resolve_model_arg(
        model, kwargs, default="gemini-2.5-flash", cls_name="GeminiModel"
    )
    return _make_gemini(model_id, **kwargs)


__all__ = [
    "create_model",
    "register_llm_provider",
    "unregister_llm_provider",
    "list_llm_providers",
    "OpenAIModel",
    "OpenAIResponsesModel",
    "AnthropicModel",
    "GeminiModel",
    "OllamaModel",
    "LiteLLMModel",
    "KimiModel",
]
