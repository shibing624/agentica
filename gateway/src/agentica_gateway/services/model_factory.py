# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 
Model factory: instantiates configured LLM models.

Extracted from AgentService to keep model creation logic independently testable
and to reduce AgentService's responsibility count.
"""
import asyncio
import dataclasses
from typing import Any, Optional

from agentica.model.cost import get_model_supports_images
from agentica.utils.log import logger
from .media_understanding import is_gemini


def resolve_supports_images(explicit: Optional[bool], model_name: str) -> bool:
    """Resolve effective image-input capability: honor explicit bool, else auto-detect."""
    if explicit is not None:
        return bool(explicit)
    return bool(get_model_supports_images(model_name) or is_gemini(model_name))


def create_model(
    model_provider: str,
    model_name: str,
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    wire_api: str = "",
    max_tokens: int = 0,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    context_window: int = 0,
    supports_images: Optional[bool] = None,
    reasoning: str = "",
    reasoning_effort: str = "",
    thinking: str = "",
    enable_cache_control: Optional[bool] = None,
    cache_control_messages: Optional[int] = None,
    cache_control_session_header: Optional[str] = None,
    extra_body: Optional[dict[str, Any]] = None,
    extra_headers: Optional[dict[str, Any]] = None,
    default_headers: Optional[dict[str, Any]] = None,
) -> Any:
    """Instantiate the configured LLM model.

    Provider instantiation is delegated to ``agentica.llm`` (``create_model`` /
    ``list_llm_providers`` covering OpenAI, Anthropic/Claude, Kimi, Azure,
    Ollama, LiteLLM, and OpenAI-compatible presets, with fallback to custom
    registered plugins). This factory only owns the gateway-specific request
    tuning (thinking mode, reasoning effort, sampling).

    Args:
        model_provider: Provider slug (e.g. "openai", "zhipuai", "ark").
        model_name: Model identifier (e.g. "gpt-4o", "glm-4.7-flash").
        base_url: Optional override for the provider's base URL.
        api_key: Optional override for the provider's API key.
        wire_api: ``responses`` selects OpenAI Responses API; empty or
            ``chat_completions`` uses the provider's default model class.
        max_tokens: Output token limit (0 = leave model default).
        temperature: Sampling temperature (None = leave default).
        top_p: Nucleus sampling probability (None = leave default).
        context_window: Context limit; overrides the catalog auto-detected
            value. NOT sent to the API — set on the instance for budget /
            compression / status display only.
        reasoning: Responses API effort: none|minimal|low|medium|high|xhigh|max.
        reasoning_effort: passed through as-is (no enum). Ignored for
            Anthropic-family providers which use a thinking budget instead.
        thinking: enabled|disabled|auto — Anthropic-family providers use a
            ``thinking`` dict; others get it via ``extra_body``.

    Returns:
        A Model instance ready for use by an Agent.

    Raises:
        ValueError: If the provider is not recognized or tuning is invalid.
    """
    _ANTHROPIC_PROVIDERS = {"kimi", "anthropic", "claude"}
    _CLAUDE_PROVIDERS = {"anthropic", "claude"}
    _GEMINI_PROVIDERS = {"gemini", "google"}
    normalized_provider = (model_provider or "").strip().lower()
    if normalized_provider in _CLAUDE_PROVIDERS and reasoning_effort == "off":
        from agentica.model.anthropic.claude import is_claude_opus_5

        if is_claude_opus_5(model_name):
            reasoning_effort = ""
    effective_wire_api = wire_api or "chat_completions"
    if effective_wire_api not in ("chat_completions", "responses"):
        raise ValueError("wire_api must be either 'chat_completions' or 'responses'")
    if wire_api and normalized_provider != "openai":
        raise ValueError("wire_api requires model_provider='openai'")
    if reasoning and effective_wire_api != "responses":
        raise ValueError("reasoning requires wire_api='responses'")
    if effective_wire_api == "responses" and reasoning_effort:
        raise ValueError("Responses API uses reasoning, not reasoning_effort")
    from agentica.config.profiles import RESPONSES_REASONING_CHOICES

    if reasoning and reasoning not in RESPONSES_REASONING_CHOICES:
        raise ValueError(f"Invalid Responses reasoning effort: {reasoning!r}")

    params: dict[str, Any] = {"timeout": 300}
    if base_url:
        params["base_url"] = base_url
    if api_key:
        params["api_key"] = api_key
    if max_tokens:
        params["max_tokens"] = max_tokens
    if temperature is not None:
        params["temperature"] = temperature
    if top_p is not None:
        params["top_p"] = top_p
    if reasoning:
        params["reasoning"] = reasoning

    # Thinking mode — Anthropic-family gets a dict, others go via extra_body.
    # A Claude profile with an effort uses adaptive thinking instead (the
    # Claude class builds it, as in the CLI). Without one, "enabled" leaves
    # thinking to the model: Claude 4.7 and later reject a fixed budget.
    claude_adaptive = normalized_provider in _CLAUDE_PROVIDERS and bool(reasoning_effort)
    if thinking and thinking in ("enabled", "disabled", "auto") and not claude_adaptive:
        if thinking == "disabled" and normalized_provider in _ANTHROPIC_PROVIDERS:
            # A budget next to "disabled" is rejected.
            params["thinking"] = {"type": "disabled"}
        elif normalized_provider in _CLAUDE_PROVIDERS:
            pass
        elif normalized_provider in _ANTHROPIC_PROVIDERS:
            params["thinking"] = {"type": thinking, "budget_tokens": 8000}
        elif normalized_provider in _GEMINI_PROVIDERS:
            if thinking == "disabled":
                params["thinking_config"] = {"thinkingBudget": 0}
            elif thinking == "enabled" and not reasoning_effort:
                params["thinking_config"] = {"includeThoughts": True}
        else:
            params["extra_body"] = {"thinking": {"type": thinking}}
        logger.info(f"Model thinking mode: {thinking} (provider={normalized_provider})")

    if normalized_provider in _ANTHROPIC_PROVIDERS:
        if default_headers:
            params["default_headers"] = dict(default_headers)
    else:
        if normalized_provider in _GEMINI_PROVIDERS and default_headers:
            params["default_headers"] = dict(default_headers)
        if extra_body:
            merged_body = dict(params.get("extra_body") or {})
            merged_body.update(extra_body)
            params["extra_body"] = merged_body
        if extra_headers:
            params["extra_headers"] = dict(extra_headers)

    # Reasoning effort — any string the endpoint accepts. Claude takes it as
    # adaptive-thinking effort; Kimi skips it (thinking budget instead);
    # DeepSeek/OpenAI/OpenRouter/Gemini take it as a top-level field; other
    # OpenAI-compatible providers get it via extra_body.
    effort = reasoning_effort
    if effort:
        if claude_adaptive:
            params["reasoning_effort"] = effort
        elif normalized_provider not in _ANTHROPIC_PROVIDERS:
            if normalized_provider in ("deepseek", "openai", "openrouter", "gemini", "google"):
                params["reasoning_effort"] = effort
            else:
                extra = params.get("extra_body") or {}
                extra["reasoning_effort"] = effort
                params["extra_body"] = extra
            logger.info(f"Reasoning effort: {effort} (provider={normalized_provider})")

    # Delegate instantiation:
    # 1. OpenAI Responses wire_api uses OpenAIResponsesModel via agentica.llm.
    # 2. Explicit custom overrides registered via agentica.model.providers
    #    (register_provider(..., overwrite=True) or agentica.providers entry points)
    #    take precedence over built-in presets so deployments can override endpoints.
    # 3. Built-in and OpenAI-compatible presets dispatch through agentica.llm.
    from agentica.llm import create_model as llm_create_model, list_llm_providers
    from agentica.model.providers import get_custom_provider_factory

    llm_slug = "anthropic" if normalized_provider == "claude" else normalized_provider
    supported_llm = set(list_llm_providers())

    if effective_wire_api == "responses":
        model = llm_create_model(f"openai-responses:{model_name}", **params)
    else:
        custom_factory = get_custom_provider_factory(normalized_provider)
        if custom_factory is None and llm_slug != normalized_provider:
            custom_factory = get_custom_provider_factory(llm_slug)
        if custom_factory is not None:
            model = custom_factory(id=model_name, **params)
        elif llm_slug in supported_llm:
            model = llm_create_model(f"{llm_slug}:{model_name}", **params)
        else:
            raise ValueError(
                f"Unknown model_provider '{model_provider}'. "
                f"Supported providers: {sorted(supported_llm)}"
            )

    fields = type(model).__dataclass_fields__ if dataclasses.is_dataclass(model) else {}
    if enable_cache_control is not None and "enable_cache_control" in fields:
        model.enable_cache_control = enable_cache_control
    if effective_wire_api == "chat_completions" and cache_control_messages is not None and "cache_control_messages" in fields:
        model.cache_control_messages = cache_control_messages
    if cache_control_session_header and "cache_control_session_header" in fields:
        model.cache_control_session_header = cache_control_session_header

    # context_window is NOT an API param — set on the instance for budget /
    # compression / status display. Overrides the catalog auto-detected value.
    if context_window:
        try:
            model.context_window = context_window
        except (AttributeError, TypeError):
            logger.debug(f"Could not set context_window on {type(model).__name__}")
    if supports_images is not None and "supports_images" in fields:
        model.supports_images = bool(supports_images)

    return model


def _gateway_cron_job_runner(job: Any) -> dict:
    """Start one run of a cron job now; return where it will land.

    Called from ``CronTool``'s sync tool entrypoint, in a worker thread. The
    run is handed to the gateway's scheduler on its own loop and not waited
    for: it is a turn of the job's conversation, which may be the very
    conversation making this call — waiting would deadlock on it.
    """
    from .. import deps

    if deps.scheduler is None or deps.main_loop is None:
        return {"job_id": job.id, "status": "failed", "error": "Scheduler not ready"}

    async def _start() -> dict:
        return deps.scheduler.run_now(job)

    return asyncio.run_coroutine_threadsafe(_start(), deps.main_loop).result(timeout=10)
