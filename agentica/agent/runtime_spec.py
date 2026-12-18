# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Shared runtime config and model/DeepAgent specification builders
used by both the CLI (``agentica.cli.runtime``) and the Gateway
(``agentica_gateway.services.agent_service``).

Keeping compression/compact-limit/sandbox resolution, product Tool/Memory/
Experience defaults, sibling model construction, and fallback chain assembly
in one place prevents CLI and Gateway from drifting when profile or runtime
options evolve.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional

from agentica.agent.config import (
    ExperienceConfig,
    SkillUpgradeConfig,
    ToolConfig,
    WorkspaceMemoryConfig,
)
from agentica.agent.permissions import validate_sandbox_mode
from agentica.compression.manager import parse_compact_token_limit_setting
from agentica.config.profiles import get_setting
from agentica.utils.log import logger


def resolve_compression_flags(
    agent_config: Optional[Mapping[str, Any]] = None,
    *,
    get_setting_fn: Callable[[str, Any], Any] = get_setting,
) -> tuple[bool, bool]:
    """Return ``(enable_evict, enable_auto_compact)``; explicit flag beats config.yaml."""
    cfg = agent_config or {}
    evict = cfg.get("enable_evict")
    if evict is None:
        evict = get_setting_fn("enable_evict", True)
    auto = cfg.get("enable_auto_compact")
    if auto is None:
        auto = get_setting_fn("enable_auto_compact", True)
    return bool(evict), bool(auto)


def resolve_compact_token_limit(
    agent_config: Optional[Mapping[str, Any]] = None,
    *,
    profile: Optional[Mapping[str, Any]] = None,
    get_setting_fn: Callable[[str, Any], Any] = get_setting,
) -> Optional[int]:
    """Return working token cap: explicit override -> profile -> config.yaml settings."""
    if agent_config:
        cap = parse_compact_token_limit_setting(agent_config.get("compact_token_limit"))
        if cap is not None:
            return cap
    if profile:
        cap = parse_compact_token_limit_setting(profile.get("compact_token_limit"))
        if cap is not None:
            return cap
    return parse_compact_token_limit_setting(get_setting_fn("compact_token_limit", None))


def resolve_sandbox_settings(
    agent_config: Optional[Mapping[str, Any]] = None,
    *,
    get_setting_fn: Callable[[str, Any], Any] = get_setting,
    check_os_support: bool = False,
) -> tuple[str, bool]:
    """Return ``(sandbox_mode, sandbox_network_access)``.

    When ``check_os_support=True`` (deployment-level Gateway settings), invalid
    or host-unsupported sandbox modes degrade to ``("off", False)`` with a
    warning instead of failing every session build.
    """
    cfg = agent_config or {}
    mode = cfg.get("sandbox") or get_setting_fn("sandbox", "off")
    if check_os_support:
        if mode in (None, "", "off"):
            return "off", False
        try:
            validate_sandbox_mode(mode)
        except ValueError as exc:
            logger.warning("settings.sandbox is invalid (%s); using off", exc)
            return "off", False
        from agentica.tools.os_sandbox import unsupported_reason

        reason = unsupported_reason()
        if reason:
            logger.warning("settings.sandbox=%r is ignored: %s", mode, reason)
            return "off", False
    return mode, bool(get_setting_fn("sandbox_network_access", False))


_FALSE_STRINGS = frozenset({"", "0", "false", "no", "off"})
_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})


def resolve_builtin_memory(
    *,
    get_setting_fn: Callable[[str, Any], Any] = get_setting,
) -> bool:
    """Return whether built-in workspace memory (tools, MEMORY.md, recall/extract) is enabled."""
    val = get_setting_fn("builtin_memory", True)
    if val is None:
        return True
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in _FALSE_STRINGS:
            return False
        if norm in _TRUE_STRINGS:
            return True
        logger.warning("settings.builtin_memory=%r is invalid; using True", val)
        return True
    return bool(val)


def build_workspace_memory_config(
    *,
    builtin_memory: bool = True,
    auto_extract_memory: bool = True,
) -> WorkspaceMemoryConfig:
    """Shared WorkspaceMemoryConfig for DeepAgent, CLI, and Gateway."""
    return WorkspaceMemoryConfig(
        auto_archive=bool(builtin_memory),
        auto_extract_memory=bool(builtin_memory and auto_extract_memory),
        # Boundary-triggered (every 10 turns or on_pre_compact) instead of
        # per-turn — keeps token cost bounded and removes post-response waits.
        extract_every_n_turns=10,
        extract_min_seconds_between=60,
        load_workspace_context=True,
        load_workspace_memory=bool(builtin_memory),
        recall_memories=bool(builtin_memory),
        recall_sessions=True,
        track_intents=True,
        max_memory_entries=5,
    )


def build_product_agent_configs(
    *,
    permission_mode: str,
    enable_evict: bool,
    enable_auto_compact: bool,
    compact_token_limit: Optional[int],
    auto_extract_memory: bool = True,
    builtin_memory: bool = True,
    enable_skill_upgrade: bool = False,
    skill_upgrade_mode: str = "shadow",
) -> tuple[ToolConfig, WorkspaceMemoryConfig, ExperienceConfig]:
    """Construct the canonical product ``(ToolConfig, WorkspaceMemoryConfig, ExperienceConfig)``."""
    tool_config = ToolConfig(
        auto_load_mcp=True,
        permission_mode=permission_mode,
        enable_evict=bool(enable_evict),
        enable_auto_compact=bool(enable_auto_compact),
        compact_token_limit=compact_token_limit,
        max_concurrent_subagents=get_setting("max_concurrent_subagents", ToolConfig.max_concurrent_subagents),
    )
    memory_config = build_workspace_memory_config(
        builtin_memory=builtin_memory,
        auto_extract_memory=auto_extract_memory,
    )
    skill_upgrade = SkillUpgradeConfig(mode=skill_upgrade_mode or "shadow") if enable_skill_upgrade else None
    experience_config = ExperienceConfig(
        capture_tool_errors=True,
        capture_user_corrections=True,
        capture_success_patterns=False,
        judge_every_n_turns=10,
        judge_min_seconds_between=60,
        skill_upgrade=skill_upgrade,
    )
    return tool_config, memory_config, experience_config


def build_sibling_model(
    cfg: Mapping[str, Any],
    prefix: str,
    *,
    model_factory: Callable[..., Any],
    inherit_endpoint_when_same_provider: bool = False,
    positional_provider_name: bool = False,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> Optional[Any]:
    """Instantiate a sibling (``auxiliary`` / ``auto_review``) model if configured."""
    sibling_name = cfg.get(f"{prefix}_model_name")
    if not sibling_name:
        return None
    main_provider = cfg["model_provider"]
    sibling_provider = cfg.get(f"{prefix}_model_provider") or main_provider
    same_provider = sibling_provider == main_provider
    base_url = cfg.get(f"{prefix}_base_url") or None
    api_key = cfg.get(f"{prefix}_api_key") or None
    if inherit_endpoint_when_same_provider and same_provider:
        base_url = base_url or cfg.get("base_url")
        api_key = api_key or cfg.get("api_key")
    kwargs: Dict[str, Any] = {
        "base_url": base_url,
        "api_key": api_key,
        "wire_api": cfg.get(f"{prefix}_wire_api"),
        "max_tokens": cfg.get("max_tokens"),
        "temperature": cfg.get("temperature"),
        "top_p": cfg.get("top_p"),
        "context_window": cfg.get("context_window"),
        "reasoning": cfg.get(f"{prefix}_reasoning"),
        "reasoning_effort": cfg.get(f"{prefix}_reasoning_effort"),
        "enable_cache_control": cfg.get("enable_cache_control"),
        "cache_control_messages": cfg.get("cache_control_messages"),
        "cache_control_session_header": cfg.get("cache_control_session_header") or None,
        "extra_body": cfg.get(f"{prefix}_extra_body"),
        "extra_headers": cfg.get(f"{prefix}_extra_headers"),
    }
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    if positional_provider_name:
        return model_factory(sibling_provider, sibling_name, **kwargs)
    return model_factory(model_provider=sibling_provider, model_name=sibling_name, **kwargs)


def build_fallback_models(
    cfg: Mapping[str, Any],
    *,
    model_factory: Callable[..., Any],
    require_provider: bool = False,
    coerce_dicts: bool = False,
    positional_provider_name: bool = False,
) -> List[Any]:
    """Build cross-provider fallback ``Model`` instances from resolved flat dicts."""
    models: List[Any] = []
    for fb in cfg.get("fallback_models") or []:
        if not isinstance(fb, dict) or not fb.get("model_name"):
            continue
        if require_provider and not fb.get("model_provider"):
            continue
        wire_api = fb.get("wire_api")
        reasoning = fb.get("reasoning")
        reasoning_effort = fb.get("reasoning_effort")
        extra_body = fb.get("extra_body")
        extra_headers = fb.get("extra_headers")
        default_headers = fb.get("default_headers")
        if coerce_dicts:
            extra_body = extra_body if isinstance(extra_body, dict) else None
            extra_headers = extra_headers if isinstance(extra_headers, dict) else None
            default_headers = default_headers if isinstance(default_headers, dict) else None
            reasoning_effort = "" if wire_api == "responses" else (reasoning_effort or "")
        kwargs: Dict[str, Any] = {
            "base_url": fb.get("base_url") or None,
            "api_key": fb.get("api_key") or None,
            "wire_api": (wire_api or "") if coerce_dicts else wire_api,
            "reasoning": (reasoning or "") if coerce_dicts else reasoning,
            "reasoning_effort": reasoning_effort,
            "extra_body": extra_body,
            "extra_headers": extra_headers,
        }
        if coerce_dicts:
            kwargs["default_headers"] = default_headers
        if positional_provider_name:
            models.append(model_factory(fb["model_provider"], fb["model_name"], **kwargs))
        else:
            models.append(
                model_factory(model_provider=fb["model_provider"], model_name=fb["model_name"], **kwargs)
            )
    return models
