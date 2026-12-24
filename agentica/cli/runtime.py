# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: CLI configuration - constants, tool registry, argument parsing, model/agent creation
"""

import importlib
import inspect
import dataclasses
import os
import sys
from typing import Any, Callable, Dict, List, Optional

from rich.console import Console

from agentica.agent.config import (
    ExperienceConfig,
    ToolConfig,
    WorkspaceMemoryConfig,
)
from agentica.agent.runtime_spec import (
    build_fallback_models as _shared_build_fallback_models,
    build_product_agent_configs,
    build_sibling_model as _shared_build_sibling_model,
    resolve_builtin_memory as _shared_resolve_builtin_memory,
    resolve_compact_token_limit as _shared_resolve_compact_token_limit,
    resolve_compression_flags as _shared_resolve_compression_flags,
    resolve_sandbox_settings as _shared_resolve_sandbox_settings,
)
from agentica.cli.args import parse_args
from agentica.config import AGENTICA_CACHE_DIR
from agentica.config.profiles import get_setting, session_reasoning_kwargs
from agentica.skills import load_system_skills
from agentica.tools.base import Function, Tool
from agentica.tools.registry import TOOL_REGISTRY
from agentica.utils.log import logger
from agentica.workspace import Workspace

# Plain Rich console — used outside TUI mode (non-interactive queries, startup).
_plain_console = Console()

# Active console — set to ChatConsole when TUI is running,
# falls back to the plain Rich console for non-TUI usage.
_active_console = None


def get_console():
    """Return the active console (ChatConsole during TUI, plain Rich otherwise)."""
    if _active_console is not None:
        return _active_console
    return _plain_console


def set_active_console(console_instance):
    """Set the active console (call with ChatConsole when entering TUI, None when leaving)."""
    global _active_console
    _active_console = console_instance


# Backward-compat alias — modules that imported `console` directly from config
# now get the plain console. All runtime output should use get_console().
console = _plain_console

# Re-exported so agentica.cli.interactive can share one cache-root constant.
CACHE_DIR = AGENTICA_CACHE_DIR

history_file = os.path.join(CACHE_DIR, "cli_history.txt")


def _generate_session_id() -> str:
    """Generate a canonical ``s_...`` session ID (same format as Web)."""
    from agentica.session.ids import new_session_id

    return new_session_id()


# Builtin tools — single source of truth for all CLI display/listing.
# Mirrors the default DeepAgent toolset assembled by get_builtin_tools()
# (file/execute/web/todos/task/skills) plus the CLI conditionals: save_memory/search_memory
# (enable_long_term_memory, agent/base.py), ask_user_question (CLI turns it
# on explicitly), and wait (registered with the background process registry).
# Keep in sync — tests/cli/test_builtin_tools_listing.py fails if the factory
# grows a function this list misses.
BUILTIN_TOOLS = [
    "read_file",
    "write_file",
    "apply_patch",
    "glob",
    "grep",
    "execute",
    "wait",
    "web_search",
    "fetch_url",
    "write_todos",
    "task",
    "send_input",
    "get_task_result",
    "stop_task",
    "analyze_image",
    "save_memory",
    "forget_memory",
    "search_memory",
    "search_session",
    "get_skill_info",
    "list_skills",
    "ask_user_question",
]


def active_tool_names(agent) -> List[str]:
    """Names of every function the agent's live toolset exposes, sorted.

    Reads ``agent.tools`` (not ``model.functions``) so the answer holds before
    the first model call. Used by /config and the handoff summary to show what
    the agent actually has — conditional tools (peer, worktree, self_manage,
    cron, skills) included — instead of the static BUILTIN_TOOLS list.

    Supports both ``Toolset`` (``Tool``) collections, single ``Function`` tools
    (such as ``@tool`` functions), and plain Python callables.
    """
    names = set()
    for t in (getattr(agent, "tools", None) or []):
        if isinstance(t, Tool):
            if t.functions:
                names.update(t.functions.keys())
        elif isinstance(t, Function):
            if t.name:
                names.add(t.name)
        elif inspect.isfunction(t) or inspect.ismethod(t):
            if t.__name__:
                names.add(t.__name__)
    return sorted(names)

# Tool icons for CLI display
TOOL_ICONS = {
    "read_file": "📖",
    "write_file": "✏️",
    "apply_patch": "✎",
    "glob": "🔍",
    "grep": "🔎",
    "execute": "⚡",
    "web_search": "🌐",
    "fetch_url": "🔗",
    "write_todos": "📋",
    "task": "🤖",
    "send_input": "↪",
    "get_task_result": "🤖",
    "stop_task": "■",
    "report_to_parent": "↳",
    "analyze_image": "👁️",
    "supervise": "🛰",
    "default": "🔧",
}

# Direct provider model classes (loaded lazily to keep CLI startup fast and
# avoid importing unrelated provider SDKs). OpenAI-compatible providers route
# through ``agentica.llm.factory.create_model`` without touching legacy
# top-level aliases.
_DIRECT_MODEL_IMPORTS = {
    "openai": ("agentica.model.openai.chat", "OpenAIChat"),
    "azure": ("agentica.model.azure.openai_chat", "AzureOpenAIChat"),
    "anthropic": ("agentica.model.anthropic.claude", "Claude"),
    "ollama": ("agentica.model.ollama.chat", "Ollama"),
    "litellm": ("agentica.model.litellm.chat", "LiteLLMChat"),
    "kimi": ("agentica.model.kimi.chat", "KimiChat"),
}

_CLI_MODEL_PROVIDERS = (
    "openai",
    "azure",
    "moonshot",
    "zhipuai",
    "deepseek",
    "yi",
    "ark",
    "anthropic",
)

_MODEL_REGISTRY_CACHE: Optional[Dict[str, Callable]] = None

# Example models for each provider (for /model command display)
EXAMPLE_MODELS = {
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-5", "gpt-5.2", "o3-mini"],
    "azure": ["gpt-4o", "gpt-4o-mini"],
    "moonshot": ["kimi-k2.5", "moonshot-v1-128k"],
    "zhipuai": ["glm-5", "glm-4-flash", "glm-4.7-flash"],
    "deepseek": ["deepseek-v4-flash", "deepseek-v4-pro", "deepseek-reasoner", "deepseek-chat"],
    "yi": ["yi-lightning", "yi-large"],
    "ark": ["doubao-1.5-pro-32k", "doubao-1.5-lite-32k", "doubao-1.5-vision-pro-32k"],
    "anthropic": ["claude-opus-4.8", "claude-sonnet-4.5", "claude-3-5-sonnet-20241022"],
}


def _load_symbol(module_path: str, attr_name: str):
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def _make_llm_provider_factory(provider: str) -> Callable:
    """Build a lazy callable wrapping ``agentica.llm.factory.create_model``."""

    def _factory(id: Optional[str] = None, *, model: Optional[str] = None, **kwargs: Any):
        from agentica.llm.factory import create_model

        model_id = model or id
        if not model_id:
            raise ValueError(f"Provider {provider!r} requires a non-empty model id.")
        return create_model(f"{provider}:{model_id}", **kwargs)

    _factory.__name__ = f"{provider}_model_factory"
    return _factory


def _get_public_model_registry() -> Dict[str, Callable]:
    """Resolve the backward-compatible public provider-to-callable mapping."""
    global _MODEL_REGISTRY_CACHE
    if _MODEL_REGISTRY_CACHE is None:
        registry: Dict[str, Callable] = {}
        for provider in _CLI_MODEL_PROVIDERS:
            direct = _DIRECT_MODEL_IMPORTS.get(provider)
            if direct is not None:
                registry[provider] = _load_symbol(direct[0], direct[1])
            else:
                registry[provider] = _make_llm_provider_factory(provider)
        _MODEL_REGISTRY_CACHE = registry
    return _MODEL_REGISTRY_CACHE


def __getattr__(name: str):
    if name == "MODEL_REGISTRY":
        return _get_public_model_registry()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"MODEL_REGISTRY"})


def _get_tool_import_path(tool_name: str) -> str:
    """Get full import path for a tool."""
    module_name, class_name, _cat, _desc = TOOL_REGISTRY[tool_name]
    return f"agentica.tools.{module_name}_tool.{class_name}"




def configure_tools(tool_names: Optional[List[str]] = None) -> List[Any]:
    """Configure and instantiate tools based on their names."""
    if not tool_names:
        return []

    con = get_console()
    tools = []
    for name in tool_names:
        if name not in TOOL_REGISTRY:
            con.print(f"[yellow]Warning: Tool '{name}' not recognized. Skipping.[/yellow]")
            continue

        try:
            import_path = _get_tool_import_path(name)
            module_path, class_name = import_path.rsplit(".", 1)
            module = importlib.import_module(module_path)
            tool_class = getattr(module, class_name)
            tool_instance = tool_class()
            tools.append(tool_instance)
            con.print(f"[green]Loaded additional tool: {name}[/green]")
        except ImportError as e:
            con.print(f"[red]Error: Could not import tool '{name}'. Missing dependencies? {str(e)}[/red]")
        except Exception as e:
            con.print(f"[red]Error: Failed to initialize tool '{name}': {str(e)}[/red]")

    return tools


def get_model(
    model_provider,
    model_name,
    base_url=None,
    api_key=None,
    wire_api=None,
    max_tokens=None,
    temperature=None,
    reasoning_effort=None,
    reasoning=None,
    top_p=None,
    context_window=None,
    enable_cache_control=None,
    cache_control_messages=None,
    cache_control_session_header=None,
    extra_body=None,
    extra_headers=None,
    default_headers=None,
):
    """Create a model instance based on the provider name.

    Delegates provider construction to ``agentica.llm.factory.create_model`` so
    provider SDK modules are imported lazily only when a model is actually built.
    """
    from agentica.llm.factory import create_model as llm_create_model, list_llm_providers

    effective_wire_api = wire_api or "chat_completions"
    if effective_wire_api not in ("chat_completions", "responses"):
        raise ValueError("wire_api must be either 'chat_completions' or 'responses'.")
    if wire_api is not None and model_provider != "openai":
        raise ValueError("The 'wire_api' config field requires model_provider: openai.")
    if reasoning is not None and effective_wire_api != "responses":
        raise ValueError("The 'reasoning' config field requires wire_api: responses.")
    if effective_wire_api == "responses" and reasoning_effort is not None:
        raise ValueError(
            "Responses API uses 'reasoning', not Chat Completions' 'reasoning_effort'."
        )
    normalized_provider = (model_provider or "").strip().lower()
    if normalized_provider == "claude":
        normalized_provider = "anthropic"
    supported_providers = list_llm_providers()
    if normalized_provider not in supported_providers:
        raise ValueError(
            f"Unsupported model provider: {model_provider}. Supported: {', '.join(supported_providers)}"
        )

    params: Dict[str, Any] = {}
    if api_key is not None:
        params["api_key"] = api_key
    if max_tokens is not None:
        params["max_tokens"] = max_tokens
    if temperature is not None:
        params["temperature"] = temperature
    if top_p is not None:
        params["top_p"] = top_p
    # context_window is a capability field (not sent to the API) used for
    # context-budget display and compression. A user-set value overrides the
    # value auto-filled from the model catalog. Every Model subclass has it.
    if context_window is not None:
        params["context_window"] = context_window
    # base_url applies to every provider, including anthropic: a corporate
    # proxy that forwards the native /v1/messages endpoint can be targeted,
    # and the Claude client seeds the bearer header for such proxies.
    if base_url is not None:
        params["base_url"] = base_url
    # OpenAI-only tuning: reasoning_effort + raw passthrough dicts. Anthropic
    # takes reasoning_effort too (mapped to adaptive thinking inside the Claude
    # model class), but NOT the OpenAI extra_body/extra_headers passthrough.
    # default_headers goes to the Anthropic client's static headers — the only
    # way to pin sticky routing (e.g. X-Sticky-Routing) on the native
    # /v1/messages path, which has no per-request extra_headers mechanism.
    if normalized_provider == "anthropic":
        is_claude_opus_5 = _load_symbol("agentica.model.anthropic.claude", "is_claude_opus_5")
        effective_effort = reasoning_effort
        if is_claude_opus_5(model_name):
            if effective_effort is None:
                effective_effort = "high"
            elif effective_effort == "off":
                effective_effort = None
        if effective_effort is not None:
            params["reasoning_effort"] = effective_effort
        if default_headers is not None:
            params["default_headers"] = default_headers
    else:
        if normalized_provider == "deepseek":
            params["reasoning_effort"] = reasoning_effort or "max"
        elif reasoning_effort is not None:
            params["reasoning_effort"] = reasoning_effort
        # Raw passthrough dicts for endpoints whose tuning knobs don't map to
        # a standard OpenAI param (e.g. Hunyuan's taiji gateway wants
        # reasoning_effort inside extra_body.chat_template_kwargs).
        if extra_body is not None:
            params["extra_body"] = extra_body
        if extra_headers is not None:
            params["extra_headers"] = extra_headers

    if reasoning is not None:
        params["reasoning"] = reasoning

    spec_provider = (
        "openai-responses"
        if normalized_provider == "openai" and effective_wire_api == "responses"
        else normalized_provider
    )
    model = llm_create_model(f"{spec_provider}:{model_name}", **params)

    # Prompt caching. ``enable_cache_control`` applies to any model class that
    # declares it (OpenAIChat for OpenAI-compatible proxies fronting Claude,
    # Claude itself for native Anthropic caching) — filling it in CLI/config
    # takes effect everywhere. The OpenAIChat-only message/header knobs are not
    # passed to Claude, which manages its own message caching natively.
    if dataclasses.is_dataclass(model):
        model_fields = type(model).__dataclass_fields__
        if enable_cache_control is not None and "enable_cache_control" in model_fields:
            model.enable_cache_control = enable_cache_control
        if effective_wire_api == "chat_completions" and "cache_control_messages" in model_fields:
            if cache_control_messages is not None:
                model.cache_control_messages = cache_control_messages
        # Gated on the field, not on wire_api: the Anthropic provider needs it
        # too. Aggregating proxies fan requests out across upstreams unless a
        # sticky header pins the route, and unrouted requests hit a much higher
        # rate of schema-validation 400s.
        if "cache_control_session_header" in model_fields:
            if cache_control_session_header is not None:
                model.cache_control_session_header = cache_control_session_header
    return model


def _build_sibling_model(agent_config: dict, prefix: str):
    """Build an auxiliary/task sibling model from CLI args.

    Returns None when no `{prefix}_model_name` was provided — in that case
    the caller should either not pass the arg to DeepAgent (so it reuses
    the main model) or pass the main model explicitly.

    Fields fall through to main-model values when a sibling field is None AND
    the sibling shares the main model's provider, so the user can override just
    the pieces that differ (e.g. only the model name, or only the
    base_url+api_key). When the sibling uses a *different* provider, base_url
    and api_key are NOT inherited from the main model — a different provider's
    endpoint/key never works for the main provider, so falling back would
    silently produce a broken client. In that case a None base_url/api_key is
    passed to the model factory, which uses the provider preset / env var.
    """
    return _shared_build_sibling_model(
        agent_config,
        prefix,
        model_factory=get_model,
        inherit_endpoint_when_same_provider=True,
    )


def _build_fallback_models(agent_config: dict) -> List[Any]:
    """Build cross-provider fallback model instances from resolved flat dicts."""
    return _shared_build_fallback_models(agent_config, model_factory=get_model)


def _resolve_compression_flags(agent_config: dict) -> tuple[bool, bool]:
    """CLI flag (via agent_config) wins; else config.yaml settings; else on."""
    return _shared_resolve_compression_flags(agent_config, get_setting_fn=get_setting)


def _resolve_compact_token_limit(agent_config: dict) -> Optional[int]:
    """CLI flag / profile wins; else config.yaml settings; else unset."""
    return _shared_resolve_compact_token_limit(agent_config, get_setting_fn=get_setting)


def _resolve_sandbox(agent_config: dict) -> tuple[str, bool]:
    """``(sandbox mode, network access)`` for ``DeepAgent``."""
    return _shared_resolve_sandbox_settings(agent_config, get_setting_fn=get_setting)


def create_agent(
    agent_config: dict,
    extra_tools: Optional[List] = None,
    workspace: Optional[Workspace] = None,
    skills_registry=None,
    *,
    include_ask_user_question: bool,
    ask_user_question_callback=None,
    background_process_registry=None,
    enable_cron_immediate_run: bool = True,
    permission_mode: Optional[str] = None,
    peer_session=None,
    worktree_binder=None,
    approve=None,
    enable_session_log: bool = True,
    bind_background_session: bool = True,
):
    """Helper to create or recreate an Agent with built-in tools and current config.

    include_ask_user_question: whether this agent may ask the user a question.
        Required, with no default, because the answer is a property of *who is
        at the terminal for this agent* and only the caller knows that. The tool
        blocks until a person answers — that is its whole design — so mounting
        it on a run with nobody to answer is a hang, not a degraded experience.
        True for the interactive CLI (and everything rebuilding that session on
        its behalf: /model, /resume, /fork, /clear); False for ``--query`` /
        ``--print``, cron jobs and ``/bg``. A default here would have silently
        been right for at most one of those, which is why there is none.
    ask_user_question_callback: optional ``(prompt, options) -> str`` used by the
        ask_user_question/confirm tools. The interactive CLI passes a prompt_toolkit-aware
        callback so the tool reads via the TUI input box instead of a bare
        ``input()`` (which deadlocks against prompt_toolkit's stdin ownership in
        the background agent thread).
    background_process_registry: optional shared registry used by
        execute(background=True), /ps, /stop, and the status bar.
    enable_cron_immediate_run: when True (interactive CLI) the ``cronjob`` tool's
        ``action='run'`` executes a job once immediately and returns its output.
        Set False for cron-spawned agents so a scheduled job cannot recursively
        trigger further immediate runs.
    permission_mode: unified 3-tier tool permission ("read-only"/"auto"/"allow-all",
        see agentica.agent.permissions). Falls back to ``agent_config["permissions"]``,
        then "allow-all" (the CLI's actual --permissions default; see parse_args()).
    peer_session: optional ``agentica.live.PeerSession``. When given, messages
        delivered to this session (cron, scheduler) are drained between tool
        batches.
    worktree_binder: optional ``agentica.cli.worktree_binding.WorktreeBinder``.
        When given, the agent gets the ``worktree`` tool and can move this
        session into a per-task checkout on its own — including when the
        instruction arrived from another session as a peer message.
    approve: optional ``Agent.approve`` callback. Interactive CLI passes the
        Codex y/p/esc TUI closer. When omitted (``--print``, cron, ``/bg``),
        a deny-on-park callback is installed so a call that would wait for a
        human cannot hang.
    enable_session_log: False for a run that must not write a transcript under
        ``~/.agentica/projects`` (cron jobs: their history lives in the cron run
        log, and a JSONL per tick would flood ``/resume``).
    """
    if permission_mode is None:
        configured_permission_mode = agent_config.get("permissions")
        permission_mode = configured_permission_mode if isinstance(configured_permission_mode, str) else "allow-all"
    enable_evict, enable_auto_compact = _resolve_compression_flags(agent_config)
    compact_token_limit = _resolve_compact_token_limit(agent_config)
    sandbox_mode, sandbox_network_access = _resolve_sandbox(agent_config)
    builtin_memory = _shared_resolve_builtin_memory(get_setting_fn=get_setting)
    load_system_skills()
    model = get_model(
        model_provider=agent_config["model_provider"],
        model_name=agent_config["model_name"],
        base_url=agent_config.get("base_url"),
        api_key=agent_config.get("api_key"),
        wire_api=agent_config.get("wire_api"),
        max_tokens=agent_config.get("max_tokens"),
        temperature=agent_config.get("temperature"),
        **session_reasoning_kwargs(agent_config),
        top_p=agent_config.get("top_p"),
        context_window=agent_config.get("context_window"),
        enable_cache_control=agent_config.get("enable_cache_control"),
        cache_control_messages=agent_config.get("cache_control_messages"),
        cache_control_session_header=agent_config.get("cache_control_session_header"),
        extra_body=agent_config.get("extra_body"),
        extra_headers=agent_config.get("extra_headers"),
        default_headers=agent_config.get("default_headers"),
    )

    # Auxiliary model: the cheap/fast model for all background LLM work (memory
    # extraction, compression, classification, goal judging, skill upgrade) AND
    # the `task` subagent tool. When --auxiliary_model_name is unset this stays None
    # and DeepAgent falls back to the main model for auxiliary work.
    auxiliary_model = _build_sibling_model(agent_config, "auxiliary")
    # The task subagent tool shares the auxiliary model (one cheap model for all
    # non-user-facing LLM work), so the CLI exposes only main + auxiliary.
    task_model = auxiliary_model
    # Auto-tier review: profile ``auto_review_model`` block, else the auxiliary
    # model, else the main model (Agent.resolve_auxiliary_model order).
    review_model = _build_sibling_model(agent_config, "auto_review")
    auxiliary_task_models = {"auto_review": review_model} if review_model is not None else None
    # Cross-provider fallback chain (resilience): built from the resolved flat
    # dicts in agent_config["fallback_models"]. [] when none configured.
    fallback_models = _build_fallback_models(agent_config)
    # Runner-level API attempts per model. CLI default is 2 (main model retries
    # once before the fallback chain takes over); the SDK default is 1.
    max_api_retry = agent_config.get("max_api_retry")
    if max_api_retry is None:
        max_api_retry = 2
    tool_config, long_term_memory_config, experience_config = build_product_agent_configs(
        permission_mode=permission_mode,
        enable_evict=enable_evict,
        enable_auto_compact=enable_auto_compact,
        compact_token_limit=compact_token_limit,
        auto_extract_memory=True,
        builtin_memory=builtin_memory,
        enable_skill_upgrade=bool(agent_config.get("enable_skill_upgrade")),
        skill_upgrade_mode=agent_config.get("skill_upgrade_mode") or "shadow",
    )

    # Build extra tools list
    work_dir = agent_config.get("work_dir")

    # Resolve an explicit user_id for the agent so session storage is keyed
    # deterministically. The CLI has no first-class user concept, so it falls
    # back to the workspace's user_id (if any) or "default". Passing this
    # explicitly (instead of leaving user_id=None) makes the CLI's session
    # directory match the Web gateway's (which uses the same default partition,
    # "default") without relying on downstream None->"default" normalization.
    from agentica.workspace import Workspace as _Workspace

    cli_user_id = agent_config.get("user_id")
    if cli_user_id is None and workspace is not None:
        cli_user_id = workspace.user_id
    if cli_user_id is None:
        cli_user_id = _Workspace.DEFAULT_USER_ID
    if background_process_registry is not None:
        background_process_registry.set_user_id(cli_user_id)

    # Branching must not append the new line of work to the transcript it came
    # from, or the two branches share one file and neither can be resumed on its
    # own. Both entry points land here: `/fork` (whole log) and `/fork <n>` /
    # `resume <id> at <uuid>` (truncated). Popped rather than read so rebuilding
    # the agent later (a `/model` switch) does not fork again from the same point.
    session_id = agent_config.get("session_id") or _generate_session_id()
    # Set when resuming a session that lives in another project directory: the
    # transcript keeps growing where it was written, wherever the agent works.
    session_base_dir = agent_config.get("session_base_dir")
    fork_at_uuid = agent_config.pop("_resume_at_uuid", None)
    fork_whole_log = agent_config.pop("_fork_session", False)
    if fork_at_uuid or fork_whole_log:
        from agentica.session.log import SessionLog

        source = SessionLog(
            session_id, base_dir=session_base_dir, work_dir=work_dir, user_id=cli_user_id
        )
        if source.exists():
            forked = source.fork(_generate_session_id(), at_uuid=fork_at_uuid)
            logger.info(
                f"Forked session {session_id} -> {forked.session_id}"
                f"{f' at {fork_at_uuid}' if fork_at_uuid else ' (whole log)'}"
            )
            session_id = forked.session_id
            agent_config["session_id"] = session_id

    if background_process_registry is not None and enable_session_log and bind_background_session:
        from agentica.session.log import SessionLog as _BgSessionLog

        _bg_log = _BgSessionLog(
            session_id, base_dir=session_base_dir, work_dir=work_dir, user_id=cli_user_id,
        )
        background_process_registry.bind_session(
            session_id=session_id,
            records_dir=_bg_log.base_dir / session_id / "background",
        )

    # Use DeepAgent for full-featured CLI experience.
    from agentica.agent.deep import DeepAgent
    from agentica.tools.skill_tool import SkillTool

    # Immediate-run executor for the cronjob tool: builds a fresh CLI agent per
    # run (mirrors the `/cron run` command) so `action='run'` is a real trial run
    # returning output, not just a "mark due" that silently needs the daemon.
    cron_job_runner: Optional[Callable[[Any], Dict[str, Any]]] = None
    if enable_cron_immediate_run:

        def _cron_job_runner(job):
            import asyncio
            from agentica.cron.scheduler import execute_job
            from agentica.cron.cli_runner import CliAgentRunner, build_cli_agent_factory

            factory = build_cli_agent_factory(agent_config, extra_tools, workspace, skills_registry)
            runner = CliAgentRunner(factory)
            return asyncio.run(execute_job(job, agent_runner=runner, verbose=False))

        cron_job_runner = _cron_job_runner

    # Product surfaces share one tool set; the CLI passes only its local
    # session config and callbacks. ``worktree_binder`` is the CLI-owned
    # instance so /worktree, --worktree and the model tool see the same state.
    from agentica.tools.product import PRODUCT_DESCRIPTION, PRODUCT_INSTRUCTIONS, build_product_tools

    cli_tools = build_product_tools(
        surface="cli",
        work_dir=work_dir,
        agent_config=agent_config,
        cron_job_runner=cron_job_runner,
        extra_tools=list(extra_tools or []),
    )
    if worktree_binder is not None:
        for tool in cli_tools:
            if tool.name == "worktree_tool":
                tool._binder = worktree_binder
    new_agent = DeepAgent(
        model=model,
        auxiliary_model=auxiliary_model,
        task_model=task_model,
        auxiliary_task_models=auxiliary_task_models,
        session_profile=agent_config.get("profile_name") or None,
        fallback_models=fallback_models,
        max_api_retry=max_api_retry,
        # Same identity and instructions as the gateway: a session resumed on
        # the web or in IM keeps its prefix cache (agentica.tools.product).
        description=PRODUCT_DESCRIPTION,
        instructions=[PRODUCT_INSTRUCTIONS],
        tools=cli_tools,  # self-management + user-specified extra tools
        work_dir=work_dir,
        workspace=workspace,
        user_id=cli_user_id,
        session_id=session_id,
        session_base_dir=session_base_dir,
        enable_session_log=enable_session_log,
        debug=agent_config["debug"],
        enable_long_term_memory=builtin_memory,
        enable_experience_capture=agent_config.get("enable_experience_capture", True),
        experience_config=experience_config,
        long_term_memory_config=long_term_memory_config,
        include_ask_user_question=include_ask_user_question,
        ask_user_question_callback=ask_user_question_callback,
        background_process_registry=background_process_registry,
        enable_diagnostics=bool(agent_config.get("enable_diagnostics")),
        diagnostics_servers=agent_config.get("diagnostics_servers"),
        permission_mode=permission_mode,
        sandbox=sandbox_mode,
        sandbox_network_access=sandbox_network_access,
        tool_config=tool_config,
        approve=approve,
    )

    if skills_registry and len(skills_registry) > 0:
        has_skill_tool = any(isinstance(tool, SkillTool) for tool in (new_agent.tools or []))
        if not has_skill_tool:
            skills_summary = skills_registry.get_skills_summary()
            if skills_summary:
                new_agent.add_session_guidance(skills_summary)

    if (
        agent_config.get("profile_name")
        and not agent_config.get("_skip_session_profile_persist")
        and new_agent._session_log is not None
    ):
        new_agent._session_log.set_profile(
            agent_config["profile_name"], agent_config.get("profile_source") or ""
        )
    new_agent.peer_session = peer_session
    if approve is None:
        from agentica.cli.approvals import build_noninteractive_approve

        new_agent.approve = build_noninteractive_approve(new_agent)
    return new_agent
