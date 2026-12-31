# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Agent base class - V2 architecture with layered configuration.

Architecture:
- Agent defines identity and capabilities ("who I am, what I can do")
- Runner handles execution (LLM calls, tool calls, streaming, memory updates)
- Mixins: PromptsMixin, AsToolMixin, ToolsMixin, GoalMixin
- Session state: in-memory WorkingMemory (serializable via to_dict/from_dict)
- Multi-modal: images/videos/audio passed as run() parameters, not stored on Agent

Parameters organized in three layers:
1. Core definition (~10): model, name, instructions, tools, etc.
2. Common config (~5): add_history_to_context, debug, enable_tracing, etc.
3. Packed config (3): PromptConfig, ToolConfig, WorkspaceMemoryConfig
"""

from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Type,
    TypeVar,
    TYPE_CHECKING,
    Union,
)

if TYPE_CHECKING:
    from agentica.run.events import Event
    from agentica.sessions.session import Session
import copy
import os
import threading
import weakref
from inspect import signature
from uuid import uuid4
from pathlib import Path
from dataclasses import dataclass, field
from agentica.utils.hook_recorder import HookRecorder
from agentica.utils.log import logger, set_log_level_to_debug, set_log_level_to_info
from agentica.utils.string import replace_invalid_utf8
from agentica.model.message import Message
from agentica.tools.base import ModelTool, Tool, Function
from agentica.tools.skill_tool import SkillTool
from agentica.model.base import Model
from agentica.run import streaming
from agentica.run.response import RunResponse, AgentCancelledError
from agentica.run.config import RunConfig, RunOptions
from agentica.run.context import RunContext, TaskAnchor
from agentica.run.state import RunState, resolve_model_spec
from agentica.memory import WorkingMemory
from agentica.session.log import SessionLog, tool_policy_key
from agentica.session.index import SessionIndex
from agentica.memory.recall import RecallBreaker
from agentica.compression import CompressionManager
from agentica.config import LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY, AGENTICA_NUM_HISTORY_TURNS
from agentica.agent.config import (
    PromptConfig,
    ToolConfig,
    WorkspaceMemoryConfig,
    HistoryConfig,
    SandboxConfig,
    ToolRuntimeConfig,
    SkillRuntimeConfig,
    ExperienceConfig,
)
from agentica.agent.history_filter import HistoryFilter
from agentica.agent.permissions import (
    sandbox_should_be_enabled,
    validate_permission_mode,
)
from agentica.agent.hooks import (
    AgentHooks,
    RunHooks,
    ConversationArchiveHooks,
    MemoryExtractHooks,
    IntentTrackHooks,
    ExperienceCaptureHooks,
    _CompositeRunHooks,
    _CompositeAgentHooks,
)
from agentica.runner import Runner
from agentica.middleware.base import Middleware, MiddlewareChain

# Bound TypeVar so find_hook(SensitiveAlertHook) is typed as Optional[SensitiveAlertHook].
_HookT = TypeVar("_HookT", bound=AgentHooks)

# Experiences are injected per turn in the user message's dynamic zone (never
# in messages[0]) so both static prefix cache and mid-session learning stay
# intact. Name the index path so the model can read_file for other cards.
_EXPERIENCE_INDEX_NOTE = (
    "Full experience index: {path} — read it with `read_file` if you need other recorded experiences."
)

# Import mixin classes — pure method containers, no state, no __init__
from agentica.agent.prompts import PromptsMixin
from agentica.agent.as_tool import AsToolMixin
from agentica.agent.tools import ToolsMixin
from agentica.agent.goal_mixin import GoalMixin


class SteerItem(NamedTuple):
    """One mid-run injection: caption, optional images, and who wrote it."""

    text: str
    relayed: bool = False
    images: tuple = ()
    # Written by software (another agent, a job report), not a person.
    automated: bool = False
    source: str = ""
    message_id: str = ""


@dataclass(init=False)
class Agent(PromptsMixin, AsToolMixin, ToolsMixin, GoalMixin):
    """AI Agent — defines identity and capabilities.

    Agent only describes "who I am, what I can do".
    Session persistence is handled by external SessionManager.

    Parameters are organized in three layers:
    1. Core definition (~10): model, name, instructions, tools, etc.
    2. Common config (~5): add_history_to_context, debug, etc.
    3. Packed config (3): prompt_config, tool_config, long_term_memory_config

    For output_language, markdown etc., set them via
    prompt_config=PromptConfig(...) or tool_config=ToolConfig(...).

    Example - Minimal:
        >>> agent = Agent(instructions="You are a helpful assistant.")
        >>> response = await agent.run("Hello!")

    Example - Full:
        >>> agent = Agent(
        ...     name="analyst",
        ...     model=OpenAIChat(id="gpt-4o"),
        ...     instructions="You are a data analyst.",
        ...     tools=[web_search, calculator],
        ...     response_model=AnalysisReport,
        ...     prompt_config=PromptConfig(markdown=True, output_language="Chinese"),
        ... )
    """

    # ============================
    # Layer 1: Core definition
    # ============================
    model: Optional[Model] = None
    # Auxiliary model for low-cost side tasks (compression, memory extraction, evaluation).
    # When set, CompressionManager and other subsystems use this instead of the main model.
    auxiliary_model: Optional[Model] = None
    # Per-task auxiliary model overrides, e.g. {"compression": cheap, "goal_judge": claude}.
    # Resolution order per task: this dict -> auxiliary_model -> main model.
    auxiliary_task_models: Dict[str, Model] = field(default_factory=dict)
    # Cross-provider fallback model chain. Activated PER-CALL (not per-run):
    # each LLM call starts from `model`; fallbacks are tried in order only when
    # the primary is filtered, hits a fallback-only outage, or exhausts retries.
    # The next call again starts from the primary.
    # RunConfig.fallback_models, if provided, overrides this default for one run.
    fallback_models: List[Model] = field(default_factory=list)
    # When the agentic loop is aborted by a safety check (death spiral / max
    # turns / cost budget), do one final tool-free inference with `fallback_models`
    # so the caller still gets a usable reply instead of empty/partial content.
    # The full history (incl. failed tool calls) is replayed so the fallback
    # model sees what went wrong; no synthetic hint is injected. Opt-in.
    fallback_on_break: bool = False
    # Runner-level API call attempts per model. 1 means no same-model retry;
    # fallback can still switch models immediately when configured.
    max_api_retry: int = 1
    name: Optional[str] = None
    agent_id: str = ""
    description: Optional[str] = None
    instructions: Optional[Union[str, List[str], Callable]] = None
    tools: Optional[List[Union[ModelTool, Tool, Callable, Dict, Function]]] = None
    workspace: Optional[Any] = None  # Workspace type
    user_id: Optional[str] = None
    work_dir: Optional[str] = None  # Working directory for file operations (used by builtin tools)
    enable_long_term_memory: bool = False  # Whether to enable long-term memory tools and hooks
    enable_experience_capture: bool = False  # Whether to enable experience capture (self-evolution)
    response_model: Optional[Type[Any]] = None
    output_type: Optional[Type[Any]] = None
    middleware: List[Middleware] = field(default_factory=list)
    _middleware_chain: MiddlewareChain = field(default_factory=MiddlewareChain, init=False, repr=False)

    # ============================
    # Layer 2: Common config
    # ============================
    add_history_to_context: bool = False
    num_history_turns: Optional[int] = AGENTICA_NUM_HISTORY_TURNS
    use_structured_outputs: bool = False
    debug: bool = False
    enable_tracing: bool = False

    # Session persistence (CC-style append-only JSONL):
    # Set session_id to enable. Stored at .sessions/{session_id}.jsonl
    # Supports compact boundaries for resume from last compaction point.
    session_id: Optional[str] = None

    # Lifecycle hooks (per-agent). Accepts a single AgentHooks or a list of
    # them (a list is wrapped in _CompositeAgentHooks at init).
    hooks: Optional[Union[AgentHooks, List[AgentHooks]]] = None

    # ============================
    # Layer 3: Packed config
    # ============================
    prompt_config: PromptConfig = field(default_factory=PromptConfig)
    tool_config: ToolConfig = field(default_factory=ToolConfig)
    long_term_memory_config: WorkspaceMemoryConfig = field(default_factory=WorkspaceMemoryConfig)
    experience_config: ExperienceConfig = field(default_factory=ExperienceConfig)
    sandbox_config: Optional[SandboxConfig] = None
    history_config: HistoryConfig = field(default_factory=HistoryConfig)
    history_filter: Optional[HistoryFilter] = None

    # Tool-level guardrails (run before/after each tool call)
    tool_input_guardrails: List[Any] = field(default_factory=list)
    tool_output_guardrails: List[Any] = field(default_factory=list)

    # ============================
    # Runtime
    # ============================
    working_memory: WorkingMemory = field(default_factory=WorkingMemory)
    run_id: Optional[str] = field(default=None, init=False, repr=False)
    run_input: Optional[Any] = field(default=None, init=False, repr=False)
    # SDK-first internal run lifecycle (arch_v5.md Phase 0/1).
    # Created by Runner at run start, holds the current run's TaskAnchor and status.
    # External code should treat this as read-only.
    run_context: Optional[RunContext] = field(default=None, init=False, repr=False)
    # Session-scoped TaskAnchor: pinned ONCE on the first run of a session and
    # reused for every subsequent run. Reset when session_id changes so a new
    # conversation can establish its own anchor. Read by prompts.py + Runner.
    task_anchor: Optional[TaskAnchor] = field(default=None, init=False, repr=False)
    _anchor_session_id: Optional[str] = field(default=None, init=False, repr=False)
    # Append-only JSONL session log. Lazily created when session_id is set
    # (see _init_execution) or by the first call to get_goal_manager().
    # Declared here so attribute access is never speculative (no getattr).
    _session_log: Optional[Any] = field(default=None, init=False, repr=False)
    # Per-session circuit breaker for the per-turn memory recall side call.
    _recall_breaker: RecallBreaker = field(default_factory=RecallBreaker, init=False, repr=False)
    # Persistent standing-goal state machine. Lazily created by
    # ``get_goal_manager()``; bound to ``_session_log`` for persistence.
    goal_manager: Optional[Any] = field(default=None, init=False, repr=False)
    # Set by subagent.spawn() before child.run() so the child Runner can record
    # parent_run_id + RunSource.subagent in its RunContext. None for top-level runs.
    _parent_run_id: Optional[str] = field(default=None, init=False, repr=False)
    run_response: RunResponse = field(default_factory=RunResponse, init=False, repr=False)
    _is_streaming: Optional[bool] = field(default=None, init=False, repr=False)
    stream_intermediate_steps: bool = field(default=False, init=False, repr=False)
    _cancelled: bool = field(default=False, init=False, repr=False)
    _running: bool = field(default=False, init=False, repr=False)
    # Asyncio handles for hard cancellation (set by Runner._run_impl).
    # Allows cancel() to inject CancelledError into blocking awaits
    # (LLM API call, tool execution, subagent run) from another thread.
    _run_loop: Optional[Any] = field(default=None, init=False, repr=False)
    _run_task: Optional[Any] = field(default=None, init=False, repr=False)
    # Live event callback. Fired synchronously from the asyncio thread by
    # the Runner (compression progress) and BuiltinTaskTool (subagent
    # progress). The CLI registers this to render real-time sub-process
    # visibility. Signature: callback(event: dict) -> None.
    _event_callback: Optional[Any] = field(default=None, init=False, repr=False)

    # Run-level hooks (set per-run via run(hooks=...))
    _run_hooks: Optional[RunHooks] = field(default=None, init=False, repr=False)
    # Per-run hook telemetry collected by Runner/Model and flushed to Langfuse trace metadata.
    # Backend-neutral: HookRecorder owns serialization, override filtering, and storage.
    _hook_recorder: HookRecorder = field(default_factory=HookRecorder, init=False, repr=False)
    # Default run hooks (auto-injected, e.g. ConversationArchiveHooks when auto_archive=True)
    _default_run_hooks: Optional[RunHooks] = field(default=None, init=False, repr=False)
    # Per-run cost budget (USD). Set by Runner before _run_impl, read by Model.
    _run_max_cost_usd: Optional[float] = field(default=None, init=False, repr=False)
    # Per-run timeout and turn budget overrides from RunConfig.
    _run_timeout: Optional[float] = field(default=None, init=False, repr=False)
    _run_max_turns: Optional[int] = field(default=None, init=False, repr=False)
    # Per-run cross-provider fallback model chain. Set by Runner from RunConfig.
    # Triggered per-call by content_filter / fallback-only outage / exhausted retry.
    _run_fallback_models: List[Any] = field(default_factory=list, init=False, repr=False)
    # Per-run break-recovery toggle. Set by Runner from RunConfig.fallback_on_break
    # (falling back to Agent.fallback_on_break). Read at the loop-break sites.
    _run_fallback_on_break: bool = field(default=False, init=False, repr=False)
    # Per-run: this turn's message came from software, not a person. Set by
    # Runner from RunConfig.automated_input; stamped on the user message.
    _run_automated_input: bool = field(default=False, init=False, repr=False)
    # Per-run: the live message list the Runner sends to the model, so the auto
    # reviewer sees this turn's user message and its steering — working memory
    # only gets them when the turn ends. None outside a run.
    _run_messages: Optional[List[Any]] = field(default=None, init=False, repr=False)
    # Per-run: the client this turn came through (RunConfig.channel), written
    # to the session sidecar as its latest entry point.
    _run_channel: Optional[str] = field(default=None, init=False, repr=False)
    # Per-run: RunConfig.input_meta, written onto this turn's user log entry.
    _run_input_meta: Optional[Dict[str, Any]] = field(default=None, init=False, repr=False)
    # Per-run dispatch identity (``agentica.ticket``), bound by the Runner and
    # inherited by anything this turn starts. Tools read it to stamp their own
    # durable records so one dispatch keeps one name across substrates.
    _run_ticket_id: Optional[str] = field(default=None, init=False, repr=False)
    # Per-run callback invoked once when this turn's user entry hits SessionLog.
    _run_on_user_logged: Optional[Callable[[], None]] = field(default=None, init=False, repr=False)
    # The config.yaml profile this agent's model was built from, when one was
    # (set by DeepAgent). Reported by self_manage so the agent can say which
    # model it runs without guessing from config.yaml's active profile.
    session_profile: Optional[str] = field(default=None, init=False, repr=False)
    # Per-run Runner-level API call attempts. Set by Runner from RunConfig.
    _run_max_api_retry: int = field(default=1, init=False, repr=False)
    # Max LLM loop turns. None = unlimited (main agent default).
    # Subagents set this via SubagentConfig.max_turns as a safety net.
    _max_turns: Optional[int] = field(default=None, init=False, repr=False)

    # Tool/Skill runtime configs (Agent-level enable/disable)
    _tool_runtime_configs: Dict[str, ToolRuntimeConfig] = field(default_factory=dict, init=False, repr=False)
    _skill_runtime_configs: Dict[str, SkillRuntimeConfig] = field(default_factory=dict, init=False, repr=False)

    # Query-level enabled_tools/enabled_skills (set per-run, cleared after run)
    _enabled_tools: Optional[List[str]] = field(default=None, init=False, repr=False)
    _enabled_skills: Optional[List[str]] = field(default=None, init=False, repr=False)
    _default_enabled_skills: Optional[List[str]] = field(default=None, init=False, repr=False)

    # Task list (populated by BuiltinTodoTool.write_todos)
    todos: List[Dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    # Context for tools and prompt functions (runtime input)
    context: Optional[Dict[str, Any]] = None
    # Stable self-description block (framework / model / tools / skills) injected
    # into the system prompt so the agent can answer "what model am I / what
    # tools do I have". Set by the CLI after construction; None for plain SDK
    # agents. Not reset by _init_runtime so Agent.clone() preserves it.
    environment_context: Optional[str] = None
    # Per-tool-call approval hook. None (SDK default) skips parking. Gateway /
    # CLI inject a closure from ``make_approve``. Not reset by _init_runtime
    # so Agent.clone() keeps the same callback.
    approve: Optional[Callable] = None
    # Lazily created auto-tier LLM reviewer (agentica.agent.reviewer). Bound to
    # this agent, so a rebuild that replaces the agent replaces the reviewer.
    _auto_reviewer: Optional[Any] = field(default=None, init=False, repr=False)
    # Session-cumulative subagent CostTracker (populated by SubagentRegistry.spawn).
    # Kept separate from ``self.model._cost_tracker`` / ``self.model.usage``.
    _subagent_cost_tracker: Optional[Any] = field(default=None, init=False, repr=False)

    def __init__(
        self,
        *,
        # ---- Core definition ----
        model: Optional[Union[Model, str]] = None,
        auxiliary_model: Optional[Union[Model, str]] = None,
        auxiliary_task_models: Optional[Dict[str, Union[Model, str]]] = None,
        fallback_models: Optional[List[Union[Model, str]]] = None,
        fallback_on_break: bool = False,
        max_api_retry: int = 1,
        name: Optional[str] = None,
        agent_id: Optional[str] = None,
        description: Optional[str] = None,
        instructions: Optional[Union[str, List[str], Callable]] = None,
        tools: Optional[List[Union[ModelTool, Tool, Callable, Dict, Function]]] = None,
        workspace: Optional[Union[Any, str]] = None,  # Workspace or str path
        user_id: Optional[str] = None,  # User ID for multi-user workspace isolation
        work_dir: Optional[str] = None,  # Working directory for file operations
        enable_long_term_memory: bool = False,  # Enable long-term memory tools and hooks
        enable_experience_capture: bool = False,  # Enable experience capture (self-evolution)
        response_model: Optional[Type[Any]] = None,
        output_type: Optional[Type[Any]] = None,
        middleware: Optional[Sequence[Middleware]] = None,
        # ---- Common config ----
        add_history_to_context: bool = False,
        num_history_turns: Optional[int] = AGENTICA_NUM_HISTORY_TURNS,
        use_structured_outputs: bool = False,
        debug: bool = False,
        enable_tracing: bool = False,
        hooks: Optional[Union[AgentHooks, List[AgentHooks]]] = None,
        # ---- Session persistence ----
        session_id: Optional[str] = None,
        session_base_dir: Optional[str] = None,
        enable_session_log: bool = True,
        # ---- Packed config ----
        prompt_config: Optional[PromptConfig] = None,
        tool_config: Optional[ToolConfig] = None,
        long_term_memory_config: Optional[WorkspaceMemoryConfig] = None,
        experience_config: Optional[ExperienceConfig] = None,
        sandbox_config: Optional[SandboxConfig] = None,
        history_config: Optional[HistoryConfig] = None,
        history_filter: Optional[HistoryFilter] = None,
        tool_input_guardrails: Optional[List[Any]] = None,
        tool_output_guardrails: Optional[List[Any]] = None,
        # ---- Agent-level guardrails (run on user input / agent output) ----
        input_guardrails: Optional[List[Any]] = None,
        output_guardrails: Optional[List[Any]] = None,
        # ---- Runtime ----
        working_memory: Optional[WorkingMemory] = None,
        context: Optional[Dict[str, Any]] = None,
        environment_context: Optional[str] = None,
        approve: Optional[Callable] = None,
    ):
        if output_type is not None and response_model is not None:
            raise ValueError(
                "Cannot specify both 'output_type' and 'response_model'. "
                "Use 'output_type' (SDK v2) or 'response_model' (legacy), not both."
            )
        if output_type is not None:
            response_model = output_type
            use_structured_outputs = True

        self._init_definition(
            model=model,
            auxiliary_model=auxiliary_model,
            auxiliary_task_models=auxiliary_task_models,
            fallback_models=fallback_models,
            fallback_on_break=fallback_on_break,
            max_api_retry=max_api_retry,
            name=name,
            agent_id=agent_id,
            description=description,
            instructions=instructions,
            tools=tools,
            workspace=workspace,
            user_id=user_id,
            work_dir=work_dir,
            enable_long_term_memory=enable_long_term_memory,
            enable_experience_capture=enable_experience_capture,
            response_model=response_model,
        )
        self._init_execution(
            add_history_to_context=add_history_to_context,
            num_history_turns=num_history_turns,
            use_structured_outputs=use_structured_outputs,
            debug=debug,
            enable_tracing=enable_tracing,
            hooks=hooks,
            session_id=session_id,
            session_base_dir=session_base_dir,
            enable_session_log=enable_session_log,
        )
        self._init_packed_config(
            prompt_config=prompt_config,
            tool_config=tool_config,
            long_term_memory_config=long_term_memory_config,
            experience_config=experience_config,
            sandbox_config=sandbox_config,
            history_config=history_config,
            history_filter=history_filter,
            tool_input_guardrails=tool_input_guardrails,
            tool_output_guardrails=tool_output_guardrails,
            input_guardrails=input_guardrails,
            output_guardrails=output_guardrails,
        )
        self._init_runtime(
            working_memory=working_memory,
            context=context,
        )

        # Set after the _init_* helpers so Agent.clone()'s copy.copy + _init_runtime
        # path preserves them (clone does not call _init_definition / _init_execution).
        self.environment_context = environment_context
        self.approve = approve
        self.output_type = output_type
        self.middleware = list(middleware) if middleware else []
        self._middleware_chain = MiddlewareChain(self.middleware)
        self._default_enabled_skills = None
        if self._middleware_chain:
            self._middleware_chain.configure_agent(self)

        # Create Runner instance
        self._runner = Runner(self)

        # Post-init setup
        self._post_init()

    def _init_definition(
        self,
        *,
        model: Optional[Union[Model, str]],
        auxiliary_model: Optional[Union[Model, str]],
        auxiliary_task_models: Optional[Dict[str, Union[Model, str]]],
        fallback_models: Optional[List[Union[Model, str]]],
        fallback_on_break: bool,
        max_api_retry: int,
        name: Optional[str],
        agent_id: Optional[str],
        description: Optional[str],
        instructions: Optional[Union[str, List[str], Callable]],
        tools: Optional[List[Union[ModelTool, Tool, Callable, Dict, Function]]],
        workspace: Optional[Union[Any, str]],
        user_id: Optional[str],
        work_dir: Optional[str],
        enable_long_term_memory: bool,
        enable_experience_capture: bool,
        response_model: Optional[Type[Any]],
    ) -> None:
        """Initialize identity and capability definition."""
        self.model = resolve_model_spec(model)
        self.auxiliary_model = resolve_model_spec(auxiliary_model)
        self.auxiliary_task_models = (
            {k: resolve_model_spec(v) for k, v in auxiliary_task_models.items()}
            if auxiliary_task_models
            else {}
        )
        self.fallback_models = (
            [resolve_model_spec(m) for m in fallback_models]
            if fallback_models
            else []
        )
        self.fallback_on_break = fallback_on_break
        if max_api_retry < 1:
            raise ValueError("max_api_retry must be >= 1; use 1 to disable Runner-level same-model retry")
        self.max_api_retry = max_api_retry
        self.name = name
        self.agent_id = agent_id or str(uuid4())
        self.description = description
        self.instructions = instructions
        self.tools = tools
        self.response_model = response_model
        self.work_dir = work_dir
        self.enable_long_term_memory = enable_long_term_memory
        self.enable_experience_capture = enable_experience_capture
        self.user_id = user_id

        if isinstance(workspace, str):
            from agentica.workspace import Workspace

            self.workspace = Workspace(workspace, user_id=user_id)
            self.user_id = self.workspace.user_id
        else:
            self.workspace = workspace
            if user_id is not None and workspace is not None:
                existing = workspace.user_id
                if existing not in (None, "default") and existing != user_id:
                    logger.warning(f"Agent user_id={user_id!r} overrides Workspace user_id={existing!r}")
                workspace.set_user(user_id)
            if self.workspace is not None:
                self.user_id = self.workspace.user_id

    def resolve_auxiliary_model(self, task: str = "default") -> Model:
        """Pick the model for an auxiliary task (compression/goal_judge/...).

        Resolution order: ``auxiliary_task_models[task]`` -> ``auxiliary_model``
        -> main ``model``. Resolved fresh each call so live ``/model`` switches
        and auxiliary-model changes are always reflected.
        """
        return self.auxiliary_task_models.get(task) or self.auxiliary_model or self.model

    def describe_tool_model(self, tool_name: str, tool_args: Optional[dict] = None) -> Optional[str]:
        """Which model a tool call will actually run, or None if not knowable.

        Display-only. The CLI renders tool calls through
        ``format_tool_display``, which sees arguments but not the agent; a
        delegation tool knows its own resolved model, so the label is fetched
        from the tool instance and passed to the formatter. Only ``task``
        (subagent model tier) can answer — everything else returns None and no
        label is printed.

        Resolved fresh on every call: ``/model`` and ``/permissions`` mutate
        the live agent without rebuilding it, so a cached label would go stale
        the moment the user switches models.
        """
        for tool in self.tools or []:
            functions = getattr(tool, "functions", None)
            if not isinstance(functions, dict) or tool_name not in functions:
                continue
            label_for = getattr(tool, "model_label_for", None)
            if not callable(label_for):
                return None
            label = label_for(tool_args)
            return str(label) if label else None
        return None

    def _init_execution(
        self,
        *,
        add_history_to_context: bool,
        num_history_turns: Optional[int],
        use_structured_outputs: bool,
        debug: bool,
        enable_tracing: bool,
        hooks: Optional[Union[AgentHooks, List[AgentHooks]]],
        session_id: Optional[str],
        session_base_dir: Optional[str] = None,
        enable_session_log: bool = True,
    ) -> None:
        """Initialize execution behavior and session state."""
        self.add_history_to_context = add_history_to_context
        self.num_history_turns = num_history_turns
        self.use_structured_outputs = use_structured_outputs
        self.debug = debug
        self.enable_tracing = enable_tracing
        # Accept a single AgentHooks or a list; wrap a list so the Runner can
        # always call agent.hooks.on_start / on_end on one object.
        if isinstance(hooks, (list, tuple)):
            self.hooks = _CompositeAgentHooks(list(hooks)) if hooks else None
        else:
            self.hooks = hooks

        self.session_id = session_id
        # A session_id normally implies a transcript on disk — CLI /resume,
        # /fork, /trace and /export, plus SDK ``agent.session_log``.
        # `enable_session_log=False` drops it, but "my service has its own
        # conversation store" is not on its own a reason to: the runner also
        # replays this file into working_memory on the process's first run
        # (see `runner/loop.py`), so for a caller that relies on the agent's
        # own history it is what carries a conversation across a restart. It
        # is a genuinely dead second copy only for a caller that passes
        # `messages=` every turn — that path neither writes it nor needs the
        # replay.
        self._session_log = None
        if session_id is not None and enable_session_log:
            # Scope session storage by project (work_dir) + user so the same
            # project resolves to the same directory across entrypoints. For the
            # CLI work_dir==cwd; for the Web it is the per-session work_dir which
            # differs from the server process cwd.
            #
            # session_base_dir pins storage to a directory the caller already
            # knows. Resuming a session from a different directory needs it: the
            # transcript must keep growing where it was written, even though the
            # agent now works somewhere else.
            self._session_log = SessionLog(
                session_id=session_id,
                base_dir=session_base_dir,
                work_dir=self.work_dir,
                user_id=self.user_id,
                search_index=SessionIndex.for_user(self.user_id),
            )

    @property
    def session_log(self) -> Optional[SessionLog]:
        """Append-only JSONL transcript (same file Web ``/traces`` reads).

        ``None`` when ``session_id`` is unset or ``enable_session_log=False``.
        Use ``session_log.analyze()`` / ``.format_trace()`` / ``.export()``.
        """
        return self._session_log

    def _init_packed_config(
        self,
        *,
        prompt_config: Optional[PromptConfig],
        tool_config: Optional[ToolConfig],
        long_term_memory_config: Optional[WorkspaceMemoryConfig],
        experience_config: Optional[ExperienceConfig],
        sandbox_config: Optional[SandboxConfig],
        history_config: Optional[HistoryConfig],
        history_filter: Optional[HistoryFilter],
        tool_input_guardrails: Optional[List[Any]],
        tool_output_guardrails: Optional[List[Any]],
        input_guardrails: Optional[List[Any]],
        output_guardrails: Optional[List[Any]],
    ) -> None:
        """Initialize structured config objects and safety controls."""
        self.prompt_config = prompt_config or PromptConfig()
        self.tool_config = tool_config or ToolConfig()
        self.long_term_memory_config = long_term_memory_config or WorkspaceMemoryConfig()
        self.experience_config = experience_config or ExperienceConfig()
        # Always hold a concrete SandboxConfig instance (never None) so
        # set_permission_mode() can flip .enabled in place later and have
        # already-constructed tool instances (which captured this exact
        # object reference at build time) observe the change immediately —
        # no Agent/tool rebuild required. Explicit sandbox_config always wins
        # as-is (advanced override); permission_mode only supplies the default.
        # writable_dirs must be seeded with work_dir: SandboxConfig only
        # enforces work_dir as a fallback when writable_dirs is non-empty
        # (see BuiltinFileTool._validate_write_path) — an empty list is a
        # silent no-op even with enabled=True.
        self.sandbox_config = sandbox_config or SandboxConfig(
            enabled=sandbox_should_be_enabled(self.tool_config.permission_mode),
            writable_dirs=[self.work_dir or os.getcwd()],
        )
        self.history_config = history_config or HistoryConfig()
        self.history_filter = history_filter
        self.tool_input_guardrails = tool_input_guardrails or []
        self.tool_output_guardrails = tool_output_guardrails or []
        self.input_guardrails = input_guardrails or []
        self.output_guardrails = output_guardrails or []

    def _init_runtime(
        self,
        *,
        working_memory: Optional[WorkingMemory],
        context: Optional[Dict[str, Any]],
    ) -> None:
        """Initialize mutable per-agent runtime state."""
        self.working_memory = working_memory or WorkingMemory()
        self.context = context
        self.run_id = None
        self.run_input = None
        self.run_context = None
        self.task_anchor = None
        self._anchor_session_id = None
        # Model the working_memory history was written for; see
        # ``ensure_history_portable``. None until a run sends a request.
        self._history_model_identity = None
        # The model that produced the last reply, fallback included. The
        # session notes request replays that request's prefix, so it goes to
        # this model: a fallback or a /model switch since then would otherwise
        # send it to one that has none of it cached.
        self._answered_model = None
        self._parent_run_id = None
        self.run_response = RunResponse()
        self._subagent_cost_tracker = None
        # Ephemeral children belong to this instance, not to a caller-chosen agent_id.
        self._subagent_owner_id = str(uuid4())
        self._subagent_registry = None
        self._on_steer_ready: Optional[Callable[[], None]] = None
        self._subagent_report_callback: Optional[Callable[[str], None]] = None
        self._event_lock = threading.Lock()
        self._event_subscribers_main: List[Callable[[Any], None]] = []
        self._event_subscribers_subagent: List[Callable[[Any], None]] = []
        self._subagent_event_callback_legacy: Optional[Callable[[Dict[str, Any]], None]] = None
        self._subagent_idle_approve: Callable | None = None
        self._is_streaming = None
        self.stream_intermediate_steps = False
        self._cancelled = False
        self._running = False
        self._run_loop = None
        self._run_task = None
        self._event_callback = None
        self._run_hooks = None
        self._hook_recorder = HookRecorder()
        self._recall_breaker = RecallBreaker()
        self._default_run_hooks = None
        self._tool_runtime_configs: Dict[str, ToolRuntimeConfig] = {}
        self._skill_runtime_configs: Dict[str, SkillRuntimeConfig] = {}
        self._enabled_tools = None
        self._enabled_skills = None
        self._run_max_cost_usd = None
        self._run_timeout = None
        self._run_max_turns = None
        self._run_fallback_models = []
        self._run_fallback_on_break = False
        self._run_automated_input = False
        self._run_messages = None
        self._run_channel = None
        self._run_input_meta = None
        self._run_ticket_id = None
        self._run_on_user_logged = None
        self._run_max_api_retry = 1
        self.todos = []
        self._tool_policy_prompts: List[str] = []
        self._session_guidance_prompts: List[str] = []
        # Session-start snapshot of the rendered session-guidance block. See
        # freeze_session_guidance(). Reset here so clone() (which re-runs
        # _init_runtime) starts unfrozen rather than inheriting the parent's.
        self._session_guidance_snapshot: Optional[str] = None
        # Active context-window prefix pins (dsh log-derived prefix stability):
        # once history exists in the window, ``messages[0]`` and existing tool
        # declarations stay byte-identical; runtime deltas append in-history,
        # and new tools append at the tail. Reset on compact_boundary / model switch.
        self._pinned_system_prompt: Optional[str] = None
        self._pinned_runtime_state: Optional[Dict[str, str]] = None
        self._pinned_tool_order: List[str] = []
        self._pinned_tool_policies: List[str] = []
        # Tool names the restored system prompt documents. Compared against the
        # live table on the next request so a tool deleted since the log was
        # written is called out once instead of being silently called.
        self._pinned_logged_tools: List[str] = []
        # Digest of the AGENTS.md rules the model has been given in this
        # window: the copy in the pinned prompt, or the last in-history
        # reminder. A different live digest means the next turn carries one.
        self._agents_md_known_digest: Optional[str] = None
        # Pending in-session self-evolution notices (new correction rule or
        # skill spawn/revise/rollback). Delivered via an in-history
        # <refinement_notice> block on the next user turn so messages[0] stays
        # byte-frozen for prompt caching.
        self._pending_refinement_notices: List[str] = []
        # Model-scheduled turn-end milestone compaction (via GoalTool.request_compact).
        # Deferred until after the current turn persists so in-flight tool rounds
        # and prompt-cache prefix reuse stay intact.
        self._pending_compact_requested: bool = False
        self._pending_compact_focus: Optional[str] = None
        self._last_clock_at = None

        # Mid-run steering: guidance pushed (possibly from another thread) while
        # the agent is inside its tool loop. Drained between tool batches and
        # injected as a user message so the model sees it on the next inference.
        # Each entry is a SteerItem: relayed marks text nobody typed on this
        # terminal (a peer message, a finished job's report) so the re-queue
        # path can re-tag it __RELAYED__; images are pasted/dropped screenshots
        # that idle turns already send as vision and mid-run must too.
        self._pending_steer: List[SteerItem] = []
        # Guidance accepted during a run's final inference — buffered after the
        # last drain, so the model never saw it. Parked here by
        # _end_steer_window() (instead of being dropped) for the caller to
        # recover via pop_undelivered_steer() and re-queue as the next turn.
        self._undelivered_steer: List[SteerItem] = []
        self._steer_lock = threading.Lock()
        # Concurrency isolation slot: sequential callers execute on `self`
        # (preserving `agent.run_response` / `agent.working_memory`), while any
        # concurrent call while the slot is held automatically executes against
        # an isolated clone + fresh `RunState` with zero state clobbering.
        self._run_slot_lock = threading.Lock()
        self._run_slot_busy: bool = False
        self._run_slot_task: Optional[Any] = None
        self._active_run_state: Optional[RunState] = None
        self._active_isolated_runs: Dict[str, RunState] = {}

        # Cross-session peer channel (``agentica.live.PeerSession``), set by the
        # CLI when this agent belongs to an interactive session. Messages from
        # the user's other sessions are pulled from it between tool batches, on
        # the same "never interrupt a running tool" boundary as steering.
        self.peer_session: Optional[Any] = None
        # First inject of a run also takes ``delivery=queue`` mail so a web /
        # SDK session with no idle peer loop still sees it on the next turn.
        self._claim_queued_peer_mail = False

    def _post_init(self):
        """Post-initialization setup."""
        if self.debug:
            set_log_level_to_debug()
            logger.debug("Set Log level: debug")
        else:
            set_log_level_to_info()

        self._warn_misconfigured_long_term_memory()

        # Auto-load MCP tools
        if self.tool_config.auto_load_mcp:
            self._load_mcp_tools()
            self._load_cli_tools()

        # Isolate stateful tools per-agent. Tools that bind agent/workspace
        # references (BuiltinTodoTool, BuiltinTaskTool, BuiltinMemoryTool,
        # SkillTool) override Tool.clone() to return a fresh instance, so the
        # caller's original tool object is never overwritten when the same
        # logical tool config is shared across multiple agents (clones,
        # subagents, manual reuse). Stateless tools clone to ``self`` (no-op).
        # Tool list may also contain raw callables / ModelTool / Function — left
        # as-is since they hold no agent state. Must happen BEFORE any mutation
        # on the tool list (skill dir injection, agent wiring, prompt merge).
        if self.tools:
            self.tools = [t.clone() if isinstance(t, Tool) else t for t in self.tools]

        # Register BuiltinMemoryTool when long-term memory is enabled and workspace exists
        if self.enable_long_term_memory and self.workspace is not None:
            from agentica.tools.builtin import BuiltinMemoryTool

            has_memory_tool = any(isinstance(t, BuiltinMemoryTool) for t in (self.tools or []))
            if not has_memory_tool:
                memory_tool = BuiltinMemoryTool()
                if self.tools is None:
                    self.tools = [memory_tool]
                else:
                    self.tools = list(self.tools) + [memory_tool]

        from agentica.tools.builtin.context_tool import BuiltinContextTool
        has_context_tool = any(isinstance(t, BuiltinContextTool) for t in (self.tools or []))
        if not has_context_tool and not (isinstance(self.context, dict) and self.context.get("_subagent_depth")):
            context_tool = BuiltinContextTool()
            if self.tools is None:
                self.tools = [context_tool]
            else:
                self.tools = list(self.tools) + [context_tool]

        # Inject generated-skill dirs into any SkillTool BEFORE first use.
        self._inject_generated_skill_dirs()

        # Bind agent-aware tools to this agent (todos, parent_agent, workspace,
        # skill registry filtering). Centralized here so Agent.clone() can call
        # the same helper without duplicating the wiring logic.
        self._wire_tools_to_self()

        # Load runtime config from workspace YAML
        self._load_runtime_config()

        # Merge tool system prompts after runtime config is loaded, so disabled
        # skills are not advertised in the frozen session guidance.
        self._merge_tool_system_prompts()

        # Layer 2 is always constructed so /compact has a
        # manager. The automatic path (runner / reactive) is gated by
        # ToolConfig.enable_auto_compact, default on.
        if self.tool_config.compression_manager is None:
            self.tool_config.compression_manager = CompressionManager(
                model=self.resolve_auxiliary_model("compression"),
            )
        # Wire auxiliary model into existing compression manager if not already set
        elif (
            self.auxiliary_model is not None
            and self.tool_config.compression_manager is not None
            and self.tool_config.compression_manager.model is None
        ):
            self.tool_config.compression_manager.model = self.auxiliary_model
        from agentica.compression.manager import parse_compact_token_limit_setting
        cap = parse_compact_token_limit_setting(self.tool_config.compact_token_limit)
        self.tool_config.compact_token_limit = cap
        self.tool_config.compression_manager.compact_token_limit = cap

        # Tracing: check Langfuse config when enabled
        if self.enable_tracing:
            if not LANGFUSE_SECRET_KEY or not LANGFUSE_PUBLIC_KEY:
                logger.warning(
                    "enable_tracing=True but Langfuse is not configured. "
                    "Set environment variables to enable:\n"
                    "  LANGFUSE_SECRET_KEY=sk-lf-xxx\n"
                    "  LANGFUSE_PUBLIC_KEY=pk-lf-xxx\n"
                    "  LANGFUSE_BASE_URL=https://cloud.langfuse.com  # or self-hosted\n"
                    "Install: pip install langfuse"
                )

        # Auto-archive: inject ConversationArchiveHooks when long-term memory is enabled and auto_archive=True (zero cost)
        # Auto-extract: inject MemoryExtractHooks when long-term memory is enabled and auto_extract_memory=True (LLM cost)
        # Intent-track: inject IntentTrackHooks when track_intents=True and a session log exists (independent of workspace memory)
        # Auto-experience: inject ExperienceCaptureHooks when experience capture is enabled (zero LLM cost)
        auto_hooks: list = []
        if self.enable_long_term_memory and self.workspace is not None:
            if self.long_term_memory_config.auto_archive:
                auto_hooks.append(ConversationArchiveHooks())
            if self.long_term_memory_config.auto_extract_memory:
                auto_hooks.append(
                    MemoryExtractHooks(
                        every_n_turns=self.long_term_memory_config.extract_every_n_turns,
                        min_seconds_between=self.long_term_memory_config.extract_min_seconds_between,
                        background=self.long_term_memory_config.extract_background,
                        timeout=self.long_term_memory_config.extract_timeout,
                    )
                )
        if self.long_term_memory_config.track_intents and self._session_log is not None:
            auto_hooks.append(
                IntentTrackHooks(
                    every_n_turns=self.long_term_memory_config.intent_every_n_turns,
                    timeout=self.long_term_memory_config.extract_timeout,
                )
            )
        if self.enable_experience_capture and self.workspace is not None:
            auto_hooks.append(ExperienceCaptureHooks(self.experience_config))
        if auto_hooks:
            self._default_run_hooks = _CompositeRunHooks(auto_hooks)

    def _warn_misconfigured_long_term_memory(self) -> None:
        """Warn when long-term memory config is set but the master switch is off.

        Common pitfall: user passes ``long_term_memory_config=WorkspaceMemoryConfig(auto_archive=True)``
        and a Workspace, but forgets ``enable_long_term_memory=True``. The hooks
        in ``_post_init`` are gated on the boolean flag, so the config is silently
        ignored. Fail loud at construction time instead.
        """
        # Only check opt-in fields (auto_archive / auto_extract_memory default to False).
        # load_workspace_* default to True, so they'd trigger on every plain Agent(workspace=...).
        cfg = self.long_term_memory_config
        opted_in = bool(cfg and (cfg.auto_archive or cfg.auto_extract_memory))
        if opted_in and not self.enable_long_term_memory:
            logger.warning(
                "long_term_memory_config has auto_archive / auto_extract_memory enabled, "
                "but enable_long_term_memory=False. These settings will be IGNORED. "
                "Pass enable_long_term_memory=True to activate."
            )
        if self.enable_long_term_memory and self.workspace is None:
            logger.warning(
                "enable_long_term_memory=True but workspace=None. Long-term memory, "
                "auto-archive and memory extraction will all be disabled. "
                "Pass workspace=Workspace('~/.agentica/workspace', user_id=...) to activate."
            )

    def _wire_tools_to_self(self) -> None:
        """Bind agent-aware tools to this agent.

        Tools are expected to have already been cloned (see ``_post_init`` /
        ``clone``) so that mutations here only affect this agent's private
        instances and never bleed into other agents that share the same
        logical tool config.
        """
        if not self.tools:
            return
        from agentica.tools.builtin import BuiltinTodoTool, BuiltinMemoryTool
        from agentica.tools.builtin.context_tool import BuiltinContextTool
        from agentica.tools.builtin.file_tool import BuiltinFileTool
        from agentica.tools.builtin_task_tool import BuiltinTaskTool
        from agentica.tools.skill_tool import SkillTool

        ask_tool = None
        for tool in self.tools:
            if hasattr(tool, "input_callback") and "ask_user_question" in getattr(tool, "functions", {}):
                ask_tool = tool
                break

        def _ask_provider():
            if ask_tool is None:
                return None
            if ask_tool.input_callback is not None:
                return ask_tool.input_callback
            from agentica.tools.ask_user_question_tool import get_default_ask_user_question_callback

            return get_default_ask_user_question_callback()

        for tool in self.tools:
            if isinstance(tool, Tool):
                tool.set_agent_model(self.model)
            if isinstance(tool, BuiltinFileTool):
                # The agent's tier is the only authority: a tool built by hand
                # or by get_builtin_tools() defaults to "allow-all".
                tool.set_permission_mode(self.tool_config.permission_mode)
            if isinstance(tool, BuiltinTodoTool):
                tool.set_agent(self)
            elif isinstance(tool, BuiltinTaskTool):
                tool.set_parent_agent(self)
            elif isinstance(tool, BuiltinMemoryTool):
                tool.set_workspace(self.workspace, work_dir=self.work_dir)
            elif isinstance(tool, BuiltinContextTool):
                tool.set_agent(self)
            elif isinstance(tool, SkillTool):
                tool._agent = self
            elif hasattr(tool, "set_ask_callback_provider"):
                tool.set_ask_callback_provider(_ask_provider if ask_tool is not None else None)

    def _inject_generated_skill_dirs(self) -> None:
        """Attach workspace generated skill dirs to any SkillTool before prompt merge."""
        if not self.enable_experience_capture or self.workspace is None:
            return
        if self.experience_config.skill_upgrade is None:
            return

        gen_dir = str(self.workspace._get_user_generated_skills_dir())
        for tool in self.tools or []:
            if isinstance(tool, SkillTool) and gen_dir not in tool._custom_skill_dirs:
                tool._custom_skill_dirs.append(gen_dir)
                # Detach from any source tool's shared box so this workspace/user
                # gets an isolated SkillRegistry for its generated skills.
                tool._registry_box = [None]

    def refresh_tool_system_prompts(self) -> None:
        """Rebuild cached tool/session guidance prompts after tool state changes."""
        self._merge_tool_system_prompts()

    async def get_workspace_context_prompt(self) -> Optional[str]:
        """Dynamically load workspace context for system prompt.

        Prefers frozen snapshot (if freeze_snapshots() was called) to keep
        system prompt prefix stable across turns for prompt cache hits.
        Falls back to live read if no snapshot exists.
        """
        if not self.workspace or not self.long_term_memory_config.load_workspace_context:
            return None
        if not self.workspace.exists():
            return None
        # Prefer frozen snapshot for prompt cache stability
        frozen = self.workspace.get_frozen_context()
        if frozen is not None:
            return frozen
        context = await self.workspace.get_context_prompt()
        return context if context else None

    async def get_workspace_memory_prompt(self, query: str = "") -> Optional[str]:
        """Load the MEMORY.md index for the system prompt.

        Prefers the session-start snapshot (if freeze_snapshots() was called)
        so mid-session writes do not move the prefix-cache. Falls back to a
        live index read when nothing was frozen (no Runner). Topic-file
        bodies are never injected; ``query`` is unused (kept so callers
        that still pass the current user turn do not break).
        """
        if not self.enable_long_term_memory:
            return None
        if not self.workspace or not self.long_term_memory_config.load_workspace_memory:
            return None
        frozen = self.workspace.get_frozen_memory()
        if frozen is not None:
            return frozen or None
        memory = await self.workspace.get_memory_index_prompt()
        return memory if memory else None

    def queue_refinement_notice(self, notice: str) -> None:
        """Queue a concise self-evolution notice for the next user turn.

        Delivered in-history (``<refinement_notice>``) rather than mutating
        ``messages[0]``, so mid-session skill/experience updates take effect
        immediately without invalidating the prompt cache prefix.
        """
        clean = (notice or "").strip()
        if not clean:
            return
        if clean not in self._pending_refinement_notices:
            self._pending_refinement_notices.append(clean)

    def schedule_turn_end_compact(self, focus: str = "") -> None:
        """Schedule a Layer 2 window cut right after the current turn persists."""
        self._pending_compact_requested = True
        clean = (focus or "").strip()
        if clean:
            self._pending_compact_focus = clean

    def consume_pending_compact_request(self) -> tuple[bool, Optional[str]]:
        """Return and clear any pending turn-end compaction request."""
        requested = self._pending_compact_requested
        focus = self._pending_compact_focus
        self._pending_compact_requested = False
        self._pending_compact_focus = None
        return requested, focus

    async def get_experience_prompt(self, query: str = "") -> Optional[str]:
        """Load relevant experiences for per-turn user dynamic-zone injection.

        Args:
            query: Current user query for relevance scoring.

        Returns:
            Formatted experience string with index pointer, or None if disabled
            or no relevant cards exist.
        """
        if (
            not self.enable_experience_capture
            or not self.experience_config.inject_experiences
            or not self.workspace
        ):
            return None
        experiences = await self.workspace.get_relevant_experiences(
            query=query,
            limit=self.experience_config.max_experiences_in_prompt,
            session_id=self.session_id,
        )
        if not experiences:
            return None
        note = _EXPERIENCE_INDEX_NOTE.format(path=self.workspace.experience_index_path)
        return f"{experiences}\n\n{note}"

    async def render_experience_dynamic_block(self, query: str = "") -> Optional[str]:
        """Render the runtime experience hints block for the user-turn dynamic zone."""
        experience_prompt = await self.get_experience_prompt(query=query)
        if not experience_prompt:
            return None
        return (
            "[RUNTIME_EXPERIENCE_HINTS | 仅与本轮问题相关时遵循]\n"
            f"{experience_prompt}"
        )

    def _load_mcp_tools(self):
        """Auto-load MCP tools from mcp.json (or legacy mcp_config.json/yaml) if available."""
        try:
            from agentica.mcp.config import (
                AUTO_DEFER_MCP_SCHEMA_CHARS_THRESHOLD,
                AUTO_DEFER_MCP_TOOL_THRESHOLD,
                AUTO_DEFER_MCP_TOTAL_SCHEMA_CHARS_THRESHOLD,
                MCPConfig,
            )
            from agentica.tools.mcp_tool import CompositeMultiMcpTool, McpTool, prepare_mcp_servers

            config = MCPConfig()
            if not config.servers:
                return

            mcp_tool = McpTool.from_config(config_path=config.config_path)
            # Tool lists come from the per-server cache when present (no
            # connection on the startup path) and are listed concurrently
            # otherwise; see agentica.tools.mcp_tool.prepare_mcp_servers.
            servers = mcp_tool.tools if isinstance(mcp_tool, CompositeMultiMcpTool) else [mcp_tool]
            ready = prepare_mcp_servers(servers)
            if not ready:
                logger.warning("Failed to auto-load MCP tools: no MCP server could be reached")
                return
            schema_sizes = {id(server): server.estimated_schema_chars() for server in ready}
            for server in ready:
                if (
                    not server._defer_loading_explicit
                    and not server.defer_loading
                    and (
                        len(server.functions) > AUTO_DEFER_MCP_TOOL_THRESHOLD
                        or schema_sizes[id(server)] > AUTO_DEFER_MCP_SCHEMA_CHARS_THRESHOLD
                    )
                ):
                    server.mark_deferred()
            # Enforce an aggregate eager-MCP schema budget across implicit servers
            # (explicit defer_loading=False servers stay eager as configured).
            eager_total = sum(schema_sizes[id(s)] for s in ready if not s.defer_loading)
            if eager_total > AUTO_DEFER_MCP_TOTAL_SCHEMA_CHARS_THRESHOLD:
                implicit_eager = sorted(
                    (s for s in ready if not s.defer_loading and not s._defer_loading_explicit),
                    key=lambda s: (-schema_sizes[id(s)], s._server_label()),
                )
                for server in implicit_eager:
                    if eager_total <= AUTO_DEFER_MCP_TOTAL_SCHEMA_CHARS_THRESHOLD:
                        break
                    server.mark_deferred()
                    eager_total -= schema_sizes[id(server)]
            if any(server.defer_loading for server in ready):
                from agentica.tools.use_capability_tool import UseCapabilityTool

                if not any(isinstance(tool, UseCapabilityTool) for tool in self.tools or []):
                    self.tools = [*(self.tools or []), UseCapabilityTool()]
            if isinstance(mcp_tool, CompositeMultiMcpTool):
                mcp_tool._adopt(ready)

            if self.tools is None:
                self.tools = [mcp_tool]
            else:
                self.tools = list(self.tools) + [mcp_tool]

            logger.info(f"Auto-loaded MCP tools from: {config.config_path}")
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"Failed to auto-load MCP tools: {e}")

    def _load_cli_tools(self):
        """Wrap user-registered CLI commands (cli_tools.json) as agent tools."""
        try:
            from agentica.tools.cli_tool import CliTool, load_cli_tool_configs

            if not load_cli_tool_configs():
                return
            cli_tool = CliTool(work_dir=self.work_dir, sandbox_config=self.sandbox_config)
            if not cli_tool.functions:
                return
            if self.tools is None:
                self.tools = [cli_tool]
            else:
                self.tools = list(self.tools) + [cli_tool]
            logger.info(f"Auto-loaded CLI tools: {', '.join(cli_tool.functions)}")
        except Exception as e:
            logger.warning(f"Failed to auto-load CLI tools: {e}")

    def add_tool_policy_prompt(self, prompt: Optional[str]) -> None:
        """Add a static tool-usage policy section to the system prompt."""
        if prompt and prompt not in self._tool_policy_prompts:
            self._tool_policy_prompts.append(prompt)

    def add_session_guidance(self, prompt: Optional[str]) -> None:
        """Add a per-session guidance section to the system prompt.

        Takes effect only until freeze_session_guidance() runs — after that the
        rendered block is pinned for the session and this only updates the
        source list (which the next session, or a rebuilt agent, renders from).
        """
        if prompt and prompt not in self._session_guidance_prompts:
            self._session_guidance_prompts.append(prompt)

    def freeze_session_guidance(self) -> None:
        """Pin the rendered session-guidance block for the rest of the session.

        The block is the skills catalogue, and it is rebuilt from live state:
        SkillTool re-ranks it by usage recency on every read, and the skill
        upgrade hook calls refresh_tool_system_prompts() mid-session. Both
        rewrite bytes that sit *before* VOLATILE_SYSTEM_MARKER — the stable
        head the provider cache breakpoint is placed on — so an unattended
        background upgrade could invalidate the cached prefix and the whole
        conversation behind it.

        Freezing costs nothing the user notices: the catalogue is names and
        one-line descriptions, and a newly installed skill still lands
        immediately because /skills rebuilds the agent (a fresh agent freezes
        again). Idempotent; call once per session.
        """
        if self._session_guidance_snapshot is None:
            self._session_guidance_snapshot = "\n\n---\n\n".join(self._session_guidance_prompts)

    def reset_window_pins(self) -> None:
        """Clear pinned system prompt and tool declaration order for a fresh window.

        Called when a ``compact_boundary`` replaces the activity window or when
        switching models rewrites history — matching dsh ``startsSeries`` node-0
        re-baselining so the new window picks up fresh date/snapshots cleanly.
        """
        self._pinned_system_prompt = None
        self._pinned_runtime_state = None
        self._pinned_tool_order = []
        self._pinned_tool_policies = []
        self._pinned_logged_tools = []
        self._agents_md_known_digest = None
        self._last_clock_at = None
        self._session_guidance_snapshot = None
        self.refresh_tool_system_prompts()

    def _logged_tool_policies(self, logged_keys: List[str]) -> List[str]:
        """The guides the recovered ``system_prompt`` already contains.

        Only guides whose fingerprint the log recorded belong to the pinned
        prompt. Anything in the live list without one arrived after that prompt
        was sent (a tool registered, or the gateway rebuilding the agent with a
        different tool table), so it must stay out of the known set and reach
        the model through ``_take_tool_policy_reminder`` instead of vanishing.
        """
        if not logged_keys:
            return []
        known = set(logged_keys)
        return [policy for policy in self._tool_policy_prompts if tool_policy_key(policy) in known]

    def _restore_prelude_from_session_log(self) -> None:
        """Recover the active window's system prompt and tool order on resume."""
        if (
            self._session_log is None
            or self._pinned_system_prompt is not None
            or len(self.working_memory.runs) == 0
        ):
            return
        model_id = self.model.id if self.model is not None else None
        prelude = self._session_log.load_active_prelude(model=model_id)
        if prelude.system_prompt:
            self._pinned_system_prompt = prelude.system_prompt
            self._pinned_runtime_state = (
                dict(prelude.runtime_state)
                if prelude.runtime_state is not None
                else self._current_runtime_state()
            )
            self._pinned_tool_policies = self._logged_tool_policies(prelude.tool_policy_keys)
            # The restored prompt is used verbatim, so a tool it documents may
            # no longer exist (1.5.x log after the 1.6.0 deletions, or a tool
            # this rebuild did not mount). The next request names those once.
            self._pinned_logged_tools = list(prelude.tools)
            # What the restored prompt (plus any reminder already in history)
            # told the model. If AGENTS.md changed since, the next turn says so.
            self._agents_md_known_digest = prelude.agents_md_digest
        if prelude.tools and not self._pinned_tool_order:
            self._pinned_tool_order = list(prelude.tools)

    def steer(
        self,
        guidance: str = "",
        *,
        relayed: bool = False,
        automated: bool = False,
        images: Optional[Sequence[Any]] = None,
        source: str = "",
        message_id: str = "",
    ) -> bool:
        """Inject guidance into a running tool loop without interrupting it.

        Unlike a queued message (which runs as a fresh turn after the current
        run finishes), steering is consumed BETWEEN tool batches of the current
        run and shown to the model as a user message on its next inference —
        so the agent can course-correct mid-task. Thread-safe: callers (e.g. a
        CLI input thread) may invoke this while ``run()`` executes elsewhere.

        ``images`` are optional vision attachments (Ctrl+V / a leading image
        path), the same payload idle turns already send. A caption-only steer
        still works; an image with no caption is accepted too.

        Returns True if the guidance was accepted into the CURRENTLY running
        loop (an upcoming inference will drain it), False otherwise — including
        the case where the run just finished between the caller's check and
        this call (a TOCTOU window that the caller cannot close on its own).
        A False return means the caller MUST fall back to queuing a fresh turn
        rather than silently dropping the text: the guidance is not buffered
        here, so it can never leak into an unrelated later run.

        A True return means the guidance WILL be delivered — but not
        necessarily to this run's model: text accepted during the run's final
        inference (after the last drain) is parked on the agent by
        ``_end_steer_window`` and recoverable via ``pop_undelivered_steer()``,
        so an interactive caller can re-queue it as the next turn. Either way
        it is never dropped.

        ``pop_undelivered_steer()`` is part of this API contract: a caller that
        drives ``run()`` in a loop and lets users steer MUST pop after each run
        end and decide what to do with the texts (the interactive CLI re-queues
        them). A caller that steers but never pops leaks nothing into later
        runs — the texts simply accumulate, awaiting an owner.

        ``relayed=True`` marks text nobody typed on this terminal (a peer
        message, a finished job's report). It only matters if the text ends
        up parked: the re-queue path re-tags it ``__RELAYED__`` so a relayed
        line can never regain slash-command dispatch (what the peer policy
        promises senders).

        ``automated=True`` (implies relayed) marks text no person wrote — a
        peer agent's message, a finished job's report — so it is not presented
        to the model as the user's guidance.
        """
        images_t = tuple(images or ())
        text = replace_invalid_utf8(guidance or "").strip()
        if not text and not images_t:
            return False
        with self._steer_lock:
            # Atomic gate: only accept steering while a run is active. Checking
            # _running under the same lock that _begin/_end_steer_window use to
            # flip it closes the race where the run ends right after a UI-thread
            # `agent_running` check but before we append.
            if not self._running:
                return False
            self._pending_steer.append(SteerItem(text, relayed or automated, images_t, automated, source, message_id))
        return True

    def _drain_steer(self) -> List[SteerItem]:
        """Atomically take and clear any buffered steering guidance.

        The delivery path (``_inject_steering``) folds text-only items into one
        user-facing marker regardless of provenance, so the relayed flag is
        projected away there; it is only preserved on the parked path. Images
        cannot ride a tool-result string, so inject appends a user message
        when any item carries them.
        """
        with self._steer_lock:
            if not self._pending_steer:
                return []
            drained = self._pending_steer
            self._pending_steer = []
            return drained

    def _begin_steer_window(self) -> None:
        """Open the steering window at run start (called by the Runner).

        Flips ``_running`` True under ``_steer_lock`` so ``steer()`` observes a
        consistent state, and drops any guidance left over from a prior run so
        stale steering can never bleed into this one.

        It must NOT touch ``_undelivered_steer``. Clearing parked guidance here
        would silently lose texts that ``steer()`` already accepted — the exact
        failure the parked buffer exists to prevent. Only the owner popping
        ``pop_undelivered_steer()`` may retire them.
        """
        with self._steer_lock:
            self._running = True
            self._pending_steer = []
            self._claim_queued_peer_mail = True
        if self._on_steer_ready is not None:
            self._on_steer_ready()

    def _end_steer_window(self) -> None:
        """Close the steering window at run end (called by the Runner).

        After this, ``steer()`` returns False so the CLI falls back to queuing
        a fresh turn. Guidance that arrived too late to be drained by an
        inference (the user typed during the final model call) is NOT dropped:
        it moves to ``_undelivered_steer`` so the caller can recover it via
        ``pop_undelivered_steer()`` and run it as the next turn.
        """
        with self._steer_lock:
            self._running = False
            if self._pending_steer:
                self._undelivered_steer.extend(self._pending_steer)
                self._pending_steer = []

    def pop_undelivered_steer(self) -> List[SteerItem]:
        """Take steering that outlived its run, so the caller can re-queue it.

        This is the contract counterpart of ``steer()`` returning True (see its
        docstring): every accepted-but-undrained item is retrievable here,
        exactly once, in order. The interactive CLI pops right after each run
        finishes and turns the entries into queued next-turn input, ahead of
        any goal-continuation prompt. Relayed entries must go back tagged
        ``__RELAYED__``, not as plain input; items with images re-queue as
        ``(text, images)`` so the next turn still sees the screenshot.
        """
        with self._steer_lock:
            if not self._undelivered_steer:
                return []
            drained = self._undelivered_steer
            self._undelivered_steer = []
            return drained

    def _merge_tool_system_prompts(self) -> None:
        """Collect tool prompts and split them into static vs dynamic sections."""
        if not self.tools:
            return

        from agentica.tools.skill_tool import SkillTool

        # Per-run ``enabled_skills`` is communicated in the user dynamic zone
        # rather than ``messages[0]``, so rebuilding tool/session guidance (e.g.
        # during compaction window reset) must never filter the session-wide
        # catalogue by a transient per-run whitelist.
        saved_per_run_skills = self._enabled_skills
        self._enabled_skills = None
        try:
            self._tool_policy_prompts = []
            self._session_guidance_prompts = []

            for tool in self.tools:
                if isinstance(tool, Tool) and hasattr(tool, "get_system_prompt"):
                    prompt = tool.get_system_prompt()
                    if not prompt:
                        continue
                    if isinstance(tool, SkillTool):
                        self.add_session_guidance(prompt)
                    else:
                        self.add_tool_policy_prompt(prompt)
        finally:
            self._enabled_skills = saved_per_run_skills

        logger.debug(
            "Collected %d tool prompts and %d session guidance prompts",
            len(self._tool_policy_prompts),
            len(self._session_guidance_prompts),
        )

    def cancel(self):
        """Cancel the current run.

        Hard-cancellation: sets the soft flag AND injects ``CancelledError``
        into the running asyncio task via ``loop.call_soon_threadsafe``.
        This unblocks any pending ``await`` (LLM API call, tool execution,
        subagent run) immediately, instead of waiting for the next safe
        boundary check.

        Safe to call from another thread.
        """
        self._cancelled = True
        active_state = getattr(self, "_active_run_state", None)
        if active_state is not None:
            active_state.cancelled = True
        if self._subagent_registry is not None and self._running:
            self._subagent_registry.cancel_owned(self, self.run_id)
        loop = self._run_loop
        task = self._run_task
        if loop is not None and task is not None and not task.done():
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass
        # Also cancel any currently active isolated concurrent / session runs
        # spawned from this Agent instance.
        slot_lock = getattr(self, "_run_slot_lock", None)
        isolated_map = getattr(self, "_active_isolated_runs", None)
        if slot_lock is not None and isolated_map:
            with slot_lock:
                isolated_states = list(isolated_map.values())
            for iso_state in isolated_states:
                iso_state.cancel()

    def _check_cancelled(self):
        """Check if cancelled and raise AgentCancelledError if so."""
        active_state = getattr(self, "_active_run_state", None)
        if self._cancelled or (active_state is not None and active_state.cancelled):
            self._cancelled = False
            if active_state is not None:
                active_state.cancelled = False
            raise AgentCancelledError("Agent run cancelled by user")

    @property
    def is_streamable(self) -> bool:
        """For structured outputs we disable streaming."""
        return self.response_model is None

    @property
    def identifier(self) -> Optional[str]:
        return self.name or self.agent_id

    @classmethod
    def from_workspace(
        cls, workspace_path: str, model: Optional["Model"] = None, initialize: bool = True, **kwargs
    ) -> "Agent":
        """Create Agent from workspace path."""
        from agentica.workspace import Workspace

        workspace = Workspace(workspace_path)
        if initialize and not workspace.exists():
            workspace.initialize()

        return cls(workspace=workspace, model=model, **kwargs)

    def add_instruction(self, instruction: str):
        """Dynamically add instruction to Agent."""
        if not instruction:
            return
        if self.instructions is None:
            self.instructions = [instruction]
        elif isinstance(self.instructions, str):
            self.instructions = [self.instructions, instruction]
        elif isinstance(self.instructions, list):
            self.instructions = list(self.instructions) + [instruction]
        else:
            logger.warning(f"Cannot add instruction: instructions is {type(self.instructions)}")
            return
        logger.debug(f"Added instruction to agent: {instruction[:50]}...")

    # =========================================================================
    # Tool/Skill runtime control
    # =========================================================================

    def enable_tool(self, name: str) -> None:
        """Enable a tool by name (function name or tool class name)."""
        self._tool_runtime_configs[name] = ToolRuntimeConfig(name=name, enabled=True)

    def disable_tool(self, name: str) -> None:
        """Disable a tool by name (function name or tool class name)."""
        self._tool_runtime_configs[name] = ToolRuntimeConfig(name=name, enabled=False)

    def enable_skill(self, name: str) -> None:
        """Enable a skill by name."""
        self._skill_runtime_configs[name] = SkillRuntimeConfig(name=name, enabled=True)

    def disable_skill(self, name: str) -> None:
        """Disable a skill by name."""
        self._skill_runtime_configs[name] = SkillRuntimeConfig(name=name, enabled=False)

    def _is_tool_enabled(self, func_name: str) -> bool:
        """Check if a tool function is enabled.

        Priority: query-level (enabled_tools) > agent-level (runtime_configs)
        > default (True). Permission mode never hides tools; it only decides
        whether the runner parks before execute (see ``Agent.approve``).
        """
        # Query-level whitelist: if set, only listed tools are allowed
        if self._enabled_tools is not None:
            return func_name in self._enabled_tools
        # Agent-level config
        cfg = self._tool_runtime_configs.get(func_name)
        if cfg is not None:
            return cfg.enabled
        return True

    async def review_tool_call(self, fc: Any) -> Optional[Any]:
        """Ask the auto tier's LLM reviewer about one parked tool call.

        Returns a ``ReviewOutcome``, or ``None`` when the reviewer is disabled
        or the agent has no model. It never raises: the approval layer treats
        every failure as "ask the human", which is also what a deny does.
        """
        if not self.tool_config.enable_auto_review:
            return None
        from agentica.agent.reviewer import ToolCallReviewer

        reviewer = self._auto_reviewer
        if reviewer is None:
            reviewer = ToolCallReviewer(self)
            self._auto_reviewer = reviewer
        return await reviewer.review(fc)

    def set_permission_mode(self, mode: str) -> None:
        """Switch the tool permission tier at runtime — no Agent rebuild needed.

        Mutates ``tool_config.permission_mode`` and the shared
        ``sandbox_config.enabled`` flag in place. Already-constructed tool
        instances (write_file/apply_patch/execute) hold a reference to this
        same ``sandbox_config`` object, so they observe the new mode on
        their very next call. See ``agentica.agent.permissions`` for the
        exact semantics of "read-only" / "auto" / "allow-all".
        """
        validate_permission_mode(mode)
        self.tool_config.permission_mode = mode
        self.sandbox_config.enabled = sandbox_should_be_enabled(mode)
        from agentica.tools.builtin.file_tool import BuiltinFileTool
        for tool in self.tools or []:
            if isinstance(tool, BuiltinFileTool):
                tool.set_permission_mode(mode)

    def _is_skill_enabled(self, skill_name: str) -> bool:
        """Check if a skill is enabled.

        Priority: query-level (enabled_skills) > middleware whitelist > agent-level (runtime_configs) > default (True).
        """
        if self._enabled_skills is not None:
            return skill_name in self._enabled_skills
        default_skills = getattr(self, "_default_enabled_skills", None)
        if default_skills is not None:
            return skill_name in default_skills
        cfg = self._skill_runtime_configs.get(skill_name)
        if cfg is not None:
            return cfg.enabled
        return True

    def _load_runtime_config(self) -> None:
        """Load tool/skill runtime configs from workspace YAML.

        Searches for `.agentica/runtime_config.yaml` in:
        1. workspace path (if workspace is set)
        2. current working directory

        YAML format:
            tools:
              execute:
                enabled: false
              write_file:
                enabled: true
            skills:
              iwiki-doc:
                enabled: false
        """
        config_name = ".agentica/runtime_config.yaml"
        config_path = None

        # Try workspace path first
        if self.workspace is not None:
            candidate = self.workspace.path / config_name
            if candidate.exists():
                config_path = candidate

        # Fallback: current working directory
        if config_path is None:
            candidate = Path(os.getcwd()) / config_name
            if candidate.exists():
                config_path = candidate

        if config_path is None:
            return

        try:
            import yaml
        except ImportError:
            logger.debug("PyYAML not installed, skipping runtime config loading")
            return

        try:
            data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return

            # Load tool configs
            tools_data = data.get("tools")
            if isinstance(tools_data, dict):
                for name, cfg in tools_data.items():
                    if isinstance(cfg, dict):
                        enabled = cfg.get("enabled", True)
                        self._tool_runtime_configs[name] = ToolRuntimeConfig(name=name, enabled=enabled)

            # Load skill configs
            skills_data = data.get("skills")
            if isinstance(skills_data, dict):
                for name, cfg in skills_data.items():
                    if isinstance(cfg, dict):
                        enabled = cfg.get("enabled", True)
                        self._skill_runtime_configs[name] = SkillRuntimeConfig(name=name, enabled=enabled)

            logger.debug(f"Loaded runtime config from {config_path}")
        except Exception as e:
            logger.warning(f"Failed to load runtime config from {config_path}: {e}")

    def clone(self) -> "Agent":
        """Create a lightweight clone of this Agent for concurrent execution.

        Shares heavy config (tools, instructions) but creates a
        fresh Model instance and resets all mutable runtime state.
        Safe for parallel asyncio.gather() calls.
        """
        clone = copy.copy(self)
        # Model isolation: route through SubagentRegistry._clone_parent_model so
        # Agent.clone() / SubagentRegistry.spawn()
        # share ONE concurrency-safe handoff strategy: shallow copy + reset
        # tools/functions/tool_choice/metrics + fresh ``Usage`` + drop HTTP
        # client (the original belongs to the source agent's loop).
        # Previously this used ``copy.deepcopy`` which (a) attempts to deepcopy
        # the bound HTTP client / sessions and (b) silently diverged from the
        # subagent path's reset semantics.
        if self.model is not None:
            from agentica.subagents import SubagentRegistry

            clone.model = SubagentRegistry._clone_parent_model(self.model)
        clone.agent_id = str(uuid4())
        clone._init_runtime(
            working_memory=WorkingMemory(),
            context=dict(self.context) if isinstance(self.context, dict) else self.context,
        )
        clone._session_log = None
        # Per-agent enable/disable runtime configs are mutable dicts. Without
        # explicit re-init, ``copy.copy`` aliases them, so ``clone.enable_tool``
        # / ``clone.disable_tool`` would silently mutate the source agent's
        # tool gating. Same for skill runtime configs.
        clone._tool_runtime_configs = dict(self._tool_runtime_configs)
        clone._skill_runtime_configs = dict(self._skill_runtime_configs)
        # Fresh Runner bound to the clone
        clone._runner = Runner(clone)
        clone.approve = self.approve
        source_mw = getattr(self, "middleware", None)
        clone.middleware = list(source_mw) if source_mw else []
        clone._middleware_chain = MiddlewareChain(clone.middleware)
        default_skills = getattr(self, "_default_enabled_skills", None)
        clone._default_enabled_skills = (
            list(default_skills)
            if default_skills is not None
            else None
        )
        # The reviewer holds the agent whose model and history it reads; a
        # shallow copy would make the clone review against the source agent.
        clone._auto_reviewer = None
        # Tool isolation: stateful tools (todos, parent_agent, workspace, skill
        # filtering) are cloned per-agent and rewired so the clone does not
        # share or overwrite the source agent's tool state slots.
        if self.tools:
            clone.tools = [t.clone() if isinstance(t, Tool) else t for t in self.tools]
            clone._wire_tools_to_self()
        return clone

    def _try_acquire_run_slot(self) -> bool:
        """Atomically claim the primary execution slot on this Agent instance.

        Reclaims the slot automatically if a previous owner task has already
        finished or been cancelled (e.g. an abandoned ``run_stream()``
        generator that was never explicitly closed with ``aclosing``).
        """
        import asyncio

        with self._run_slot_lock:
            if self._run_slot_busy:
                owner_task = self._run_slot_task
                if owner_task is not None and owner_task.done():
                    self._run_slot_busy = False
                    self._run_slot_task = None
                else:
                    return False
            self._run_slot_busy = True
            try:
                self._run_slot_task = asyncio.current_task()
            except RuntimeError:
                self._run_slot_task = None
            return True

    def _release_run_slot(self) -> None:
        """Release the primary execution slot on this Agent instance."""
        with self._run_slot_lock:
            self._run_slot_busy = False
            self._run_slot_task = None

    def _register_isolated_run(self, state: RunState) -> None:
        """Track an active isolated clone run so ``Agent.cancel()`` reaches it."""
        with self._run_slot_lock:
            self._active_isolated_runs[state.run_id] = state

    def _unregister_isolated_run(self, state: RunState) -> None:
        """Stop tracking an isolated clone run after it finishes."""
        with self._run_slot_lock:
            self._active_isolated_runs.pop(state.run_id, None)

    def _clone_for_isolated_run(
        self,
        *,
        session_id: Optional[str] = None,
        preserve_agent_id: bool = True,
        forward_events_to_parent: bool = True,
        share_session_log: bool = False,
    ) -> "Agent":
        """Create an isolated execution clone for concurrent or explicit-session runs.

        Clones the model (fresh Usage / CostTracker / tools / HTTP client),
        working memory, stateful tools, and runtime slots while preserving the
        agent definition and optionally forwarding bus events back to ``self``.

        When ``share_session_log=True`` and ``self._session_log`` is set (i.e.
        no explicit ``Session`` was passed and the Runner owns JSONL logging),
        attaches a shallow sibling copy of ``self._session_log`` pointing to
        the same JSONL file with isolated per-turn bookkeeping so concurrent
        turns all persist cleanly without overwriting each other's turn state.
        """
        clone = self.clone()
        if preserve_agent_id:
            clone.agent_id = self.agent_id
        if session_id is not None:
            clone.session_id = session_id
        if share_session_log and self._session_log is not None:
            sibling_log = copy.copy(self._session_log)
            sibling_log._turn_start_uuid = None
            sibling_log._turn_user_uuid = None
            sibling_log._turn_written_tool_call_ids = set()
            sibling_log._turn_written_tool_call_rounds = set()
            clone._session_log = sibling_log
        # Preserve merged tool/skill system prompts collected in _post_init.
        clone._tool_policy_prompts = list(self._tool_policy_prompts)
        clone._session_guidance_prompts = list(self._session_guidance_prompts)
        # Isolate auxiliary / fallback models too so concurrent runs never race on them.
        if self.auxiliary_model is not None or self.fallback_models:
            from agentica.subagents import SubagentRegistry

            if self.auxiliary_model is not None:
                clone.auxiliary_model = SubagentRegistry._clone_parent_model(self.auxiliary_model)
            if self.fallback_models:
                clone.fallback_models = [
                    SubagentRegistry._clone_parent_model(m) for m in self.fallback_models
                ]
        if forward_events_to_parent:
            from agentica.run.events import emit_agent_event, has_agent_event_listeners

            parent_ref = weakref.ref(self)

            def _forward_main(payload: Any) -> None:
                parent = parent_ref()
                if parent is not None and has_agent_event_listeners(parent, channel="main"):
                    emit_agent_event(parent, payload, channel="main")

            def _forward_subagent(payload: Any) -> None:
                parent = parent_ref()
                if parent is not None and has_agent_event_listeners(parent, channel="subagent"):
                    emit_agent_event(parent, payload, channel="subagent")

            clone.subscribe(_forward_main, channel="main")
            clone.subscribe(_forward_subagent, channel="subagent")
        return clone

    def add_introduction(self, introduction: str) -> None:
        """Add an introduction message to memory."""
        if introduction is None:
            return
        for message in self.working_memory.messages:
            if message.role == "assistant" and message.content == introduction:
                return
        self.working_memory.add_message(Message(role="assistant", content=introduction))

    def _resolve_context(self) -> None:
        logger.debug("Resolving context")
        if self.context is None:
            return
        # context may be a dict / string / callable / any resolved object.
        # Only dict-shaped context has per-key callables to resolve; everything
        # else is treated as an already-resolved value and passed through.
        if not isinstance(self.context, dict):
            if callable(self.context):
                sig = signature(self.context)
                resolved = self.context(agent=self) if "agent" in sig.parameters else self.context()
                if resolved is not None:
                    self.context = resolved
            return
        for ctx_key, ctx_value in self.context.items():
            if callable(ctx_value):
                try:
                    sig = signature(ctx_value)
                    resolved_ctx_value = None
                    if "agent" in sig.parameters:
                        resolved_ctx_value = ctx_value(agent=self)
                    else:
                        resolved_ctx_value = ctx_value()
                    if resolved_ctx_value is not None:
                        self.context[ctx_key] = resolved_ctx_value
                except Exception as e:
                    logger.warning(f"Failed to resolve context for {ctx_key}: {e}")
            else:
                self.context[ctx_key] = ctx_value

    def iter_hooks(self) -> Iterator[AgentHooks]:
        """Yield each per-agent ``AgentHooks`` instance.

        Hides how ``hooks`` was configured — None, a single instance, or a list
        wrapped in ``_CompositeAgentHooks`` — so callers never branch on the
        container shape. Useful for ``for h in agent.iter_hooks(): ...``.
        """
        hooks = self.hooks
        if hooks is None:
            return
        if isinstance(hooks, _CompositeAgentHooks):
            yield from hooks.hooks
        else:
            yield hooks

    def find_hook(self, hook_type: Type[_HookT]) -> Optional[_HookT]:
        """Return the first attached ``AgentHooks`` of ``hook_type``, or None.

        Works regardless of whether ``hooks`` is a single instance or a list,
        so downstream code stays a single line::

            alert = agent.find_hook(SensitiveAlertHook)
            if alert is not None:
                alert.set_request_context(...)
        """
        return next(
            (h for h in self.iter_hooks() if isinstance(h, hook_type)),
            None,
        )

    def update_model(self) -> None:
        if self.model is None:
            from agentica.model.defaults import create_default_model

            logger.debug("Model not set, resolving default model from configured provider credentials")
            self.model = create_default_model()
            self._wire_tools_to_self()
        model_cls = self.model.name or self.model.__class__.__name__
        logger.debug(
            f"Agent '{self.name}' using {model_cls}("
            f"id={self.model.id}, provider={self.model.provider}, "
            f"thinking={self.model.describe_thinking_mode()})"
        )

        # Clear previously registered tools/functions and metrics to prevent accumulation
        # across multiple run() calls on the same Agent instance.
        if self.model.functions:
            self.model.functions.clear()
        if self.model.tools:
            self.model.tools.clear()
        self.model.metrics.clear()
        # Reset run-local tool choice. Tool-call stack and failed-call counters
        # live in ModelRunState (ContextVar), not on the shared Model instance.
        self.model.set_tool_choice(None)

        # Set agent reference on model (legacy, for backward compatibility with
        # direct model.run_function_calls() calls in tests/examples).
        # In normal Runner-driven execution, run_tools=False and Runner owns
        # tool execution, so _agent_ref is not needed.
        self.model._agent_ref = weakref.ref(self)

        # Set response_format
        if self.response_model is not None and self.model.response_format is None:
            if self.use_structured_outputs and self.model.supports_structured_outputs:
                logger.debug("Setting Model.response_format to Agent.response_model")
                self.model.response_format = self.response_model
                self.model.use_structured_outputs = True
            else:
                self.model.response_format = {"type": "json_object"}

        # Add tools to the Model (with runtime filtering)
        agent_tools = self.get_tools()
        if agent_tools is not None and self.tool_config.support_tool_calls:
            for tool in agent_tools:
                if (
                    self.response_model is not None
                    and self.use_structured_outputs
                    and self.model.supports_structured_outputs
                ):
                    self.model.add_tool(tool=tool, strict=True, agent=self)
                else:
                    self.model.add_tool(tool=tool, agent=self)

            # Filter out disabled functions from model after add_tool
            self._filter_model_functions()
            # Preserve existing tool declaration positions and append additions at the tail.
            self._stabilize_model_tool_order()

        # Set tool_choice
        if self.model.get_tool_choice() is None and self.tool_config.tool_choice is not None:
            self.model.set_tool_choice(self.tool_config.tool_choice)

        # Set tool_call_limit
        if self.tool_config.tool_call_limit is not None:
            self.model.tool_call_limit = self.tool_config.tool_call_limit

        # Add trace identity to Models for Langfuse/OpenAI integration.
        for model in [self.model, *self.fallback_models]:
            model.user_id = self.user_id
            model.session_id = self.session_id
            model.agent_name = self.name

    def _file_tools(self) -> list:
        from agentica.tools.builtin.file_tool import BuiltinFileTool

        return [t for t in self.tools or [] if isinstance(t, BuiltinFileTool)]

    def take_external_file_change_note(self) -> Optional[str]:
        """Note naming files changed on disk since the model last saw them.

        Each change is reported once (see ``take_external_changes``). None
        when nothing changed or the agent has no file tool.
        """
        from agentica.tools.builtin.file_tool import format_external_change_note

        changed: List[str] = []
        for tool in self._file_tools():
            changed += tool.take_external_changes()
        return format_external_change_note(changed) if changed else None

    def _build_post_tool_hook(self):
        """Post-tool hook: external file-change note, then the todo reminder.

        Returns an async callable (messages, function_call_results) -> None, or
        None when the agent has neither a file tool nor an active todo reminder.
        Both notes are appended as ``_injected`` user messages right after the
        result batch, so Layer 1 still treats that round as live.
        """
        todo_hook = self._build_todo_reminder_hook()
        if todo_hook is None and not self._file_tools():
            return None

        async def _post_tool_hook(messages: list, function_call_results: list) -> None:
            note = self.take_external_file_change_note()
            if note:
                notice = Message(role="user", content=note)
                notice._injected = True
                notice._runtime_notice = True
                messages.append(notice)
                logger.debug("Injected external file-change note")
            if todo_hook is not None:
                await todo_hook(messages, function_call_results)

        return _post_tool_hook

    def _build_todo_reminder_hook(self):
        """Build the post-tool hook function for todo reminder injection.

        Returns an async callable (messages, function_call_results) -> None, or None
        if no todo tool is registered.

        Mirrors CC's getTodoReminderAttachments: after each tool batch, count how many
        assistant turns have passed since the last write_todos call. If the count exceeds
        todo_reminder_interval and there are active todos, inject a gentle user-role
        reminder message containing the current todo list state.

        This is ephemeral -- the reminder appears in the in-flight messages only and
        does not persist to memory, avoiding permanent context pollution.
        """
        from agentica.tools.builtin import BuiltinTodoTool

        # Check if agent has a BuiltinTodoTool registered
        has_todo_tool = False
        if self.tools:
            for tool in self.tools:
                if isinstance(tool, BuiltinTodoTool):
                    has_todo_tool = True
                    break

        if not has_todo_tool:
            return None

        reminder_interval = self.prompt_config.todo_reminder_interval
        if reminder_interval <= 0:
            return None

        agent_ref = self  # captured in closure

        async def _post_tool_hook(messages: list, function_call_results: list) -> None:
            # Count assistant turns since last write_todos call
            turns_since_write = 0
            turns_since_reminder = 0
            found_write = False
            found_reminder = False

            for m in reversed(messages):
                if m.role == "assistant":
                    if not found_write:
                        turns_since_write += 1
                    if not found_reminder:
                        turns_since_reminder += 1
                elif m.role == "tool" and m.tool_name == "write_todos" and not found_write:
                    found_write = True
                elif (
                    m.role == "user"
                    and isinstance(m.content, str)
                    and "[Todo Reminder]" in m.content
                    and not found_reminder
                ):
                    found_reminder = True

                if found_write and found_reminder:
                    break

            # Only inject if enough turns have passed since both last write and last reminder
            if turns_since_write < reminder_interval:
                return
            if turns_since_reminder < reminder_interval:
                return

            # Only inject if there are active (non-empty) todos
            todos = agent_ref.todos
            if not todos:
                return

            # Build reminder message (mirrors CC's todo_reminder attachment content)
            todo_items = "\n".join(
                f"  {i + 1}. [{t.get('status', 'pending')}] {t.get('content', '')}" for i, t in enumerate(todos)
            )
            reminder_content = (
                "[Todo Reminder] The write_todos tool hasn't been used recently. "
                "If you're working on tasks that would benefit from tracking progress, "
                "consider using the write_todos tool to update your progress. "
                "Also consider cleaning up the todo list if it has become stale. "
                "Only use it if relevant to the current work.\n\n"
                f"Current todo list:\n{todo_items}"
            )
            # Runs as a post-tool hook, so this lands right after a result batch
            # the model has not been called on yet. Marked so Layer 1 still
            # treats that round as live (``live_tool_round_start``); an
            # unmarked tail would move the cutoff above it and evict the
            # results of the tools that just ran.
            reminder = Message(role="user", content=reminder_content)
            reminder._injected = True
            reminder._runtime_notice = True
            messages.append(reminder)
            logger.debug(f"Injected todo reminder ({len(todos)} items, {turns_since_write} turns since write)")

        return _post_tool_hook

    def _filter_model_functions(self) -> None:
        """Filter disabled functions from the model.

        Removes functions that are disabled via agent-level config or query-level whitelist.
        This is called after update_model() adds all tools, so we filter at the function level.
        """
        if self.model is None or self.model.functions is None:
            return

        # If no filtering configured, skip
        if (
            self._enabled_tools is None
            and not self._tool_runtime_configs
            and self.tool_config.permission_mode == "allow-all"
        ):
            return

        disabled_funcs = []
        for func_name in list(self.model.functions.keys()):
            if not self._is_tool_enabled(func_name):
                disabled_funcs.append(func_name)

        if not disabled_funcs:
            return

        for func_name in disabled_funcs:
            del self.model.functions[func_name]

        # Rebuild model.tools list to match remaining functions
        if self.model.tools is not None:
            self.model.tools = [
                t
                for t in self.model.tools
                if not (
                    isinstance(t, dict)
                    and t.get("type") == "function"
                    and t.get("function", {}).get("name") in disabled_funcs
                )
            ]

        logger.debug(f"Filtered {len(disabled_funcs)} disabled tools: {disabled_funcs}")

    def _stabilize_model_tool_order(self) -> None:
        """Keep existing tool declarations in their established order; append additions last.

        Tool schemas sit at offset 0 of every provider's KV cache (ahead of ``system``).
        Inserting a mid-session tool ahead of an existing one invalidates the entire
        cached prefix. Only skipped when a per-query ``enabled_tools`` whitelist is set.
        """
        if self._enabled_tools is not None or self.model is None:
            return

        func_tools: Dict[str, Dict[str, Any]] = {}
        other_tools: List[Any] = []
        for entry in self.model.tools or []:
            if isinstance(entry, dict) and entry.get("type") == "function":
                fn = entry.get("function")
                name = fn.get("name") if isinstance(fn, dict) else None
                if isinstance(name, str) and name:
                    func_tools[name] = entry
                    continue
            other_tools.append(entry)

        current_names = list(func_tools.keys()) or list((self.model.functions or {}).keys())
        if not current_names:
            return

        if self._pinned_tool_order:
            pinned_set = set(self._pinned_tool_order)
            current_set = set(current_names)
            ordered_names = [n for n in self._pinned_tool_order if n in current_set]
            new_names = [n for n in current_names if n not in pinned_set]
            ordered_names.extend(new_names)
            self._pinned_tool_order.extend(new_names)
        else:
            ordered_names = current_names
            self._pinned_tool_order = list(current_names)

        if func_tools and self.model.tools is not None:
            self.model.tools = [func_tools[n] for n in ordered_names if n in func_tools] + other_tools

        if self.model.functions:
            reordered_funcs = {
                n: self.model.functions[n] for n in ordered_names if n in self.model.functions
            }
            for k, v in self.model.functions.items():
                if k not in reordered_funcs:
                    reordered_funcs[k] = v
            self.model.functions = reordered_funcs

    # =========================================================================
    # Run API — delegates to self._runner
    # =========================================================================

    async def run(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        options: Optional[RunOptions] = None,
        session: Optional["Session"] = None,
        deps: Optional[Any] = None,
        **kwargs: Any,
    ) -> RunResponse:
        """Run the Agent and return the final response (non-streaming).

        Args:
            timeout: Total wall-clock seconds for this run (maps to RunConfig.run_timeout).
                For fine-grained stream timeouts use RunConfig(first_token_timeout=..., idle_timeout=...).
            hooks: Per-run lifecycle hooks (maps to RunConfig.hooks).
            options: SDK v2 per-run overrides (mutually exclusive with ``config``).
            session: Explicit ``Session`` for loading/persisting conversation history
                without mutating this ``Agent`` instance's ``working_memory``.
            deps: Per-run dependency payload accessible via ``get_current_run_state().deps``.
        """
        return await self._runner.run(
            message=message,
            messages=messages,
            audio=audio,
            images=images,
            videos=videos,
            timeout=timeout,
            hooks=hooks,
            config=config,
            options=options,
            session=session,
            deps=deps,
            **kwargs,
        )

    async def stream(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        options: Optional[RunOptions] = None,
        session: Optional["Session"] = None,
        deps: Optional[Any] = None,
        **kwargs: Any,
    ) -> AsyncIterator["Event"]:
        """Run the Agent and yield a typed SDK v2 ``Event`` stream.

        Method-style counterpart of top-level ``agentica.stream(agent, ...)``.
        """
        async for event in streaming.stream(
            self,
            message=message,
            messages=messages,
            audio=audio,
            images=images,
            videos=videos,
            timeout=timeout,
            hooks=hooks,
            config=config,
            options=options,
            session=session,
            deps=deps,
            **kwargs,
        ):
            yield event

    async def run_stream(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        options: Optional[RunOptions] = None,
        session: Optional["Session"] = None,
        deps: Optional[Any] = None,
        **kwargs: Any,
    ) -> AsyncIterator[RunResponse]:
        """Run the Agent and stream incremental responses.

        When breaking out early, prefer ``async with contextlib.aclosing(agent.run_stream(...))``
        so the primary execution slot and underlying resources release immediately.
        """
        async for chunk in self._runner.run_stream(
            message=message,
            messages=messages,
            audio=audio,
            images=images,
            videos=videos,
            timeout=timeout,
            hooks=hooks,
            config=config,
            options=options,
            session=session,
            deps=deps,
            **kwargs,
        ):
            yield chunk

    # Standing goal loop moved to GoalMixin (agent/goal_mixin.py):
    # get_goal_manager / enable_goal_tool / run_goal / run_goal_step.

    def run_sync(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        options: Optional[RunOptions] = None,
        session: Optional["Session"] = None,
        deps: Optional[Any] = None,
        **kwargs: Any,
    ) -> RunResponse:
        """Synchronous wrapper for `run()` (non-streaming only)."""
        return self._runner.run_sync(
            message=message,
            messages=messages,
            audio=audio,
            images=images,
            videos=videos,
            timeout=timeout,
            hooks=hooks,
            config=config,
            options=options,
            session=session,
            deps=deps,
            **kwargs,
        )

    def stream_sync(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        options: Optional[RunOptions] = None,
        session: Optional["Session"] = None,
        deps: Optional[Any] = None,
        **kwargs: Any,
    ) -> Iterator["Event"]:
        """Synchronous wrapper for ``stream()`` yielding typed SDK v2 ``Event``s.

        Method-style counterpart of top-level ``agentica.stream_sync(agent, ...)``.
        """
        return streaming.stream_sync(
            self,
            message=message,
            messages=messages,
            audio=audio,
            images=images,
            videos=videos,
            timeout=timeout,
            hooks=hooks,
            config=config,
            options=options,
            session=session,
            deps=deps,
            **kwargs,
        )

    def run_stream_sync(
        self,
        message: Optional[Union[str, List, Dict, Message]] = None,
        *,
        messages: Optional[Sequence[Union[Dict, Message]]] = None,
        audio: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
        videos: Optional[Sequence[Any]] = None,
        timeout: Optional[float] = None,
        hooks: Optional[RunHooks] = None,
        config: Optional[RunConfig] = None,
        options: Optional[RunOptions] = None,
        session: Optional["Session"] = None,
        deps: Optional[Any] = None,
        **kwargs: Any,
    ) -> Iterator[RunResponse]:
        """Synchronous wrapper for `run_stream()`."""
        return self._runner.run_stream_sync(
            message=message,
            messages=messages,
            audio=audio,
            images=images,
            videos=videos,
            timeout=timeout,
            hooks=hooks,
            config=config,
            options=options,
            session=session,
            deps=deps,
            **kwargs,
        )

    # =========================================================================
    # Public Event Bus API (SDK v2 Phase 1A)
    # =========================================================================

    _VALID_EVENT_CHANNELS = ("main", "subagent", "all")

    def subscribe(
        self,
        handler: Callable[[Any], None],
        *,
        channel: str = "main",
    ) -> Callable[[], None]:
        """Subscribe ``handler`` to this agent's event bus.

        Args:
            handler: Callable invoked synchronously with each event payload.
                Exceptions raised by a handler are caught and logged so one
                faulty listener can never break other listeners or the run.
            channel: ``"main"`` for main-run events, ``"subagent"`` for
                background subagent events, or ``"all"`` for both.

        Returns:
            An idempotent zero-argument ``unsubscribe`` callable.
        """
        if channel not in self._VALID_EVENT_CHANNELS:
            raise ValueError(
                f"Invalid event channel {channel!r}; expected one of {self._VALID_EVENT_CHANNELS}"
            )
        if not callable(handler):
            raise TypeError(f"Event handler must be callable, got {type(handler).__name__}")
        with self._event_lock:
            if channel in ("main", "all"):
                if handler not in self._event_subscribers_main:
                    self._event_subscribers_main.append(handler)
            if channel in ("subagent", "all"):
                if handler not in self._event_subscribers_subagent:
                    self._event_subscribers_subagent.append(handler)

        agent_ref = weakref.ref(self)

        def _unsubscribe() -> None:
            target = agent_ref()
            if target is not None:
                target.unsubscribe(handler, channel=channel)

        return _unsubscribe

    def unsubscribe(
        self,
        handler: Callable[[Any], None],
        *,
        channel: Optional[str] = None,
    ) -> None:
        """Remove ``handler`` from this agent's event bus (no-op if not present)."""
        if channel is not None and channel not in self._VALID_EVENT_CHANNELS:
            raise ValueError(
                f"Invalid event channel {channel!r}; expected one of {self._VALID_EVENT_CHANNELS} or None"
            )
        with self._event_lock:
            if channel in (None, "main", "all"):
                try:
                    self._event_subscribers_main.remove(handler)
                except ValueError:
                    pass
            if channel in (None, "subagent", "all"):
                try:
                    self._event_subscribers_subagent.remove(handler)
                except ValueError:
                    pass

    @property
    def _subagent_event_callback(self) -> Optional[Callable[[Dict[str, Any]], None]]:
        """Backward-compatible accessor for the subagent event channel.

        Returns an explicitly assigned legacy callback if set, otherwise a
        dispatcher into ``channel='subagent'`` subscribers when any exist.
        """
        if self._subagent_event_callback_legacy is not None:
            return self._subagent_event_callback_legacy
        with self._event_lock:
            has_subs = bool(self._event_subscribers_subagent)
        if has_subs:
            return self._emit_subagent_subscribers_only
        return None

    @_subagent_event_callback.setter
    def _subagent_event_callback(
        self,
        value: Optional[Callable[[Dict[str, Any]], None]],
    ) -> None:
        self._subagent_event_callback_legacy = value

    def _emit_subagent_subscribers_only(self, payload: Dict[str, Any]) -> None:
        with self._event_lock:
            handlers = list(self._event_subscribers_subagent)
        event_type = payload.get("type", "unknown") if isinstance(payload, dict) else getattr(payload, "type", "unknown")
        for handler in handlers:
            try:
                handler(payload)
            except Exception as exc:
                logger.warning(
                    f"event subscriber failed for {event_type}: {exc}",
                    exc_info=True,
                )

    def _has_bus_listeners(self, *, channel: str = "main") -> bool:
        """Return True if any subscriber or legacy callback is active on ``channel``."""
        with self._event_lock:
            if channel == "subagent":
                return bool(self._event_subscribers_subagent) or self._subagent_event_callback_legacy is not None
            if channel == "all":
                return (
                    bool(self._event_subscribers_main)
                    or bool(self._event_subscribers_subagent)
                    or self._event_callback is not None
                    or self._subagent_event_callback_legacy is not None
                )
            return bool(self._event_subscribers_main) or self._event_callback is not None

    def _emit_bus_event(
        self,
        payload: Dict[str, Any],
        *,
        channel: str = "main",
    ) -> None:
        """Emit an event payload to all subscribers and legacy callback on ``channel``.

        Thread-safe and exception-isolated: a failing subscriber is logged and
        never prevents subsequent subscribers or the agent run from continuing.
        """
        with self._event_lock:
            if channel == "subagent":
                handlers = list(self._event_subscribers_subagent)
                legacy = self._subagent_event_callback_legacy
            elif channel == "main":
                handlers = list(self._event_subscribers_main)
                legacy = self._event_callback
            elif channel == "all":
                handlers = list(self._event_subscribers_main)
                for h in self._event_subscribers_subagent:
                    if h not in handlers:
                        handlers.append(h)
                legacy = self._event_callback
            else:
                raise ValueError(
                    f"Invalid event channel {channel!r}; expected one of {self._VALID_EVENT_CHANNELS}"
                )

        event_type = payload.get("type", "unknown") if isinstance(payload, dict) else getattr(payload, "type", "unknown")
        for handler in handlers:
            try:
                handler(payload)
            except Exception as exc:
                logger.warning(
                    f"event subscriber failed for {event_type}: {exc}",
                    exc_info=True,
                )
        if legacy is not None:
            try:
                legacy(payload)
            except Exception as exc:
                logger.warning(
                    f"event callback failed for {event_type}: {exc}",
                    exc_info=True,
                )

    # =========================================================================
    # SDK shutdown helper — drain boundary-triggered work before process exit.
    # =========================================================================

    async def flush_pending(self) -> None:
        """Drain any in-memory work that hooks have buffered for later flushing.

        Memory extraction (``MemoryExtractHooks``) and the batched correction
        judge (``ExperienceCaptureHooks``) intentionally batch turns instead
        of calling the LLM every turn. They flush on natural boundaries
        (``every_n_turns``, ``on_pre_compact``). For SDK callers that own
        the process lifecycle — e.g. a CLI exiting after the last turn, a
        worker about to be recycled — anything still in the buffer is lost
        because the buffers are in-process by design (multi-tenant safety:
        no shared disk state, no cross-user collisions).

        ``flush_pending`` gives integrators an explicit hook to drain those
        buffers for THIS agent (this ``user_id`` + ``session_id``) before
        shutdown:

        .. code-block:: python

            try:
                response = await agent.run("…")
            finally:
                await agent.flush_pending()  # call from your shutdown hook

        - Force-flushes the buffers tied to this agent's ``(user_id,
          session_id)`` key, bypassing ``every_n_turns`` and the idle gate.
        - Safe to call even with no hooks attached (no-op).
        - Other tenants' buffers are untouched: this method scopes only
          to the agent it's called on.
        - Idempotent: a second call with nothing buffered is a no-op.
        """
        for hooks in (self._default_run_hooks, self._run_hooks):
            if hooks is None:
                continue
            try:
                await hooks.flush_pending(agent=self)
            except Exception as e:
                logger.warning(f"flush_pending failed for {type(hooks).__name__}: {e}")

    def flush_pending_sync(self) -> None:
        """Synchronous wrapper for :meth:`flush_pending`.

        Convenient for ``atexit``-style shutdown paths that aren't async.
        Runs the async drain in a private event loop, mirroring how
        :meth:`run_sync` wraps :meth:`run`.
        """
        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop.is_running():
            raise RuntimeError(
                "flush_pending_sync() cannot be called from a running event loop; "
                "use `await agent.flush_pending()` instead."
            )
        asyncio.run(self.flush_pending())

    async def close(self, *, include_browser: bool = True) -> None:
        """Close long-lived tools (MCP connections/subprocesses, BrowserTool) on this agent."""
        if self._subagent_registry is not None:
            await self._subagent_registry.close_owned(self)
        if not self.tools:
            return
        import asyncio
        import inspect
        import threading
        from agentica.tools.base import Tool
        from agentica.tools.browser_tool import BrowserTool

        targets = []
        for tool in self.tools:
            if not isinstance(tool, Tool):
                continue
            if not include_browser and isinstance(tool, BrowserTool):
                continue
            targets.append(tool)
        if not targets:
            return

        async def _run_sync_close(t: Tool) -> None:
            loop = asyncio.get_running_loop()
            fut = loop.create_future()

            def _worker() -> None:
                try:
                    t.close()
                except BaseException as exc:
                    if not loop.is_closed():
                        loop.call_soon_threadsafe(lambda e=exc: not fut.done() and fut.set_exception(e))
                    return
                if not loop.is_closed():
                    loop.call_soon_threadsafe(lambda: not fut.done() and fut.set_result(None))

            threading.Thread(target=_worker, name=f"close-{type(t).__name__}", daemon=True).start()
            await fut

        tasks = []
        task_tools = []
        for t in targets:
            if inspect.iscoroutinefunction(t.close):
                tasks.append(t.close())
            else:
                tasks.append(_run_sync_close(t))
            task_tools.append(t)
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for t, res in zip(task_tools, results, strict=True):
            if isinstance(res, BaseException):
                logger.warning(f"Tool cleanup failed for {type(t).__name__}: {res}")

    def close_sync(self, *, timeout: float = 3.0, include_browser: bool = True) -> None:
        """Synchronous wrapper for :meth:`close`, intended for CLI shutdown paths."""
        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop.is_running():
            raise RuntimeError("close_sync() cannot be called from a running event loop; use `await agent.close()`.")
        asyncio.run(asyncio.wait_for(self.close(include_browser=include_browser), timeout=timeout))
