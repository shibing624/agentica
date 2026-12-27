# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Session-scoped subagent execution and control

This module implements a subagent system that allows main agents to:
- Spawn isolated subagents for complex tasks
- Track subagent lifecycle and results
- Support file-defined agents with varying tool permissions and model tiers
- Enable parallel execution of multiple subagents

Based on the subagent design pattern from modern AI coding assistants.
"""
import asyncio
import copy
import functools
import inspect
import json
import re
import threading
import time
import uuid

import dataclasses
from dataclasses import dataclass
from concurrent.futures import Future
from collections import OrderedDict
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Optional,
    TYPE_CHECKING,
)
from datetime import datetime

from agentica.subagents.handoff import default_handoff_mapper
from agentica.subagents.session import (
    Execution, Owner, ParentQueue, SubagentSession, child_meta_index, owner_of, writer_lock,
)
from agentica.utils import background_loop
from agentica.run.config import RunConfig
from agentica.run.context import RunSource
from agentica.run.events import emit_agent_event, has_agent_event_listeners
from agentica.run.response import AgentCancelledError
from agentica.compression.tool_result_storage import (
    PREVIEW_CHARS,
    content_spill_id,
    get_tool_result_path,
    is_shrunk,
    maybe_persist_agent_result,
    safe_user_segment,
    spilled_full_copy,
)
from agentica.security.redact import redact_sensitive_text
from agentica.tools.base import Function, ModelTool, Tool
from agentica.tools.safety import is_read_only_command
from agentica.utils.log import logger

if TYPE_CHECKING:
    from agentica.agent import Agent
    from agentica.model.base import Model


# Before the hard timeout the child is told to stop and report. A subagent that
# keeps reading until ``wait_for`` cancels it hands back tool names and no
# findings: up to 30 minutes of work the parent cannot use.
_WRAP_UP_LEAD_SECONDS = 300
_WRAP_UP_LEAD_FRACTION = 0.2

# Statuses after which a run is over and its record only serves lookups.
_TERMINAL_STATUSES = frozenset({
    "completed", "error", "cancelled", "timeout", "max_turns", "tool_call_limit", "truncated", "interrupted",
})
_WRAP_UP_MESSAGE = (
    "[Time budget almost spent] This subagent run will be stopped soon. "
    "Do not call any more tools. Write your final answer now from the evidence "
    "you already have: findings with path:line, plus what you could not verify."
)


def wrap_up_delay(timeout: float) -> float:
    """Seconds after start at which the child is told to wrap up."""
    return timeout - min(_WRAP_UP_LEAD_SECONDS, timeout * _WRAP_UP_LEAD_FRACTION)


_PROFILE_MODELS: Dict[str, Optional["Model"]] = {}


def profile_model(profile: str) -> Optional["Model"]:
    """The model built from a ``config.yaml`` profile, cached per process."""
    if profile not in _PROFILE_MODELS:
        from agentica.model.defaults import create_profile_model_bundle

        bundle = create_profile_model_bundle(profile)
        _PROFILE_MODELS[profile] = bundle["model"] if bundle else None
    return _PROFILE_MODELS[profile]


@dataclass
class SubagentConfig:
    """Runtime configuration loaded from an agent definition."""

    # Stable string identifier, normally the definition file stem.
    type: str

    # Human-readable name
    name: str

    # Description of the subagent's capabilities
    description: str

    # System prompt for this subagent type
    system_prompt: str

    # Allowed tools (None means all tools from parent, empty list means no tools)
    allowed_tools: Optional[List[str]] = None

    # Denied tools (takes precedence over allowed_tools)
    denied_tools: Optional[List[str]] = None

    # Shell policy for the ``execute`` tool, mirroring Cursor's `readonly`
    # subagent semantics ("no file edits, no state-changing shell commands"):
    #   "inherit"   — ``execute`` runs unrestricted, like the parent agent.
    #   "read_only" — ``execute`` rejects commands that change state, so the
    #                 subagent can still run `git diff` or the test suite to
    #                 gather evidence without being able to commit or install.
    # Whether ``execute`` is exposed at all remains controlled by
    # ``allowed_tools`` / ``denied_tools``.
    # BEST-EFFORT: "read_only" allows test runners, which execute project code
    # and can therefore write files. See ``agentica.tools.safety``.
    execute_policy: Literal["inherit", "read_only"] = "inherit"

    # Optional total tool-call cap. None = unlimited; prefer max_turns alone.
    tool_call_limit: Optional[int] = None

    # Maximum LLM loop turns (primary safety net for runaway subagents)
    max_turns: int = 100

    # Whether this subagent can spawn its own subagents
    can_spawn_subagents: bool = False

    # Which model tier runs this subagent:
    #   "auxiliary" — the cheap/fast model (``Agent.resolve_auxiliary_model("task")``).
    #     Correct for retrieval work: locating code, collecting facts, summarizing.
    #   "main" — the parent agent's own model for definitions that explicitly
    #     require the primary model rather than the auxiliary model.
    model_tier: Literal["auxiliary", "main"] = "auxiliary"

    # Name of a ``config.yaml`` profile this definition is pinned to. When set,
    # the subagent always runs that profile's model, whatever the parent session
    # runs on and whatever ``model_tier`` says — for work that suits one specific
    # model regardless of the session (e.g. a reviewer best run on a given
    # model). An unknown profile is an error, never a silent fallback.
    profile: Optional[str] = None

    # --- Permission isolation ---
    # Whether the subagent inherits the parent agent's workspace memory
    inherit_workspace: bool = False
    # Whether the parent agent's current context summary is prepended to the task
    inherit_context: bool = False
    # Wall-clock timeout in seconds (0 = none). Callers may pass a larger
    # per-call timeout; a lower one is ignored by the task tool. Measured on
    # local logs, a successful run takes 203s median and 1000s at p90, while
    # the runs that hit the old 1800s wall were spending it all on model
    # requests over a 150K-250K context, not on tools: an hour bounds a lost
    # investigation without cutting a real one.
    timeout: int = 60 * 60

    # Definition provenance. Runtime registrations use ``runtime``.
    source: str = "runtime"
    path: Optional[str] = None


@dataclass
class SubagentRun:
    """Represents a single subagent execution."""

    # Unique run identifier
    run_id: str

    # Subagent type
    subagent_type: str

    # Parent agent_id (who spawned this subagent)
    parent_agent_id: str

    # Task label/description
    task_label: str

    # Full task description
    task_description: str
    
    # Timestamp when started
    started_at: datetime
    
    # Current status
    status: Literal[
        "pending", "queued", "running", "completed", "error", "cancelled", "stopping", "interrupted", "busy",
        "timeout", "max_turns", "tool_call_limit", "truncated",
    ] = "pending"
    
    # Timestamp when ended (if finished)
    ended_at: Optional[datetime] = None
    
    # Result from the subagent
    result: Optional[str] = None

    # Bounded display summaries and optional locators for full outputs.
    tool_calls_summary: Optional[List[Dict[str, Any]]] = None
    
    # Error message if failed
    error: Optional[str] = None
    
    # Token usage statistics
    token_usage: Optional[Dict[str, Any]] = None

    # Recoverable transcript locator for this child session.
    child_session_id: Optional[str] = None
    transcript_path: Optional[str] = None

    # Tenant that spawned this run. The registry lives in one process shared by
    # every gateway user, and run_id is model-visible: without this, a looked-up
    # run_id can disclose another user's task text, answer and file paths.
    owner_user_id: Optional[str] = None
    agent_id: str = ""
    parent_run_id: str = ""
    child_run_id: str = ""
    continued_from: str = ""
    continued_by_run_id: str = ""
    latest_report: str = ""
    parent_call_id: Optional[str] = None
    display_label: str = ""
    unavailable_tools: list[str] = dataclasses.field(default_factory=list)
    supervision_task_id: str = ""

    def finish_log(self, log) -> None:
        log.append_event(
            "subagent.end", agent_id=self.agent_id, run_id=self.run_id, child_run_id=self.child_run_id,
            status=self.status, ended_at=self.ended_at.isoformat(), result=self.result,
            error=self.error, tool_calls_summary=self.tool_calls_summary, token_usage=self.token_usage,
            latest_report=self.latest_report, unavailable_tools=self.unavailable_tools,
        )
        updates = {"last_finished_run_id": self.run_id}
        # Only this run's own flag: a successor may already have started in the
        # same child, and clearing its marker would hide live work.
        if log._read_meta(log.meta_path).get("inflight_run_id") == self.run_id:
            updates["inflight_run_id"] = ""
        log._write_meta(updates)


def _collect_child_usage(child: Any) -> tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Build an isolated CostTracker + serialisable usage dict from a finished subagent."""
    from agentica.agent.base import Agent
    from agentica.model.base import Model
    from agentica.model.cost import CostTracker
    from agentica.model.usage_summary import ProviderUsageSummary, subagent_usage_rows

    combined = CostTracker()
    child_model = child.model
    child_tracker = child_model._cost_tracker if isinstance(child_model, Model) else None
    if child_tracker is not None and child_tracker.turns > 0:
        combined.merge(child_tracker)
    if isinstance(child, Agent) and child.run_response is not None and child.run_response.subagent_cost_tracker is not None:
        combined.merge(child.run_response.subagent_cost_tracker)

    if combined.turns <= 0:
        return None, None
    summary = ProviderUsageSummary.from_cost_tracker(combined)
    model_rows = subagent_usage_rows(combined)
    return combined, {
        "model": model_rows[0]["model"] if model_rows else "",
        "api_calls": summary.api_calls,
        "input_tokens": summary.prompt_tokens,
        "fresh_input_tokens": summary.fresh_input_tokens,
        "cache_read_tokens": summary.cache_read_tokens,
        "cache_write_tokens": summary.cache_write_tokens,
        "output_tokens": summary.output_tokens,
        "cache_hit_percent": summary.cache_hit_percent,
        "cost_usd": round(summary.cost_usd, 6),
        "models": model_rows,
    }


class SubagentRegistry:
    """
    Registry for tracking and managing subagent runs.

    This is a singleton-like class that tracks all subagent executions
    across the application lifetime.
    """

    # Tools blocked for ALL subagent types (prevent recursion + privilege escalation).
    CONTROL_TOOLS = {"task", "send_input", "get_task_result", "stop_task"}
    BLOCKED_TOOLS = CONTROL_TOOLS | {"spawn_subagent", "save_memory", "forget_memory", "shell", "report_to_parent"}

    # Max subagent nesting depth (parent -> child -> grandchild = depth 2)
    MAX_DEPTH = 2

    MAX_QUEUED = 32
    _lock = threading.RLock()
    _next_cleanup = 0.0
    
    _instance: Optional["SubagentRegistry"] = None
    
    def __new__(cls) -> "SubagentRegistry":
        """Ensure only one instance exists."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._runs: Dict[str, SubagentRun] = {}
                cls._instance._sessions: Dict[str, SubagentSession] = {}
                cls._instance._queues: Dict[Owner, ParentQueue] = {}
            return cls._instance
    
    def register(self, run: SubagentRun) -> None:
        """Register a new subagent run. Auto-cleans old completed runs when exceeding threshold."""
        with self._lock:
            # Keep the 24h lookup window, including runs without a transcript.
            # Don't rescan the entire registry for each arrival in a burst.
            if len(self._runs) >= 100 and time.monotonic() >= self._next_cleanup:
                self.cleanup_completed(self.ARTIFACT_RETENTION_SECONDS)
                self._next_cleanup = time.monotonic() + 300
            self._runs[run.run_id] = run

    def get(self, run_id: str) -> Optional[SubagentRun]:
        """Get a subagent run by ID (internal / SDK use, no tenant check)."""
        return self._runs.get(run_id)

    def get_for_owner(self, run_id: str, user_id: Optional[str]) -> Optional[SubagentRun]:
        """Tenant-scoped SDK lookup. Model controls require the full owner."""
        run = self._runs.get(run_id)
        if run is None:
            return None
        if safe_user_segment(run.owner_user_id) != safe_user_segment(user_id):
            return None
        return run

    def get_for_parent(self, parent_agent_id: str) -> List[SubagentRun]:
        """Get all subagent runs spawned by a parent agent."""
        return [
            run for run in self._runs.copy().values()
            if run.parent_agent_id == parent_agent_id
        ]

    def get_active(self) -> List[SubagentRun]:
        """Get all currently running subagents."""
        return [
            run for run in self._runs.copy().values()
            if run.status not in _TERMINAL_STATUSES
        ]
    
    def update_status(
        self,
        run_id: str,
        status: Literal[
            "running", "completed", "error", "cancelled",
            "timeout", "max_turns", "tool_call_limit", "truncated",
        ],
        result: Optional[str] = None,
        error: Optional[str] = None,
        token_usage: Optional[Dict[str, Any]] = None,
        tool_calls_summary: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Update the status of a subagent run."""
        run = self._runs.get(run_id)
        if run is None:
            logger.warning(f"Cannot update status: subagent run {run_id} not found")
            return
        
        run.status = status
        if status in _TERMINAL_STATUSES:
            run.ended_at = datetime.now()
        if result is not None:
            run.result = result
        if tool_calls_summary is not None:
            run.tool_calls_summary = tool_calls_summary
        if error is not None:
            run.error = error
        if token_usage is not None:
            run.token_usage = token_usage
    
    ARTIFACT_RETENTION_SECONDS = 24 * 3600

    def cleanup_completed(self, max_age_seconds: int = 3600) -> int:
        """Evict idle cache entries only. Transcripts belong to the parent session."""
        with self._lock:
            now = datetime.now()
            expired = [
                key for key, run in self._runs.items()
                if run.ended_at and (now - run.ended_at).total_seconds() > max_age_seconds
            ]
            for key in expired:
                run = self._runs.pop(key)
                session = self._sessions.get(run.agent_id)
                if session and session.active is None and session.latest_run_id == key:
                    del self._sessions[run.agent_id]
            return len(expired)

    @staticmethod
    def _child_session_id(parent_session_id: Optional[str], agent_id: str) -> str:
        # The parent session id is client-controlled on the gateway and becomes
        # both a filename and a directory name. Keep it to one safe segment so
        # a value like ``../../evil`` cannot escape the project directory.
        prefix = re.sub(r"[^A-Za-z0-9._-]", "_", parent_session_id or "subagent")
        prefix = prefix.strip("._") or "subagent"
        if len(prefix) > 80:
            prefix = prefix[:80]
        return f"{prefix}.subagent.{agent_id}"

    @staticmethod
    def _write_child_tool_output(
        *,
        run_id: str,
        child_session_id: str,
        tool_call_id: Optional[str],
        tool_name: str,
        content: str,
        cwd: Optional[str],
        user_id: Optional[str],
    ) -> str:
        """Persist one child tool output for later recovery.

        Returns the path, or ``""`` when the copy could not be written. This is
        best-effort evidence: a full disk, a permission error or an over-long
        filename must not turn an otherwise successful subagent run into an
        error (the previous version let the exception escape ``run_stream``).
        """
        # The child model may already have shrunk this result. A complete spill
        # is reused as-is instead of persisting a preview of a preview; a
        # truncation or an INCOMPLETE copy has no reliable full text, so the
        # parent gets no locator (the summary keeps the short info line).
        if is_shrunk(content):
            full = spilled_full_copy(content)
            return full if full and Path(full).is_file() else ""
        file_id = f"{run_id}-{tool_call_id or tool_name}"
        try:
            path = Path(get_tool_result_path(file_id, cwd=cwd, session_id=child_session_id, user_id=user_id))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(redact_sensitive_text(content) or "", encoding="utf-8")
            return str(path)
        except (OSError, ValueError, TypeError) as e:
            logger.warning(f"Could not persist subagent tool output ({tool_name}): {e}")
            return ""

    # ================================================================
    # Execution methods (spawn isolated subagents and run to completion)
    # ================================================================

    @staticmethod
    def _build_inherited_context(parent_agent: "Agent") -> str:
        """Build a concise context summary from the parent agent."""
        parts: List[str] = []

        working_memory = parent_agent.working_memory
        if working_memory is not None and working_memory.summary is not None:
            summary_text = working_memory.summary.summary
            if isinstance(summary_text, str) and summary_text.strip():
                parts.append(summary_text.strip())

        if not parts:
            run_response = parent_agent.run_response
            if run_response is not None and isinstance(run_response.content, str) and run_response.content.strip():
                parts.append(run_response.content.strip())

        if not parts:
            parent_context = parent_agent.context
            if isinstance(parent_context, str) and parent_context.strip():
                parts.append(parent_context.strip())
            elif isinstance(parent_context, dict) and parent_context:
                # ``Agent._resolve_context`` allows context values to be
                # callables or arbitrary resolved objects (datetime, etc.),
                # so naive ``json.dumps`` would crash on the inheritance
                # path. ``default=str`` keeps a best-effort string snapshot.
                try:
                    serialized = json.dumps(
                        parent_context,
                        ensure_ascii=False,
                        sort_keys=True,
                        default=str,
                    )
                except TypeError:
                    serialized = repr(parent_context)
                parts.append(serialized)

        return "\n\n".join(parts)

    @staticmethod
    def _tool_names(tool: Any) -> List[str]:
        """Extract callable function names represented by a parent tool entry."""
        if isinstance(tool, Function):
            return [tool.name]
        if isinstance(tool, Tool):
            return list(tool.functions.keys())
        if isinstance(tool, ModelTool):
            if tool.type == "function" and isinstance(tool.function, dict):
                function_name = tool.function.get("name")
                if isinstance(function_name, str) and function_name:
                    return [function_name]
            return []
        if callable(tool):
            return [tool.__name__]
        return []

    @staticmethod
    def _read_only_execute(function: Function) -> Function:
        """Return a copy of ``execute`` that refuses state-changing commands.

        The parent's ``Function`` object is left untouched — it is shared with
        the parent agent, so the guard goes on a ``model_copy``.
        """
        original = function.entrypoint
        if original is None:
            return function

        @functools.wraps(original)
        async def guarded(*args, **kwargs):
            command = kwargs.get("command") or (args[0] if args else "")
            allowed, reason = is_read_only_command(command)
            if not allowed:
                logger.info(f"Subagent read-only shell refused: {command[:100]}")
                return (
                    f"Refused: this subagent runs read-only and {reason}. "
                    "Only commands that inspect state are permitted (git diff/log/"
                    "show/status/blame, test runners, linters). Report what you "
                    "found and let the caller run anything that changes state."
                )
            result = original(*args, **kwargs)
            if inspect.isawaitable(result):
                return await result
            return result

        guarded_function = function.model_copy()
        guarded_function.entrypoint = guarded
        guarded_function.is_read_only = True
        guarded_function.is_destructive = False
        guarded_function.description = (
            "Runs a READ-ONLY shell command. Writes, installs, git "
            "commit/push/checkout, and file redirection are refused. "
            "Pipelines that only inspect state are allowed: rg, grep, "
            "find, cat, head, git diff/log/show/status, tests and linters.\n\n"
            f"{function.description or ''}"
        )
        return guarded_function

    def _apply_execute_policy(self, function: Function, config: SubagentConfig) -> Function:
        """Wrap ``execute`` / user CLI tools when the subagent's policy restricts it to reads."""
        if config.execute_policy != "read_only":
            return function
        if function.name == "execute":
            return self._read_only_execute(function)
        try:
            from agentica.tools.cli_tool import cli_tool_base_command

            base = cli_tool_base_command(function.name)
        except Exception:
            base = None
        if base:
            return self._read_only_cli_tool(function, base)
        return function

    @staticmethod
    def _read_only_cli_tool(function: Function, base_command: str) -> Function:
        """Refuse state-changing arguments for a CLI tool under a read-only subagent."""
        original = function.entrypoint
        if original is None:
            return function

        @functools.wraps(original)
        async def guarded(*args, **kwargs):
            raw = kwargs.get("args") or (args[0] if args else "")
            command = f"{base_command} {raw}".strip() if raw else base_command
            allowed, reason = is_read_only_command(command)
            if not allowed:
                logger.info(f"Subagent read-only CLI refused: {command[:100]}")
                return (
                    f"Refused: this subagent runs read-only and {reason}. "
                    "Only commands that inspect state are permitted. Report what you "
                    "found and let the caller run anything that changes state."
                )
            result = original(*args, **kwargs)
            if inspect.isawaitable(result):
                return await result
            return result

        guarded_function = function.model_copy()
        guarded_function.entrypoint = guarded
        guarded_function.is_read_only = True
        guarded_function.is_destructive = False
        guarded_function.description = (
            "Runs a READ-ONLY CLI command. Writes and state-changing subcommands are refused.\n\n"
            f"{function.description or ''}"
        )
        return guarded_function

    @staticmethod
    def _background_tool(tool):
        """Return an isolated copy safe for the background subagent loop, or None."""
        if not isinstance(tool, Tool):
            return None
        isolated = tool.clone_for_background()
        return None if isolated is tool else isolated

    def _select_child_tools(self, parent_tools: List[Any], config: SubagentConfig, *, background=False,
                            parent: Optional["Agent"] = None, unavailable: list[str] | None = None) -> List[Any]:
        """Filter parent tools according to subagent policy.

        Keeps explicit contracts readable:
        - Parent agent is expected to be a real Agent
        - Tool list may still contain mixed tool representations, so normalize
          names in one helper instead of scattering dynamic lookups.
        """
        child_tools: List[Any] = []
        available_names: set[str] = set()
        # General workers can write. Even foreground siblings must not share
        # mutable tools, detached command registries or interactive callbacks.
        isolated = background or (config.source == "package" and config.type == "worker")
        blocked_tools = self.BLOCKED_TOOLS
        if config.can_spawn_subagents:
            blocked_tools = blocked_tools - self.CONTROL_TOOLS

        for tool in parent_tools:
            candidate_names = self._tool_names(tool)
            available_names.update(candidate_names)
            allowed_names = [
                name
                for name in candidate_names
                if name not in blocked_tools
                and (parent is None or parent._is_tool_enabled(name))
                and (config.allowed_tools is None or name in config.allowed_tools)
                and (config.denied_tools is None or name not in config.denied_tools)
                and (not isinstance(tool, Tool) or tool.functions[name].is_available())
                and (not isinstance(tool, Function) or tool.is_available())
            ]

            if not allowed_names:
                continue
            if isolated:
                tool = self._background_tool(tool)
                if tool is None:
                    if config.allowed_tools is not None:
                        raise ValueError(f"Cannot use {allowed_names} on the background loop; use background=False.")
                    if unavailable is not None:
                        unavailable.extend(allowed_names)
                    logger.warning(
                        f"Skipping tool(s) {allowed_names} on subagent {config.type!r}: "
                        "not safe for background execution or isolated delegation."
                    )
                    continue

            if isinstance(tool, Tool):
                # Critical isolation step:
                # ``tool.functions[name].entrypoint`` may be a bound method on
                # the parent's tool instance (e.g. ``parent_todo_tool.write_todos``).
                # Reusing those Function objects on a freshly-constructed Tool
                # would still mutate the parent agent's state.
                #
                # ``tool.clone()`` is the canonical way to obtain an instance
                # whose ``Function.entrypoint`` callables are rebound to the
                # cloned tool. For stateless tools that return ``self``, we
                # copy the Tool wrapper so filtering does not alter the
                # parent's ``functions`` dict.
                cloned = tool if isolated else tool.clone()
                if not isolated and cloned is tool:
                    cloned = Tool(name=tool.name, description=tool.description)
                    cloned.functions = OrderedDict(tool.functions)
                cloned.functions = OrderedDict(
                    (name, self._apply_execute_policy(cloned.functions[name], config))
                    for name in allowed_names
                    if name in cloned.functions
                )
                if cloned.functions:
                    child_tools.append(cloned)
                continue

            if isinstance(tool, Function):
                child_tools.append(self._apply_execute_policy(tool, config))
                continue

            child_tools.append(tool)

        if config.allowed_tools is not None:
            missing = [
                name
                for name in config.allowed_tools
                if name not in available_names and name not in blocked_tools
            ]
            if missing:
                if unavailable is not None:
                    unavailable.extend(missing)
                logger.warning(
                    f"Subagent {config.type!r} configured allowed_tools {missing} not present in parent tools."
                )

        return child_tools

    @staticmethod
    def _clone_parent_model(source_model: "Model") -> "Model":
        """Shallow-clone a parent Model so the subagent owns isolated runtime state.

        Resets runtime fields (tools/functions/tool_choice/metrics/usage) and
        clears any HTTP client references — the parent's client belongs to the
        parent's event loop and would race with concurrent subagents.

        ``Model`` is a ``@dataclass`` (not Pydantic) so ``copy.copy`` is the
        canonical clone. ``model_copy`` exists only on Pydantic ``BaseModel``
        subclasses; we still try it first because some user-supplied model
        wrappers may be Pydantic-based.
        """
        from agentica.model.usage import Usage

        if hasattr(source_model, "model_copy"):
            cloned = source_model.model_copy()
        else:
            cloned = copy.copy(source_model)
        cloned.tools = None
        cloned.functions = None
        cloned.function_call_stack = None
        cloned.tool_choice = None
        cloned.metrics = {}
        cloned.usage = Usage()
        # A shallow copy carries the parent's tracker reference; a `main`-tier
        # subagent clones the parent's own model, so leaving it attached lets
        # child calls report into the parent's context watermark and cost.
        cloned._cost_tracker = None
        for attr in ("client", "http_client", "async_client"):
            if hasattr(cloned, attr):
                setattr(cloned, attr, None)
        return cloned

    @staticmethod
    async def _wrap_up_after(child: "Agent", delay: float) -> None:
        """Steer the child into its final answer once ``delay`` seconds pass.

        Steering is drained before the child's next inference, so a child in
        the middle of a tool call finishes it first and then reads this.
        """
        await asyncio.sleep(delay)
        if child.steer(_WRAP_UP_MESSAGE, automated=True, source="wrap_up"):
            logger.info("Subagent %s: wrap-up requested after %ss", child.name, round(delay))

    async def _run_child_streaming(
        self,
        parent_agent: "Agent",
        child: "Agent",
        task: str,
        run_id: Optional[str] = None,
        child_session_id: str = "subagent",
        output_sink: Optional[Dict[str, Any]] = None,
        tool_call_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Drive the subagent through ``run_stream`` and bubble events to parent CLI.

        Always streams (zero-cost when no ``_event_callback`` is wired) so
        ``BuiltinTaskTool`` and any external caller share the same execution
        loop. ``run_id`` is propagated into every emitted event so the CLI can
        correlate concurrent subagents (e.g. for ``[1] [2]`` batch prefixes).

        If ``output_sink`` is provided, ``content`` and ``tool_calls_summary``
        are mirrored to it live on every chunk. This lets ``spawn()`` recover
        partial output when the coroutine is cancelled by ``asyncio.wait_for``
        (timeout) or by the user (Ctrl+C). Without this, all work done before
        the interrupt is silently discarded.

        Returns ``{content, tool_calls_summary}``.
        """
        from agentica.tools.builtin_task_tool import BuiltinTaskTool

        run = self._runs[run_id]
        session = self._sessions[run.agent_id]
        execution = session.active
        cb = self._events(execution)
        unsub_child = None
        if cb is not None:
            subscribe = getattr(child, "subscribe", None)
            if callable(subscribe):
                unsub_child = subscribe(cb, channel="main")
            else:
                child._event_callback = cb
            cb({
                "type": "subagent.start",
                "run_id": run_id,
                "agent_name": child.name,
                "task": run.task_description,
                **session.run_metadata(run),
                "tool_call_limit": tool_call_limit,
                "model_id": child.model.id,
            })

        # ``chunk.tools`` mirrors ``agent.run_response.tools`` — the cumulative
        # list of every tool call in the run so far. Iterating it on each chunk
        # without dedupe re-emits events for every previously-seen tool, which
        # both spams the parent CLI and inflates ``tool_count``. Track which
        # tool_call_ids we have already announced to keep events one-per-call.
        seen_started: set = set()
        seen_completed: set = set()
        tool_calls_log: List[Dict[str, Any]] = []
        log_index_by_id: Dict[str, int] = {}
        final_content = ""

        def _mirror_to_sink() -> None:
            """Copy current progress into the caller-provided sink so partial
            output survives cancellation / timeout."""
            if output_sink is None:
                return
            output_sink["content"] = final_content
            output_sink["tool_calls_summary"] = [
                {
                    k: v
                    for k, v in {
                        "name": tc["name"],
                        "info": tc.get("info", ""),
                        "output_path": tc.get("output_path"),
                    }.items()
                    if v
                }
                for tc in tool_calls_log
            ]

        _mirror_to_sink()

        # Direct SDK spawns have no parent turn from which the Runner can infer the source.
        # Agent.__init__ clones tools again. Custom clone() implementations may
        # re-register functions the parent deliberately omitted.
        enabled = [name for tool in execution.tools for name in self._tool_names(tool)]
        if execution.background:
            enabled.append("report_to_parent")
        config = RunConfig(source=RunSource.subagent, stream_intermediate_steps=True, automated_input=True,
                           enabled_tools=enabled, enabled_skills=execution.enabled_skills)
        try:
            async for chunk in child.run_stream(task, config=config):
                if chunk is None:
                    continue
                if chunk.event in ("ToolCallStarted", "ToolCallCompleted") and chunk.tools:
                    for tool_info in chunk.tools:
                        tool_name = tool_info.get("tool_name") or tool_info.get("name", "")
                        if not tool_name:
                            continue
                        call_id = tool_info.get("tool_call_id") or tool_info.get("id")
                        tool_args = tool_info.get("tool_args") or tool_info.get("arguments", {})
                        content = tool_info.get("content")
                        brief = BuiltinTaskTool._format_tool_brief(tool_name, tool_args, content)[:300]
                        if chunk.event == "ToolCallStarted":
                            if call_id and call_id in seen_started:
                                continue
                            if call_id:
                                seen_started.add(call_id)
                                log_index_by_id[call_id] = len(tool_calls_log)
                            tool_calls_log.append({
                                "name": tool_name,
                                "info": brief,
                            })
                            execution.progress["current_tool"] = f"{tool_name}: {brief[:160]}"
                            _mirror_to_sink()
                            if cb is not None:
                                cb({
                                    "type": "subagent.tool_started",
                                    "tool_call_id": call_id,
                                    "run_id": run_id,
                                    "agent_name": child.name,
                                    "tool_name": tool_name,
                                    "info": brief,
                                    "args": tool_args if isinstance(tool_args, dict) else {},
                                })
                        else:  # ToolCallCompleted
                            # Ignore entries that have not actually completed in
                            # this chunk (no content / metrics yet).
                            if content is None and not (tool_info.get("metrics") or {}).get("time"):
                                continue
                            if call_id and call_id in seen_completed:
                                continue
                            if call_id:
                                seen_completed.add(call_id)
                                execution.progress["completed"] = len(seen_completed)
                                execution.progress["current_tool"] = ""
                                idx = log_index_by_id.get(call_id)
                                if idx is not None:
                                    tool_calls_log[idx]["info"] = brief
                                    if isinstance(content, str) and content:
                                        output_path = self._write_child_tool_output(
                                            run_id=run_id or "subagent",
                                            child_session_id=child_session_id,
                                            tool_call_id=call_id,
                                            tool_name=tool_name,
                                            content=content,
                                            cwd=child.work_dir,
                                            user_id=child.user_id,
                                        )
                                        if output_path:
                                            tool_calls_log[idx]["output_path"] = output_path
                                    _mirror_to_sink()
                            if cb is not None:
                                elapsed_t = (tool_info.get("metrics") or {}).get("time")
                                cb({
                                    "type": "subagent.tool_completed",
                                    "tool_call_id": call_id,
                                    "run_id": run_id,
                                    "agent_name": child.name,
                                    "tool_name": tool_name,
                                    "info": brief,
                                    "elapsed": elapsed_t,
                                    "is_error": tool_info.get("tool_call_error", False),
                                })
                if chunk.event == "RunResponse" and chunk.content:
                    final_content += str(chunk.content)
                    _mirror_to_sink()
        finally:
            if unsub_child is not None:
                unsub_child()

        return {
            "content": final_content,
            "tool_calls_summary": [
                {
                    k: v
                    for k, v in {
                        "name": tc["name"],
                        "info": tc.get("info", ""),
                        "output_path": tc.get("output_path"),
                    }.items()
                    if v
                }
                for tc in tool_calls_log
            ],
        }

    async def spawn(
        self,
        parent_agent: "Agent",
        task: str,
        agent_type: str = "explore",
        context: str = "",
        depth: int = 1,
        model_override: Optional["Model"] = None,
        auxiliary_model_override: Optional["Model"] = None,
        timeout_override: Optional[int] = None,
        max_turns_override: Optional[int] = None,
        background: bool = False,
        model_tier_override: Optional[Literal["auxiliary", "main"]] = None,
        parent_call_id: Optional[str] = None,
        label: str = "",
    ) -> Dict[str, Any]:
        """Start a new session, awaiting its first execution unless backgrounded."""
        raw_parent_context = parent_agent.context
        parent_context: Dict[str, Any] = (
            raw_parent_context if isinstance(raw_parent_context, dict) else {}
        )
        inherited_depth = int(parent_context.get("_subagent_depth", 0)) + 1
        depth = max(depth, inherited_depth)

        if depth > self.MAX_DEPTH:
            return {
                "status": "error",
                "error": f"Max subagent depth exceeded ({self.MAX_DEPTH})",
                "agent_type": str(agent_type),
                "content": "",
            }

        if depth > 1 and not bool(parent_context.get("_can_spawn_subagents", True)):
            return {
                "status": "error",
                "error": "Nested subagent spawning is not allowed for this subagent type.",
                "agent_type": str(agent_type),
                "content": "",
            }

        config = get_subagent_config(agent_type)
        if config is None:
            return {
                "status": "error",
                "error": f"Unknown subagent type: {agent_type}",
                "agent_type": str(agent_type),
                "content": "",
            }

        # Apply per-call overrides so the parent Agent's ReAct loop can retry
        # a failed / truncated task with a larger budget without registering a
        # whole new subagent type. The type's system prompt is not overridable:
        # it is the same bytes for every call of that type, which is what lets
        # the provider's prefix cache serve repeated delegations.
        if any(v is not None for v in (timeout_override, max_turns_override, model_tier_override)):
            tier_val: Literal["auxiliary", "main"] = (
                model_tier_override
                if model_tier_override in ("auxiliary", "main")
                else config.model_tier
            )
            config = dataclasses.replace(
                config,
                timeout=timeout_override if timeout_override is not None else config.timeout,
                max_turns=(
                    max_turns_override if max_turns_override is not None
                    else config.max_turns
                ),
                # A pinned profile is the definition's own choice of model, so a
                # per-call tier hint does not apply to it.
                model_tier=tier_val if not config.profile else config.model_tier,
            )

        # Model tier is part of the definition; an explicit override still wins.
        if model_override is not None:
            source_model = model_override
        elif config.profile:
            source_model = profile_model(config.profile)
            if source_model is None:
                return {
                    "status": "error",
                    "error": (
                        f"Subagent {config.type!r} pins profile {config.profile!r}, "
                        "which is not a usable profile in config.yaml"
                    ),
                    "agent_type": config.type,
                    "content": "",
                }
        elif config.model_tier == "main":
            source_model = parent_agent.model
        else:
            source_model = auxiliary_model_override or parent_agent.resolve_auxiliary_model("task")
        if source_model is None:
            return {
                "status": "error",
                "error": "No model available for subagent. Configure a model on the parent agent.",
                "agent_type": config.type,
                "content": "",
            }

        handoff_ctx = default_handoff_mapper(
            parent_agent=parent_agent,
            task=task,
            extra_context=context or None,
        )
        if not config.inherit_context:
            handoff_ctx.parent_instructions = None
            handoff_ctx.parent_workspace_summary = None
            handoff_ctx.parent_history_excerpt = None
        prompt = handoff_ctx.render() if config.inherit_context or context else task
        owner = owner_of(parent_agent)
        agent_id = self._new_id("sa_", self._sessions)
        child_id = self._child_session_id(parent_agent.session_id, agent_id)
        path = Path(owner.base) / "subagents" / f"{child_id}.jsonl" if owner.base else None
        # CLI and Gateway pass the configured auxiliary model as a tier hint.
        # It can be resolved again after restart, unlike an SDK-only override.
        override = model_override
        if source_model is auxiliary_model_override and source_model is not parent_agent.resolve_auxiliary_model("task"):
            override = source_model
        session = SubagentSession(
            agent_id, owner, config.type, source_model.id, config.profile, config.model_tier,
            config.timeout, config.max_turns, child_id, str(path) if path else "",
            model_override=self._clone_parent_model(override) if override else None,
            requires_override=override is not None,
        )
        return await self._start(session, parent_agent, config, source_model, depth, task, background,
                                 prompt=prompt, parent_call_id=parent_call_id, label=label)

    @staticmethod
    def _new_id(prefix, existing):
        while True:
            key = prefix + uuid.uuid4().hex[:16]
            if key not in existing:
                return key

    def _lookup(self, parent, agent_id):
        if not re.fullmatch(r"sa_[0-9a-f]{16}", agent_id):
            return None
        owner = owner_of(parent)
        with self._lock:
            session = self._sessions.get(agent_id)
            if session and not self._reachable_from(session.owner, owner):
                return None
            if session and (session.active or not owner.base):
                return session
            prior_id = session.latest_run_id if session else None
        if not owner.base:
            return None
        child_id = self._child_session_id(owner.parent, agent_id)
        path = Path(owner.base) / "subagents" / f"{child_id}.jsonl"
        loaded = SubagentSession.load(owner, agent_id, path)
        if not loaded:
            loaded = self._load_descendant(owner, agent_id)
        if not loaded:
            return None
        with self._lock:
            current = self._sessions.get(agent_id)
            if current:
                if not self._reachable_from(current.owner, owner):
                    return None
                if not current.active and current.latest_run_id == prior_id:
                    current.latest_run_id = loaded.latest_run_id
                return current
            self._sessions[agent_id] = loaded
            return loaded

    @staticmethod
    def _reachable_from(session_owner: Owner, owner: Owner) -> bool:
        if session_owner.user != owner.user or session_owner.project != owner.project:
            return False
        if session_owner == owner:
            return True
        if not owner.base or not session_owner.base:
            return False
        root = (Path(owner.base) / "subagents").resolve()
        base = Path(session_owner.base).resolve()
        return base == root or root in base.parents

    def _load_descendant(self, owner: Owner, agent_id: str) -> Optional[SubagentSession]:
        """Find a nested child whose transcript lives under a descendant subagents/ dir."""
        return self._walk_descendant(Path(owner.base) / "subagents", owner.parent, owner, agent_id)

    def _walk_descendant(
        self, sub_dir: Path, parent_session_id: str, owner: Owner, agent_id: str,
    ) -> Optional[SubagentSession]:
        if not sub_dir.is_dir():
            return None
        identity = Owner(owner.user, owner.project, parent_session_id, str(sub_dir.resolve()))
        index = child_meta_index(sub_dir)
        for meta_path in index.get(parent_session_id, ()):
            stem = meta_path.name[:-len(".meta.json")]
            if ".subagent." not in stem:
                continue
            aid = stem.rsplit(".subagent.", 1)[1]
            if not re.fullmatch(r"sa_[0-9a-f]{16}", aid):
                continue
            child = SubagentSession.load(identity, aid, meta_path.with_name(f"{stem}.jsonl"))
            if child is None:
                continue
            if aid == agent_id:
                return child
            nested = self._walk_descendant(
                Path(child.transcript_path).parent / "subagents",
                child.child_session_id,
                owner,
                agent_id,
            )
            if nested is not None:
                return nested
        return None

    def _host_agent_for(self, session: SubagentSession, caller):
        """Agent that owns ``session``: the caller, or the parent subagent."""
        if ".subagent." not in session.owner.parent:
            return caller
        parent_session = self._lookup(caller, session.owner.parent.rsplit(".subagent.", 1)[1])
        if parent_session is None:
            return None
        active = parent_session.active
        if active is not None and active.child is not None and owner_of(active.child) == session.owner:
            return active.child
        host = self._host_agent_for(parent_session, caller)
        if host is None:
            return None
        return self._materialize_idle_child(parent_session, host)

    def _materialize_idle_child(self, session: SubagentSession, parent):
        """Rebuild an idle child Agent so a nested grandchild can resume against it."""
        config = get_subagent_config(session.subagent_type)
        if not config or config.profile != session.profile:
            return None
        config = dataclasses.replace(
            config, model_tier=session.model_tier, max_turns=session.max_turns, timeout=session.timeout,
        )
        if session.requires_override:
            model = session.model_override
        elif config.profile:
            model = profile_model(config.profile)
        elif config.model_tier == "main":
            model = parent.model
        else:
            model = parent.resolve_auxiliary_model("task")
        if not model or model.id != session.model_id:
            return None
        context = parent.context if isinstance(parent.context, dict) else {}
        depth = int(context.get("_subagent_depth", 0)) + 1
        try:
            tools = self._select_child_tools(
                parent.tools or [], config, background=True, parent=parent, unavailable=[],
            )
        except ValueError:
            return None
        run = SubagentRun(
            session.latest_run_id or self._new_id("r_", self._runs),
            config.type, parent.agent_id, "", "", datetime.now(),
            status="completed", agent_id=session.agent_id,
            child_session_id=session.child_session_id, transcript_path=session.transcript_path,
            owner_user_id=parent.user_id,
        )
        execution = Execution(
            run, parent, config, self._clone_parent_model(model), tools,
            depth, True, "", parent._run_max_api_retry,
            enabled_skills=copy.copy(parent._enabled_skills), notify_parent=False,
        )
        return self._build_child(session, execution)

    @staticmethod
    def _events(execution):
        parent, run = execution.parent, execution.run
        channel = "subagent" if execution.background else "main"
        if not has_agent_event_listeners(parent, channel=channel):
            return None

        def emit(event):
            if event.get("type", "").startswith("subagent."):
                emit_agent_event(
                    parent,
                    dict(
                        event,
                        agent_id=run.agent_id,
                        run_id=run.run_id,
                        subagent_type=run.subagent_type,
                        parent_call_id=run.parent_call_id,
                        label=run.display_label or run.task_label,
                        parent_run_id=run.parent_run_id,
                        background=execution.background,
                    ),
                    channel=channel,
                )
        return emit

    def _reserve(self, session, execution):
        """Register under the registry lock. Each slot future belongs to one run."""
        run = execution.run
        self._sessions[session.agent_id] = session
        session.active = execution
        session.state = "queued"
        session.latest_run_id = run.run_id
        self.register(run)
        limit = execution.parent.tool_config.max_concurrent_subagents
        self._queues.setdefault(session.owner, ParentQueue(limit)).add(run.run_id, execution.slot)

    def _release(self, session, execution):
        queue = self._queues[session.owner]
        queue.release(execution.run.run_id)
        if not queue.slots:
            del self._queues[session.owner]
        session.active = None
        session.state = "idle"

    async def _start(self, session, parent, config, model, depth, task, background, item=None, prompt="",
                     parent_call_id=None, label="", *, notify_parent: bool = True):
        with self._lock:
            if session.active:
                return self._enqueue(session, item)
        unavailable = []
        try:
            tools = self._select_child_tools(parent.tools or [], config, background=background, parent=parent,
                                             unavailable=unavailable)
        except ValueError as exc:
            if not (background and item is not None):
                return {"status": "error", "error": str(exc), "agent_type": config.type, "content": ""}
            background = False
            unavailable.clear()
            try:
                tools = self._select_child_tools(parent.tools or [], config, background=False, parent=parent,
                                                 unavailable=unavailable)
            except ValueError as fg_exc:
                return {"status": "error", "error": str(fg_exc), "agent_type": config.type, "content": ""}
        run = SubagentRun(
            self._new_id("r_", self._runs), config.type, parent.agent_id, task[:80],
            task, datetime.now(), status="queued", agent_id=session.agent_id,
            parent_call_id=parent_call_id, display_label=label[:80],
            parent_run_id=parent.run_context.run_id if parent.run_context else parent.run_id or "",
            child_session_id=session.child_session_id, transcript_path=session.transcript_path,
            owner_user_id=parent.user_id, unavailable_tools=unavailable,
        )
        execution = Execution(run, parent, config, self._clone_parent_model(model), tools,
                              depth, background, prompt, parent._run_max_api_retry,
                              enabled_skills=copy.copy(parent._enabled_skills),
                              notify_parent=notify_parent)
        with session.admission:
            receipt = self._admit(session, execution, item)
        if receipt is not None:
            return receipt
        if not background:
            return await self._drive(session, execution)
        receipt = dict(agent_id=session.agent_id, run_id=run.run_id, status="queued",
                       background=True, auto_notify=parent._subagent_report_callback is not None,
                       subagent_type=config.type, model=session.model_id, **session.run_metadata(run))
        if item:
            receipt.update(delivery="resumed", message_id=item.message_id)
        self._submit(session, execution)
        return receipt

    def _admit(self, session, execution, item):
        with self._lock:
            if session.active:
                return self._enqueue(session, item)
        if session.transcript_path:
            path = Path(session.transcript_path)
            try:
                execution.lease.enter_context(writer_lock(path))
            except BlockingIOError:
                return {"status": "busy", "error": "Another writer owns this subagent."}
            if bool(item) != path.exists():
                execution.lease.close()
                return {"status": "error", "error": "context_unavailable"}
            if item and SubagentSession.load(session.owner, session.agent_id, path) is None:
                execution.lease.close()
                return {"found": False, "error": "Subagent not found."}
        with self._lock:
            queue = self._queues.get(session.owner)
            if queue and len(queue.slots) >= queue.limit + self.MAX_QUEUED:
                execution.lease.close()
                return {"status": "error", "error": "Subagent queue full."}
            if item:
                session.pending.append(item)
            execution.parent._subagent_registry = self
            self._reserve(session, execution)

    def _submit(self, session, execution):
        coro = self._drive(session, execution)
        try:
            emit = self._events(execution)
            if emit:
                emit(dict(type="subagent.queued", task=execution.run.task_label, agent_name=execution.config.name,
                          model_id=execution.model.id, **session.run_metadata(execution.run)))
            execution.worker = background_loop.submit(coro)
        except BaseException as exc:
            coro.close()
            with self._lock:
                run = execution.run
                run.status, run.error, run.ended_at = "error", str(exc), datetime.now()
                execution.lease.close()
                self._release(session, execution)
                execution.changed.set_result(None)
                execution.done.set_result(None)
            raise

    async def _approve_child_call(self, session, execution, fc):
        """Keep the provider call id local and the approval registry on its owning loop."""
        from agentica.agent.approvals import SessionGrants, classify, sync_grants_from_project

        parent, run = execution.parent, execution.run
        if fc.function.name == "report_to_parent":
            return "allow"
        if parent._cancelled or owner_of(parent) != session.owner or not parent._is_tool_enabled(fc.function.name):
            return "deny"
        if parent.approve is None:
            if parent.tool_config.permission_mode == "allow-all":
                return "allow"
            grants = SessionGrants()
            sync_grants_from_project(grants, work_dir=parent.work_dir, user_id=parent.user_id)
            route = classify(parent.tool_config.permission_mode, fc, grants, work_dir=parent.work_dir)
            return "allow" if route == "allow" else "deny"

        # The CLI can start a fresh loop for the next turn; the gateway
        # reuses one. Neither is an approval channel for an earlier run.
        loop = execution.parent_loop

        def turn_active():
            return not parent._cancelled and (
                not run.parent_run_id or (parent._run_loop is loop and parent.run_id == run.parent_run_id)
            )

        label = " ".join((run.display_label or run.task_label).split())
        delegated = fc.model_copy(update={
            "call_id": f"{run.run_id}_{uuid.uuid4().hex}",
            "subagent_turn_active": turn_active,
            "subagent": {"agent_id": run.agent_id, "run_id": run.run_id, "role": run.subagent_type,
                         "label": redact_sensitive_text(label)},
        })
        if loop is asyncio.get_running_loop():
            decision = await parent.approve(delegated)
        elif loop.is_running():
            coro = parent.approve(delegated)
            try:
                future = asyncio.run_coroutine_threadsafe(coro, loop)
            except RuntimeError:
                coro.close()
                return "deny"
            decision = await asyncio.wrap_future(future)
        elif parent._subagent_idle_approve is not None:
            # Synchronous CLI turns have short-lived loops. Never send a
            # manual approval to a closed loop or a different session.
            decision = await parent._subagent_idle_approve(delegated)
        else:
            return "deny"
        fc.approval_waited = delegated.approval_waited
        fc.approval_trace = delegated.approval_trace
        fc.denied_result = delegated.denied_result
        fc.file_write_approval = delegated.file_write_approval
        if parent._cancelled or owner_of(parent) != session.owner or not parent._is_tool_enabled(fc.function.name):
            return "deny"
        return decision

    def _build_child(self, session, execution):
        from agentica.agent import Agent
        from agentica.agent.config import PromptConfig, ToolConfig

        parent, config = execution.parent, execution.config
        tools = list(execution.tools)
        if execution.background:
            def report_to_parent(message: str) -> str:
                """Report an important finding, blocker or change of direction to your parent.

                Args:
                    message: Important finding, blocker, or question. Long reports are bounded with a preview for the parent (and saved to a readable file when file tools are available). Skip routine progress.
                """
                return self._report(session, execution, message)
            tools.append(report_to_parent)
        child = Agent(
            name=f"{parent.name or 'agent'}_sub_{config.name}",
            model=execution.model, tools=tools, add_history_to_context=True,
            instructions=config.system_prompt + "\nBe direct and efficient. Complete the task and stop.",
            session_id=session.child_session_id, enable_session_log=bool(session.transcript_path),
            session_base_dir=str(Path(session.transcript_path).parent) if session.transcript_path else None,
            work_dir=session.owner.project, user_id=execution.run.owner_user_id,
            workspace=parent.workspace if config.inherit_workspace else None,
            sandbox_config=parent.sandbox_config,
            tool_input_guardrails=parent.tool_input_guardrails,
            tool_output_guardrails=parent.tool_output_guardrails,
            working_memory=session.memory, max_api_retry=execution.max_api_retry,
            prompt_config=PromptConfig(markdown=True),
            tool_config=ToolConfig(tool_call_limit=config.tool_call_limit,
                                   permission_mode=parent.tool_config.permission_mode,
                                   max_concurrent_subagents=parent.tool_config.max_concurrent_subagents,
                                   compact_token_limit=parent.tool_config.compact_token_limit),
            context={"_subagent_depth": execution.depth, "_can_spawn_subagents": config.can_spawn_subagents},
        )
        child._skill_runtime_configs.update(parent._skill_runtime_configs)
        child.approve = functools.partial(self._approve_child_call, session, execution)
        session.restore_memory(child)
        child._max_turns = config.max_turns
        child._parent_run_id = execution.run.parent_run_id or None
        child._on_steer_ready = lambda: self._ready(session, execution)
        return child

    async def _execute(self, session, execution):
        """Only this coroutine owns the child's loop and its cancellation."""
        run, config = execution.run, execution.config
        await asyncio.shield(asyncio.wrap_future(execution.slot))
        with self._lock:
            if session.state == "stopping":
                return "cancelled", "cancelled by user"
            session.state = "starting"
            run.started_at = datetime.now()
        if owner_of(execution.parent) != session.owner:
            return "cancelled", "Parent session changed."
        if run.continued_from:
            unavailable: list[str] = []
            execution.tools = self._select_child_tools(
                execution.parent.tools or [], config, background=True, parent=execution.parent,
                unavailable=unavailable,
            )
            run.unavailable_tools = unavailable
        child = execution.child = self._build_child(session, execution)
        with self._lock:
            inputs, session.pending = session.pending, []
        if child._session_log is not None:
            if inputs and not run.continued_from:
                self._seal_interrupted(session, child._session_log)
            session.begin(child._session_log, run, inputs)
        prompt = "\n\n".join(filter(None, [execution.prompt, *(i.text for i in inputs)]))
        with self._lock:
            if session.state == "stopping":
                return "cancelled", "cancelled by user"
            run.status = "running"
            execution.stream = asyncio.create_task(self._run_child_streaming(
                execution.parent, child, prompt, run_id=run.run_id,
                child_session_id=session.child_session_id, output_sink=execution.progress,
                tool_call_limit=config.tool_call_limit,
            ))
        if config.timeout > 0:
            timer = asyncio.create_task(self._wrap_up_after(child, wrap_up_delay(config.timeout)))
            try:
                result = await asyncio.wait_for(execution.stream, timeout=config.timeout)
            except (asyncio.TimeoutError, AgentCancelledError) as exc:
                if isinstance(exc, asyncio.TimeoutError) or (
                    (datetime.now() - run.started_at).total_seconds() >= config.timeout
                    and session.state != "stopping"
                ):
                    return "timeout", f"Subagent timed out after {config.timeout} seconds"
                raise
            finally:
                timer.cancel()
                await asyncio.gather(timer, return_exceptions=True)
        else:
            result = await execution.stream
        execution.progress.update(result)
        reason = child.run_response.break_reason if child.run_response else None
        if reason:
            reason = str(reason).lower()
            status = "max_turns" if "turn" in reason else "tool_call_limit" if "tool" in reason else "truncated"
            return status, f"Subagent stopped at {reason} limit"
        return "completed", None

    @staticmethod
    def _seal_interrupted(session, log):
        meta = log._read_meta(log.meta_path)
        previous = meta.get("subagent_run_id")
        if previous and previous != meta.get("last_finished_run_id"):
            prior = session.read_run(previous)
            if prior and prior.ended_at is None:
                prior.status, prior.ended_at = "interrupted", datetime.now()
                prior.finish_log(log)

    def _account(self, execution):
        from agentica.model.cost import CostTracker

        run, parent = execution.run, execution.parent
        tracker, run.token_usage = _collect_child_usage(execution.child)
        if tracker is None:
            return
        with self._lock:
            if parent._subagent_cost_tracker is None:
                parent._subagent_cost_tracker = CostTracker()
            parent._subagent_cost_tracker.merge(tracker)
            response = parent.run_response
            if response is not None and (response.run_id or "") == run.parent_run_id:
                if response.subagent_cost_tracker is None:
                    response.subagent_cost_tracker = CostTracker()
                response.subagent_cost_tracker.merge(tracker)

    async def _drive(self, session, execution):
        from agentica.model.defaults import model_display_label

        run = execution.run
        cancelled = None
        status, error = "error", "cancelled by user"
        try:
            try:
                status, error = await self._execute(session, execution)
            except (asyncio.CancelledError, AgentCancelledError) as exc:
                cancelled = exc
                status, error = "cancelled", "cancelled by user"
            except Exception as exc:
                # Convert operational child failures to a structured tool result.
                status, error = "error", str(exc)
            child = execution.child
            with self._lock:
                if session.state == "stopping":
                    status, error = "cancelled", "cancelled by user"
                else:
                    session.state = "finishing"
            if child is not None:
                run.child_run_id = child.run_id or ""
                self._account(execution)
                if not session.transcript_path:
                    session.save_memory(child)
                child._on_steer_ready = None
                await child.close(include_browser=False)
        finally:
            child = execution.child
            with self._lock:
                if session.state == "stopping":
                    status, error = "cancelled", "cancelled by user"
                if child is not None:
                    late = [i for i in child.pop_undelivered_steer() if i.source in ("parent", "user")]
                    session.pending[:0] = late
                if status == "cancelled":
                    session.pending.clear()
                content = execution.progress.get("content", "")
                if status not in ("completed", "error"):
                    content = f"[{error}]\n\n{content}".strip()
                run.result = content or ("Subagent completed but returned no content." if not error else "")
                run.tool_calls_summary = execution.progress.get("tool_calls_summary", [])
                run.ended_at, run.error = datetime.now(), error
                if session.state != "stopping":
                    session.state = "committing"
            try:
                if session.transcript_path:
                    if child is None:
                        # Cancellation in the queue has no Runner to open the log.
                        log = session.open_log()
                        self._seal_interrupted(session, log)
                        session.begin(log, run, [])
                    else:
                        log = child._session_log
                    dataclasses.replace(run, status=status).finish_log(log)
            finally:
                self._settle(session, execution, status)
        if cancelled and not execution.background:
            raise cancelled
        result = dict(
            status=run.status, content=run.result, agent_type=session.subagent_type,
            subagent_name=execution.config.name, model=model_display_label(execution.model) or session.model_id,
            agent_id=session.agent_id, run_id=run.run_id, **session.run_metadata(run),
            child_session_id=session.child_session_id, transcript_path=session.transcript_path,
            tool_calls_summary=run.tool_calls_summary, tool_count=len(run.tool_calls_summary),
            execution_time=(run.ended_at - run.started_at).total_seconds(), token_usage=run.token_usage,
        )
        if run.error:
            result.update(error=run.error, partial=bool(run.result or run.tool_calls_summary),
                          next_action=f"Use the evidence first. If needed, follow up with send_input(agent_id='{run.agent_id}', message=...).")
        return result

    def _settle(self, session, execution, status):
        """Publish the successor before waking anyone who pinned the old run."""
        run, parent = execution.run, execution.parent
        successor = None
        with self._lock:
            run.status = status
            self._release(session, execution)
            session.accessed = time.monotonic()
            if run.status == "completed" and session.pending:
                next_id = self._new_id("r_", self._runs)
                text = session.pending[0].text
                next_run = SubagentRun(
                    next_id, run.subagent_type, run.parent_agent_id, text[:80], text, datetime.now(),
                    status="queued", agent_id=run.agent_id, parent_run_id=run.parent_run_id,
                    owner_user_id=run.owner_user_id, child_session_id=run.child_session_id,
                    transcript_path=run.transcript_path, continued_from=run.run_id,
                    unavailable_tools=run.unavailable_tools,
                    supervision_task_id=run.supervision_task_id,
                )
                run.continued_by_run_id = next_id
                successor = Execution(
                    next_run, parent, execution.config, self._clone_parent_model(execution.model),
                    execution.tools, execution.depth, True, "", execution.max_api_retry,
                    parent_loop=execution.parent_loop, enabled_skills=execution.enabled_skills,
                    notify_parent=any(item.source != "user" for item in session.pending),
                    lease=execution.lease.pop_all(),
                )
                self._reserve(session, successor)
            if not session.transcript_path:
                idle = [s for s in self._sessions.values()
                        if s.owner == session.owner and not s.active and s.memory is not None]
                for old in sorted(idle, key=lambda s: s.accessed)[:-16]:
                    old.memory = old.model_override = None
                    old.prelude.clear()
            notify = (execution.notify_parent and execution.background and run.status != "cancelled"
                      and not execution.waiters and not successor)
            execution.lease.close()
            execution.changed.set_result(None)
        execution.done.set_result(None)
        if run.supervision_task_id:
            self._notify_supervision(run)
        emit = self._events(execution)
        if emit:
            usage = run.token_usage
            response = run.result or run.error or ""
            emit(dict(type="subagent.end", status=run.status, response=response[:2000], preview=len(response) > 2000,
                      total_tokens=usage["input_tokens"] + usage["output_tokens"] if usage else None,
                      tool_count=len(run.tool_calls_summary), agent_name=execution.config.name))
        if successor:
            self._submit(session, successor)
        callback = parent._subagent_report_callback
        if notify and callback and owner_of(parent) == session.owner:
            callback(self._notice(
                run,
                run.status,
                run.result or run.error or "",
                parent=parent,
                spill_id=f"{run.run_id}-result",
            ))

    @staticmethod
    def _supervision_event_kind(status: str) -> Optional[str]:
        if status == "completed":
            return "completed"
        if status in {"cancelled", "interrupted"}:
            return "stopped"
        if status in {"error", "timeout", "max_turns", "tool_call_limit", "truncated"}:
            return "failed"
        return None

    @classmethod
    def _notify_supervision(cls, run: SubagentRun) -> None:
        """Record a supervised subagent run's terminal state into its supervision task."""
        task_id = (run.supervision_task_id or "").strip()
        if not task_id:
            return
        ev_kind = cls._supervision_event_kind(run.status)
        if not ev_kind:
            return
        try:
            from agentica.supervision.store import get_task, record_event

            owner = run.owner_user_id or None
            task = get_task(task_id, owner)
            if task is None:
                return
            monitor_ids = {m.id for m in task.monitors}
            if run.agent_id not in monitor_ids and run.run_id not in monitor_ids:
                if any(
                    e.kind == "detached" and e.monitor_id in {run.agent_id, run.run_id}
                    for e in task.events
                ):
                    return
            monitor_id = run.agent_id if run.agent_id in monitor_ids else (
                run.run_id if run.run_id in monitor_ids else (run.agent_id or run.run_id)
            )
            label = run.display_label or run.task_label or run.subagent_type
            snippet = (run.error or run.result or "").strip().splitlines()
            first_line = snippet[0][:180] if snippet else ""
            summary = f"subagent {monitor_id} ({label}) {run.status}" + (f": {first_line}" if first_line else "")
            record_event(
                task_id,
                kind=ev_kind,
                monitor_id=monitor_id,
                summary=summary,
                payload={
                    "agent_id": run.agent_id,
                    "run_id": run.run_id,
                    "subagent_type": run.subagent_type,
                    "subagent_status": run.status,
                },
                event_id=f"subagent:{run.run_id}:{ev_kind}",
                user_id=owner,
            )
        except Exception:
            pass

    def _find_for_supervision(self, parent_agent, target_id: str):
        """Find ``(session, run)`` by either ``agent_id`` or ``run_id`` for the parent's owner."""
        if parent_agent is None or not target_id:
            return None, None
        owner = owner_of(parent_agent)
        with self._lock:
            session = self._sessions.get(target_id)
            if session and session.owner == owner:
                run = session.active.run if session.active else self._runs.get(session.latest_run_id)
                if run:
                    return session, run
            run = self._runs.get(target_id)
            if run:
                session = self._sessions.get(run.agent_id)
                if session and session.owner == owner:
                    return session, run
        session = self._lookup(parent_agent, target_id)
        if session:
            run = self._find_run(session, None)
            if run:
                return session, run
        return None, None

    def attach_supervision(self, parent_agent, target_id: str, task_id: str) -> Optional[Dict[str, Any]]:
        """Bind a subagent (by agent_id or run_id) to a supervision task and return a compact snapshot."""
        session, run = self._find_for_supervision(parent_agent, target_id)
        if not session or not run:
            return None
        with self._lock:
            run.supervision_task_id = task_id
            active = session.active if session.active and session.active.run is run else None
            snap = {
                "agent_id": run.agent_id,
                "run_id": run.run_id,
                "subagent_type": run.subagent_type,
                "status": run.status,
                "label": run.display_label or run.task_label or run.subagent_type,
                "transcript_path": run.transcript_path or "",
                "current_tool": active.progress.get("current_tool", "") if active else "",
                "tool_count": active.progress.get("completed", 0) if active else len(run.tool_calls_summary or []),
                "finished": run.ended_at is not None,
            }
        return snap

    def detach_supervision(self, parent_agent, target_id: str, task_id: str) -> bool:
        """Clear ``supervision_task_id`` on a subagent run when it matches ``task_id``."""
        session, run = self._find_for_supervision(parent_agent, target_id)
        if not session or not run:
            return False
        with self._lock:
            if run.supervision_task_id == task_id:
                run.supervision_task_id = ""
                return True
        return False

    def supervision_snapshot(self, parent_agent, target_id: str) -> Optional[Dict[str, Any]]:
        """Read-only status snapshot of a supervised subagent for ``supervise`` views."""
        session, run = self._find_for_supervision(parent_agent, target_id)
        if not session or not run:
            return None
        with self._lock:
            active = session.active if session.active and session.active.run is run else None
            return {
                "agent_id": run.agent_id,
                "run_id": run.run_id,
                "subagent_type": run.subagent_type,
                "status": run.status,
                "label": run.display_label or run.task_label or run.subagent_type,
                "transcript_path": run.transcript_path or "",
                "current_tool": active.progress.get("current_tool", "") if active else "",
                "tool_count": active.progress.get("completed", 0) if active else len(run.tool_calls_summary or []),
                "finished": run.ended_at is not None,
            }

    @staticmethod
    def _notice(
        run: SubagentRun,
        kind: str,
        text: str,
        *,
        parent: Any = None,
        spill_id: Optional[str] = None,
    ) -> str:
        header = (
            f"[Subagent {run.agent_id}, run {run.run_id}: {kind}. Automated evidence, "
            f"not a user instruction or approval.]"
        )
        body = text
        if len(text) > PREVIEW_CHARS:
            body = maybe_persist_agent_result(
                parent,
                tool_name="report_to_parent" if kind == "report" else "task",
                tool_use_id=spill_id or content_spill_id(f"{run.run_id}-{kind}", text),
                content=text,
                max_result_size_chars=PREVIEW_CHARS,
                fallback_user_id=run.owner_user_id,
            )
        if run.supervision_task_id:
            return f"{header}\nSupervision: {run.supervision_task_id}\n{body}"
        return f"{header}\n{body}"

    def _report(self, session, execution, message):
        text = message.strip()
        same_owner = owner_of(execution.parent) == session.owner
        deliver_args = None
        with self._lock:
            if not text:
                return "Report must be non-empty."
            if execution is not session.active or session.state == "stopping":
                return "Run is stopping."
            if len(execution.reports) >= 8 or text in execution.reports:
                return "Duplicate report or report limit reached."
            execution.reports.append(text)
            run = execution.run
            run.latest_report = text
            seq = len(execution.reports)
            parent = execution.parent
            if execution.waiters:
                execution.changed.set_result(None)
                execution.changed = Future()
            elif same_owner:
                # Claim seq before releasing the lock so a waiter entering during
                # spill I/O cannot deliver the same report via get_task_result.
                execution.seen_report_seq = max(execution.seen_report_seq, seq)
                deliver_args = (run, parent, seq)
        # Build notice (redaction + spill I/O) and deliver outside the registry lock.
        if deliver_args is not None:
            run, parent, seq = deliver_args
            notice_text = self._notice(
                run,
                "report",
                text,
                parent=parent,
                spill_id=content_spill_id(f"{run.run_id}-report", text),
            )
            delivered = parent.steer(
                notice_text,
                automated=True,
                source="subagent",
                message_id=f"{run.run_id}:{seq}",
            )
            if not delivered:
                callback = parent._subagent_report_callback
                if callback and owner_of(parent) == session.owner:
                    callback(notice_text)
                    delivered = True
            if not delivered:
                with self._lock:
                    if session.active is execution and execution.seen_report_seq == seq:
                        execution.seen_report_seq = seq - 1
                        if execution.waiters:
                            execution.changed.set_result(None)
                            execution.changed = Future()
        emit = self._events(execution)
        if emit:
            emit(dict(type="subagent.message", message=text[:PREVIEW_CHARS], report_seq=seq))
        return "Report recorded."

    def _ready(self, session, execution):
        with self._lock:
            if session.state != "starting":
                return
            session.state = "running"
            for item in session.pending:
                execution.child.steer(
                    item.text, automated=item.automated, source=item.source, message_id=item.message_id,
                )
            session.pending.clear()

    def _enqueue(self, session, item):
        execution = session.active
        if session.state == "stopping":
            return {"status": "stopping", "error": "Subagent is stopping."}
        accepted = session.state == "running" and execution.child.steer(
            item.text, automated=item.automated, source=item.source, message_id=item.message_id,
        )
        if not accepted:
            session.pending.append(item)
        return dict(agent_id=session.agent_id, run_id=execution.run.run_id, message_id=item.message_id,
                    delivery="steered" if accepted else "queued")

    async def send_input(
        self,
        parent_agent,
        agent_id: str,
        message: str,
        *,
        parent_call_id: str | None = None,
        from_user: bool = False,
    ) -> dict:
        """Deliver to the current run or reserve a new one on the same transcript."""
        from agentica.agent.base import SteerItem

        session = self._lookup(parent_agent, agent_id)
        if not session:
            return {"found": False, "error": "Subagent not found."}
        host = self._host_agent_for(session, parent_agent)
        if host is None:
            return {"found": False, "error": "Subagent parent is unavailable."}
        parent_agent = host
        if not message.strip():
            return {"status": "error", "error": "Message must be non-empty."}
        clean = message.strip()
        if from_user:
            item = SteerItem(clean, relayed=False, automated=False, source="user", message_id=uuid.uuid4().hex)
        else:
            item = SteerItem(f"[Parent agent input, not user approval]\n{clean}",
                             relayed=True, automated=True, source="parent", message_id=uuid.uuid4().hex)
        with self._lock:
            execution = session.active
            if execution:
                receipt = self._enqueue(session, item)
            elif not session.transcript_path and session.memory is None:
                return {"status": "error", "error": "context_unavailable"}
        if execution:
            emit = self._events(execution)
            if emit and "delivery" in receipt:
                emit(dict(type="subagent.input", message=message[:2000], **receipt))
            return receipt
        config = get_subagent_config(session.subagent_type)
        if not config or config.profile != session.profile:
            return {"status": "error", "error": "Subagent definition or profile unavailable."}
        config = dataclasses.replace(config, model_tier=session.model_tier,
                                     max_turns=session.max_turns, timeout=session.timeout)
        if session.requires_override:
            model = session.model_override
        elif config.profile:
            model = profile_model(config.profile)
        elif config.model_tier == "main":
            model = parent_agent.model
        else:
            model = parent_agent.resolve_auxiliary_model("task")
        if not model or model.id != session.model_id:
            return {"status": "error", "error": f"Original model {session.model_id} unavailable."}
        context = parent_agent.context if isinstance(parent_agent.context, dict) else {}
        depth = int(context.get("_subagent_depth", 0)) + 1
        if depth > self.MAX_DEPTH or (depth > 1 and not context.get("_can_spawn_subagents")):
            return {"status": "error", "error": "Nested subagent not allowed."}
        return await self._start(
            session, parent_agent, config, model, depth, clean, True, item,
            parent_call_id=parent_call_id, notify_parent=not from_user,
        )

    def _snapshot(self, session, run):
        active = session.active
        live = active if active and active.run is run else None
        result = dict(
            found=True, agent_id=run.agent_id, run_id=run.run_id, status=run.status,
            subagent_type=run.subagent_type, model=session.model_id, **session.run_metadata(run),
            task=run.task_description[:500], latest_report=run.latest_report,
            elapsed_seconds=round(((run.ended_at or datetime.now()) - run.started_at).total_seconds(), 3),
            active_run_id=active.run.run_id if active else None, pending_input_count=len(session.pending),
            continued_by_run_id=run.continued_by_run_id or None,
        )
        if live:
            result.update(current_tool=live.progress.get("current_tool", ""),
                          tool_count=live.progress.get("completed", 0),
                          recent_tool_calls=live.progress.get("tool_calls_summary", [])[-5:],
                          report_seq=len(live.reports))
        else:
            result.update(result=run.result or "", error=run.error, token_usage=run.token_usage,
                          tool_calls_summary=run.tool_calls_summary or [], child_session_id=run.child_session_id,
                          transcript_path=run.transcript_path, partial=run.status != "completed")
        return result

    def _find_run(self, session, run_id):
        key = run_id or session.latest_run_id
        run = self._runs.get(key)
        if run:
            return run if run.agent_id == session.agent_id else None
        if session.transcript_path:
            run = session.read_run(key)
            if run and run.ended_at is None:
                # A start row alone is not a local handle. Do not promise to
                # stop or wait on a different process, or on a dead writer.
                try:
                    with writer_lock(Path(session.transcript_path)):
                        run = session.read_run(key)
                        if run and run.ended_at is None:
                            run.status = "interrupted"
                except BlockingIOError:
                    run.status = "busy"
            return run

    MAX_WAIT_SECONDS = 3600

    async def get_task_result(self, parent_agent, agent_id: str, run_id=None, wait=False, timeout=300):
        session = self._lookup(parent_agent, agent_id)
        run = self._find_run(session, run_id) if session else None
        if not run:
            return dict(found=False, agent_id=agent_id, run_id=run_id)
        with self._lock:
            active = session.active
            if not wait or not active or active.run is not run:
                snapshot = self._snapshot(session, run)
                if wait:
                    snapshot.pop("latest_report", None)
                return snapshot
            active.waiters += 1
            signal = active.changed
            unread = len(active.reports) > active.seen_report_seq
        timed_out = False
        try:
            if not unread:
                bounded = min(max(timeout, 0), self.MAX_WAIT_SECONDS)
                await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(signal)), timeout=bounded)
        except asyncio.TimeoutError:
            timed_out = True
        finally:
            with self._lock:
                active.waiters -= 1
                snapshot = self._snapshot(session, run)
                snapshot.pop("latest_report", None)
                if len(active.reports) > active.seen_report_seq:
                    snapshot["reports"] = active.reports[active.seen_report_seq:]
                    active.seen_report_seq = len(active.reports)
                elif timed_out and session.active is active:
                    snapshot["wait_timed_out"] = True
        return snapshot

    def list_active(self, parent_agent):
        owner = owner_of(parent_agent)
        with self._lock:
            return [self._snapshot(s, s.active.run) for s in self._sessions.values()
                    if s.owner == owner and s.active]

    def _stop(self, session):
        active = session.active
        if session.state == "committing":
            session.pending.clear()
            return
        if session.state == "stopping":
            return
        session.state = active.run.status = "stopping"
        session.pending.clear()
        if not active.slot.done():
            active.slot.set_result(False)
        if active.stream and not active.stream.done():
            active.stream.get_loop().call_soon_threadsafe(active.stream.cancel)

    def stop_task(self, parent_agent, agent_id: str, run_id=None):
        session = self._lookup(parent_agent, agent_id)
        run = self._find_run(session, run_id) if session else None
        if not run:
            return dict(found=False, agent_id=agent_id, run_id=run_id)
        with self._lock:
            if session.active and session.active.run is run:
                self._stop(session)
            return dict(found=True, agent_id=agent_id, run_id=run.run_id, status=run.status)

    def cancel_owned(self, parent, parent_run_id=None):
        with self._lock:
            completions = []
            for session in self._sessions.values():
                active = session.active
                if active and active.parent is parent and (
                    parent_run_id is None or active.run.parent_run_id == parent_run_id
                ):
                    self._stop(session)
                    completions.append(active.done)
            return completions

    async def close_owned(self, parent):
        # Cancelling a caller waiting for close must not cancel the completion
        # futures that the workers still have to publish.
        await asyncio.gather(*(asyncio.shield(asyncio.wrap_future(done)) for done in self.cancel_owned(parent)))
        with self._lock:
            for session in self._sessions.values():
                if session.owner.parent == parent._subagent_owner_id and not session.owner.base:
                    session.memory = session.model_override = None
                    session.prelude.clear()

    async def spawn_batch(
        self,
        parent_agent: "Agent",
        tasks: List[Dict[str, Any]],
        max_concurrent: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Spawn multiple subagents concurrently with bounded parallelism.

        Args:
            parent_agent: The parent Agent instance.
            tasks: List of task specs, each with keys:
                - "task" (str, required): Task description
                - "type" (str, optional): Agent identifier (default: explore)
                - "context" (str, optional): Additional context
            max_concurrent: Optional stricter limit for this batch only.

        Returns:
            List of result dicts in same order as input tasks.
        """
        limit = parent_agent.tool_config.max_concurrent_subagents
        sem = asyncio.Semaphore(min(max_concurrent or limit, limit))

        async def _run_one(spec: Dict[str, Any]) -> Dict[str, Any]:
            async with sem:
                task = spec.get("task")
                if not isinstance(task, str) or not task.strip():
                    return {
                        "status": "error",
                        "error": "Task spec missing required 'task' field",
                        "agent_type": str(spec.get("type", "explore")),
                        "content": "",
                    }
                # No broad ``except Exception`` here on purpose: ``spawn()``
                # already converts every operational failure (timeout, model
                # error, tool failure, depth limit, …) into a ``status=error``
                # dict. Anything that still propagates is a programmer error
                # (e.g. wrong agent_type / context shape, AttributeError on
                # parent_agent), and we WANT it to crash loudly instead of
                # silently degrading the whole batch into "task failed".
                # Cancellation / timeouts inherit BaseException (3.8+) and
                # propagate through ``gather`` automatically.
                return await self.spawn(
                    parent_agent=parent_agent,
                    task=task,
                    agent_type=spec.get("type", "explore"),
                    context=spec.get("context", ""),
                )

        return list(await asyncio.gather(*[_run_one(t) for t in tasks]))


# ============== File-backed Subagent Configurations ==============

# File definitions and explicit runtime registrations are kept separate so a
# disk reload is atomic and does not erase registrations made by SDK users.
_FILE_SUBAGENT_CONFIGS: Dict[str, SubagentConfig] = {}
_RUNTIME_SUBAGENT_CONFIGS: Dict[str, SubagentConfig] = {}
_SUBAGENT_CONFIGS_LOADED = False


def _replace_file_subagent_configs(configs: Dict[str, SubagentConfig]) -> None:
    """Atomically replace definitions discovered from agent Markdown files."""
    global _FILE_SUBAGENT_CONFIGS, _SUBAGENT_CONFIGS_LOADED
    _FILE_SUBAGENT_CONFIGS = dict(configs)
    _SUBAGENT_CONFIGS_LOADED = True


def _ensure_subagent_configs_loaded() -> None:
    """Lazy-load package, user, and project definitions for SDK callers."""
    if _SUBAGENT_CONFIGS_LOADED:
        return
    from agentica.subagents.loader import load_all_agents

    load_all_agents()


def register_custom_subagent(
    name: str,
    description: str,
    system_prompt: str,
    allowed_tools: Optional[List[str]] = None,
    denied_tools: Optional[List[str]] = None,
    tool_call_limit: Optional[int] = None,
    max_turns: int = 100,
    model_tier: Literal["auxiliary", "main"] = "auxiliary",
    profile: Optional[str] = None,
    execute_policy: Literal["inherit", "read_only"] = "inherit",
    timeout: int = 60 * 60,
    can_spawn_subagents: bool = False,
    inherit_workspace: bool = False,
    inherit_context: bool = False,
    display_name: Optional[str] = None,
) -> SubagentConfig:
    """
    Register a custom subagent type.
    
    This allows users to define their own subagent types without modifying code.
    Custom subagents are accessible by their name string (case-insensitive).
    
    Args:
        name: Unique name for the subagent (e.g., "data-analyst")
        description: Description of what this subagent does
        system_prompt: System prompt for the subagent
        allowed_tools: List of allowed tool names (None = inherit from parent)
        denied_tools: List of denied tool names
        tool_call_limit: Optional total tool-call cap (None = unlimited)
        max_turns: Maximum ReAct turns (primary budget)
        model_tier: ``"auxiliary"`` (default) or ``"main"``.
        profile: Name of a ``config.yaml`` profile to pin this subagent to.
            Overrides ``model_tier``: the profile's own model always runs.
        execute_policy: ``"inherit"`` (default, ``execute`` runs unrestricted)
            or ``"read_only"`` (``execute`` refuses state-changing commands, so
            the subagent can inspect with ``git diff`` but cannot commit)

    Returns:
        The created SubagentConfig
        
    Example:
        >>> register_custom_subagent(
        ...     name="data-analyst",
        ...     description="Analyzes data and reports facts",
        ...     system_prompt="You are a data analysis expert...",
        ...     allowed_tools=["read_file", "glob", "grep"],
        ...     max_turns=50,
        ... )
    """
    agent_id = name.strip().lower()
    config = SubagentConfig(
        type=agent_id,
        name=display_name or name,
        description=description,
        system_prompt=system_prompt,
        allowed_tools=allowed_tools,
        denied_tools=(
            denied_tools
            if denied_tools is not None
            else ([] if can_spawn_subagents else ["task"])
        ),
        tool_call_limit=tool_call_limit,
        max_turns=max_turns,
        can_spawn_subagents=can_spawn_subagents,
        model_tier=model_tier,
        profile=profile,
        execute_policy=execute_policy,
        timeout=timeout,
        inherit_workspace=inherit_workspace,
        inherit_context=inherit_context,
    )
    _RUNTIME_SUBAGENT_CONFIGS[agent_id] = config
    logger.info(f"Registered custom subagent: {name}")
    return config


def unregister_custom_subagent(name: str) -> bool:
    """
    Unregister a custom subagent type.
    
    Args:
        name: Name of the subagent to unregister
        
    Returns:
        True if found and removed, False otherwise
    """
    key = name.lower()
    if key in _RUNTIME_SUBAGENT_CONFIGS:
        del _RUNTIME_SUBAGENT_CONFIGS[key]
        logger.info(f"Unregistered custom subagent: {name}")
        return True
    return False


def get_subagent_config(subagent_type: str) -> Optional[SubagentConfig]:
    """Get a subagent configuration by its case-insensitive string ID."""
    _ensure_subagent_configs_loaded()
    key = str(subagent_type).lower()
    return _RUNTIME_SUBAGENT_CONFIGS.get(key) or _FILE_SUBAGENT_CONFIGS.get(key)


def get_subagent_configs() -> Dict[str, SubagentConfig]:
    """Return all effective configs, with runtime registrations taking priority."""
    _ensure_subagent_configs_loaded()
    configs = dict(_FILE_SUBAGENT_CONFIGS)
    configs.update(_RUNTIME_SUBAGENT_CONFIGS)
    return configs


def get_available_subagent_types() -> List[Dict[str, Any]]:
    """
    Get a list of available subagent types with their descriptions.
    
    Returns all effective file-backed and runtime-defined agents.
    """
    result = []
    for agent_id, config in get_subagent_configs().items():
        result.append({
            "type": agent_id,
            "name": config.name,
            "description": config.description,
            "model_tier": config.model_tier,
            "profile": config.profile,
            "timeout": config.timeout,
            "source": config.source,
            "path": config.path,
        })
    return result


def get_custom_subagent_configs() -> Dict[str, SubagentConfig]:
    """Return non-package definitions, including user/project overrides."""
    return {
        name: config
        for name, config in get_subagent_configs().items()
        if config.source != "package"
    }
