# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Subagent system for managing ephemeral agent tasks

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
import shutil
import time
import uuid

import dataclasses
from dataclasses import dataclass
from collections import OrderedDict
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    TYPE_CHECKING,
)
from datetime import datetime

from agentica.subagents.handoff import default_handoff_mapper
from agentica.run.response import AgentCancelledError
from agentica.compression.tool_result_storage import (
    get_tool_result_path,
    is_shrunk,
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
    "completed", "error", "cancelled", "timeout", "max_turns", "tool_call_limit", "truncated",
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
        "pending", "running", "completed", "error", "cancelled",
        "timeout", "max_turns", "tool_call_limit", "truncated",
    ] = "pending"
    
    # Timestamp when ended (if finished)
    ended_at: Optional[datetime] = None
    
    # Result from the subagent
    result: Optional[str] = None

    # Completed tool calls retained for a bounded resume handoff. Each entry
    # contains the tool name, a short display summary, and serialized inputs.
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
    BLOCKED_TOOLS = {"spawn_subagent", "save_memory", "forget_memory", "shell", "task"}

    # Max subagent nesting depth (parent -> child -> grandchild = depth 2)
    MAX_DEPTH = 2

    # Max concurrent subagents in a single spawn_batch call
    MAX_CONCURRENT = 3
    
    _instance: Optional["SubagentRegistry"] = None
    
    def __new__(cls) -> "SubagentRegistry":
        """Ensure only one instance exists."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._runs: Dict[str, SubagentRun] = {}
        return cls._instance
    
    def register(self, run: SubagentRun) -> None:
        """Register a new subagent run. Auto-cleans old completed runs when exceeding threshold."""
        # Auto-cleanup when accumulated runs exceed threshold. The in-memory
        # record and its on-disk evidence share one lifetime: purging files at
        # 600s would delete a transcript the parent can still legitimately ask
        # for by run_id, so both use the artifact retention window.
        if len(self._runs) > 100:
            self.cleanup_completed(
                max_age_seconds=self.ARTIFACT_RETENTION_SECONDS, purge_files=True
            )
        self._runs[run.run_id] = run
        logger.debug(f"Registered subagent run: {run.run_id} ({run.subagent_type})")
    
    def get(self, run_id: str) -> Optional[SubagentRun]:
        """Get a subagent run by ID (internal / SDK use, no tenant check)."""
        return self._runs.get(run_id)

    def get_for_owner(self, run_id: str, user_id: Optional[str]) -> Optional[SubagentRun]:
        """Get a run only if it belongs to this tenant.

        ``run_id`` is visible to the model (it is returned by ``task`` and
        accepted by ``get_task_result`` / ``resume_from_run_id``), and a gateway
        process serves several users from one registry. Comparing the owning
        ``user_id`` keeps one user's answer, task text and file locators from
        being read by another. ``None`` and ``"default"`` are the same tenant;
        both are normalized through the same helper the spill paths use.
        """
        run = self._runs.get(run_id)
        if run is None:
            return None
        if safe_user_segment(run.owner_user_id) != safe_user_segment(user_id):
            return None
        return run

    def get_for_parent(self, parent_agent_id: str) -> List[SubagentRun]:
        """Get all subagent runs spawned by a parent agent."""
        return [
            run for run in self._runs.values()
            if run.parent_agent_id == parent_agent_id
        ]

    def get_active(self) -> List[SubagentRun]:
        """Get all currently running subagents."""
        return [
            run for run in self._runs.values()
            if run.status in ("pending", "running")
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
    
    # Child transcripts and per-tool output files are evidence the parent may
    # still want to read, so they outlive nothing: keep them exactly as long as
    # the in-memory run record and remove both together.
    ARTIFACT_RETENTION_SECONDS = 24 * 3600

    def cleanup_completed(self, max_age_seconds: int = 3600, *, purge_files: bool = False) -> int:
        """Remove finished runs (any terminal status) older than max_age_seconds.

        With ``purge_files`` also removes that run's transcript and its
        per-tool output directory. Both are keyed by ``.subagent.`` in their
        name and confined to the session's own project directory; anything
        else (a hand-made path, a test stub) is left alone. A delete failure is
        logged and never fails the cleanup.
        """
        now = datetime.now()
        to_remove = []

        for run_id, run in self._runs.items():
            if run.status in _TERMINAL_STATUSES and run.ended_at:
                age = (now - run.ended_at).total_seconds()
                if age > max_age_seconds:
                    to_remove.append(run_id)

        for run_id in to_remove:
            run = self._runs.pop(run_id, None)
            if run is not None and purge_files:
                self._purge_run_files(run)

        if to_remove:
            logger.debug(f"Cleaned up {len(to_remove)} old subagent runs")

        return len(to_remove)

    @staticmethod
    def _purge_run_files(run: SubagentRun) -> None:
        """Delete one run's on-disk evidence, if it is unmistakably ours."""
        transcript = Path(run.transcript_path or "")
        child_id = run.child_session_id or ""
        marker = ".subagent."
        targets: List[Path] = []
        if (
            marker in transcript.name
            and transcript.parent.name == "subagents"
            and transcript.suffix == ".jsonl"
        ):
            targets.append(transcript)
            targets.append(transcript.with_suffix(".meta.json"))
            # tool-results live in <project>/<child_session_id>/tool-results/,
            # a sibling of the "subagents" directory.
            if marker in child_id and "/" not in child_id and "\\" not in child_id:
                targets.append(transcript.parent.parent / child_id / "tool-results")
        for target in targets:
            try:
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.is_file():
                    target.unlink()
            except OSError as e:
                logger.warning(f"Could not remove subagent artifact {target}: {e}")

    @staticmethod
    def _child_session_id(parent_session_id: Optional[str], run_id: str) -> str:
        # The parent session id is client-controlled on the gateway and becomes
        # both a filename and a directory name. Keep it to one safe segment so
        # a value like ``../../evil`` cannot escape the project directory.
        prefix = re.sub(r"[^A-Za-z0-9._-]", "_", parent_session_id or "subagent")
        prefix = prefix.strip("._") or "subagent"
        if len(prefix) > 80:
            prefix = prefix[:80]
        return f"{prefix}.subagent.{run_id}"

    @staticmethod
    def _child_session_base_dir(parent_agent: "Agent") -> Optional[str]:
        parent_log = parent_agent._session_log
        if parent_log is None:
            return None
        return str(parent_log.base_dir / "subagents")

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
        """Wrap ``execute`` when the subagent's policy restricts it to reads."""
        if function.name == "execute" and config.execute_policy == "read_only":
            return self._read_only_execute(function)
        return function

    def _select_child_tools(self, parent_tools: List[Any], config: SubagentConfig) -> List[Any]:
        """Filter parent tools according to subagent policy.

        Keeps explicit contracts readable:
        - Parent agent is expected to be a real Agent
        - Tool list may still contain mixed tool representations, so normalize
          names in one helper instead of scattering dynamic lookups.
        """
        child_tools: List[Any] = []
        blocked_tools = self.BLOCKED_TOOLS
        if config.can_spawn_subagents:
            blocked_tools = blocked_tools - {"task"}

        for tool in parent_tools:
            candidate_names = self._tool_names(tool)
            allowed_names = [
                name
                for name in candidate_names
                if name not in blocked_tools
                and (config.allowed_tools is None or name in config.allowed_tools)
                and (config.denied_tools is None or name not in config.denied_tools)
            ]

            if not allowed_names:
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
                cloned = tool.clone()
                if cloned is tool:
                    cloned = Tool(name=tool.name, description=tool.description)
                    cloned.functions = OrderedDict(tool.functions)
                cloned.functions = OrderedDict(
                    (name, self._apply_execute_policy(cloned.functions[name], config))
                    for name in allowed_names
                    if name in cloned.functions
                )
                child_tools.append(cloned)
                continue

            if isinstance(tool, Function):
                child_tools.append(self._apply_execute_policy(tool, config))
                continue

            child_tools.append(tool)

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
        if child.steer(_WRAP_UP_MESSAGE, automated=True):
            logger.info("Subagent %s: wrap-up requested after %ss", child.name, round(delay))

    async def _run_child_streaming(
        self,
        parent_agent: "Agent",
        child: "Agent",
        task: str,
        run_id: Optional[str] = None,
        child_session_id: str = "subagent",
        output_sink: Optional[Dict[str, Any]] = None,
        max_turns: Optional[int] = None,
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
        from agentica.run.config import RunConfig
        from agentica.tools.builtin_task_tool import BuiltinTaskTool

        cb: Optional[Callable[[Dict[str, Any]], None]] = parent_agent._event_callback
        if cb is not None:
            child._event_callback = cb
            cb({
                "type": "subagent.start",
                "run_id": run_id,
                "agent_name": child.name,
                "task": task,
                "max_turns": max_turns,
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

        async for chunk in child.run_stream(task, config=RunConfig(stream_intermediate_steps=True)):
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
                    brief = BuiltinTaskTool._format_tool_brief(tool_name, tool_args, content)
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
                        _mirror_to_sink()
                        if cb is not None:
                            cb({
                                "type": "subagent.tool_started",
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
                                        cwd=parent_agent.work_dir,
                                        user_id=parent_agent.user_id,
                                    )
                                    if output_path:
                                        tool_calls_log[idx]["output_path"] = output_path
                                _mirror_to_sink()
                        if cb is not None:
                            elapsed_t = (tool_info.get("metrics") or {}).get("time")
                            cb({
                                "type": "subagent.tool_completed",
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

        if cb is not None:
            cb({
                "type": "subagent.end",
                "run_id": run_id,
                "agent_name": child.name,
                "response": final_content,
                "tool_count": len(tool_calls_log),
            })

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
        resume_from_run_id: Optional[str] = None,
        model_tier_override: Optional[Literal["auxiliary", "main"]] = None,
    ) -> Dict[str, Any]:
        """Spawn an isolated subagent and run it to completion.

        Single source of truth for subagent execution. Handles:
          - depth check (``MAX_DEPTH=2``) and nested-spawn permission
          - registry registration / status updates
          - model tier selection (``config.model_tier``) + cloning (isolated
            tools/functions/usage/HTTP client)
          - tool inheritance (parent's tools, filtered by ``BLOCKED_TOOLS`` +
            config ``allowed_tools`` / ``denied_tools``; ``Agent._post_init``
            clones each ``Tool`` again to keep agent-bound state isolated)
          - streamed event bubbling to parent's ``_event_callback``
          - usage merge back into parent model
          - timeout enforcement and graceful error reporting

        Args:
            parent_agent: The parent Agent instance.
            task: Task description for the subagent.
            agent_type: Type of subagent (determines tool permissions).
            context: Optional context to inject into the subagent prompt.
            depth: Current nesting depth (1 = direct child of user agent).
            model_override: Hard override — this exact model runs the subagent
                regardless of ``config.model_tier``.
            auxiliary_model_override: Model to use when the resolved config is
                ``model_tier="auxiliary"``. Defaults to the parent's
                ``resolve_auxiliary_model("task")``. Ignored by ``main``-tier
                types, which always run on the parent's own model.

        Returns:
            Dict with keys ``status``, ``content``, ``agent_type``, ``run_id``,
            and on completion ``tool_calls_summary``, ``execution_time``,
            ``tool_count``. On error ``error`` is populated and ``content`` is
            empty.
        """
        # ``Agent.context`` is typed as ``Optional[Dict[str, Any]]`` but other
        # parts of the runtime accept loose shapes (string summaries are even
        # rendered by ``_build_inherited_context`` below). Coerce to a dict so
        # ``.get`` is always safe — non-dict context simply contributes no
        # depth/permission hints.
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

        # Resume support: pull the previous run's partial output and stitch it
        # into the new task so the subagent continues from where it left off.
        # This is the missing piece that lets the parent Agent iterate on a
        # timed-out / truncated task instead of having to restart from zero.
        if resume_from_run_id:
            # Same tenant boundary as get_task_result: a resume stitches the
            # previous run's answer and tool outputs into this agent's prompt.
            prev = self.get_for_owner(resume_from_run_id, parent_agent.user_id)
            if prev is None:
                return {
                    "status": "error",
                    "error": f"resume_from_run_id={resume_from_run_id!r} not found in registry",
                    "agent_type": config.type,
                    "content": "",
                }
            prev_partial = (prev.result or "").strip()
            prev_tools = prev.tool_calls_summary or []
            prev_status = prev.status
            tool_lines = []
            for tool_call in prev_tools:
                name = tool_call.get("name", "tool")
                input_text = tool_call.get("input", "")
                info = tool_call.get("info", "")
                output_path = tool_call.get("output_path", "")
                detail = f" input={input_text}" if input_text else ""
                if info:
                    detail += f" result={info}"
                if output_path:
                    detail += f" output_path={output_path}"
                tool_lines.append(f"- {name}:{detail}")
            previous_tools = "\n".join(tool_lines) or "(none recorded)"
            resume_prefix = (
                f"[RESUME] You are continuing a previous {config.type} subagent run "
                f"(run_id={resume_from_run_id}, previous status={prev_status}). "
                f"Below is the partial output from that run — read it, then finish the task. "
                f"Do NOT redo work already done; pick up where it stopped.\n\n"
                f"--- PREVIOUS PARTIAL OUTPUT ---\n{prev_partial or '(empty)'}\n"
                f"--- END OF PREVIOUS OUTPUT ---\n\n"
                f"--- COMPLETED TOOL CALLS ---\n{previous_tools}\n"
                f"--- END OF TOOL CALLS ---\n\n"
                "When a completed tool call has output_path, read_file that path to recover "
                "the exact output. Re-run only the reads still needed before giving a verdict.\n\n"
                f"[CONTINUATION TASK]\n"
            )
            task = resume_prefix + task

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

        from agentica.model.defaults import model_display_label
        resolved_model_label = model_display_label(source_model) or str(source_model.id or "")

        run_id = str(uuid.uuid4())
        run = SubagentRun(
            run_id=run_id,
            subagent_type=config.type,
            parent_agent_id=parent_agent.agent_id,
            task_label=task[:50] + "..." if len(task) > 50 else task,
            task_description=task,
            started_at=datetime.now(),
            status="running",
            child_session_id=self._child_session_id(parent_agent.session_id, run_id),
            owner_user_id=parent_agent.user_id,
        )
        self.register(run)

        _parent_label = parent_agent.name or parent_agent.agent_id
        _model_note = f"profile {config.profile}" if config.profile else f"{config.model_tier} model"
        logger.chat(
            f"[spawn] {_parent_label} -> {config.type} subagent "
            f"({_model_note} {source_model.id}): "
            f"{task[:120]}{'...' if len(task) > 120 else ''}"
        )

        parent_tools = parent_agent.tools or []
        child_tools = self._select_child_tools(parent_tools, config)

        instructions_parts: List[str] = [config.system_prompt]

        # Structured handoff: default_handoff_mapper bundles parent identity,
        # condensed instructions, workspace summary, recent history and the
        # caller-supplied context string into one Markdown block. When
        # config.inherit_context is False we still emit the user-supplied
        # `context` arg via the mapper's extra_context slot, but skip the
        # parent-derived sections (instructions/workspace/history) so a
        # non-inheriting subagent stays isolated.
        handoff_ctx = default_handoff_mapper(
            parent_agent=parent_agent,
            task=task,
            extra_context=context or None,
        )
        if not config.inherit_context:
            handoff_ctx.parent_instructions = None
            handoff_ctx.parent_workspace_summary = None
            handoff_ctx.parent_history_excerpt = None
        instructions_parts.append("\n" + handoff_ctx.render())
        instructions_parts.append("\nBe direct and efficient. Complete the task and stop.")

        from agentica.agent import Agent
        from agentica.agent.config import PromptConfig, ToolConfig

        child_session_id = self._child_session_id(parent_agent.session_id, run_id)
        child_session_base_dir = self._child_session_base_dir(parent_agent)
        child_kwargs: Dict[str, Any] = dict(
            name=f"{parent_agent.name or 'agent'}_sub_{config.name}",
            model=self._clone_parent_model(source_model),
            instructions="\n".join(instructions_parts),
            tools=child_tools,
            session_id=child_session_id,
            session_base_dir=child_session_base_dir,
            user_id=parent_agent.user_id,
            work_dir=parent_agent.work_dir,
            prompt_config=PromptConfig(markdown=True),
            tool_config=ToolConfig(tool_call_limit=config.tool_call_limit),
            # The child faces the same flaky gateway as the parent, so it gets
            # the parent's resolved per-run budget rather than ``Agent``'s bare
            # default of 1. That default disables the Runner's mid-stream
            # re-issue outright (it is gated on ``_ms_attempt < budget - 1``),
            # which is why one malformed SSE frame used to kill a subagent run
            # that the parent would have survived.
            max_api_retry=parent_agent._run_max_api_retry,
            context={
                "_subagent_depth": depth,
                "_can_spawn_subagents": config.can_spawn_subagents,
            },
        )
        if config.inherit_workspace and parent_agent.workspace is not None:
            child_kwargs["workspace"] = parent_agent.workspace

        child = Agent(**child_kwargs)
        child._max_turns = config.max_turns
        child_transcript_path = str(child._session_log.path) if child._session_log is not None else ""
        run.transcript_path = child_transcript_path
        if child._session_log is not None:
            parent_run_id = (
                parent_agent.run_context.run_id
                if parent_agent.run_context is not None
                else parent_agent.run_id or ""
            )
            child._session_log._write_meta({
                "source": "subagent",
                "parent_session_id": parent_agent.session_id or "",
                "parent_run_id": str(parent_run_id or ""),
                "subagent_run_id": run_id,
            })

        # Wire arch_v5.md Phase 0 lineage so the child's RunContext records
        # who spawned it (used by Runner._run_impl to set parent_run_id +
        # RunSource.subagent on the child run). Read once by the Runner and
        # cleared after the run. Both attributes are declared on Agent
        # (run_context defaults to None when no run is active).
        if parent_agent.run_context is not None:
            child._parent_run_id = parent_agent.run_context.run_id
        elif parent_agent.run_id:
            child._parent_run_id = parent_agent.run_id

        start_time = time.time()
        child_usage_payload: Optional[Dict[str, Any]] = None
        # Shared mutable sink so we can recover partial output when the child
        # run is aborted by timeout / user cancel / unexpected exception.
        # Without this, ``final_content`` lives only inside ``_run_child_streaming``
        # and is silently discarded on interrupt — which is exactly why users
        # were seeing "task failed with no content" for long-running subagents.
        partial_sink: Dict[str, Any] = {"content": "", "tool_calls_summary": []}
        wrap_up_task: Optional[asyncio.Task] = None
        try:
            run_coro = self._run_child_streaming(
                parent_agent,
                child,
                task,
                run_id=run_id,
                child_session_id=child_session_id,
                output_sink=partial_sink,
                max_turns=config.max_turns,
                tool_call_limit=config.tool_call_limit,
            )
            if config.timeout > 0:
                wrap_up_task = asyncio.create_task(
                    self._wrap_up_after(child, wrap_up_delay(config.timeout))
                )
                stream_result = await asyncio.wait_for(run_coro, timeout=config.timeout)
            else:
                stream_result = await run_coro
        except asyncio.TimeoutError:
            elapsed = round(time.time() - start_time, 3)
            partial_content = partial_sink.get("content") or ""
            partial_tools = partial_sink.get("tool_calls_summary") or []
            logger.warning(
                "Subagent timed out after %ss (partial: %d chars, %d tool calls)",
                config.timeout, len(partial_content), len(partial_tools),
            )
            timeout_note = (
                f"[Subagent timed out after {config.timeout}s. "
                f"Partial output below reflects {len(partial_tools)} completed tool call(s).]"
            )
            content_out = (
                f"{timeout_note}\n\n{partial_content}" if partial_content else timeout_note
            )
            _, timeout_usage = _collect_child_usage(child)
            self.update_status(
                run_id=run_id,
                status="timeout",
                result=content_out,
                token_usage=timeout_usage,
                tool_calls_summary=partial_tools,
            )
            return {
                "status": "timeout",
                "error": f"Subagent timed out after {config.timeout} seconds",
                "agent_type": config.type,
                "subagent_name": config.name,
                "model": resolved_model_label,
                "model_tier": config.model_tier,
                "run_id": run_id,
                "child_session_id": child_session_id,
                "transcript_path": child_transcript_path,
                "content": content_out,
                "tool_calls_summary": partial_tools,
                "tool_count": len(partial_tools),
                "elapsed_seconds": elapsed,
                "execution_time": elapsed,
                "partial": True,
                "token_usage": timeout_usage,
                "next_action": (
                    f"Partial output above reflects the work completed before the "
                    f"{config.timeout}s timeout. Prefer synthesizing it directly. Only if the "
                    "task genuinely needs to run to completion may you resume it once via the "
                    f"task tool with resume_from_run_id={run_id!r} and a larger timeout "
                    f"(e.g. timeout={config.timeout * 2}); do not resume repeatedly."
                ),
            }
        except (asyncio.CancelledError, AgentCancelledError):
            # Distinguish two paths that both surface as CancelledError:
            #
            # 1. ``asyncio.wait_for`` fires its own cancel on timeout, and if
            #    the inner ``run_stream`` catches ``CancelledError`` and
            #    re-raises as ``AgentCancelledError`` (which it does), the
            #    ``TimeoutError`` branch above never sees it. We reroute to
            #    the timeout payload by checking elapsed time.
            #
            # 2. Real user Ctrl+C: propagate so the whole parent run tears
            #    down cleanly (but still persist partial output to registry).
            elapsed = round(time.time() - start_time, 3)
            partial_content = partial_sink.get("content") or ""
            partial_tools = partial_sink.get("tool_calls_summary") or []

            if config.timeout > 0 and elapsed >= config.timeout - 0.5:
                logger.warning(
                    "Subagent timed out after %ss via cancel path "
                    "(partial: %d chars, %d tool calls)",
                    config.timeout, len(partial_content), len(partial_tools),
                )
                timeout_note = (
                    f"[Subagent timed out after {config.timeout}s. "
                    f"Partial output below reflects {len(partial_tools)} completed tool call(s).]"
                )
                content_out = (
                    f"{timeout_note}\n\n{partial_content}" if partial_content else timeout_note
                )
                _, cancel_timeout_usage = _collect_child_usage(child)
                self.update_status(
                    run_id=run_id,
                    status="timeout",
                    result=content_out,
                    token_usage=cancel_timeout_usage,
                    tool_calls_summary=partial_tools,
                )
                return {
                    "status": "timeout",
                    "error": f"Subagent timed out after {config.timeout} seconds",
                    "agent_type": config.type,
                    "subagent_name": config.name,
                    "model": resolved_model_label,
                    "model_tier": config.model_tier,
                    "run_id": run_id,
                    "child_session_id": child_session_id,
                    "transcript_path": child_transcript_path,
                    "content": content_out,
                    "tool_calls_summary": partial_tools,
                    "tool_count": len(partial_tools),
                    "elapsed_seconds": elapsed,
                    "execution_time": elapsed,
                    "partial": True,
                    "token_usage": cancel_timeout_usage,
                    "next_action": (
                        f"Partial output above reflects the work completed before the "
                        f"{config.timeout}s timeout. Prefer synthesizing it directly. Only if "
                        "the task genuinely needs to run to completion may you resume it once "
                        f"via the task tool with resume_from_run_id={run_id!r} and a larger "
                        f"timeout (e.g. timeout={config.timeout * 2}); do not resume repeatedly."
                    ),
                }

            # Genuine cancel: persist partial + propagate.
            cancel_note = (
                f"[Subagent cancelled after {elapsed}s. "
                f"Partial output reflects {len(partial_tools)} completed tool call(s).]"
            )
            content_out = (
                f"{cancel_note}\n\n{partial_content}" if partial_content else cancel_note
            )
            _, cancel_usage = _collect_child_usage(child)
            self.update_status(
                run_id=run_id,
                status="cancelled",
                result=content_out,
                error="cancelled by user",
                token_usage=cancel_usage,
                tool_calls_summary=partial_tools,
            )
            raise
        except Exception as e:
            elapsed = round(time.time() - start_time, 3)
            partial_content = partial_sink.get("content") or ""
            partial_tools = partial_sink.get("tool_calls_summary") or []
            logger.error(f"Subagent execution failed: {e}")
            _, err_usage = _collect_child_usage(child)
            self.update_status(
                run_id=run_id,
                status="error",
                result=partial_content or None,
                error=str(e),
                token_usage=err_usage,
                tool_calls_summary=partial_tools,
            )
            return {
                "status": "error",
                "error": str(e),
                "agent_type": config.type,
                "subagent_name": config.name,
                "model": resolved_model_label,
                "model_tier": config.model_tier,
                "run_id": run_id,
                "child_session_id": child_session_id,
                "transcript_path": child_transcript_path,
                "content": partial_content,
                "tool_calls_summary": partial_tools,
                "tool_count": len(partial_tools),
                "elapsed_seconds": elapsed,
                "execution_time": elapsed,
                "partial": bool(partial_content or partial_tools),
                "token_usage": err_usage,
                "next_action": (
                    (
                        "Partial output above was recovered before the error. Prefer using it "
                        "directly. If the task must be completed you may resume it once via the "
                        f"task tool with resume_from_run_id={run_id!r}; do not retry repeatedly."
                    )
                    if partial_content or partial_tools else
                    (
                        "The subagent failed before producing any output. If this task is "
                        "essential you may retry once with a simpler description or a different "
                        "subagent_type; otherwise proceed without it."
                    )
                ),
            }
        finally:
            if wrap_up_task is not None:
                wrap_up_task.cancel()
            # Keep subagent spend in dedicated subagent trackers on the parent
            # agent/run_response instead of merging into parent_agent.model.usage
            # or parent_agent.model._cost_tracker: main and child often run
            # different models, so mixing their token/cache/request stats
            # corrupts turn usage displays and pricing. Budget guards still add
            # both trackers together.
            from agentica.agent.base import Agent
            from agentica.model.cost import CostTracker

            child_combined, child_usage_payload = _collect_child_usage(child)
            if child_combined is not None and isinstance(parent_agent, Agent):
                if parent_agent._subagent_cost_tracker is None:
                    parent_agent._subagent_cost_tracker = CostTracker()
                parent_agent._subagent_cost_tracker.merge(child_combined)
                if parent_agent.run_response is not None:
                    if parent_agent.run_response.subagent_cost_tracker is None:
                        parent_agent.run_response.subagent_cost_tracker = CostTracker()
                    parent_agent.run_response.subagent_cost_tracker.merge(child_combined)
            try:
                await child.close(include_browser=False)
            except Exception as e:
                logger.debug(f"Subagent tool cleanup failed: {e}")

        elapsed = round(time.time() - start_time, 3)
        raw_content = stream_result["content"]
        tool_calls_summary = stream_result["tool_calls_summary"]

        # Detect ``Runner`` graceful break (max_turns / tool_call_limit). When
        # this happens the run returns normally but ``break_reason`` is set on
        # the last RunResponse. Surface it as a first-class status so callers
        # know the answer was truncated by budget rather than by the model
        # declaring itself done.
        break_reason = None
        run_response = getattr(child, "run_response", None)
        if run_response is not None:
            break_reason = getattr(run_response, "break_reason", None)

        if break_reason:
            # ``break_reason`` from runner.py is a plain string like
            # "MAX_TURNS" / "TOOL_CALL_LIMIT". Normalise to lowercase status.
            reason_str = str(break_reason).lower()
            if "turn" in reason_str:
                status_out = "max_turns"
            elif "tool" in reason_str:
                status_out = "tool_call_limit"
            else:
                status_out = "truncated"
            note = (
                f"[Subagent stopped at {reason_str} limit after {len(tool_calls_summary)} "
                f"tool call(s). Output below is what was produced before the limit.]"
            )
            final_content = f"{note}\n\n{raw_content}" if raw_content else note
            self.update_status(
                run_id=run_id,
                status=status_out,
                result=final_content,
                token_usage=child_usage_payload,
                tool_calls_summary=tool_calls_summary,
            )
            return {
                "status": status_out,
                "error": f"stopped at {reason_str} limit",
                "content": final_content,
                "agent_type": config.type,
                "subagent_name": config.name,
                "model": resolved_model_label,
                "model_tier": config.model_tier,
                "run_id": run_id,
                "child_session_id": child_session_id,
                "transcript_path": child_transcript_path,
                "tool_calls_summary": tool_calls_summary,
                "tool_count": len(tool_calls_summary),
                "elapsed_seconds": elapsed,
                "execution_time": elapsed,
                "partial": True,
                "token_usage": child_usage_payload,
                "next_action": (
                    f"Partial output above was produced before the {reason_str} limit. Prefer "
                    "synthesizing it directly. Only if the task genuinely needs to finish may "
                    f"you resume it once via the task tool with resume_from_run_id={run_id!r} "
                    f"and a larger max_turns (e.g. {(config.max_turns or 100) * 2}); "
                    "do not resume repeatedly."
                ),
            }

        final_content = raw_content or "Subagent completed but returned no content."
        self.update_status(
            run_id=run_id,
            status="completed",
            result=final_content,
            token_usage=child_usage_payload,
            tool_calls_summary=tool_calls_summary,
        )

        logger.chat(
            f"[return] {config.type} subagent -> {parent_agent.name or parent_agent.agent_id}: "
            f"{(final_content or '')[:120]}{'...' if len(final_content or '') > 120 else ''}"
        )

        return {
            "status": "completed",
            "content": final_content,
            "agent_type": config.type,
            "subagent_name": config.name,
            "model": resolved_model_label,
            "model_tier": config.model_tier,
            "run_id": run_id,
            "child_session_id": child_session_id,
            "transcript_path": child_transcript_path,
            "tool_calls_summary": stream_result["tool_calls_summary"],
            "tool_count": len(stream_result["tool_calls_summary"]),
            "execution_time": elapsed,
            "token_usage": child_usage_payload,
        }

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
            max_concurrent: Max parallel subagents (default: MAX_CONCURRENT).

        Returns:
            List of result dicts in same order as input tasks.
        """
        sem = asyncio.Semaphore(max_concurrent or self.MAX_CONCURRENT)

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
