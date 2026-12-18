# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: BuiltinTaskTool — thin LLM-facing adapter over ``SubagentRegistry.spawn()``.

The real subagent runtime (model cloning, tool inheritance + filtering, depth
limit, registry tracking, event streaming, usage merge, timeout) lives in
``agentica.subagents.runtime.SubagentRegistry``. This tool only:

  1. Renders the user-facing system prompt (the available subagent table).
  2. Starts, steers, queries and stops the bound parent's subagents.
  3. JSON-serializes the registry's structured result for the LLM.
"""
import json
import re
from textwrap import dedent
from typing import Optional, Dict, Any, TYPE_CHECKING

from agentica.compression.tool_result_storage import (
    DEFAULT_MAX_RESULT_SIZE_CHARS,
    PREVIEW_CHARS,
    can_agent_recover_spill,
    content_spill_id,
    maybe_persist_agent_result,
)
from agentica.tools.base import Tool

if TYPE_CHECKING:
    from agentica.agent import Agent
    from agentica.model.base import Model


DEFAULT_TASK_ROLE = "worker"


class BuiltinTaskTool(Tool):
    """LLM-facing wrapper around the subagent runtime.

    Subagent execution itself is implemented by ``SubagentRegistry.spawn()`` —
    this class is intentionally a thin adapter so there is exactly one place to
    fix subagent behavior.

    Available types come from package, user, and project Markdown definitions.
    """

    # Note the leading backslash: without it the first line carries no indent,
    # ``dedent`` finds a common prefix of "" and leaves every other line indented
    # by 4 spaces — which markdown renders as a code block and which splits the
    # substituted subagent table from its header row.
    TASK_SYSTEM_PROMPT_TEMPLATE = dedent("""\
    ## task Tool (Subagent Spawner)

    `worker` (default) inherits delegable tools including MCP. Its model tier
    does not change its permissions. It gets a brief handoff, not the full conversation.
    Choose subagent_type="explore" for lightweight read-only repository searches;
    `code` and `research` are also read-only.
    For a simple lookup in a known file, look there yourself.

    {subagent_table}

    Choose model_tier for each assignment, not the whole query. Follow explicit
    user model choices first. Otherwise, even in a complex project:
    - For well-defined, low-risk work with a verifiable result (routine MCP reads,
      format conversion, running existing checks), explicitly pass model_tier="auxiliary".
    - For complex reasoning, debugging, consequential edits or uncertain scope,
      keep the default current main model. Verify weak results yourself or start
      a new main-model worker for unresolved work. Resuming keeps the original model.
    Example mixed batch:
    - task(description="Collect metrics", prompt="Fetch daily totals via MCP and return raw counts.", model_tier="auxiliary")
    - task(description="Diagnose data loss", prompt="Trace concurrent writes and propose a safe fix.", model_tier="main")

    When asked for multiple agents, plan the requested split, then launch
    independent tasks in the same turn. Give each a self-contained goal, inputs,
    ownership (files or scope), shared constraints and expected evidence.
    Workers share the parent's default cwd and cannot call `worktree` themselves:
    for parallel or multi-feature edits, create one worktree per track first via
    `worktree(action="new", name=...)` and instruct each worker to pass that path
    as `work_dir` (`path` for file-search tools), or assign disjoint files and
    serialize conflicts. Keep integration, verification, correctness
    judgements, commits and delivery with the parent.

    - Independent tasks run in parallel, up to {limit} at a time across foreground,
      background and resumed work in this session. Extra work queues.
    - Check unavailable_tools for missing dependencies. A missing source is not
      evidence of no results. Once delegated, do not duplicate that work yourself.
    - Omit timeout unless a deadline is required. Workers have no default wall-clock
      limit; a positive task timeout stops execution. For timed roles you may only
      extend the limit. The timeout on get_task_result only limits the wait.
    - Use parallel foreground calls when you need all results together. Use
      background=True to continue other work or steer. Submission is not completion.
      Only the user or the session's dedicated reviewer can approve actions.
      Keep this turn open if background workers may need approval.
      Follow up or redirect with send_input(agent_id, message). An idle agent resumes
      its own history. Each execution gets a distinct run_id.
    - Inspect progress with get_task_result(agent_id), or wait=True when blocked.
      Check continued_by_run_id for a correction delivered to the following run.
      Use partial evidence and output_path locators before asking for more work.
      Stop unneeded work with stop_task. The command wait tool is unrelated.""")

    def __init__(self, auxiliary_model: Optional["Model"] = None):
        """
        Args:
            auxiliary_model: Model used by ``model_tier="auxiliary"`` subagents
                spawned through this tool. When ``None`` (default) the parent
                agent's ``resolve_auxiliary_model("task")`` decides.
        """
        super().__init__(name="builtin_task_tool")
        self._auxiliary_model = auxiliary_model
        self._parent_agent: Optional["Agent"] = None
        # Independent dispatch can overlap. The child's calls have their own approval checks.
        self.register(self.task, concurrency_safe=True)
        # Keep waits in model order with sends and stops, outside the parallel batch.
        self.register(self.get_task_result, is_read_only=True)
        self.functions["get_task_result"].manages_own_timeout = True
        self.register(self.send_input)
        self.register(self.stop_task)
        task_fn = self.functions["task"]
        task_fn.manages_own_timeout = True
        task_fn.process_entrypoint()
        task_fn.parameters["properties"]["model_tier"]["enum"] = ["auxiliary", "main"]
        task_fn.skip_entrypoint_processing = True

    def _build_subagent_table(self) -> str:
        """Build a markdown table of available subagent types with their model tier."""
        from agentica.subagents import get_available_subagent_types

        lines = [
            "| Type | Name | Model | Timeout | Description |",
            "|------|------|-------|---------|-------------|",
        ]
        for st in get_available_subagent_types():
            desc_clean = " ".join(st["description"].split())
            desc = desc_clean[:200] + ("..." if len(desc_clean) > 200 else "")
            timeout = f"{st['timeout']}s" if st["timeout"] else "none"
            model = f"profile: {st['profile']}" if st.get("profile") else st["model_tier"]
            lines.append(
                f"| `{st['type']}` | {st['name']} | {model} | {timeout} | {desc} |"
            )
        return "\n".join(lines)

    def get_system_prompt(self) -> Optional[str]:
        """Render the available subagent types into the system prompt.

        Regenerated each call so newly registered custom subagents show up.
        """
        from agentica.agent.config import ToolConfig

        config = self._parent_agent.tool_config if self._parent_agent else ToolConfig
        return self.TASK_SYSTEM_PROMPT_TEMPLATE.format(
            limit=config.max_concurrent_subagents,
            subagent_table=self._build_subagent_table(),
        )

    def set_parent_agent(self, agent: "Agent") -> None:
        """Bind to the parent agent so ``task()`` can spawn through the registry."""
        self._parent_agent = agent

    def _can_recover_spill(self) -> bool:
        """Whether this session has a tool that can read a spilled file back.

        ``maybe_persist_result`` writes ``Use read_file ... for the rest`` only
        when the caller says it is recoverable; an IM or otherwise
        tool-restricted session must get a truncation instead.
        """
        return can_agent_recover_spill(self._parent_agent)

    async def send_input(self, agent_id: str, message: str, fc=None) -> str:
        """Redirect a running subagent or wake it with a follow-up. Returns a receipt, not an answer.

        Args:
            agent_id: Stable child ID returned by task.
            message: New guidance or follow-up question, without repeating the old task.
        """
        from agentica.subagents import SubagentRegistry

        receipt = await SubagentRegistry().send_input(
            self._parent_agent, agent_id, message, parent_call_id=fc.call_id if fc else None,
        )
        return json.dumps(receipt, ensure_ascii=False)

    async def stop_task(self, agent_id: str, run_id: Optional[str] = None) -> str:
        """Stop the current execution or a specified run without deleting its context.

        Args:
            agent_id: Stable child ID returned by task.
            run_id: Specific execution to stop; omit for the current execution.
        """
        from agentica.subagents import SubagentRegistry

        return json.dumps(SubagentRegistry().stop_task(self._parent_agent, agent_id, run_id), ensure_ascii=False)

    async def get_task_result(self, agent_id: str, run_id: Optional[str] = None,
                              wait: bool = False, timeout: int = 300) -> str:
        """Read progress or results for this subagent's current/latest run or a specified run.

        wait=True waits up to timeout seconds for completion or a new important report.
        A wait timeout does not stop work. Follow continued_by_run_id for late corrections.

        Args:
            agent_id: Stable child ID returned by task.
            run_id: Specific execution to inspect; omit for the current or latest one.
            wait: Wait for a report or completion rather than taking a snapshot.
            timeout: Maximum seconds to wait (default 300).
        """
        from agentica.subagents import SubagentRegistry

        parent = self._parent_agent
        payload = await SubagentRegistry().get_task_result(parent, agent_id, run_id, wait, timeout)
        if "tool_calls_summary" in payload:
            payload["tool_calls_summary"] = self._display_tool_calls(payload["tool_calls_summary"])
        if len(payload.get("result", "")) > DEFAULT_MAX_RESULT_SIZE_CHARS:
            payload["result"] = maybe_persist_agent_result(
                parent, "get_task_result", f"{payload['run_id']}-result", payload["result"],
            )
        if len(payload.get("latest_report") or "") > DEFAULT_MAX_RESULT_SIZE_CHARS:
            payload["latest_report"] = maybe_persist_agent_result(
                parent,
                "get_task_result",
                content_spill_id(f"{payload['run_id']}-report", payload["latest_report"]),
                payload["latest_report"],
            )
        if isinstance(payload.get("reports"), list) and payload["reports"]:
            bounded_reports = [
                maybe_persist_agent_result(
                    parent,
                    "get_task_result",
                    content_spill_id(f"{payload['run_id']}-report", report),
                    report,
                )
                if isinstance(report, str) and len(report) > DEFAULT_MAX_RESULT_SIZE_CHARS
                else report
                for report in payload["reports"]
            ]
            total_chars = sum(len(r) for r in bounded_reports if isinstance(r, str))
            if total_chars > DEFAULT_MAX_RESULT_SIZE_CHARS:
                by_size = sorted(
                    (i for i, r in enumerate(bounded_reports) if isinstance(r, str) and len(r) > PREVIEW_CHARS),
                    key=lambda i: len(bounded_reports[i]),
                    reverse=True,
                )
                for idx in by_size:
                    if total_chars <= DEFAULT_MAX_RESULT_SIZE_CHARS:
                        break
                    orig = bounded_reports[idx]
                    shrunk = maybe_persist_agent_result(
                        parent,
                        "get_task_result",
                        content_spill_id(f"{payload['run_id']}-report", orig),
                        orig,
                        max_result_size_chars=PREVIEW_CHARS,
                    )
                    bounded_reports[idx] = shrunk
                    total_chars -= len(orig) - len(shrunk)
            payload["reports"] = bounded_reports
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _display_tool_calls(summary: Any) -> Any:
        """Keep parent-facing tool locators without replaying raw arguments."""
        if not isinstance(summary, list):
            return []
        return [
            {
                k: v
                for k, v in {
                    "name": item.get("name", ""),
                    "info": item.get("info", ""),
                    "output_path": item.get("output_path"),
                }.items()
                if v
            }
            for item in summary
            if isinstance(item, dict)
        ]

    def model_label_for(self, tool_args: Optional[dict] = None) -> Optional[str]:
        """Which model the subagent this call would spawn actually runs.

        Mirrors ``SubagentRegistry.spawn``'s tier selection exactly: a type
        declared ``model_tier: main`` runs the parent's own model, everything
        else runs the auxiliary model this tool was handed (or the parent's
        ``resolve_auxiliary_model("task")``). The user is told because "task"
        on its own does not say whether the work went to the cheap model or
        back to the main one.
        """
        from agentica.model.defaults import model_display_label
        from agentica.subagents import get_subagent_config

        args = tool_args or {}
        agent_type = str(args.get("subagent_type") or DEFAULT_TASK_ROLE).strip().lower()
        config = get_subagent_config(agent_type)
        if config is not None and config.profile:
            from agentica.subagents.runtime import profile_model

            return model_display_label(profile_model(config.profile)) or f"profile: {config.profile}"
        # An unknown type is refused by spawn() anyway; label the tier it would
        # have resolved to so the call line does not go blank with the error.
        explicit_tier = str(args.get("model_tier") or "").strip().lower()
        tier = explicit_tier if explicit_tier in ("auxiliary", "main") else (config.model_tier if config is not None else "auxiliary")
        if tier == "main":
            return model_display_label(self._parent_agent.model if self._parent_agent is not None else None)
        auxiliary = self._auxiliary_model
        if auxiliary is None and self._parent_agent is not None:
            auxiliary = self._parent_agent.resolve_auxiliary_model("task")
        return model_display_label(auxiliary)

    def clone(self) -> "BuiltinTaskTool":
        """Fresh instance so each agent owns its ``_parent_agent`` slot.

        Preserves the source's exposed ``functions`` keys so registry-side
        function filtering survives Agent re-cloning. ``task`` is on
        ``SubagentRegistry.BLOCKED_TOOLS`` so child agents normally do not
        inherit this tool at all, but the symmetry is worth keeping.
        """
        from collections import OrderedDict
        new = BuiltinTaskTool(auxiliary_model=self._auxiliary_model)
        if set(new.functions) != set(self.functions):
            new.functions = OrderedDict(
                (name, new.functions[name])
                for name in self.functions
                if name in new.functions
            )
        return new

    def clone_for_background(self) -> "BuiltinTaskTool":
        """Return a fresh BuiltinTaskTool for a background subagent."""
        return self.clone()

    async def task(
        self,
        description: str,
        prompt: str,
        subagent_type: str = DEFAULT_TASK_ROLE,
        timeout: Optional[int] = None,
        max_turns: Optional[int] = None,
        background: bool = False,
        model_tier: Optional[str] = None,
        fc=None,  # FunctionCall injection; not an LLM argument.
    ) -> str:
        """Delegate an independent assignment. Set model_tier per the "task Tool" section before calling.

        Args:
            description: Short (3-5 word) label for this task, shown to the user.
            prompt: Self-contained assignment with goal, constraints, files or scope owned, and verification expected. The child does not share the full conversation.
            subagent_type: Subagent type id (default "worker"). Use "worker" for edits/tests/MCP, "explore" for read-only repo search, "code" for call-graph/flow analysis, "research" for external web/docs synthesis.
            timeout: Execution deadline in seconds. Omit for the role default (worker: no wall-clock limit). A positive value sets a deadline for an unbounded role or extends a finite one.
            max_turns: ReAct turn budget; defaults to the type's own (100-200). Pass only to raise it, e.g. when resuming.
            background: Return agent_id and run_id immediately so you can keep working.
            model_tier: Explicitly set "auxiliary" for routine, low-risk, verifiable work. Use "main" (worker default) for difficult or uncertain work. A pinned profile takes precedence.
        """
        if self._parent_agent is None:
            return json.dumps({
                "success": False,
                "error": "task tool is not bound to a parent agent.",
            }, ensure_ascii=False)

        from agentica.subagents import SubagentRegistry, get_subagent_config

        tier_override = (
            model_tier.strip().lower()
            if isinstance(model_tier, str) and model_tier.strip().lower() in ("auxiliary", "main")
            else None
        )
        # Don't let guessed small budgets shorten a finite default. A zero
        # timeout means no deadline unless the caller explicitly supplies one.
        config = get_subagent_config(subagent_type)
        if max_turns is not None and config is not None and max_turns < config.max_turns:
            max_turns = None
        if timeout is not None and config is not None and timeout < config.timeout:
            timeout = None
        result = await SubagentRegistry().spawn(
            parent_agent=self._parent_agent,
            task=prompt,
            agent_type=subagent_type,
            auxiliary_model_override=self._auxiliary_model,
            timeout_override=timeout,
            max_turns_override=max_turns,
            background=background,
            model_tier_override=tier_override,  # type: ignore[arg-type]
            parent_call_id=fc.call_id if fc else None,
            label=description,
        )

        status = result.get("status", "error")
        if status in ("queued", "running"):
            return json.dumps(dict(result, success=True), ensure_ascii=False)
        if len(result.get("content") or "") > DEFAULT_MAX_RESULT_SIZE_CHARS:
            result["content"] = maybe_persist_agent_result(
                self._parent_agent,
                "task",
                f"{result.get('run_id') or 'subagent'}-result",
                result["content"],
            )
        # ``completed`` = clean success. ``timeout`` / ``max_turns`` /
        # ``tool_call_limit`` / ``truncated`` = the subagent got interrupted
        # by a budget limit but still produced partial output that the caller
        # should see. We surface those as ``success=false`` (so the parent
        # model knows the task did not finish cleanly) but include ``result``,
        # ``tool_calls_summary`` and ``partial=true`` so the parent can still
        # use whatever work was done. Only genuine ``error`` / ``cancelled``
        # states drop into the bare error payload.
        metadata = {k: result[k] for k in ("profile", "timeout", "max_turns", "unavailable_tools") if k in result}
        if status == "completed":
            payload: Dict[str, Any] = {
                **metadata,
                "success": True,
                "agent_id": result.get("agent_id"),
                "status": status,
                "subagent_type": result["agent_type"],
                "subagent_name": result.get("subagent_name", result["agent_type"]),
                "model": result.get("model", ""),
                "model_tier": result.get("model_tier", ""),
                "result": result["content"],
                "tool_calls_summary": self._display_tool_calls(result.get("tool_calls_summary", [])),
                "execution_time": result.get("execution_time", 0.0),
                "tool_count": result.get("tool_count", 0),
            }
            if result.get("run_id"):
                payload["run_id"] = result["run_id"]
            if result.get("child_session_id"):
                payload["child_session_id"] = result["child_session_id"]
            if result.get("transcript_path"):
                payload["transcript_path"] = result["transcript_path"]
            if result.get("token_usage"):
                payload["token_usage"] = result["token_usage"]
            return json.dumps(payload, ensure_ascii=False, indent=2)

        if status in ("timeout", "max_turns", "tool_call_limit", "truncated"):
            partial_payload: Dict[str, Any] = {
                **metadata,
                "success": False,
                "agent_id": result.get("agent_id"),
                "status": status,
                "partial": True,
                "error": result.get("error", f"Subagent stopped due to {status}."),
                "subagent_type": result.get("agent_type", subagent_type),
                "subagent_name": result.get("subagent_name", subagent_type),
                "model": result.get("model", ""),
                "model_tier": result.get("model_tier", ""),
                "result": result.get("content", ""),
                "tool_calls_summary": self._display_tool_calls(result.get("tool_calls_summary", [])),
                "tool_count": result.get("tool_count", 0),
                "execution_time": result.get("execution_time", result.get("elapsed_seconds", 0.0)),
                # ``run_id`` + ``next_action`` are how the parent Agent's ReAct
                # loop learns it can resume this task instead of restarting.
                "run_id": result.get("run_id"),
                "child_session_id": result.get("child_session_id"),
                "transcript_path": result.get("transcript_path"),
                "next_action": result.get("next_action"),
                "description": description[:300],
            }
            if result.get("token_usage"):
                partial_payload["token_usage"] = result["token_usage"]
            return json.dumps(partial_payload, ensure_ascii=False, indent=2)

        # Genuine failure: still surface partial content if any was recovered
        # (e.g. exception mid-stream), otherwise fall back to bare error.
        payload: Dict[str, Any] = {
            **metadata,
            "success": False,
            "agent_id": result.get("agent_id"),
            "status": status,
            "error": result.get("error", "Subagent failed without an error message."),
            "subagent_type": result.get("agent_type", subagent_type),
            "model": result.get("model", ""),
            "model_tier": result.get("model_tier", ""),
            "run_id": result.get("run_id"),
            "child_session_id": result.get("child_session_id"),
            "transcript_path": result.get("transcript_path"),
            "next_action": result.get("next_action"),
            "description": description[:300],
        }
        partial_content = result.get("content") or ""
        if partial_content:
            payload["result"] = partial_content
            payload["partial"] = True
            payload["tool_calls_summary"] = self._display_tool_calls(result.get("tool_calls_summary", []))
        if result.get("token_usage"):
            payload["token_usage"] = result["token_usage"]
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @staticmethod
    def _format_tool_brief(tool_name: str, tool_args, content=None) -> str:
        """Format a one-line summary of a subagent tool call for CLI rendering.

        Used by ``SubagentRegistry._run_child_streaming`` to label each
        ``ToolCallStarted`` / ``ToolCallCompleted`` event the subagent emits.
        """
        if isinstance(tool_args, str):
            try:
                tool_args = json.loads(tool_args)
            except (json.JSONDecodeError, TypeError):
                tool_args = {}
        if not isinstance(tool_args, dict):
            tool_args = {}

        if tool_name == "read_file":
            fp = tool_args.get("file_path", "")
            if fp:
                fname = fp.rsplit("/", 1)[-1] if "/" in fp else fp
                lines = ""
                if tool_args.get("offset") or tool_args.get("limit"):
                    start = (tool_args.get("offset", 0) or 0) + 1
                    end = start + (tool_args.get("limit", 500) or 500) - 1
                    lines = f" (L{start}-{end})"
                if content:
                    line_count = str(content).count("\n") + 1
                    return f"Read {line_count} line(s) from {fname}"
                return f"{fname}{lines}"
        elif tool_name in ("grep", "search_content"):
            pattern = tool_args.get("pattern", "")
            if content and isinstance(content, str):
                match_count = content.count("\n") + 1 if content.strip() else 0
                return f'Found {match_count} match(es) for "{pattern[:40]}"'
            return f'"{pattern[:40]}"'
        elif tool_name in ("glob", "search_file"):
            pattern = tool_args.get("pattern", "")
            return f"pattern: {pattern}"
        elif tool_name == "execute":
            cmd = tool_args.get("command", "")
            return cmd[:80] + ("..." if len(cmd) > 80 else "")
        elif tool_name == "write_file":
            fp = tool_args.get("file_path", "")
            return fp.rsplit("/", 1)[-1] if "/" in fp else fp
        elif tool_name == "apply_patch":
            patch = str(tool_args.get("patch", ""))
            count = len(re.findall(
                r"^\*\*\* (?:Add|Update|Delete) File: ", patch, re.MULTILINE
            ))
            return f"{count} {'file' if count == 1 else 'files'}"
        elif tool_name == "web_search":
            queries = tool_args.get("queries", "")
            if isinstance(queries, list):
                return ", ".join(str(q)[:30] for q in queries[:2])
            return str(queries)[:60]
        elif tool_name == "fetch_url":
            url = tool_args.get("url", "")
            return url[:60] + ("..." if len(url) > 60 else "")

        for k, v in tool_args.items():
            return f"{k}={str(v)[:50]}"
        return ""
