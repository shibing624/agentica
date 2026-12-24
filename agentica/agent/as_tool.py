# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Agent.as_tool() — wrap an Agent as a callable Function so it can
be used as a tool by another agent.

This is the *only* multi-agent surface area at the Agent level. Earlier "team"
machinery (transfer functions, has_team, get_transfer_prompt) has been removed
in favor of two clearer composition primitives:
  - ``Agent.as_tool()`` — orchestrator agent calls a worker agent as a tool
  - ``BuiltinTaskTool`` — explicit subagent runtime

SDK v2 enhancements (Phase 3B):
  - ``input_schema``: optional Pydantic ``BaseModel`` subclass to expose a
    structured JSON Schema to the orchestrator LLM and format validated fields
    into the child agent prompt.
  - ``propagate_cancel``: propagates parent ``RunState`` / task cancellation to
    the child clone (default ``True``).
  - ``propagate_usage``: merges child ``CostTracker`` spend into the parent's
    ``_subagent_cost_tracker`` and ``RunState.subagent_cost_tracker`` (default ``True``).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Dict, Optional, TYPE_CHECKING, Type

from pydantic import BaseModel

from agentica.tools.base import Function, normalize_tool_name, validate_tool_name
from agentica.tools.origin import ToolOrigin

if TYPE_CHECKING:
    from agentica.run.state import RunState

_CANCEL_POLL_INTERVAL_S = 0.02


def _serialize_content(content: Any) -> str:
    """Serialize agent response content to string.

    Handles Pydantic models, lists of Pydantic models, dicts, and plain values.
    """
    if isinstance(content, str):
        return content

    if hasattr(content, 'model_dump'):
        return json.dumps(content.model_dump(), ensure_ascii=False, default=str)

    if isinstance(content, (list, tuple)):
        items = [i.model_dump() if hasattr(i, 'model_dump') else i for i in content]
        return json.dumps(items, ensure_ascii=False, default=str)

    return json.dumps(content, ensure_ascii=False, default=str)


def _schema_from_model(input_schema: Type[BaseModel]) -> Dict[str, Any]:
    """Generate a clean LLM tool-calling JSON Schema object from a Pydantic model."""
    raw = input_schema.model_json_schema()
    schema: Dict[str, Any] = {
        "type": "object",
        "properties": raw.get("properties", {}),
        "required": raw.get("required", []),
    }
    if "$defs" in raw:
        schema["$defs"] = raw["$defs"]
    return schema


def _format_structured_input(model_instance: BaseModel) -> str:
    """Format validated Pydantic model fields into a readable prompt for the child agent."""
    data = model_instance.model_dump()
    lines = []
    for key, value in data.items():
        if isinstance(value, (dict, list)):
            rendered = json.dumps(value, ensure_ascii=False, default=str)
        else:
            rendered = str(value)
        lines.append(f"{key}: {rendered}")
    return "\n".join(lines)


def _tracker_has_usage(tracker: Any) -> bool:
    if tracker is None:
        return False
    return bool(
        getattr(tracker, "turns", 0) > 0
        or getattr(tracker, "total_cost_usd", 0.0) > 0
        or getattr(tracker, "model_usage", None)
    )


def _propagate_child_usage(
    clone: Any,
    response: Any,
    parent_state: Optional["RunState"],
    fallback_parent_agent: Optional[Any],
) -> None:
    """Merge child ``CostTracker`` spend into the parent agent and parent ``RunState``."""
    from agentica.model.cost import CostTracker

    combined = CostTracker()

    # Primary spend: prefer response.cost_tracker when populated, else clone.model._cost_tracker
    resp_tracker = getattr(response, "cost_tracker", None) if response is not None else None
    model_tracker = getattr(getattr(clone, "model", None), "_cost_tracker", None)
    primary = resp_tracker if _tracker_has_usage(resp_tracker) else model_tracker
    if _tracker_has_usage(primary):
        combined.merge(primary)

    # Nested subagent spend (e.g. orchestrator -> worker_a -> worker_b)
    resp_sub = getattr(response, "subagent_cost_tracker", None) if response is not None else None
    clone_sub = getattr(clone, "_subagent_cost_tracker", None)
    nested = resp_sub if _tracker_has_usage(resp_sub) else clone_sub
    if _tracker_has_usage(nested) and nested is not primary:
        combined.merge(nested)

    if not _tracker_has_usage(combined):
        return

    parent_agent = (
        getattr(parent_state, "_target_agent", None)
        if parent_state is not None
        else None
    ) or fallback_parent_agent

    parent_resp = None
    if parent_agent is not None:
        if getattr(parent_agent, "_subagent_cost_tracker", None) is None:
            parent_agent._subagent_cost_tracker = CostTracker()
        parent_agent._subagent_cost_tracker.merge(combined)

        parent_resp = getattr(parent_agent, "run_response", None)
        if parent_resp is not None:
            if getattr(parent_resp, "subagent_cost_tracker", None) is None:
                parent_resp.subagent_cost_tracker = CostTracker()
            parent_resp.subagent_cost_tracker.merge(combined)

    if parent_state is not None:
        state_tracker = getattr(parent_state, "subagent_cost_tracker", None)
        if state_tracker is None:
            state_tracker = CostTracker()
            setattr(parent_state, "subagent_cost_tracker", state_tracker)
        state_tracker.merge(combined)

        state_resp = getattr(parent_state, "run_response", None)
        if state_resp is not None and state_resp is not parent_resp:
            if getattr(state_resp, "subagent_cost_tracker", None) is None:
                state_resp.subagent_cost_tracker = CostTracker()
            state_resp.subagent_cost_tracker.merge(combined)


async def _run_clone_with_cancel_propagation(
    clone: Any,
    prompt: str,
    parent_state: Optional["RunState"],
) -> Any:
    """Execute ``clone.run(prompt)`` while propagating parent ``RunState`` / task cancellation."""
    from agentica.run.response import AgentCancelledError

    if parent_state is None:
        try:
            return await clone.run(prompt)
        except asyncio.CancelledError:
            cancel_fn = getattr(clone, "cancel", None)
            if callable(cancel_fn):
                cancel_fn()
            raise

    if parent_state.is_cancelled():
        cancel_fn = getattr(clone, "cancel", None)
        if callable(cancel_fn):
            cancel_fn()
        raise AgentCancelledError("Parent run cancelled before sub-agent tool execution.")

    child_task = asyncio.create_task(clone.run(prompt))
    cancelled_by_parent = False

    async def _watch_parent() -> None:
        nonlocal cancelled_by_parent
        while not child_task.done():
            if parent_state.is_cancelled():
                cancelled_by_parent = True
                cancel_fn = getattr(clone, "cancel", None)
                if callable(cancel_fn):
                    cancel_fn()
                if not child_task.done():
                    child_task.cancel()
                return
            await asyncio.sleep(_CANCEL_POLL_INTERVAL_S)

    watcher = asyncio.create_task(_watch_parent())
    try:
        return await child_task
    except asyncio.CancelledError:
        cancel_fn = getattr(clone, "cancel", None)
        if callable(cancel_fn):
            cancel_fn()
        if not child_task.done():
            child_task.cancel()
            try:
                await child_task
            except (asyncio.CancelledError, AgentCancelledError):
                pass
        if cancelled_by_parent or parent_state.is_cancelled():
            raise AgentCancelledError("Parent run cancelled during sub-agent tool execution.") from None
        raise
    finally:
        if not watcher.done():
            watcher.cancel()
            try:
                await watcher
            except asyncio.CancelledError:
                pass


class AsToolMixin:
    """Mixin exposing ``as_tool()`` on Agent."""

    def as_tool(
        self,
        tool_name: Optional[str] = None,
        tool_description: Optional[str] = None,
        custom_output_extractor: Optional[Callable] = None,
        input_schema: Optional[Type[BaseModel]] = None,
        propagate_cancel: bool = True,
        propagate_usage: bool = True,
    ) -> Function:
        """Convert this Agent to a Function that can be used by other agents.

        Args:
            tool_name: Tool name. Defaults to snake_case of agent name or 'agent_{id}'.
            tool_description: Tool description. Defaults to description or role.
            custom_output_extractor: Optional callable to extract output from RunResponse.
            input_schema: Optional Pydantic ``BaseModel`` subclass defining structured
                tool parameters. When provided, its JSON Schema is exposed to the
                calling LLM and validated fields are formatted into the child prompt.
            propagate_cancel: If True (default), cancelling the parent ``RunState``
                or task cancels the child clone.
            propagate_usage: If True (default), merges the child's ``CostTracker``
                spend into the parent agent's ``_subagent_cost_tracker`` and the
                active parent ``RunState.subagent_cost_tracker``.

        Returns:
            A Function instance that wraps this agent.
        """
        if input_schema is not None and not (
            isinstance(input_schema, type) and issubclass(input_schema, BaseModel)
        ):
            raise TypeError(
                f"input_schema must be a Pydantic BaseModel subclass, got {input_schema!r}"
            )

        if tool_name:
            # Explicit user input — strict validate so a typo fails fast
            # instead of silently being mangled.
            validate_tool_name(tool_name)
            name = tool_name
        elif self.name:
            name = normalize_tool_name(self.name)
        else:
            name = f"agent_{self.agent_id[:8]}"

        description = (
            tool_description
            or self.description
            or self.prompt_config.role
            or f"Run the {name} agent."
        )

        agent_self = self
        fn_holder: list[Optional[Function]] = [None]

        async def _execute_prompt(prompt: str) -> str:
            from agentica.run.state import get_current_run_state

            parent_state = get_current_run_state()
            clone = agent_self.clone()
            response = None
            try:
                if propagate_cancel:
                    response = await _run_clone_with_cancel_propagation(
                        clone, prompt, parent_state
                    )
                else:
                    response = await clone.run(prompt)
            finally:
                if propagate_usage:
                    fallback_parent = (
                        fn_holder[0]._agent if fn_holder[0] is not None else None
                    )
                    _propagate_child_usage(
                        clone, response, parent_state, fallback_parent
                    )

            if custom_output_extractor and response:
                return custom_output_extractor(response)

            if response and response.content:
                return _serialize_content(response.content)
            return "No response from agent."

        if input_schema is not None:
            schema = _schema_from_model(input_schema)

            async def structured_entrypoint(**kwargs: Any) -> str:
                """Run the agent with structured validated input and return the response."""
                validated = input_schema.model_validate(kwargs)
                prompt = _format_structured_input(validated)
                return await _execute_prompt(prompt)

            fn = Function(
                name=name,
                description=description,
                parameters=schema,
                parameters_override=schema,
                entrypoint=structured_entrypoint,
                origin=ToolOrigin(
                    type="agent",
                    agent_name=self.name,
                    source_tool_name=name,
                ),
            )
            fn_holder[0] = fn
            return fn

        async def agent_entrypoint(message: str) -> str:
            """Run the agent with the given message and return the response."""
            return await _execute_prompt(message)

        fn = Function(
            name=name,
            description=description,
            entrypoint=agent_entrypoint,
            origin=ToolOrigin(
                type="agent",
                agent_name=self.name,
                source_tool_name=name,
            ),
        )
        fn_holder[0] = fn
        return fn
