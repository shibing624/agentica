# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Coding agent and DeepAgent preset factories (SDK v2 Phase 3C).

Transparent, AI-Agent-First factories composed directly from SDK v2 primitives:
``Agent``, ``agentica.llm.create_model``, ``agentica.toolsets``,
``agentica.middleware``, and ``agentica.sandbox``.
"""

from __future__ import annotations

import os
from typing import Any, Callable, List, Optional, Sequence, Union

from agentica.agent.base import Agent
from agentica.agent.config import PromptConfig, SandboxConfig
from agentica.agent.deep import DeepAgent
from agentica.agent.permissions import sandbox_should_be_enabled
from agentica.llm import Model, create_model
from agentica.middleware import (
    ApprovalHandler,
    CompactionMiddleware,
    EvolutionMiddleware,
    GitSnapshotMiddleware,
    MemoryMiddleware,
    Middleware,
    PermissionMiddleware,
    PermissionPolicy,
    validate_permission_mode,
)
from agentica.sandbox import SandboxPolicy
from agentica.toolsets import (
    FileToolset,
    MemoryToolset,
    ShellToolset,
    SkillToolset,
    SubagentToolset,
    TodoToolset,
    VisionToolset,
    WebToolset,
)


def _resolve_preset_model(model: Optional[Union[Model, str]]) -> Model:
    """Resolve a ``Model`` instance, ``"provider:model_id"`` string, or default model."""
    if model is None:
        from agentica.model.defaults import create_default_model

        return create_default_model()
    return create_model(model)


def _resolve_sandbox_policy(
    *,
    permission: PermissionPolicy,
    work_dir: str,
    os_sandbox: bool,
    sandbox_policy: Optional[Union[SandboxPolicy, SandboxConfig]],
) -> SandboxConfig:
    """Validate and resolve a single shared ``SandboxConfig`` for toolsets + middleware."""
    if sandbox_policy is not None and os_sandbox:
        raise ValueError(
            "Conflicting sandbox arguments: pass either 'sandbox_policy' or "
            "'os_sandbox=True', not both. Set os_sandbox directly on SandboxPolicy."
        )

    if sandbox_policy is not None:
        if isinstance(sandbox_policy, SandboxPolicy):
            return sandbox_policy.to_sandbox_config()
        if isinstance(sandbox_policy, SandboxConfig):
            return sandbox_policy
        raise TypeError(
            f"sandbox_policy must be a SandboxPolicy or SandboxConfig, "
            f"got {type(sandbox_policy).__name__}"
        )

    return SandboxPolicy(
        enabled=sandbox_should_be_enabled(permission) or bool(os_sandbox),
        writable_dirs=[work_dir],
        os_sandbox=bool(os_sandbox),
    ).to_sandbox_config()


def _reject_conflicting_agent_kwargs(
    agent_kwargs: dict[str, Any],
    *,
    preset_name: str,
    forbidden: dict[str, str],
) -> None:
    """Fail loud if caller passes kwargs that conflict with explicit preset parameters."""
    for key, guidance in forbidden.items():
        if key in agent_kwargs:
            raise ValueError(f"{preset_name}() received conflicting kwarg {key!r}: {guidance}")


def coding_agent(
    model: Optional[Union[Model, str]] = None,
    *,
    work_dir: Optional[str] = None,
    workspace: Optional[Union[Any, str]] = None,
    name: Optional[str] = None,
    instructions: Optional[Union[str, List[str], Callable]] = None,
    permission: PermissionPolicy = "auto",
    os_sandbox: bool = False,
    sandbox_policy: Optional[Union[SandboxPolicy, SandboxConfig]] = None,
    approval_handler: Optional[ApprovalHandler] = None,
    include_web: bool = True,
    include_vision: bool = True,
    include_subagents: bool = True,
    include_skills: bool = True,
    include_memory: bool = False,
    include_evolution: bool = False,
    extra_tools: Optional[Sequence[Any]] = None,
    extra_middleware: Optional[Sequence[Middleware]] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    **agent_kwargs: Any,
) -> Agent:
    """Create a coding-ready ``Agent`` transparently composed from SDK v2 primitives.

    Mounts:
    - Toolsets: ``FileToolset``, ``ShellToolset``, ``TodoToolset``, and optionally
      ``WebToolset``, ``VisionToolset``, ``SubagentToolset``, ``SkillToolset``,
      ``MemoryToolset``, plus ``extra_tools``.
    - Middleware: ``CompactionMiddleware``, ``PermissionMiddleware``,
      ``GitSnapshotMiddleware``, and optionally ``MemoryMiddleware``,
      ``EvolutionMiddleware``, plus ``extra_middleware``.

    Unlike legacy ``DeepAgent``, plain ``coding_agent()`` does NOT implicitly read
    or write ``~/.agentica/workspace`` unless ``workspace`` is passed or
    ``include_memory=True`` / ``include_evolution=True``.
    """
    validate_permission_mode(permission)
    _reject_conflicting_agent_kwargs(
        agent_kwargs,
        preset_name="coding_agent",
        forbidden={
            "tools": "pass additional tools via 'extra_tools=' instead.",
            "middleware": "pass additional middleware via 'extra_middleware=' instead.",
            "permission_mode": "use 'permission=' instead.",
            "sandbox_config": "use 'sandbox_policy=' instead.",
            "tool_config": (
                "coding_agent() configures CompactionMiddleware and PermissionMiddleware "
                "on tool_config; pass custom middleware via 'extra_middleware=' instead."
            ),
        },
    )
    if approval_handler is not None and "approve" in agent_kwargs:
        raise ValueError(
            "coding_agent() received both 'approval_handler' and 'approve'; "
            "pass only 'approval_handler'."
        )

    resolved_model = _resolve_preset_model(model)
    resolved_work_dir = os.path.abspath(work_dir) if work_dir else os.getcwd()
    resolved_sandbox_cfg = _resolve_sandbox_policy(
        permission=permission,
        work_dir=resolved_work_dir,
        os_sandbox=os_sandbox,
        sandbox_policy=sandbox_policy,
    )

    # Assemble toolsets explicitly (single shared SandboxConfig reference so
    # runtime agent.set_permission_mode() updates all tools in place).
    toolsets: List[Any] = [
        FileToolset(
            work_dir=resolved_work_dir,
            sandbox_config=resolved_sandbox_cfg,
            permission_mode=permission,
        ),
        ShellToolset(
            work_dir=resolved_work_dir,
            sandbox_config=resolved_sandbox_cfg,
        ),
        TodoToolset(),
    ]
    if include_web:
        toolsets.append(WebToolset())
    if include_vision:
        toolsets.append(VisionToolset(work_dir=resolved_work_dir))
    if include_subagents:
        toolsets.append(SubagentToolset())
    if include_skills:
        toolsets.append(SkillToolset())
    if include_memory:
        toolsets.append(MemoryToolset())
    if extra_tools:
        toolsets.extend(extra_tools)

    # Resolve workspace only when caller provided one or enabled workspace-backed features.
    resolved_workspace = workspace
    if resolved_workspace is None and (include_memory or include_evolution):
        resolved_workspace = os.path.expanduser("~/.agentica/workspace")

    # Assemble onion middleware stack explicitly.
    middlewares: List[Middleware] = [
        CompactionMiddleware(),
        PermissionMiddleware(
            policy=permission,
            sandbox_policy=resolved_sandbox_cfg,
            handler=approval_handler,
        ),
        GitSnapshotMiddleware(enabled=True, work_dir=resolved_work_dir),
    ]
    if include_memory:
        middlewares.append(
            MemoryMiddleware(
                workspace=resolved_workspace,
                user_id=user_id,
                load_context=True,
                load_memory=True,
                auto_archive=True,
                auto_extract=True,
            )
        )
    if include_evolution:
        middlewares.append(EvolutionMiddleware())
    if extra_middleware:
        middlewares.extend(extra_middleware)

    kwargs = dict(agent_kwargs)
    prompt_config = kwargs.pop("prompt_config", None) or PromptConfig(
        markdown=True,
        enable_agentic_prompt=True,
        add_datetime_to_instructions=True,
        add_name_to_instructions=True,
        add_git_snapshot=True,
    )
    add_history_to_context = kwargs.pop("add_history_to_context", True)

    return Agent(
        model=resolved_model,
        name=name or "CodingAgent",
        instructions=instructions,
        tools=toolsets,
        middleware=middlewares,
        work_dir=resolved_work_dir,
        workspace=resolved_workspace,
        session_id=session_id,
        user_id=user_id,
        prompt_config=prompt_config,
        add_history_to_context=add_history_to_context,
        **kwargs,
    )


def deep_agent(
    model: Optional[Union[Model, str]] = None,
    *,
    work_dir: Optional[str] = None,
    workspace: Optional[Union[Any, str]] = None,
    name: str = "DeepAgent",
    instructions: Optional[Union[str, List[str], Callable]] = None,
    permission: Optional[PermissionPolicy] = None,
    os_sandbox: bool = False,
    sandbox_policy: Optional[Union[SandboxPolicy, SandboxConfig]] = None,
    approval_handler: Optional[ApprovalHandler] = None,
    extra_tools: Optional[Sequence[Any]] = None,
    extra_middleware: Optional[Sequence[Middleware]] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    **deep_kwargs: Any,
) -> DeepAgent:
    """Create a full-product-parity ``DeepAgent`` via a clean SDK v2 factory.

    Supports both SDK v2 conventions (``model="provider:model_id"``,
    ``permission=...``, ``sandbox_policy=...``, ``os_sandbox=True``,
    ``approval_handler=...``, ``extra_tools=...``, ``extra_middleware=...``)
    and full ``DeepAgent`` keyword arguments for CLI / Gateway / ACP parity.
    """
    kwargs = dict(deep_kwargs)

    # Resolve string model specs cleanly via agentica.llm.create_model.
    resolved_model: Optional[Model] = (
        create_model(model) if model is not None else None
    )
    for model_key in ("auxiliary_model", "task_model", "vision_model"):
        if model_key in kwargs and isinstance(kwargs[model_key], str):
            kwargs[model_key] = create_model(kwargs[model_key])

    # Permission mapping with fail-loud conflict checks.
    if permission is not None:
        if "permission_mode" in kwargs:
            raise ValueError(
                "deep_agent() received both 'permission' and 'permission_mode'; pass only one."
            )
        validate_permission_mode(permission)
        kwargs["permission_mode"] = permission

    # Sandbox mapping with fail-loud conflict checks.
    if sandbox_policy is not None and (os_sandbox or kwargs.get("sandbox", "off") != "off"):
        raise ValueError(
            "Conflicting sandbox arguments in deep_agent(): pass either "
            "'sandbox_policy' or 'os_sandbox=True'/'sandbox=...', not both."
        )
    if sandbox_policy is not None and "sandbox_config" in kwargs:
        raise ValueError(
            "deep_agent() received both 'sandbox_policy' and 'sandbox_config'; pass only one."
        )
    if sandbox_policy is not None:
        if isinstance(sandbox_policy, SandboxPolicy):
            kwargs["sandbox_config"] = sandbox_policy.to_sandbox_config()
        elif isinstance(sandbox_policy, SandboxConfig):
            kwargs["sandbox_config"] = sandbox_policy
        else:
            raise TypeError(
                f"sandbox_policy must be a SandboxPolicy or SandboxConfig, "
                f"got {type(sandbox_policy).__name__}"
            )
    elif os_sandbox:
        if kwargs.get("sandbox") not in (None, "off", "workspace-write"):
            raise ValueError(
                f"Conflicting sandbox={kwargs['sandbox']!r} with os_sandbox=True."
            )
        kwargs["sandbox"] = "workspace-write"

    # Approval handler mapping.
    if approval_handler is not None:
        if "approve" in kwargs:
            raise ValueError(
                "deep_agent() received both 'approval_handler' and 'approve'; pass only one."
            )
        if "tool_config" in kwargs:
            raise ValueError(
                "deep_agent() cannot combine 'approval_handler' with 'tool_config': "
                "PermissionMiddleware configures tool_config in place. Pass a "
                "PermissionMiddleware via 'extra_middleware=' or omit 'tool_config'."
            )
        combined_mw = list(kwargs.get("middleware") or []) + list(extra_middleware or [])
        if any(isinstance(m, PermissionMiddleware) for m in combined_mw):
            raise ValueError(
                "deep_agent() received 'approval_handler' together with a "
                "PermissionMiddleware in middleware/extra_middleware; set handler "
                "directly on that PermissionMiddleware instead."
            )
        # Wrap ApprovalHandler protocol via PermissionMiddleware or pass directly
        # when caller supplied an ApprovalHandler taking ToolCallRequest.
        # Note: DeepAgent's approve callback receives a FunctionCall; mounting
        # PermissionMiddleware(handler=approval_handler) adapts ToolCallRequest
        # cleanly without conflicting with DeepAgent's sandbox_config.
        perm_mw = PermissionMiddleware(
            policy=kwargs.get("permission_mode", "allow-all"),
            sandbox_policy=kwargs.get("sandbox_config"),
            handler=approval_handler,
        )
        existing_mw = list(kwargs.get("middleware") or [])
        existing_mw.append(perm_mw)
        kwargs["middleware"] = existing_mw

    # Merge extra_tools / extra_middleware cleanly.
    if extra_tools:
        existing_tools = list(kwargs.get("tools") or [])
        existing_tools.extend(extra_tools)
        kwargs["tools"] = existing_tools

    if extra_middleware:
        existing_mw = list(kwargs.get("middleware") or [])
        existing_mw.extend(extra_middleware)
        kwargs["middleware"] = existing_mw

    return DeepAgent(
        model=resolved_model,
        name=name,
        instructions=instructions,
        work_dir=work_dir,
        workspace=workspace,
        session_id=session_id,
        user_id=user_id,
        **kwargs,
    )


__all__ = ["coding_agent", "deep_agent"]
