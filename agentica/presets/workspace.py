# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Workspace-memory assistant preset factory (SDK v2 Phase 3C).
"""

from __future__ import annotations

import os
from typing import Any, Callable, List, Optional, Sequence, Union

from agentica.agent.base import Agent
from agentica.agent.config import PromptConfig
from agentica.llm import Model
from agentica.middleware import (
    ApprovalHandler,
    CompactionMiddleware,
    MemoryMiddleware,
    Middleware,
    PermissionMiddleware,
    PermissionPolicy,
    validate_permission_mode,
)
from agentica.presets.coding import (
    _reject_conflicting_agent_kwargs,
    _resolve_preset_model,
)
from agentica.toolsets import (
    MemoryToolset,
    SkillToolset,
    WebToolset,
)


def workspace_agent(
    model: Optional[Union[Model, str]] = None,
    *,
    workspace: Optional[Union[Any, str]] = None,
    work_dir: Optional[str] = None,
    name: Optional[str] = None,
    instructions: Optional[Union[str, List[str], Callable]] = None,
    permission: PermissionPolicy = "auto",
    approval_handler: Optional[ApprovalHandler] = None,
    include_web: bool = False,
    include_skills: bool = False,
    auto_archive: bool = True,
    auto_extract: bool = True,
    recall_memories: bool = False,
    extra_tools: Optional[Sequence[Any]] = None,
    extra_middleware: Optional[Sequence[Middleware]] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    **agent_kwargs: Any,
) -> Agent:
    """Create a lightweight workspace-memory assistant ``Agent``.

    Designed for personal assistant / knowledge workflows:
    - Mounts ``MemoryToolset`` + ``MemoryMiddleware`` + ``CompactionMiddleware`` +
      ``PermissionMiddleware``.
    - Does NOT mount ``FileToolset`` or ``ShellToolset`` by default (no filesystem
      writes or shell execution unless explicitly supplied via ``extra_tools``).
    """
    validate_permission_mode(permission)
    _reject_conflicting_agent_kwargs(
        agent_kwargs,
        preset_name="workspace_agent",
        forbidden={
            "tools": "pass additional tools via 'extra_tools=' instead.",
            "middleware": "pass additional middleware via 'extra_middleware=' instead.",
            "permission_mode": "use 'permission=' instead.",
            "tool_config": (
                "workspace_agent() configures CompactionMiddleware and PermissionMiddleware "
                "on tool_config; pass custom middleware via 'extra_middleware=' instead."
            ),
            "sandbox_config": (
                "workspace_agent() manages sandbox state via PermissionMiddleware; "
                "do not pass 'sandbox_config=' directly."
            ),
        },
    )
    if approval_handler is not None and "approve" in agent_kwargs:
        raise ValueError(
            "workspace_agent() received both 'approval_handler' and 'approve'; "
            "pass only 'approval_handler'."
        )

    resolved_model = _resolve_preset_model(model)
    resolved_workspace = (
        workspace if workspace is not None else os.path.expanduser("~/.agentica/workspace")
    )
    resolved_work_dir = os.path.abspath(work_dir) if work_dir else None

    toolsets: List[Any] = [MemoryToolset()]
    if include_web:
        toolsets.append(WebToolset())
    if include_skills:
        toolsets.append(SkillToolset())
    if extra_tools:
        toolsets.extend(extra_tools)

    middlewares: List[Middleware] = [
        CompactionMiddleware(),
        MemoryMiddleware(
            workspace=resolved_workspace,
            user_id=user_id,
            load_context=True,
            load_memory=True,
            recall_memories=recall_memories,
            auto_archive=auto_archive,
            auto_extract=auto_extract,
        ),
        PermissionMiddleware(
            policy=permission,
            handler=approval_handler,
        ),
    ]
    if extra_middleware:
        middlewares.extend(extra_middleware)

    kwargs = dict(agent_kwargs)
    prompt_config = kwargs.pop("prompt_config", None) or PromptConfig(
        markdown=True,
        add_datetime_to_instructions=True,
        add_name_to_instructions=True,
    )
    add_history_to_context = kwargs.pop("add_history_to_context", True)

    return Agent(
        model=resolved_model,
        name=name or "WorkspaceAgent",
        instructions=instructions,
        tools=toolsets,
        middleware=middlewares,
        workspace=resolved_workspace,
        work_dir=resolved_work_dir,
        session_id=session_id,
        user_id=user_id,
        prompt_config=prompt_config,
        add_history_to_context=add_history_to_context,
        **kwargs,
    )


__all__ = ["workspace_agent"]
