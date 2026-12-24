# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Public exports for agentica.middleware (SDK v2 Phase 3A).
"""

from agentica.middleware.base import (
    Middleware,
    MiddlewareChain,
    ModelCallNext,
    ModelCallRequest,
    ToolCallNext,
    ToolCallOutcome,
    ToolCallRequest,
)
from agentica.middleware.compaction import CompactionMiddleware
from agentica.middleware.evolution import EvolutionMiddleware
from agentica.middleware.git_snapshot import GitSnapshotMiddleware
from agentica.middleware.guardrail import (
    GuardrailMiddleware,
    GuardrailStage,
    GuardrailViolation,
    InputGuardrail,
    OutputGuardrail,
    ToolGuardrail,
)
from agentica.middleware.memory import MemoryMiddleware
from agentica.middleware.permission import (
    ApprovalHandler,
    PERMISSION_MODES,
    PERMISSION_POLICY_ORDER,
    PermissionMiddleware,
    PermissionPolicy,
    is_policy_stricter_or_equal,
    permission_policy_rank,
    validate_permission_mode,
)
from agentica.middleware.shell_hook import ShellHookMiddleware
from agentica.middleware.skill import SkillMiddleware

__all__ = [
    # Core protocol
    "Middleware",
    "MiddlewareChain",
    "ModelCallNext",
    "ModelCallRequest",
    "ToolCallNext",
    "ToolCallOutcome",
    "ToolCallRequest",
    # Semantic builtin middlewares
    "CompactionMiddleware",
    "EvolutionMiddleware",
    "GitSnapshotMiddleware",
    "GuardrailMiddleware",
    "GuardrailStage",
    "GuardrailViolation",
    "InputGuardrail",
    "MemoryMiddleware",
    "OutputGuardrail",
    "ApprovalHandler",
    "PERMISSION_MODES",
    "PERMISSION_POLICY_ORDER",
    "PermissionMiddleware",
    "PermissionPolicy",
    "ShellHookMiddleware",
    "SkillMiddleware",
    "ToolGuardrail",
    "is_policy_stricter_or_equal",
    "permission_policy_rank",
    "validate_permission_mode",
]
