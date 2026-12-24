# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Layer 3 — Semantic Agentica preset factories (SDK v2 Phase 3C).

Provides transparent, composable entrypoints built directly on SDK v2 primitives:
- ``coding_agent()``: coding harness composed from ``FileToolset``, ``ShellToolset``,
  ``TodoToolset``, ``WebToolset``, ``VisionToolset``, ``SubagentToolset``,
  ``SkillToolset`` + ``CompactionMiddleware``, ``PermissionMiddleware``,
  ``GitSnapshotMiddleware``.
- ``workspace_agent()``: lightweight workspace-memory assistant focused on
  ``MemoryToolset`` + ``MemoryMiddleware`` + ``CompactionMiddleware``.
- ``deep_agent()``: full-product-parity ``DeepAgent`` factory for CLI / Gateway / ACP.
"""

from agentica.presets.coding import coding_agent, deep_agent
from agentica.presets.workspace import workspace_agent

__all__ = [
    "coding_agent",
    "workspace_agent",
    "deep_agent",
]
