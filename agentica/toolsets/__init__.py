# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Semantic agentica.toolsets package (SDK v2 Phase 3B).

All exports are lazily imported via ``__getattr__`` so ``import agentica.toolsets``
remains fast and never eagerly loads heavy or optional dependencies (such as
``mcp`` or browser drivers).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

_LAZY_ATTRS = {
    "Toolset": ("agentica.tools.base", "Toolset"),
    "FileToolset": ("agentica.toolsets.file", "FileToolset"),
    "ShellToolset": ("agentica.toolsets.shell", "ShellToolset"),
    "WebToolset": ("agentica.toolsets.web", "WebToolset"),
    "register_web_search_backend": ("agentica.toolsets.web", "register_web_search_backend"),
    "TodoToolset": ("agentica.toolsets.task_state", "TodoToolset"),
    "MemoryToolset": ("agentica.toolsets.task_state", "MemoryToolset"),
    "VisionToolset": ("agentica.toolsets.vision", "VisionToolset"),
    "SubagentToolset": ("agentica.toolsets.subagent", "SubagentToolset"),
    "SkillToolset": ("agentica.toolsets.skill", "SkillToolset"),
    "MCPToolset": ("agentica.toolsets.mcp", "MCPToolset"),
    "MultiMCPToolset": ("agentica.toolsets.mcp", "MultiMCPToolset"),
    "BrowserToolset": ("agentica.toolsets.browser", "BrowserToolset"),
    "WorktreeToolset": ("agentica.toolsets.worktree", "WorktreeToolset"),
    "AskUserToolset": ("agentica.toolsets.ask_user", "AskUserToolset"),
    "CronToolset": ("agentica.toolsets.cron", "CronToolset"),
    "SupervisionToolset": ("agentica.toolsets.supervision", "SupervisionToolset"),
    "GoalToolset": ("agentica.toolsets.goal", "GoalToolset"),
}

if TYPE_CHECKING:
    from agentica.tools.base import Toolset  # noqa: F401
    from agentica.toolsets.ask_user import AskUserToolset  # noqa: F401
    from agentica.toolsets.browser import BrowserToolset  # noqa: F401
    from agentica.toolsets.cron import CronToolset  # noqa: F401
    from agentica.toolsets.file import FileToolset  # noqa: F401
    from agentica.toolsets.goal import GoalToolset  # noqa: F401
    from agentica.toolsets.mcp import MCPToolset, MultiMCPToolset  # noqa: F401
    from agentica.toolsets.shell import ShellToolset  # noqa: F401
    from agentica.toolsets.skill import SkillToolset  # noqa: F401
    from agentica.toolsets.subagent import SubagentToolset  # noqa: F401
    from agentica.toolsets.supervision import SupervisionToolset  # noqa: F401
    from agentica.toolsets.task_state import MemoryToolset, TodoToolset  # noqa: F401
    from agentica.toolsets.vision import VisionToolset  # noqa: F401
    from agentica.toolsets.web import WebToolset, register_web_search_backend  # noqa: F401
    from agentica.toolsets.worktree import WorktreeToolset  # noqa: F401


def __getattr__(name: str):
    entry = _LAZY_ATTRS.get(name)
    if entry is not None:
        mod_path, attr_name = entry
        mod = importlib.import_module(mod_path)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__))


__all__ = [
    "Toolset",
    "FileToolset",
    "ShellToolset",
    "WebToolset",
    "register_web_search_backend",
    "TodoToolset",
    "MemoryToolset",
    "VisionToolset",
    "SubagentToolset",
    "SkillToolset",
    "MCPToolset",
    "MultiMCPToolset",
    "BrowserToolset",
    "WorktreeToolset",
    "AskUserToolset",
    "CronToolset",
    "SupervisionToolset",
    "GoalToolset",
]
