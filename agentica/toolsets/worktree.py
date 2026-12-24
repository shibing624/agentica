# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: WorktreeToolset — semantic SDK v2 wrapper over WorktreeTool.
"""

from __future__ import annotations

from agentica.tools.worktree_tool import WorktreeTool


class WorktreeToolset(WorktreeTool):
    """Git worktree management toolset exposing ``worktree``."""

    pass


__all__ = ["WorktreeToolset"]
