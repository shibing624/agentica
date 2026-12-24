# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: GoalToolset — semantic SDK v2 wrapper over GoalTool.
"""

from __future__ import annotations

from agentica.tools.goal_tool import GoalTool


class GoalToolset(GoalTool):
    """Standing-goal verification toolset exposing ``verify_completion`` and ``update_goal``."""

    pass


__all__ = ["GoalToolset"]
