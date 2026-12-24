# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: TodoToolset & MemoryToolset — semantic SDK v2 wrappers over BuiltinTodoTool / BuiltinMemoryTool.
"""

from __future__ import annotations

from agentica.tools.builtin.task_state_tools import BuiltinMemoryTool, BuiltinTodoTool


class TodoToolset(BuiltinTodoTool):
    """Task checklist toolset exposing ``write_todos``."""

    pass


class MemoryToolset(BuiltinMemoryTool):
    """Long-term workspace memory toolset exposing ``save_memory``, ``forget_memory``, and ``search_memory``."""

    pass


__all__ = ["TodoToolset", "MemoryToolset"]
