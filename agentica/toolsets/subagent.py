# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: SubagentToolset — semantic SDK v2 wrapper over BuiltinTaskTool.
"""

from __future__ import annotations

from agentica.tools.builtin_task_tool import BuiltinTaskTool


class SubagentToolset(BuiltinTaskTool):
    """Subagent delegation toolset exposing ``task``, ``get_task_result``, ``send_input``, and ``stop_task``."""

    pass


__all__ = ["SubagentToolset"]
