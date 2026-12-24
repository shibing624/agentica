# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: SupervisionToolset — semantic SDK v2 wrapper over SuperviseTool.
"""

from __future__ import annotations

from agentica.tools.supervise_tool import SuperviseTool


class SupervisionToolset(SuperviseTool):
    """Long-running task supervision toolset exposing ``supervise``."""

    pass


__all__ = ["SupervisionToolset"]
