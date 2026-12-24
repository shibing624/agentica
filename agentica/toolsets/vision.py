# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: VisionToolset — semantic SDK v2 wrapper over BuiltinVisionTool.
"""

from __future__ import annotations

from agentica.tools.builtin.vision_tool import BuiltinVisionTool


class VisionToolset(BuiltinVisionTool):
    """Image inspection toolset exposing ``analyze_image``."""

    pass


__all__ = ["VisionToolset"]
