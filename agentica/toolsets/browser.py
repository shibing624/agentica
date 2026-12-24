# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: BrowserToolset — semantic SDK v2 wrapper over BrowserTool.
"""

from __future__ import annotations

from agentica.tools.browser_tool import BrowserTool


class BrowserToolset(BrowserTool):
    """Managed browser automation toolset exposing ``browser_observe``, ``browser_act``, ``browser_press``, ``browser_upload``, and ``browser_close``."""

    pass


__all__ = ["BrowserToolset"]
