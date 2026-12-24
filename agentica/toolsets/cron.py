# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: CronToolset — semantic SDK v2 wrapper over CronTool.
"""

from __future__ import annotations

from agentica.tools.cron_tool import CronTool


class CronToolset(CronTool):
    """Scheduled cron job toolset exposing ``cronjob``."""

    pass


__all__ = ["CronToolset"]
