# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: SkillToolset — semantic SDK v2 wrapper over SkillTool.
"""

from __future__ import annotations

from agentica.tools.skill_tool import SkillTool


class SkillToolset(SkillTool):
    """Skill discovery and loading toolset exposing ``list_skills`` and ``get_skill_info``."""

    pass


__all__ = ["SkillToolset"]
