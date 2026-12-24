# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: SkillMiddleware — declarative skill directory registration and skill whitelisting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from agentica.middleware.base import Middleware


@dataclass
class SkillMiddleware(Middleware):
    """Configure ``SkillTool`` discovery directories and optional enabled-skill whitelist."""

    skill_dirs: Optional[Sequence[str]] = None
    enabled_skills: Optional[Sequence[str]] = None
    auto_load: bool = False

    def configure_agent(self, agent: Any) -> None:
        from agentica.tools.skill_tool import SkillTool

        dirs: List[str] = [str(d) for d in (self.skill_dirs or ())]
        existing_skill_tool: Optional[SkillTool] = None
        for tool in getattr(agent, "tools", None) or ():
            if isinstance(tool, SkillTool):
                existing_skill_tool = tool
                break

        if existing_skill_tool is not None:
            for d in dirs:
                if d not in existing_skill_tool._custom_skill_dirs:
                    existing_skill_tool._custom_skill_dirs.append(d)
            if self.auto_load:
                existing_skill_tool._auto_load = True
        else:
            skill_tool = SkillTool(
                custom_skill_dirs=dirs or None,
                auto_load=self.auto_load,
            )
            current_tools = getattr(agent, "tools", None)
            if current_tools is None:
                agent.tools = [skill_tool]
            else:
                agent.tools = list(current_tools) + [skill_tool]

        if self.enabled_skills is not None:
            allowed = list(self.enabled_skills)
            agent._default_enabled_skills = allowed
            for skill_name in allowed:
                agent.enable_skill(skill_name)


__all__ = ["SkillMiddleware"]
