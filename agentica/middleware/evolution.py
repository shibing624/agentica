# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: EvolutionMiddleware — declarative self-evolution experience capture and skill upgrades.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from agentica.agent.config import ExperienceConfig
from agentica.middleware.base import Middleware


@dataclass
class EvolutionMiddleware(Middleware):
    """Configure self-evolution experience capture and optional skill-upgrade pipeline.

    Replaces ``enable_experience_capture`` and ``experience_config=ExperienceConfig(...)``
    on ``Agent.__init__``.
    """

    capture_tool_errors: bool = True
    capture_user_corrections: bool = True
    capture_success_patterns: bool = False
    skill_upgrade: Optional[Any] = None
    feedback_confidence_threshold: float = 0.8
    judge_every_n_turns: int = 10
    judge_min_seconds_between: int = 60
    judge_background: bool = True
    judge_timeout: float = 60.0
    promotion_count: int = 3
    promotion_window_days: int = 7
    demotion_days: int = 30
    archive_days: int = 90
    max_experiences_in_prompt: int = 3
    inject_experiences: bool = True

    def configure_agent(self, agent: Any) -> None:
        agent.enable_experience_capture = True
        agent.experience_config = ExperienceConfig(
            capture_tool_errors=self.capture_tool_errors,
            capture_user_corrections=self.capture_user_corrections,
            capture_success_patterns=self.capture_success_patterns,
            feedback_confidence_threshold=self.feedback_confidence_threshold,
            judge_every_n_turns=self.judge_every_n_turns,
            judge_min_seconds_between=self.judge_min_seconds_between,
            judge_background=self.judge_background,
            judge_timeout=self.judge_timeout,
            promotion_count=self.promotion_count,
            promotion_window_days=self.promotion_window_days,
            demotion_days=self.demotion_days,
            archive_days=self.archive_days,
            max_experiences_in_prompt=self.max_experiences_in_prompt,
            inject_experiences=self.inject_experiences,
            skill_upgrade=self.skill_upgrade,
        )


__all__ = ["EvolutionMiddleware"]
