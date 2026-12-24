# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: AskUserToolset — semantic SDK v2 wrapper over AskUserQuestionTool.
"""

from __future__ import annotations

from agentica.tools.ask_user_question_tool import AskUserQuestionTool


class AskUserToolset(AskUserQuestionTool):
    """Human-in-the-loop question toolset exposing ``ask_user_question``."""

    pass


__all__ = ["AskUserToolset"]
