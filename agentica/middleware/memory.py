# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: MemoryMiddleware — declarative workspace context, recall, archive, and memory extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

from agentica.agent.config import WorkspaceMemoryConfig
from agentica.middleware.base import Middleware


@dataclass
class MemoryMiddleware(Middleware):
    """Configure workspace long-term memory, recall, intent tracking, and archiving.

    Replaces ``enable_long_term_memory``, ``workspace``, and
    ``long_term_memory_config=WorkspaceMemoryConfig(...)`` on ``Agent``.
    """

    workspace: Optional[Union[Any, str]] = None
    user_id: Optional[str] = None
    load_context: bool = True
    load_memory: bool = True
    recall_memories: bool = False
    max_memory_entries: int = 5
    recall_timeout: float = 5.0
    recall_sessions: bool = False
    track_intents: bool = False
    intent_every_n_turns: int = 8
    auto_archive: bool = False
    auto_extract: bool = False
    extract_every_n_turns: int = 10
    extract_min_seconds_between: int = 60
    extract_background: bool = True
    extract_timeout: float = 60.0

    def configure_agent(self, agent: Any) -> None:
        if self.workspace is not None:
            if isinstance(self.workspace, str):
                from agentica.workspace import Workspace

                agent.workspace = Workspace(
                    self.workspace,
                    user_id=self.user_id or getattr(agent, "user_id", None),
                )
            else:
                agent.workspace = self.workspace
                if self.user_id is not None and hasattr(agent.workspace, "set_user"):
                    agent.workspace.set_user(self.user_id)
            if getattr(agent.workspace, "user_id", None) is not None:
                agent.user_id = agent.workspace.user_id

        agent.enable_long_term_memory = bool(
            self.load_memory
            or self.recall_memories
            or self.auto_archive
            or self.auto_extract
        )
        agent.long_term_memory_config = WorkspaceMemoryConfig(
            load_workspace_context=self.load_context,
            load_workspace_memory=self.load_memory,
            recall_memories=self.recall_memories,
            max_memory_entries=self.max_memory_entries,
            recall_timeout=self.recall_timeout,
            recall_sessions=self.recall_sessions,
            track_intents=self.track_intents,
            intent_every_n_turns=self.intent_every_n_turns,
            auto_archive=self.auto_archive,
            auto_extract_memory=self.auto_extract,
            extract_every_n_turns=self.extract_every_n_turns,
            extract_min_seconds_between=self.extract_min_seconds_between,
            extract_background=self.extract_background,
            extract_timeout=self.extract_timeout,
        )


__all__ = ["MemoryMiddleware"]
