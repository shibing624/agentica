# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: GitSnapshotMiddleware — inject a git working-tree snapshot on the first turn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import TYPE_CHECKING, Any, List, Optional, Set

from agentica.middleware.base import Middleware

if TYPE_CHECKING:
    from agentica.model.message import Message
    from agentica.run.state import RunState


@dataclass
class GitSnapshotMiddleware(Middleware):
    """Enable ``<git_snapshot>`` injection for git repository awareness.

    When mounted on an ``Agent``, configures ``agent.prompt_config.add_git_snapshot``.
    When mounted directly on stateless ``agent_loop()`` with ``work_dir``, injects
    the snapshot into the first user message once per run.
    """

    enabled: bool = True
    work_dir: Optional[str] = None
    _injected_runs: Set[str] = field(
        default_factory=set, init=False, repr=False, compare=False
    )

    def configure_agent(self, agent: Any) -> None:
        prompt_cfg = getattr(agent, "prompt_config", None)
        if prompt_cfg is not None:
            prompt_cfg.add_git_snapshot = self.enabled
        if self.work_dir is not None and getattr(agent, "work_dir", None) is None:
            agent.work_dir = self.work_dir

    async def transform_messages(
        self,
        state: "RunState",
        messages: List["Message"],
    ) -> List["Message"]:
        # Agent already injects <git_snapshot> via PromptConfig.add_git_snapshot.
        if not self.enabled or getattr(state, "_target_agent", None) is not None:
            return messages
        if not self.work_dir:
            return messages
        run_id = getattr(state, "run_id", "") or ""
        if run_id in self._injected_runs:
            return messages
        self._injected_runs.add(run_id)
        if len(self._injected_runs) > 256:
            self._injected_runs.clear()
            self._injected_runs.add(run_id)

        from agentica.utils.git_snapshot import build_git_snapshot

        snapshot = build_git_snapshot(os.path.abspath(self.work_dir))
        if not snapshot:
            return messages

        updated = list(messages)
        for idx, msg in enumerate(updated):
            if getattr(msg, "role", None) == "user" and isinstance(
                getattr(msg, "content", None), str
            ):
                cloned = msg.model_copy(deep=True)
                cloned.content = f"{snapshot}\n\n{cloned.content}"
                updated[idx] = cloned
                break
        return updated


__all__ = ["GitSnapshotMiddleware"]
