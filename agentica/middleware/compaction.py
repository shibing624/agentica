# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: CompactionMiddleware — declarative context eviction and auto-compaction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

from agentica.middleware.base import Middleware


@dataclass
class CompactionMiddleware(Middleware):
    """Configure Layer-1 tool-result eviction and Layer-2 auto-compaction on an Agent.

    Replaces the compression fields previously packed into ``ToolConfig``
    (``enable_evict``, ``enable_auto_compact``, ``compact_token_limit``,
    ``compression_manager``).
    """

    enable_evict: bool = True
    enable_auto_compact: bool = True
    token_limit: Optional[Union[int, str]] = None
    manager: Optional[Any] = None

    def configure_agent(self, agent: Any) -> None:
        tool_cfg = getattr(agent, "tool_config", None)
        if tool_cfg is None:
            return
        tool_cfg.enable_evict = self.enable_evict
        tool_cfg.enable_auto_compact = self.enable_auto_compact
        if self.token_limit is not None:
            tool_cfg.compact_token_limit = self.token_limit
        if self.manager is not None:
            tool_cfg.compression_manager = self.manager


__all__ = ["CompactionMiddleware"]
