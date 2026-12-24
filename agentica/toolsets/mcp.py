# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: MCPToolset — semantic SDK v2 wrapper over McpTool / CompositeMultiMcpTool.

Supports ``async with MCPToolset(...) as mcp:`` for explicit connection lifecycle
management, plus ``MCPToolset.from_config(...)`` and ``MCPToolset.combine([...])``.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

from agentica.tools.mcp_tool import CompositeMultiMcpTool, McpTool


class MultiMCPToolset(CompositeMultiMcpTool):
    """Multi-server MCP toolset combining multiple :class:`MCPToolset` instances.

    Supports ``async with`` to enter/close all underlying server connections
    concurrently.
    """

    def clone(self) -> "MultiMCPToolset":
        base = super().clone()
        cloned = MultiMCPToolset(base.tools)
        cloned.functions = dict(base.functions)
        return cloned

    def clone_for_background(self) -> Optional["MultiMCPToolset"]:
        base = super().clone_for_background()
        if base is None:
            return None
        cloned = MultiMCPToolset(base.tools)
        cloned.functions = dict(base.functions)
        return cloned


class MCPToolset(McpTool):
    """Model Context Protocol (MCP) toolset with async context manager support.

    Thin semantic wrapper around :class:`McpTool` that keeps ``mcp`` SDK imports
    strictly lazy until a connection is opened.
    """

    @classmethod
    def from_config(
        cls,
        server_names: Optional[Union[str, list[str]]] = None,
        config_path: Optional[str] = None,
    ) -> Union["MCPToolset", MultiMCPToolset]:
        """Build an ``MCPToolset`` (single server) or ``MultiMCPToolset`` (multiple servers) from config."""
        result = super().from_config(server_names=server_names, config_path=config_path)
        if isinstance(result, CompositeMultiMcpTool) and not isinstance(result, MultiMCPToolset):
            return MultiMCPToolset(result.tools)
        return result

    @classmethod
    def combine(cls, toolsets: Sequence[McpTool]) -> MultiMCPToolset:
        """Combine multiple ``MCPToolset`` / ``McpTool`` instances into one ``MultiMCPToolset``."""
        return MultiMCPToolset(list(toolsets))


__all__ = ["MCPToolset", "MultiMCPToolset"]
