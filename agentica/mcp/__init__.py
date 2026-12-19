# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: MCP: Model Context Protocol client/server.

The server/client classes need the [mcp] extras:
    pip install agentica[mcp]

They are loaded on first access, not at import: the mcp SDK costs ~0.2 s to
import, and ``agentica.mcp.config`` (read on every agent build that auto-loads
MCP) must not pay it when the tool list comes from cache. The config and
importer submodules are plain Python, so importing ``agentica.mcp`` or those
submodules never requires the SDK; the SDK-backed names below raise the
install hint when it is absent.
"""
import importlib

from agentica.mcp._sdk import require_mcp_sdk

_LAZY = {
    "MCPServer": ".server",
    "MCPServerSse": ".server",
    "MCPServerSseParams": ".server",
    "MCPServerStdio": ".server",
    "MCPServerStdioParams": ".server",
    "MCPServerStreamableHttp": ".server",
    "MCPServerStreamableHttpParams": ".server",
    "MCPClient": ".client",
}

__all__ = list(_LAZY)


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    require_mcp_sdk()
    value = getattr(importlib.import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
