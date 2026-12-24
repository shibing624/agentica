# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Single-source registry for Agentica's top-level v2.0 Tier 1 public API.
"""

EAGER_PUBLIC_EXPORTS = [
    "__version__",
]

LAZY_IMPORTS = {
    # Core Agent
    "Agent": "agentica.agent",
    # Execution entry points
    "run": "agentica.run.streaming",
    "stream": "agentica.run.streaming",
    "run_sync": "agentica.run.streaming",
    "stream_sync": "agentica.run.streaming",
    "agent_loop": "agentica.run.loop_api",
    "iter_run": "agentica.run.loop_api",
    "TurnStep": "agentica.run.loop_api",
    # Tool system
    "Tool": "agentica.tools.base",
    "Toolset": "agentica.tools.base",
    "HostedTool": "agentica.tools.base",
    "tool": "agentica.tools.decorators",
    "ToolContext": "agentica.tools.context",
    # Middleware
    "Middleware": "agentica.middleware.base",
    # Events & Run models
    "Event": "agentica.run.events",
    "RunResult": "agentica.run.response",
    "RunOptions": "agentica.run.config",
    "RunMetadata": "agentica.run.config",
    "RunBreakReason": "agentica.run.response",
    # Session
    "Session": "agentica.sessions.session",
    # LLM & Messages
    "Model": "agentica.model.base",
    "Message": "agentica.model.message",
    "create_model": "agentica.llm.factory",
}

LAZY_ATTR_OVERRIDES = {
    "Tool": "Function",
}

PUBLIC_API_ALL = [
    "__version__",
    "Agent",
    "run", "stream", "run_sync", "stream_sync",
    "agent_loop", "iter_run", "TurnStep",
    "Tool", "Toolset", "HostedTool", "tool", "ToolContext",
    "Middleware",
    "Event",
    "RunResult", "RunOptions", "RunMetadata", "RunBreakReason",
    "Session",
    "Model", "Message", "create_model",
]
