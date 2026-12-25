# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Agentica - AI-Agent-First SDK for building autonomous agents.

Tier 1 top-level API (24 core symbols, all lazy-loaded except ``__version__``)::

    from agentica import (
        Agent,
        run, stream, run_sync, stream_sync,
        agent_loop, iter_run, TurnStep,
        Tool, Toolset, HostedTool, tool, ToolContext,
        Middleware,
        Event,
        RunResult, RunOptions, RunMetadata, RunBreakReason,
        Session,
        Model, Message, create_model,
    )

Modular subsystems (import from their dedicated namespace)::

    from agentica.llm import create_model, OpenAIModel, AnthropicModel, OllamaModel
    from agentica.middleware import Middleware, PermissionMiddleware, CompactionMiddleware
    from agentica.toolsets import FileToolset, ShellToolset, WebToolset, MemoryToolset
    from agentica.sessions import Session, JsonlSessionStore, InMemorySessionStore
    from agentica.sandbox import SandboxPolicy, SandboxConfig, OSSandboxPolicy
    from agentica.presets import coding_agent, workspace_agent, deep_agent

See ``docs/SDK_V2_SPEC.md`` and ``docs/API.md`` for the complete v2.0 surface.
"""

import importlib
import sys
import threading
import types
from typing import TYPE_CHECKING

from . import api_registry as _api_registry
from agentica.version import __version__  # noqa: F401

_LAZY_CACHE = {}
_LAZY_LOCK = threading.Lock()


def __getattr__(name: str):
    """Lazy import handler for Tier 1 top-level symbols."""
    if name in _api_registry.LAZY_IMPORTS:
        if name not in _LAZY_CACHE:
            with _LAZY_LOCK:
                if name not in _LAZY_CACHE:
                    module_path = _api_registry.LAZY_IMPORTS[name]
                    module = importlib.import_module(module_path)
                    attr_name = _api_registry.LAZY_ATTR_OVERRIDES.get(name, name)
                    _LAZY_CACHE[name] = getattr(module, attr_name)
        return _LAZY_CACHE[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """List top-level public Tier 1 exports."""
    return sorted(_api_registry.PUBLIC_API_ALL)


class _AgenticaModule(types.ModuleType):
    """Prevent subpackage binding (e.g. ``agentica.run``) from shadowing Tier 1 symbols."""

    def __setattr__(self, name: str, value) -> None:
        if name in _api_registry.LAZY_IMPORTS and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _AgenticaModule


if TYPE_CHECKING:
    from agentica.agent import Agent  # noqa: F401
    from agentica.llm.factory import create_model  # noqa: F401
    from agentica.middleware.base import Middleware  # noqa: F401
    from agentica.model.base import Model  # noqa: F401
    from agentica.model.message import Message  # noqa: F401
    from agentica.run.config import RunMetadata, RunOptions  # noqa: F401
    from agentica.run.events import Event  # noqa: F401
    from agentica.run.loop_api import TurnStep, agent_loop, iter_run  # noqa: F401
    from agentica.run.response import RunBreakReason, RunResult  # noqa: F401
    from agentica.run.streaming import run, run_sync, stream, stream_sync  # noqa: F401
    from agentica.sessions.session import Session  # noqa: F401
    from agentica.tools.base import Function as Tool, HostedTool, Toolset  # noqa: F401
    from agentica.tools.context import ToolContext  # noqa: F401
    from agentica.tools.decorators import tool  # noqa: F401


__all__ = _api_registry.PUBLIC_API_ALL
