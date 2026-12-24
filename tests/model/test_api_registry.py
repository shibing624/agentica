# -*- coding: utf-8 -*-
"""Regression tests for the v2.0 Tier 1 top-level API registry."""

import json
import os
import subprocess
import sys

from agentica.api_registry import (
    EAGER_PUBLIC_EXPORTS,
    LAZY_ATTR_OVERRIDES,
    LAZY_IMPORTS,
    PUBLIC_API_ALL,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EXPECTED_TIER1 = [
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


def test_public_api_converged_to_24_tier1_symbols():
    import agentica

    assert agentica.__all__ == PUBLIC_API_ALL
    assert PUBLIC_API_ALL == EXPECTED_TIER1
    assert len(agentica.__all__) == 24
    assert len(agentica.__all__) <= 25
    assert EAGER_PUBLIC_EXPORTS == ["__version__"]
    assert set(EAGER_PUBLIC_EXPORTS) | set(LAZY_IMPORTS.keys()) == set(PUBLIC_API_ALL)


def test_removed_v1_symbols_not_in_top_level_api():
    import agentica

    for removed in (
        "DeepSeekChat", "DeepSeek", "MoonshotChat", "QwenChat", "ZhipuAIChat",
        "NvidiaChat", "PROVIDER_FACTORIES", "OpenAIChat", "OpenAIResponses",
        "DeepAgent", "BuiltinFileTool", "BuiltinTodoTool", "Workspace",
        "WorkingMemory", "RunResponse", "RunConfig", "InputGuardrail",
        "AskUserQuestionTool", "SqliteDb", "Workflow",
        "DalleTool", "HackerNewsTool", "JinaTool", "WeatherTool", "CodeTool",
    ):
        assert removed not in LAZY_IMPORTS
        assert removed not in agentica.__all__
        assert not hasattr(agentica, removed)


def test_tier1_semantic_mappings():
    import agentica
    from agentica.tools.base import Function, HostedTool, Toolset
    from agentica.tools.context import ToolContext as GenericToolContext
    from agentica.guardrails import ToolContext as GuardrailToolContext
    from agentica.llm.factory import create_model
    from agentica.middleware.base import Middleware
    from agentica.run.events import Event
    from agentica.run.response import RunBreakReason, RunResult
    from agentica.run.config import RunMetadata, RunOptions
    from agentica.sessions.session import Session

    assert LAZY_ATTR_OVERRIDES == {"Tool": "Function"}
    assert agentica.Tool is Function
    assert agentica.Toolset is Toolset
    assert agentica.HostedTool is HostedTool
    assert agentica.ToolContext is GenericToolContext
    assert agentica.ToolContext is not GuardrailToolContext
    assert agentica.create_model is create_model
    assert agentica.Middleware is Middleware
    assert agentica.Event is Event
    assert agentica.RunResult is RunResult
    assert agentica.RunOptions is RunOptions
    assert agentica.RunMetadata is RunMetadata
    assert agentica.RunBreakReason is RunBreakReason
    assert agentica.Session is Session


def test_all_tier1_exports_resolve():
    import agentica
    from agentica import Agent, run
    from agentica.run.streaming import run as streaming_run

    for name in agentica.__all__:
        assert getattr(agentica, name) is not None
    assert Agent is not None
    assert run is streaming_run
    assert agentica.run is streaming_run


def test_agentica_dir_matches_public_api():
    import agentica

    visible = dir(agentica)
    assert visible == sorted(PUBLIC_API_ALL)
    assert "api_registry" not in visible
    assert "LAZY_IMPORTS" not in visible
    assert "PUBLIC_API_ALL" not in visible


def test_cold_start_import_is_fast_and_dependency_free():
    script = """
import json, sys, time
t0 = time.perf_counter()
import agentica
dt_ms = (time.perf_counter() - t0) * 1000
heavy = [
    m for m in (
        'openai', 'anthropic', 'httpx', 'pydantic', 'rich',
        'agentica.agent', 'agentica.model', 'agentica.tools', 'agentica.run',
    )
    if m in sys.modules
]
print(json.dumps({"dt_ms": dt_ms, "heavy": heavy, "count": len(agentica.__all__)}))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    data = json.loads(res.stdout)
    assert data["count"] == 24
    assert data["heavy"] == [], f"Unexpected eager imports: {data['heavy']}"
    assert data["dt_ms"] < 500, f"Cold import unexpectedly slow: {data['dt_ms']:.1f}ms"
