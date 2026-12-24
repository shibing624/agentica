# -*- coding: utf-8 -*-
"""Regression tests for the v2.0 Tier 1 top-level API registry."""

import json
import os
import re
import subprocess
import sys
import asyncio
import inspect
import importlib
from pathlib import Path

import pytest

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


def test_top_level_run_is_coroutine_even_after_subpackage_imports():
    """Pin the agentica.run function-vs-subpackage contract."""
    import agentica
    from agentica import Agent
    from agentica.run import RunBreakReason, RunResult, streaming
    from agentica import run

    assert Agent is not None
    assert RunResult is not None
    assert RunBreakReason is agentica.RunBreakReason
    assert streaming.run is run
    assert agentica.run is run
    assert inspect.iscoroutinefunction(run)


def test_sdk_v2_spec_module_map_imports_and_patterns_run():
    """Every documented module-map symbol in docs/SDK_V2_SPEC.md resolves and core patterns execute."""
    spec_text = (Path(REPO_ROOT) / "docs" / "SDK_V2_SPEC.md").read_text(encoding="utf-8")

    # Parse Section 2 markdown table rows for core agentica.* modules
    for line in spec_text.splitlines():
        m = re.match(r"^\|\s*[^|]+\|\s*`(agentica(?:\.[a-z_]+)?)`\s*\|\s*([^|]+)\|$", line)
        if not m:
            continue
        mod_name, raw_exports = m.group(1), m.group(2)
        mod = importlib.import_module(mod_name)
        for token in raw_exports.split(","):
            sym = token.strip().strip("`")
            if not sym or sym.startswith("*") or " " in sym or sym == "etc.":
                continue
            assert hasattr(mod, sym), f"{mod_name}.{sym} documented in SDK_V2_SPEC.md does not exist"

    # Execute Pattern 2 event match (ToolCallStartEvent.name), Pattern 5 Middleware.wrap_tool_call
    # (state, req, call_next with req.name), and Section 3 async with iter_run(...).
    from agentica import Agent, Middleware, iter_run
    from agentica.middleware import MiddlewareChain, ToolCallOutcome, ToolCallRequest
    from agentica.model.base import Model
    from agentica.model.response import ModelResponse
    from agentica.run.events import RunFinishedEvent, TextDeltaEvent, ToolCallStartEvent
    from agentica.run.state import RunState

    seen_events = []
    for ev in (
        TextDeltaEvent(delta="hi"),
        ToolCallStartEvent(name="read_file"),
        RunFinishedEvent(),
    ):
        match ev:
            case TextDeltaEvent(delta=t):
                seen_events.append(("text", t))
            case ToolCallStartEvent(name=n):
                seen_events.append(("tool", n))
            case RunFinishedEvent():
                seen_events.append(("done", None))
    assert seen_events == [("text", "hi"), ("tool", "read_file"), ("done", None)]

    seen_calls = []

    class Audit(Middleware):
        async def wrap_tool_call(self, state, req, call_next):
            seen_calls.append(req.name)
            return await call_next(req)

    async def _run_patterns():
        chain = MiddlewareChain([Audit()])
        req = ToolCallRequest(call_id="c1", name="quota", args={"resource": "gpu"})
        out = await chain.wrap_tool_call(
            RunState(), req, lambda r: asyncio.sleep(0, result=ToolCallOutcome(result="ok"))
        )
        assert out.result == "ok"
        assert seen_calls == ["quota"]

        class _EchoModel(Model):
            id: str = "echo"
            provider: str = "test"

            @property
            def request_kwargs(self):
                return {}

            async def invoke(self, *args, **kwargs):
                return ModelResponse(content="pong")

            async def invoke_stream(self, *args, **kwargs):
                yield ModelResponse(content="pong")

            async def response(self, messages, **kwargs):
                return ModelResponse(content="pong")

            async def response_stream(self, messages, **kwargs):
                yield ModelResponse(content="pong")

        agent = Agent(model=_EchoModel(), enable_session_log=False)
        step_count = 0
        async with iter_run(agent, "ping") as steps:
            async for step in steps:
                step_count += 1
        assert step_count >= 1

    asyncio.run(_run_patterns())


def test_default_model_id_for_unknown_provider_raises():
    from agentica.model.defaults import default_model_id_for_provider

    with pytest.raises(ValueError, match="Unknown OpenAI-compatible provider"):
        default_model_id_for_provider("does-not-exist-xyz")
