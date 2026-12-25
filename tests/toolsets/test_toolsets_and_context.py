# -*- coding: utf-8 -*-
"""Tests for ToolContext[DepsT], @tool aliases, agentica.toolsets, and enhanced Agent.as_tool()."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import BaseModel, Field

from agentica.agent import Agent
from agentica.guardrails.tool import ToolContext as GuardrailToolContext
from agentica.model.base import Model
from agentica.model.cost import CostTracker
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.model.usage import RequestUsage
from agentica.run import RunState, run, run_state_scope
from agentica.run.response import AgentCancelledError, RunResponse
from agentica.sandbox import SandboxPolicy
from agentica.sessions import InMemorySessionStore, Session
from agentica.tools.base import (
    Function,
    FunctionCall,
    HostedTool,
    ModelTool,
    SingleTool,
    Tool,
    Toolset,
)
from agentica.tools.context import ToolContext
from agentica.tools.decorators import tool


@dataclass
class GlobalDeps:
    tenant: str
    secret_token: str = "tok"


class _SingleToolCallModel(Model):
    """Minimal deterministic mock model that calls the first registered tool once,
    then echoes the tool output."""

    id: str = "gpt-4o-mini"
    name: str = "SingleToolCallModel"
    provider: str = "mock"

    def __init__(self, *, tool_args_fn=None, delay: float = 0.0, **kwargs):
        kwargs.setdefault("id", "gpt-4o-mini")
        kwargs.setdefault("name", "SingleToolCallModel")
        kwargs.setdefault("provider", "mock")
        super().__init__(**kwargs)
        self._tool_args_fn = tool_args_fn
        self._delay = delay

    @property
    def request_kwargs(self) -> Dict[str, Any]:
        return {}

    async def invoke(self, *args, **kwargs):
        raise NotImplementedError

    async def invoke_stream(self, *args, **kwargs):
        raise NotImplementedError

    async def response_stream(self, messages: List[Message]):
        raise NotImplementedError

    async def response(self, messages: List[Message]) -> ModelResponse:
        if self._delay:
            await asyncio.sleep(self._delay)

        user_text = ""
        for m in reversed(messages):
            if m.role == "user" and isinstance(m.content, str):
                user_text = m.content
                break

        if messages and messages[-1].role == "tool":
            self.usage.add(RequestUsage(input_tokens=50, output_tokens=10))
            if self._cost_tracker is not None:
                self._cost_tracker.record(model_id=self.id, input_tokens=50, output_tokens=10)
            reply = f"done:{messages[-1].content}"
            messages.append(Message(role="assistant", content=reply))
            return ModelResponse(content=reply, finish_reason="stop")

        fn_name = next(iter(self.functions.keys()))
        args = self._tool_args_fn(user_text) if self._tool_args_fn else {"item": user_text}
        call_id = f"call_{user_text}"
        calls = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(args)},
            }
        ]
        self.usage.add(RequestUsage(input_tokens=40, output_tokens=15))
        if self._cost_tracker is not None:
            self._cost_tracker.record(model_id=self.id, input_tokens=40, output_tokens=15)
        messages.append(Message(role="assistant", content=None, tool_calls=calls))
        return ModelResponse(content=None, finish_reason="tool_calls")


# =============================================================================
# 1. Semantic aliases & @tool decorator read_only / destructive kwargs
# =============================================================================


def test_semantic_base_aliases():
    assert Toolset is Tool
    assert HostedTool is ModelTool
    assert SingleTool is Function
    # Guardrails ToolContext remains distinct and untouched.
    assert GuardrailToolContext is not ToolContext


def test_tool_decorator_concise_and_legacy_kwargs():
    @tool(read_only=True, destructive=False)
    def read_item(key: str) -> str:
        """Read an item."""
        return key

    fn = Function.from_callable(read_item)
    assert fn.is_read_only is True
    assert fn.is_destructive is False

    @tool(read_only=False, destructive=True)
    def delete_item(key: str) -> str:
        """Delete an item."""
        return key

    fn_del = Function.from_callable(delete_item)
    assert fn_del.is_read_only is False
    assert fn_del.is_destructive is True

    # Matching canonical + legacy values are accepted.
    @tool(read_only=True, is_read_only=True, destructive=False, is_destructive=False)
    def consistent_tool(x: str) -> str:
        return x

    fn_ok = Function.from_callable(consistent_tool)
    assert fn_ok.is_read_only is True
    assert fn_ok.is_destructive is False


def test_tool_decorator_conflicting_kwargs_fail_loud():
    with pytest.raises(ValueError, match="read_only"):
        @tool(read_only=True, is_read_only=False)
        def bad_ro(x: str) -> str:
            return x

    with pytest.raises(ValueError, match="read_only"):
        @tool(read_only=False, is_read_only=True)
        def bad_ro_rev(x: str) -> str:
            return x

    with pytest.raises(ValueError, match="destructive"):
        @tool(destructive=True, is_destructive=False)
        def bad_dest(x: str) -> str:
            return x

    with pytest.raises(ValueError, match="destructive"):
        @tool(destructive=False, is_destructive=True)
        def bad_dest_rev(x: str) -> str:
            return x


# =============================================================================
# 2. ToolContext[DepsT] schema omission & runtime injection
# =============================================================================


def test_tool_context_omitted_from_schema_future_annotations_and_local_deps():
    @dataclass
    class LocalDeps:
        db_name: str

    @tool(read_only=True)
    async def fetch_record(
        ctx: ToolContext[LocalDeps],
        record_id: str,
        include_meta: bool = False,
    ) -> str:
        """Fetch a record by ID.

        Args:
            record_id: Identifier of the record.
            include_meta: Whether to include metadata.
        """
        return f"{ctx.deps.db_name}:{record_id}:{include_meta}"

    fn = Function.from_callable(fetch_record)
    props = fn.parameters["properties"]
    req = fn.parameters["required"]

    assert "ctx" not in props
    assert "ctx" not in req
    assert set(props.keys()) == {"record_id", "include_meta"}
    assert props["record_id"]["type"] == "string"
    assert props["include_meta"]["type"] == "boolean"
    assert req == ["record_id"]


def test_tool_context_omitted_from_schema_direct_runtime_annotations():
    # Build a function without `from __future__ import annotations` so annotations
    # are live runtime generic alias objects (ToolContext[GlobalDeps]).
    ns: Dict[str, Any] = {"ToolContext": ToolContext, "GlobalDeps": GlobalDeps, "tool": tool}
    code = compile(
        """
@tool(read_only=True)
def direct_lookup(context: ToolContext[GlobalDeps], order_id: str, limit: int = 5) -> str:
    '''Lookup order.'''
    return f"{context.deps.tenant}:{order_id}:{limit}"
""",
        "<direct_annotations>",
        "exec",
        dont_inherit=True,
    )
    exec(code, ns)
    direct_lookup = ns["direct_lookup"]
    # Confirm annotations are real runtime generic objects, not strings.
    assert not isinstance(direct_lookup.__annotations__["context"], str)

    fn = Function.from_callable(direct_lookup)
    assert "context" not in fn.parameters["properties"]
    assert "context" not in fn.parameters["required"]
    assert set(fn.parameters["properties"].keys()) == {"order_id", "limit"}
    assert fn.parameters["required"] == ["order_id"]


def test_tool_context_omitted_in_toolset_register_process_entrypoint():
    class MyToolset(Toolset):
        def __init__(self):
            super().__init__(name="custom_toolset")
            self.register(self.inspect_item, is_read_only=True)

        def inspect_item(self, ctx: ToolContext[GlobalDeps], item: str) -> str:
            return f"{ctx.deps.tenant}/{item}"

    ts = MyToolset()
    fn = ts.functions["inspect_item"]
    fn.process_entrypoint()
    assert "ctx" not in fn.parameters["properties"]
    assert "ctx" not in fn.parameters["required"]
    assert list(fn.parameters["properties"].keys()) == ["item"]


@pytest.mark.asyncio
async def test_tool_context_injected_sync_and_async_in_run_and_emit():
    @dataclass
    class AppDeps:
        tenant: str

    captured_events: List[Dict[str, Any]] = []

    @tool(read_only=True)
    async def async_tool(ctx: ToolContext[AppDeps], item: str) -> str:
        """Async tool reading ToolContext."""
        await asyncio.sleep(0)
        ctx.emit({"type": "custom.progress", "tenant": ctx.deps.tenant, "item": item})
        return json.dumps({
            "tenant": ctx.deps.tenant,
            "run_id": ctx.run_id,
            "tool_call_id": ctx.tool_call_id,
            "session_id": ctx.session_id,
            "cancelled": ctx.cancelled,
            "has_agent": ctx.agent is not None,
            "item": item,
        })

    @tool(read_only=True)
    def sync_tool(ctx: ToolContext[AppDeps], item: str) -> str:
        """Sync tool reading ToolContext inside thread pool."""
        return json.dumps({
            "tenant": ctx.deps.tenant,
            "run_id": ctx.run_id,
            "tool_call_id": ctx.tool_call_id,
            "session_id": ctx.session_id,
            "cancelled": ctx.cancelled,
            "item": item,
        })

    store = InMemorySessionStore()
    session_async = Session(session_id="sess-async-1", store=store)
    agent_async = Agent(
        name="AsyncCtxAgent",
        model=_SingleToolCallModel(),
        tools=[async_tool],
    )
    agent_async._event_callback = lambda ev: captured_events.append(ev)

    res_async = await run(
        agent_async,
        "order-1",
        deps=AppDeps(tenant="acme"),
        session=session_async,
    )
    payload_async = json.loads(res_async.content.removeprefix("done:"))
    assert payload_async["tenant"] == "acme"
    assert payload_async["run_id"]
    assert payload_async["tool_call_id"] == "call_order-1"
    assert payload_async["session_id"] == "sess-async-1"
    assert payload_async["cancelled"] is False
    assert payload_async["has_agent"] is True
    assert payload_async["item"] == "order-1"
    assert any(
        ev.get("type") == "custom.progress" and ev.get("tenant") == "acme"
        for ev in captured_events
    )

    session_sync = Session(session_id="sess-sync-1", store=store)
    agent_sync = Agent(
        name="SyncCtxAgent",
        model=_SingleToolCallModel(),
        tools=[sync_tool],
    )
    res_sync = await run(
        agent_sync,
        "order-2",
        deps=AppDeps(tenant="globex"),
        session=session_sync,
    )
    payload_sync = json.loads(res_sync.content.removeprefix("done:"))
    assert payload_sync["tenant"] == "globex"
    assert payload_sync["run_id"]
    assert payload_sync["tool_call_id"] == "call_order-2"
    assert payload_sync["session_id"] == "sess-sync-1"
    assert payload_sync["cancelled"] is False
    assert payload_sync["item"] == "order-2"


@pytest.mark.asyncio
async def test_tool_context_cannot_be_overwritten_by_llm_args():
    @tool(read_only=True)
    def safe_tool(ctx: ToolContext[GlobalDeps], item: str) -> str:
        return f"{ctx.deps.tenant}:{item}"

    fn = Function.from_callable(safe_tool)
    state = RunState(deps=GlobalDeps(tenant="real-tenant"))
    with run_state_scope(state):
        fc = FunctionCall(
            function=fn,
            call_id="cid-1",
            arguments={"item": "abc", "ctx": "spoofed"},
        )
        ok = await fc.execute()
    assert ok is True
    assert fc.result == "real-tenant:abc"


@pytest.mark.asyncio
async def test_tool_context_concurrent_gather_isolation():
    @dataclass
    class TenantDeps:
        tenant_id: str
        request_num: int

    @tool(read_only=True)
    async def read_tenant_async(ctx: ToolContext[TenantDeps], item: str) -> str:
        await asyncio.sleep(0.01 * (5 - (ctx.deps.request_num % 5)))
        return f"{ctx.deps.tenant_id}:{ctx.deps.request_num}:{item}:{ctx.run_id}"

    @tool(read_only=True)
    def read_tenant_sync(ctx: ToolContext[TenantDeps], item: str) -> str:
        time.sleep(0.005)
        return f"{ctx.deps.tenant_id}:{ctx.deps.request_num}:{item}:{ctx.run_id}"

    for tool_fn in (read_tenant_async, read_tenant_sync):
        shared_agent = Agent(
            name="SharedAgent",
            model=_SingleToolCallModel(delay=0.005),
            tools=[tool_fn],
        )

        results = await asyncio.gather(
            *[
                run(
                    shared_agent,
                    f"item-{i}",
                    deps=TenantDeps(tenant_id=f"tenant-{i}", request_num=i),
                )
                for i in range(8)
            ]
        )

        seen_run_ids = set()
        for i, res in enumerate(results):
            body = res.content.removeprefix("done:")
            parts = body.split(":")
            assert parts[0] == f"tenant-{i}"
            assert parts[1] == str(i)
            assert parts[2] == f"item-{i}"
            seen_run_ids.add(parts[3])
        assert len(seen_run_ids) == 8


# =============================================================================
# 3. agentica.toolsets exports & lazy import behavior
# =============================================================================


def test_toolsets_lazy_import_does_not_load_heavy_optional_deps():
    code = """
import sys, time
t0 = time.perf_counter()
import agentica.toolsets as ts
dt_ms = (time.perf_counter() - t0) * 1000
heavy = [
    m for m in ("mcp", "agentica.tools.mcp_tool", "agentica.tools.browser_tool", "agentica.tools.cron_tool")
    if m in sys.modules
]
assert not heavy, f"Heavy modules eagerly imported: {heavy}"
assert "FileToolset" in ts.__all__
assert "MCPToolset" in ts.__all__
print(f"OK {dt_ms:.1f}ms")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_toolsets_all_exports_and_basic_instantiation(tmp_path):
    import agentica.toolsets as toolsets

    expected = [
        "FileToolset",
        "ShellToolset",
        "WebToolset",
        "TodoToolset",
        "MemoryToolset",
        "VisionToolset",
        "SubagentToolset",
        "SkillToolset",
        "MCPToolset",
        "BrowserToolset",
        "WorktreeToolset",
        "AskUserToolset",
        "CronToolset",
        "SupervisionToolset",
        "GoalToolset",
    ]
    for name in expected:
        cls = getattr(toolsets, name)
        assert issubclass(cls, Toolset), f"{name} must be a Toolset subclass"
        assert issubclass(cls, Tool), f"{name} must remain compatible with Tool"

    # FileToolset with SandboxPolicy and fail-loud conflict
    policy = SandboxPolicy.workspace_write([str(tmp_path)])
    file_ts = toolsets.FileToolset(work_dir=str(tmp_path), sandbox_policy=policy)
    assert {"read_file", "write_file", "apply_patch", "glob", "grep"}.issubset(file_ts.functions)
    assert file_ts._sandbox_config.enabled is True
    with pytest.raises(ValueError, match="sandbox_policy"):
        toolsets.FileToolset(
            work_dir=str(tmp_path),
            sandbox_policy=policy,
            sandbox_config=policy.to_sandbox_config(),
        )

    # ShellToolset with SandboxPolicy
    shell_ts = toolsets.ShellToolset(work_dir=str(tmp_path), sandbox_policy=policy)
    assert "execute" in shell_ts.functions
    assert shell_ts._sandbox_config.enabled is True

    # WebToolset composite (both search + fetch, and individual modes)
    async def fake_search(queries, max_results=5):
        return f"results:{queries}"

    web_both = toolsets.WebToolset(search_fn=fake_search)
    assert set(web_both.functions.keys()) == {"web_search", "fetch_url"}

    web_fetch_only = toolsets.WebToolset(include_search=False, include_fetch=True)
    assert set(web_fetch_only.functions.keys()) == {"fetch_url"}

    web_search_only = toolsets.WebToolset(include_search=True, include_fetch=False, search_fn=fake_search)
    assert set(web_search_only.functions.keys()) == {"web_search"}

    with pytest.raises(ValueError):
        toolsets.WebToolset(include_search=False, include_fetch=False)

    # TodoToolset & MemoryToolset
    todo_ts = toolsets.TodoToolset()
    assert "write_todos" in todo_ts.functions
    mem_ts = toolsets.MemoryToolset()
    assert {"save_memory", "forget_memory", "search_memory"}.issubset(mem_ts.functions)

    # MCPToolset exposes async context manager methods without requiring mcp at import time
    mcp_ts = toolsets.MCPToolset(url="http://localhost:9999/mcp")
    assert hasattr(mcp_ts, "__aenter__") and hasattr(mcp_ts, "__aexit__")


# =============================================================================
# 4. Enhanced Agent.as_tool(input_schema=..., propagate_cancel=..., propagate_usage=...)
# =============================================================================


class ResearchRequest(BaseModel):
    topic: str = Field(description="Research topic to investigate.")
    max_sources: int = Field(default=3, description="Maximum number of sources.")


@pytest.mark.asyncio
async def test_agent_as_tool_structured_input_schema():
    worker = Agent(name="Research Worker", instructions="Research topics.")
    fn = worker.as_tool(
        tool_name="research_worker",
        tool_description="Run structured research.",
        input_schema=ResearchRequest,
    )

    assert fn.name == "research_worker"
    assert set(fn.parameters["properties"].keys()) == {"topic", "max_sources"}
    assert fn.parameters["required"] == ["topic"]

    # process_entrypoint must preserve the structured Pydantic schema
    fn.process_entrypoint()
    assert set(fn.parameters["properties"].keys()) == {"topic", "max_sources"}
    assert fn.parameters["required"] == ["topic"]

    captured_prompts: List[str] = []

    async def fake_run(self, message=None, **kwargs):
        captured_prompts.append(str(message))
        return RunResponse(content=f"researched:{message}")

    with patch.object(Agent, "run", new=fake_run):
        fc = FunctionCall(
            function=fn,
            call_id="c-struct-1",
            arguments={"topic": "quantum computing", "max_sources": 5},
        )
        ok = await fc.execute()

    assert ok is True
    assert len(captured_prompts) == 1
    assert "topic: quantum computing" in captured_prompts[0]
    assert "max_sources: 5" in captured_prompts[0]
    assert "quantum computing" in fc.result

    # Invalid input_schema type fails loud at creation time
    with pytest.raises(TypeError, match="BaseModel"):
        worker.as_tool(input_schema=dict)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_agent_as_tool_propagate_cancel():
    worker = Agent(name="Slow Worker", instructions="Work slowly.")
    tool_fn = worker.as_tool(tool_name="slow_worker", propagate_cancel=True)

    # Case 1: parent RunState already cancelled before invocation
    cancelled_state = RunState(cancelled=True)
    with run_state_scope(cancelled_state):
        with pytest.raises(AgentCancelledError):
            await tool_fn.entrypoint("hello")

    # Case 2: parent RunState cancelled mid-flight cancels the child clone
    parent_state = RunState()
    child_cancelled = False
    started = asyncio.Event()

    async def slow_child_run(self, message=None, **kwargs):
        nonlocal child_cancelled
        started.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            child_cancelled = True
            raise
        return RunResponse(content="should not finish")

    with patch.object(Agent, "run", new=slow_child_run):
        with run_state_scope(parent_state):
            task = asyncio.create_task(tool_fn.entrypoint("long task"))
            await started.wait()
            parent_state.cancel()
            with pytest.raises(AgentCancelledError):
                await task

    assert child_cancelled is True

    # Case 3: propagate_cancel=False ignores parent soft-cancel flag
    tool_no_cancel = worker.as_tool(tool_name="no_cancel_worker", propagate_cancel=False)
    with patch.object(Agent, "run", new_callable=AsyncMock, return_value=RunResponse(content="ok")):
        with run_state_scope(RunState(cancelled=True)):
            assert await tool_no_cancel.entrypoint("hello") == "ok"


@pytest.mark.asyncio
async def test_agent_as_tool_propagate_usage():
    parent = Agent(name="Orchestrator", instructions="Delegate work.")
    worker = Agent(name="Worker", instructions="Do work.")

    tool_fn = worker.as_tool(tool_name="worker_tool", propagate_usage=True)
    tool_fn._agent = parent

    child_tracker = CostTracker()
    child_tracker.record(model_id="gpt-4o-mini", input_tokens=200, output_tokens=80)
    mock_resp = RunResponse(content="done", cost_tracker=child_tracker)

    parent_state = RunState()
    parent_state._target_agent = parent

    with patch.object(Agent, "run", new_callable=AsyncMock, return_value=mock_resp):
        with run_state_scope(parent_state):
            out = await tool_fn.entrypoint("compute")

    assert out == "done"
    assert parent._subagent_cost_tracker is not None
    assert parent._subagent_cost_tracker.turns == 1
    assert parent._subagent_cost_tracker.total_input_tokens == 200
    assert parent._subagent_cost_tracker.total_output_tokens == 80

    # Ensure no undeclared dynamic attribute is attached to RunState.
    assert not hasattr(parent_state, "subagent_cost_tracker")

    # When parent has an active RunResponse, child spend flows into
    # parent.run_response.subagent_cost_tracker and total_cost_usd.
    parent_tracker = CostTracker()
    parent_tracker.record(model_id="gpt-4o-mini", input_tokens=100, output_tokens=50)
    parent.run_response = RunResponse(cost_tracker=parent_tracker)
    base_cost = parent.run_response.total_cost_usd

    with patch.object(Agent, "run", new_callable=AsyncMock, return_value=mock_resp):
        with run_state_scope(parent_state):
            out_with_resp = await tool_fn.entrypoint("compute-2")

    assert out_with_resp == "done"
    assert parent.run_response.subagent_cost_tracker is not None
    assert parent.run_response.subagent_cost_tracker.turns == 1
    assert parent.run_response.subagent_cost_tracker.total_input_tokens == 200
    assert parent.run_response.subagent_cost_tracker.total_output_tokens == 80
    assert parent.run_response.total_cost_usd == pytest.approx(
        base_cost + child_tracker.total_cost_usd
    )

    # propagate_usage=False leaves parent trackers untouched
    parent2 = Agent(name="Orchestrator2", instructions="Delegate.")
    parent2.run_response = RunResponse(cost_tracker=CostTracker())
    tool_no_usage = worker.as_tool(tool_name="worker_no_usage", propagate_usage=False)
    tool_no_usage._agent = parent2
    state2 = RunState()
    state2._target_agent = parent2

    with patch.object(Agent, "run", new_callable=AsyncMock, return_value=mock_resp):
        with run_state_scope(state2):
            out2 = await tool_no_usage.entrypoint("compute")

    assert out2 == "done"
    assert parent2._subagent_cost_tracker is None
    assert parent2.run_response.subagent_cost_tracker is None


# =============================================================================
# 5. Review regression tests: thread safety, globals precedence, toolset cloning
# =============================================================================


def test_safe_validate_call_multithreaded_no_annotations_race():
    """8 concurrent threads calling Function.from_callable(shared_fn) must never
    mutate __annotations__ or leak ctx into parameters['properties']/['required']."""
    @dataclass
    class SharedLocalDeps:
        tag: str

    @tool(read_only=True)
    def shared_fn(ctx: ToolContext[SharedLocalDeps], query: str, limit: int = 10) -> str:
        """Shared tool function."""
        return f"{ctx.deps.tag}:{query}:{limit}"

    original_wrapper_ann = dict(shared_fn.__annotations__)
    original_inner_ann = dict(shared_fn.__wrapped__.__annotations__)

    num_threads = 8
    iters_per_thread = 30
    barrier = threading.Barrier(num_threads)
    errors: List[str] = []

    def worker(tid: int) -> None:
        barrier.wait()
        for i in range(iters_per_thread):
            fn = Function.from_callable(shared_fn)
            props = fn.parameters.get("properties", {})
            req = fn.parameters.get("required", [])
            if "ctx" in props or "ctx" in req:
                errors.append(f"t{tid}#{i}: ctx leaked into schema: {fn.parameters}")
            if set(props.keys()) != {"query", "limit"} or req != ["query"]:
                errors.append(f"t{tid}#{i}: wrong schema: {fn.parameters}")
            # Original annotations must remain untouched on every iteration.
            if shared_fn.__annotations__ != original_wrapper_ann:
                errors.append(f"t{tid}#{i}: wrapper __annotations__ mutated")
            if shared_fn.__wrapped__.__annotations__ != original_inner_ann:
                errors.append(f"t{tid}#{i}: inner __annotations__ mutated")

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = [pool.submit(worker, t) for t in range(num_threads)]
        for fut in futures:
            fut.result()

    assert not errors, "\n".join(errors[:5])
    assert shared_fn.__annotations__ == original_wrapper_ann
    assert shared_fn.__wrapped__.__annotations__ == original_inner_ann


def test_user_module_globals_win_over_decorator_module_globals():
    """Innermost user function globals must win over agentica.tools.decorators
    globals when resolving both ToolContext aliases and parameter type hints."""
    user_mod = types.ModuleType("tests._synthetic_user_tool_mod")
    exec(
        """
from __future__ import annotations
from agentica.tools.context import ToolContext
from agentica.tools.decorators import tool

# Deliberately collide with names imported in agentica.tools.decorators:
# decorators.py imports `Optional` and `Union` from `typing`.
Optional = int
Union = ToolContext

def build_tool():
    class LocalDeps:
        def __init__(self, scope: str) -> None:
            self.scope = scope

    @tool(read_only=True)
    def shadowed_tool(ctx: Union[LocalDeps], count: Optional, label: str = "a") -> str:
        '''Uses user-module globals that shadow decorators.py imports.'''
        return f"{ctx.deps.scope}:{count}:{label}"

    return LocalDeps, shadowed_tool
""",
        user_mod.__dict__,
    )

    LocalDeps, shadowed_tool = user_mod.build_tool()
    fn = Function.from_callable(shadowed_tool)

    # `ctx: Union[LocalDeps]` resolved via user_mod.Union (= ToolContext), NOT decorators.Union
    assert "ctx" not in fn.parameters["properties"]
    assert "ctx" not in fn.parameters["required"]
    # `count: Optional` resolved via user_mod.Optional (= int -> JSON type "number"),
    # NOT decorators.Optional (typing.Optional)
    assert fn.parameters["properties"]["count"]["type"] == "number"
    assert fn.parameters["properties"]["label"]["type"] == "string"
    assert fn.parameters["required"] == ["count"]

    # Runtime execution validates `count` as int (user_mod.Optional) and injects ToolContext
    state = RunState(deps=LocalDeps(scope="user-win"))
    with run_state_scope(state):
        fc = FunctionCall(function=fn, call_id="cid-glob", arguments={"count": "42"})
        ok = asyncio.run(fc.execute())
    assert ok is True
    assert fc.result == "user-win:42:a"


def test_web_toolset_clone_for_background_and_multi_mcp_toolset_clone():
    from agentica.toolsets import MCPToolset, MultiMCPToolset, WebToolset

    async def custom_search(queries, max_results=5):
        return "custom"

    # Search-only with non-background-safe custom search_fn -> returns None
    ws_custom_only = WebToolset(include_search=True, include_fetch=False, search_fn=custom_search)
    assert ws_custom_only.clone_for_background() is None

    # Fetch-only whose underlying clone returns None -> returns None
    ws_fetch = WebToolset(include_search=False, include_fetch=True)
    with patch.object(ws_fetch.fetch_tool, "clone_for_background", return_value=None):
        assert ws_fetch.clone_for_background() is None

    # Both enabled with custom search_fn -> background clone keeps fetch_url cleanly
    ws_both = WebToolset(include_search=True, include_fetch=True, search_fn=custom_search)
    bg_both = ws_both.clone_for_background()
    assert isinstance(bg_both, WebToolset)
    assert set(bg_both.functions.keys()) == {"fetch_url"}
    assert not hasattr(bg_both, "_search_fn")

    # MultiMCPToolset.clone() and clone_for_background() preserve MultiMCPToolset type
    m1 = MCPToolset(url="http://localhost:9001/mcp")
    m2 = MCPToolset(url="http://localhost:9002/mcp")
    multi = MCPToolset.combine([m1, m2])
    assert isinstance(multi, MultiMCPToolset)

    cloned = multi.clone()
    assert isinstance(cloned, MultiMCPToolset)
    assert len(cloned.tools) == 2

    bg_multi = multi.clone_for_background()
    assert isinstance(bg_multi, MultiMCPToolset)
    assert len(bg_multi.tools) == 2


def test_toolsets_exports_register_web_search_backend():
    from agentica.tools.builtin.web_tools import register_web_search_backend as canonical
    from agentica.toolsets import register_web_search_backend
    from agentica.toolsets.web import register_web_search_backend as web_export

    assert register_web_search_backend is canonical
    assert web_export is canonical
