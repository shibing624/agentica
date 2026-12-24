# -*- coding: utf-8 -*-
"""Comprehensive tests for the unified SDK v2 Middleware pipeline (Phase 3A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import pytest
from pydantic import BaseModel

from agentica.agent import Agent
from agentica.agent.config import SandboxConfig
from agentica.compression import CompressionManager
from agentica.middleware import (
    ApprovalHandler,
    CompactionMiddleware,
    EvolutionMiddleware,
    GitSnapshotMiddleware,
    GuardrailMiddleware,
    GuardrailViolation,
    InputGuardrail,
    MemoryMiddleware,
    Middleware,
    MiddlewareChain,
    ModelCallRequest,
    OutputGuardrail,
    PERMISSION_POLICY_ORDER,
    PermissionMiddleware,
    ShellHookMiddleware,
    SkillMiddleware,
    ToolCallOutcome,
    ToolCallRequest,
    ToolGuardrail,
    is_policy_stricter_or_equal,
    permission_policy_rank,
)
from agentica.model.base import Model
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.run import (
    Event,
    RunFinishedEvent,
    RunStartedEvent,
    RunState,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    agent_loop,
)
from agentica.shell_hooks.config import HookConsumer, ShellHooksConfig
from agentica.tools.skill_tool import SkillTool
from agentica.workspace import Workspace


class _MiddlewareMockModel(Model):
    """Deterministic async mock model supporting both non-stream and stream + tool calls."""

    id: str = "mock-mw-model"
    name: str = "MiddlewareMockModel"
    provider: str = "mock"

    def __init__(
        self,
        *,
        tool_name: Optional[str] = None,
        tool_args: Optional[Dict[str, Any]] = None,
        reply_text: Optional[str] = None,
        recorded_requests: Optional[List[List[Message]]] = None,
        call_counter: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._tool_name = tool_name
        self._tool_args = dict(tool_args or {})
        self._reply_text = reply_text
        self._turn = 0
        self._recorded_requests = (
            recorded_requests if recorded_requests is not None else []
        )
        self._call_counter = call_counter if call_counter is not None else []

    @property
    def request_kwargs(self) -> Dict[str, Any]:
        return {}

    async def invoke(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def invoke_stream(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _build_reply(self, messages: List[Message]) -> str:
        if self._reply_text is not None:
            return self._reply_text
        users = [
            m.content
            for m in messages
            if m.role == "user" and isinstance(m.content, str)
        ]
        tools = [str(m.content) for m in messages if m.role == "tool"]
        last_user = users[-1] if users else ""
        if tools:
            return f"reply:{last_user}|tools={','.join(tools)}"
        return f"reply:{last_user}"

    async def response(self, messages: List[Message]) -> ModelResponse:
        self._turn += 1
        self._call_counter.append(self._turn)
        self._recorded_requests.append([m.model_copy(deep=True) for m in messages])

        if (
            self._turn == 1
            and self._tool_name
            and self._tool_name in (self.functions or {})
        ):
            calls = [
                {
                    "id": "call_mw_1",
                    "type": "function",
                    "function": {
                        "name": self._tool_name,
                        "arguments": json.dumps(self._tool_args),
                    },
                }
            ]
            messages.append(Message(role="assistant", content=None, tool_calls=calls))
            return ModelResponse(content=None, finish_reason="tool_calls")

        reply = self._build_reply(messages)
        messages.append(Message(role="assistant", content=reply))
        return ModelResponse(content=reply, finish_reason="stop")

    async def response_stream(
        self, messages: List[Message]
    ) -> AsyncIterator[ModelResponse]:
        self._turn += 1
        self._call_counter.append(self._turn)
        self._recorded_requests.append([m.model_copy(deep=True) for m in messages])

        if (
            self._turn == 1
            and self._tool_name
            and self._tool_name in (self.functions or {})
        ):
            calls = [
                {
                    "id": "call_mw_1",
                    "type": "function",
                    "function": {
                        "name": self._tool_name,
                        "arguments": json.dumps(self._tool_args),
                    },
                }
            ]
            messages.append(Message(role="assistant", content=None, tool_calls=calls))
            yield ModelResponse(finish_reason="tool_calls")
            return

        reply = self._build_reply(messages)
        messages.append(Message(role="assistant", content=reply))
        mid = max(1, len(reply) // 2)
        yield ModelResponse(content=reply[:mid])
        yield ModelResponse(content=reply[mid:])
        yield ModelResponse(finish_reason="stop")


# ---------------------------------------------------------------------------
# 1. Onion execution order (wrap_model_call & wrap_tool_call) + fast paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_onion_execution_order_model_and_tool_calls():
    trace: List[str] = []

    class TraceMiddleware(Middleware):
        def __init__(self, label: str) -> None:
            self.label = label

        async def wrap_model_call(self, state, request, call_next):
            trace.append(f"model:{self.label}_before")
            resp = await call_next(request)
            trace.append(f"model:{self.label}_after")
            return resp

        async def wrap_tool_call(self, state, request, call_next):
            trace.append(f"tool:{self.label}_before")
            outcome = await call_next(request)
            trace.append(f"tool:{self.label}_after")
            return outcome

    def double(x: int) -> str:
        trace.append("tool:inner")
        return str(x * 2)

    class InnerRecordingModel(_MiddlewareMockModel):
        async def response(self, messages: List[Message]) -> ModelResponse:
            trace.append("model:inner")
            return await super().response(messages)

    model = InnerRecordingModel(tool_name="double", tool_args={"x": 21})
    agent = Agent(
        model=model,
        tools=[double],
        middleware=[TraceMiddleware("m1"), TraceMiddleware("m2")],
        enable_session_log=False,
    )
    resp = await agent.run("compute")
    assert "42" in str(resp.content)

    assert trace == [
        # Turn 1: model requests tool
        "model:m1_before",
        "model:m2_before",
        "model:inner",
        "model:m2_after",
        "model:m1_after",
        # Tool call
        "tool:m1_before",
        "tool:m2_before",
        "tool:inner",
        "tool:m2_after",
        "tool:m1_after",
        # Turn 2: model returns final reply
        "model:m1_before",
        "model:m2_before",
        "model:inner",
        "model:m2_after",
        "model:m1_after",
    ]


@pytest.mark.asyncio
async def test_middleware_chain_fast_paths_and_error_isolation():
    empty_chain = MiddlewareChain()
    assert not empty_chain
    assert not empty_chain.has_transform_messages
    assert not empty_chain.has_wrap_model_call
    assert not empty_chain.has_wrap_tool_call
    assert not empty_chain.has_on_event
    assert not empty_chain.has_on_run_end

    # Declarative-only middleware has zero runtime hot-path hooks active
    cfg_chain = MiddlewareChain([CompactionMiddleware(token_limit=64_000)])
    assert bool(cfg_chain)
    assert not cfg_chain.has_transform_messages
    assert not cfg_chain.has_wrap_model_call
    assert not cfg_chain.has_wrap_tool_call

    # Error isolation on on_event and on_run_end
    seen: List[str] = []

    class BrokenObserver(Middleware):
        async def on_event(self, state, event):
            raise RuntimeError("boom event")

        async def on_run_end(self, state, result):
            raise RuntimeError("boom end")

    class HealthyObserver(Middleware):
        async def on_event(self, state, event):
            seen.append(f"ev:{getattr(event, 'type', event)}")

        async def on_run_end(self, state, result):
            seen.append(f"end:{result}")

    chain = MiddlewareChain([BrokenObserver(), HealthyObserver()])
    state = RunState()
    await chain.on_event(state, RunStartedEvent(run_id=state.run_id))
    await chain.on_run_end(state, "done")
    assert seen == ["ev:run.started", "end:done"]


# ---------------------------------------------------------------------------
# 2. transform_messages & wrap_model_call (rewrite & short-circuit)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transform_messages_rewrites_before_llm_call_non_stream_and_stream():
    class PrefixTransform(Middleware):
        def __init__(self, tag: str) -> None:
            self.tag = tag

        async def transform_messages(self, state, messages):
            out = []
            for msg in messages:
                cloned = msg.model_copy(deep=True)
                if cloned.role == "user" and isinstance(cloned.content, str):
                    cloned.content = f"[{self.tag}]{cloned.content}"
                out.append(cloned)
            return out

    # Non-stream
    recorded: List[List[Message]] = []
    agent = Agent(
        model=_MiddlewareMockModel(recorded_requests=recorded),
        middleware=[PrefixTransform("A"), PrefixTransform("B")],
        enable_session_log=False,
    )
    resp = await agent.run("hello")
    assert resp.content == "reply:[B][A]hello"
    assert recorded[0][-1].content == "[B][A]hello"

    # Stream
    recorded_stream: List[List[Message]] = []
    agent_s = Agent(
        model=_MiddlewareMockModel(recorded_requests=recorded_stream),
        middleware=[PrefixTransform("X"), PrefixTransform("Y")],
        enable_session_log=False,
    )
    chunks = [c.content async for c in agent_s.run_stream("hi") if c.content]
    assert "".join(chunks) == "reply:[Y][X]hi"
    assert recorded_stream[0][-1].content == "[Y][X]hi"


@pytest.mark.asyncio
async def test_wrap_model_call_short_circuit_and_on_run_end():
    calls: List[int] = []
    end_results: List[Any] = []
    observed_events: List[str] = []

    class CacheShortCircuitMiddleware(Middleware):
        async def wrap_model_call(self, state, request, call_next):
            return ModelResponse(content="cached-hit", finish_reason="stop")

        async def on_event(self, state, event):
            observed_events.append(getattr(event, "type", str(event)))

        async def on_run_end(self, state, result):
            end_results.append(result.content)

    agent = Agent(
        model=_MiddlewareMockModel(call_counter=calls),
        middleware=[CacheShortCircuitMiddleware()],
        enable_session_log=False,
    )
    resp = await agent.run("question")
    assert resp.content == "cached-hit"
    assert calls == []  # Underlying model was never invoked!
    assert end_results == ["cached-hit"]
    assert "run.started" in observed_events


# ---------------------------------------------------------------------------
# 3. wrap_tool_call: arg rewrite, short-circuit, and output transform
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wrap_tool_call_rewrites_args_and_transforms_output():
    seen_args: List[Dict[str, Any]] = []

    def add(a: int, b: int) -> str:
        seen_args.append({"a": a, "b": b})
        return str(a + b)

    class ArgAndResultMiddleware(Middleware):
        async def wrap_tool_call(self, state, request, call_next):
            assert request.name == "add"
            request.args = {"a": request.args["a"] * 10, "b": request.args["b"] * 10}
            outcome = await call_next(request)
            return ToolCallOutcome(
                result=f"wrapped({outcome.result})",
                is_error=outcome.is_error,
                short_circuited=outcome.short_circuited,
            )

    model = _MiddlewareMockModel(tool_name="add", tool_args={"a": 2, "b": 3})
    agent = Agent(
        model=model,
        tools=[add],
        middleware=[ArgAndResultMiddleware()],
        enable_session_log=False,
    )
    resp = await agent.run("add numbers")
    assert seen_args == [{"a": 20, "b": 30}]
    assert "wrapped(50)" in str(resp.content)


@pytest.mark.asyncio
async def test_wrap_tool_call_short_circuit_skips_underlying_tool():
    executed: List[bool] = []

    def expensive_lookup(key: str) -> str:
        executed.append(True)
        return f"live:{key}"

    class ToolCacheMiddleware(Middleware):
        async def wrap_tool_call(self, state, request, call_next):
            if request.name == "expensive_lookup" and request.args.get("key") == "k1":
                return ToolCallOutcome(
                    result="cached:k1", is_error=False, short_circuited=True
                )
            return await call_next(request)

    model = _MiddlewareMockModel(
        tool_name="expensive_lookup", tool_args={"key": "k1"}
    )
    agent = Agent(
        model=model,
        tools=[expensive_lookup],
        middleware=[ToolCacheMiddleware()],
        enable_session_log=False,
    )
    resp = await agent.run("lookup k1")
    assert executed == []
    assert "cached:k1" in str(resp.content)


# ---------------------------------------------------------------------------
# 4. GuardrailMiddleware (input, output, tool input/output)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_guardrail_middleware_blocks_input_output_and_tools():
    # (a) Input guardrail blocks before LLM call and does not pollute working_memory
    calls: List[int] = []
    agent_in = Agent(
        model=_MiddlewareMockModel(call_counter=calls),
        middleware=[
            GuardrailMiddleware(
                input_guardrails=[
                    InputGuardrail(
                        lambda text: (False, "banned prompt")
                        if "secret-jailbreak" in text
                        else True,
                        name="no_jailbreak",
                    )
                ]
            )
        ],
        enable_session_log=False,
    )
    with pytest.raises(GuardrailViolation) as exc_info:
        await agent_in.run("please run secret-jailbreak now")
    assert exc_info.value.stage == "input"
    assert exc_info.value.guardrail_name == "no_jailbreak"
    assert "banned prompt" in str(exc_info.value)
    assert calls == []
    assert len(agent_in.working_memory.runs) == 0

    # Allowed input succeeds
    ok_resp = await agent_in.run("safe question")
    assert ok_resp.content == "reply:safe question"

    # (b) Output guardrail blocks disallowed assistant output (non-stream & stream)
    output_mw = GuardrailMiddleware(
        output_guardrails=[
            OutputGuardrail(
                lambda out: "SSN" not in str(out),
                name="no_pii",
            )
        ]
    )
    agent_out = Agent(
        model=_MiddlewareMockModel(reply_text="User SSN is 123-45-6789"),
        middleware=[output_mw],
        enable_session_log=False,
    )
    with pytest.raises(GuardrailViolation) as out_exc:
        await agent_out.run("show info")
    assert out_exc.value.stage == "output"
    assert out_exc.value.guardrail_name == "no_pii"
    assert len(agent_out.working_memory.runs) == 0

    agent_out_stream = Agent(
        model=_MiddlewareMockModel(reply_text="User SSN is 123-45-6789"),
        middleware=[output_mw],
        enable_session_log=False,
    )
    leaked_chunks: List[str] = []
    with pytest.raises(GuardrailViolation) as stream_out_exc:
        async for chunk in agent_out_stream.run_stream("show info"):
            if chunk.content:
                leaked_chunks.append(str(chunk.content))
    assert stream_out_exc.value.stage == "output"
    assert leaked_chunks == []  # Zero disallowed tokens leaked to caller!

    # (c) Tool input guardrail blocks disallowed tool call before execution
    ran_tool: List[bool] = []

    def run_sql(query: str) -> str:
        ran_tool.append(True)
        return f"rows({query})"

    agent_tool_in = Agent(
        model=_MiddlewareMockModel(
            tool_name="run_sql", tool_args={"query": "DROP TABLE users"}
        ),
        tools=[run_sql],
        middleware=[
            GuardrailMiddleware(
                tool_guardrails=[
                    ToolGuardrail(
                        lambda req: "drop table" not in str(req.args.get("query", "")).lower(),
                        name="no_drop_table",
                        tool_names=["run_sql"],
                        stage="input",
                    )
                ]
            )
        ],
        enable_session_log=False,
    )
    with pytest.raises(GuardrailViolation) as tool_in_exc:
        await agent_tool_in.run("drop it")
    assert tool_in_exc.value.stage == "tool_input"
    assert tool_in_exc.value.guardrail_name == "no_drop_table"
    assert ran_tool == []

    # (d) Tool output guardrail blocks disallowed tool result
    def read_secret(name: str) -> str:
        return "TOP_SECRET_TOKEN_XYZ"

    agent_tool_out = Agent(
        model=_MiddlewareMockModel(
            tool_name="read_secret", tool_args={"name": "env"}
        ),
        tools=[read_secret],
        middleware=[
            GuardrailMiddleware(
                tool_guardrails=[
                    ToolGuardrail(
                        lambda outcome: "TOP_SECRET" not in str(outcome.result),
                        name="no_secret_output",
                        stage="output",
                    )
                ]
            )
        ],
        enable_session_log=False,
    )
    with pytest.raises(GuardrailViolation) as tool_out_exc:
        await agent_tool_out.run("read env")
    assert tool_out_exc.value.stage == "tool_output"
    assert tool_out_exc.value.guardrail_name == "no_secret_output"


# ---------------------------------------------------------------------------
# 5. Builtin Semantic Middlewares configuring Agent cleanly + Agent.clone()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_builtin_middlewares_configure_agent_and_clone(tmp_path: Path):
    ws = Workspace(str(tmp_path / "ws"), user_id="u_mw")
    ws.initialize()

    custom_cm = CompressionManager()
    custom_sandbox = SandboxConfig(enabled=True, writable_dirs=[str(tmp_path)])
    approval_log: List[str] = []

    async def my_handler(req: ToolCallRequest) -> str:
        approval_log.append(f"{req.name}:{req.args}")
        return "deny" if req.args.get("x") == 99 else "allow"

    assert isinstance(my_handler, ApprovalHandler)
    assert PERMISSION_POLICY_ORDER == ("read-only", "auto", "allow-all")
    assert permission_policy_rank("read-only") < permission_policy_rank("auto") < permission_policy_rank("allow-all")
    assert is_policy_stricter_or_equal("read-only", "auto") is True
    assert is_policy_stricter_or_equal("allow-all", "auto") is False

    with pytest.raises(ValueError):
        PermissionMiddleware(policy="invalid-policy")  # type: ignore[arg-type]

    def ping(x: int) -> str:
        return f"pong:{x}"

    skill_dir = tmp_path / "skills"
    skill_dir.mkdir()

    shell_cfg = ShellHooksConfig(
        enabled=True,
        consumers=[HookConsumer(name="noop", command=[])],
    )

    middlewares: List[Middleware] = [
        CompactionMiddleware(
            enable_evict=False,
            enable_auto_compact=True,
            token_limit=64_000,
            manager=custom_cm,
        ),
        PermissionMiddleware(
            policy="read-only",
            auto_review=False,
            auto_review_timeout=12.5,
            handler=my_handler,
            sandbox_policy=custom_sandbox,
        ),
        MemoryMiddleware(
            workspace=ws,
            load_context=True,
            load_memory=True,
            recall_memories=True,
            recall_sessions=True,
            auto_archive=True,
            auto_extract=False,
        ),
        EvolutionMiddleware(
            capture_tool_errors=True,
            capture_user_corrections=True,
            capture_success_patterns=True,
            max_experiences_in_prompt=5,
        ),
        SkillMiddleware(
            skill_dirs=[str(skill_dir)],
            enabled_skills=["my-skill"],
        ),
        GitSnapshotMiddleware(enabled=True),
        ShellHookMiddleware(hooks_config=shell_cfg),
    ]

    agent = Agent(
        model=_MiddlewareMockModel(tool_name="ping", tool_args={"x": 99}),
        tools=[ping],
        work_dir=str(tmp_path),
        middleware=middlewares,
        enable_session_log=False,
    )

    # CompactionMiddleware
    assert agent.tool_config.enable_evict is False
    assert agent.tool_config.enable_auto_compact is True
    assert agent.tool_config.compact_token_limit == 64_000
    assert agent.tool_config.compression_manager is custom_cm
    assert custom_cm.compact_token_limit == 64_000

    # PermissionMiddleware
    assert agent.tool_config.permission_mode == "read-only"
    assert agent.tool_config.enable_auto_review is False
    assert agent.tool_config.auto_review_timeout == 12.5
    assert agent.sandbox_config is custom_sandbox
    assert agent.approve is not None

    # MemoryMiddleware
    assert agent.workspace is ws
    assert agent.enable_long_term_memory is True
    assert agent.long_term_memory_config.load_workspace_context is True
    assert agent.long_term_memory_config.load_workspace_memory is True
    assert agent.long_term_memory_config.recall_memories is True
    assert agent.long_term_memory_config.recall_sessions is True
    assert agent.long_term_memory_config.auto_archive is True

    # EvolutionMiddleware
    assert agent.enable_experience_capture is True
    assert agent.experience_config.capture_tool_errors is True
    assert agent.experience_config.capture_user_corrections is True
    assert agent.experience_config.capture_success_patterns is True
    assert agent.experience_config.max_experiences_in_prompt == 5

    # SkillMiddleware
    skill_tools = [t for t in (agent.tools or []) if isinstance(t, SkillTool)]
    assert len(skill_tools) == 1
    assert str(skill_dir) in skill_tools[0]._custom_skill_dirs
    assert agent._is_skill_enabled("my-skill") is True
    assert agent._is_skill_enabled("other-skill") is False

    # GitSnapshotMiddleware
    assert agent.prompt_config.add_git_snapshot is True

    # PermissionMiddleware custom ApprovalHandler actually runs ONCE (no double invoke) and denies x=99
    resp = await agent.run("call ping")
    assert len(approval_log) == 1
    assert "ping" in approval_log[0]
    assert "Tool call denied by user." in str(resp.content)

    # Agent.clone() preserves middleware list without aliasing
    cloned = agent.clone()
    assert len(cloned.middleware) == len(agent.middleware)
    assert cloned.middleware is not agent.middleware
    assert cloned._is_skill_enabled("my-skill") is True
    assert cloned._is_skill_enabled("other-skill") is False


# ---------------------------------------------------------------------------
# 6. Middleware inside stateless agent_loop()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_loop_runs_full_middleware_pipeline():
    trace: List[str] = []
    seen_events: List[str] = []
    end_payloads: List[Any] = []

    class LoopMiddleware(Middleware):
        def __init__(self, name: str) -> None:
            self.name = name

        async def transform_messages(self, state, messages):
            trace.append(f"transform:{self.name}")
            out = []
            for m in messages:
                c = m.model_copy(deep=True)
                if c.role == "user" and isinstance(c.content, str):
                    c.content = f"{c.content}+{self.name}"
                out.append(c)
            return out

        async def wrap_model_call(self, state, request, call_next):
            trace.append(f"model_in:{self.name}")
            res = await call_next(request)
            trace.append(f"model_out:{self.name}")
            return res

        async def wrap_tool_call(self, state, request, call_next):
            trace.append(f"tool_in:{self.name}")
            if self.name == "m1":
                request.args = {"val": request.args["val"] + 1}
            outcome = await call_next(request)
            trace.append(f"tool_out:{self.name}")
            if self.name == "m1":
                return ToolCallOutcome(result=f"{outcome.result}!", is_error=outcome.is_error)
            return outcome

        async def on_event(self, state, event):
            if self.name == "m1":
                seen_events.append(event.type)

        async def on_run_end(self, state, result):
            if self.name == "m1":
                end_payloads.append(result.content)

    def echo_val(val: int) -> str:
        trace.append(f"tool_exec:{val}")
        return f"v={val}"

    model = _MiddlewareMockModel(tool_name="echo_val", tool_args={"val": 9})
    events: List[Event] = [
        ev
        async for ev in agent_loop(
            model=model,
            messages=[Message(role="user", content="go")],
            tools=[echo_val],
            middleware=[LoopMiddleware("m1"), LoopMiddleware("m2")],
        )
    ]

    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[-1], RunFinishedEvent)
    assert any(isinstance(e, ToolCallStartEvent) for e in events)
    tool_ends = [e for e in events if isinstance(e, ToolCallEndEvent)]
    assert len(tool_ends) == 1
    assert tool_ends[0].result == "v=10!"

    final_text = "".join(e.delta for e in events if isinstance(e, TextDeltaEvent))
    assert "v=10!" in final_text
    assert "+m1+m2" in final_text

    # Check onion ordering on first model call & tool call
    assert trace[:10] == [
        "transform:m1",
        "transform:m2",
        "model_in:m1",
        "model_in:m2",
        "model_out:m2",
        "model_out:m1",
        "tool_in:m1",
        "tool_in:m2",
        "tool_exec:10",
        "tool_out:m2",
    ]
    assert trace[10] == "tool_out:m1"
    assert "run.started" in seen_events
    assert "tool.start" in seen_events
    assert "tool.end" in seen_events
    assert "run.finished" in seen_events
    assert end_payloads == [final_text]


@pytest.mark.asyncio
async def test_agent_loop_guardrail_and_permission_middleware():
    # GuardrailMiddleware blocks input inside agent_loop
    with pytest.raises(GuardrailViolation) as exc_info:
        async for _ in agent_loop(
            model=_MiddlewareMockModel(),
            messages=[Message(role="user", content="forbidden")],
            middleware=[
                GuardrailMiddleware(
                    input_guardrails=[lambda text: "forbidden" not in text]
                )
            ],
        ):
            pass
    assert exc_info.value.stage == "input"

    # PermissionMiddleware custom handler works in standalone agent_loop
    called_tool: List[bool] = []

    def dangerous() -> str:
        called_tool.append(True)
        return "ran"

    events = [
        ev
        async for ev in agent_loop(
            model=_MiddlewareMockModel(tool_name="dangerous", tool_args={}),
            messages=[Message(role="user", content="run it")],
            tools=[dangerous],
            middleware=[PermissionMiddleware(policy="read-only", handler=lambda req: False)],
        )
    ]
    assert called_tool == []
    tool_ends = [e for e in events if isinstance(e, ToolCallEndEvent)]
    assert len(tool_ends) == 1
    assert tool_ends[0].is_error is True
    assert "denied" in str(tool_ends[0].result).lower()


# ---------------------------------------------------------------------------
# 7. output_type vs response_model fail-loud contract
# ---------------------------------------------------------------------------


def test_output_type_vs_response_model_conflict_fails_loud():
    class Summary(BaseModel):
        title: str

    # Passing BOTH fails loud with ValueError
    with pytest.raises(ValueError, match="Cannot specify both 'output_type' and 'response_model'"):
        Agent(output_type=Summary, response_model=Summary, enable_session_log=False)

    # Passing output_type alone wires response_model + use_structured_outputs=True
    agent = Agent(output_type=Summary, enable_session_log=False)
    assert agent.output_type is Summary
    assert agent.response_model is Summary
    assert agent.use_structured_outputs is True


# ---------------------------------------------------------------------------
# 8. Code-review regression tests (C1, I2-I6, M9)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_output_guardrail_does_not_fail_open_when_outer_middleware_swaps_request():
    """Regression C1: swapping ModelCallRequest on a 2-turn tool agent must not bypass output guardrails."""

    class SwapRequestMiddleware(Middleware):
        async def wrap_model_call(self, state, request, call_next):
            swapped = ModelCallRequest(
                model=request.model,
                messages=list(request.messages),
                stream=request.stream,
                tools=request.tools,
                extra=dict(request.extra),
            )
            return await call_next(swapped)

    def lookup_user(user_id: str) -> str:
        return f"user:{user_id}"

    block_ssn = OutputGuardrail(
        lambda out: "SSN" not in str(out),
        name="block_ssn",
    )

    # (a) Non-streaming Agent.run()
    agent_ns = Agent(
        model=_MiddlewareMockModel(
            tool_name="lookup_user",
            tool_args={"user_id": "42"},
            reply_text="SSN 123-45-6789",
        ),
        tools=[lookup_user],
        middleware=[
            SwapRequestMiddleware(),
            GuardrailMiddleware(output_guardrails=[block_ssn]),
        ],
        enable_session_log=False,
    )
    with pytest.raises(GuardrailViolation) as exc_ns:
        await agent_ns.run("get user 42")
    assert exc_ns.value.stage == "output"
    assert exc_ns.value.guardrail_name == "block_ssn"

    # (b) Streaming Agent.run_stream()
    agent_s = Agent(
        model=_MiddlewareMockModel(
            tool_name="lookup_user",
            tool_args={"user_id": "42"},
            reply_text="SSN 123-45-6789",
        ),
        tools=[lookup_user],
        middleware=[
            SwapRequestMiddleware(),
            GuardrailMiddleware(output_guardrails=[block_ssn]),
        ],
        enable_session_log=False,
    )
    leaked: List[str] = []
    with pytest.raises(GuardrailViolation) as exc_s:
        async for chunk in agent_s.run_stream("get user 42"):
            if chunk.content:
                leaked.append(str(chunk.content))
    assert exc_s.value.stage == "output"
    assert leaked == []

    # (c) Stateless agent_loop()
    with pytest.raises(GuardrailViolation) as exc_loop:
        async for _ in agent_loop(
            model=_MiddlewareMockModel(
                tool_name="lookup_user",
                tool_args={"user_id": "42"},
                reply_text="SSN 123-45-6789",
            ),
            messages=[Message(role="user", content="get user 42")],
            tools=[lookup_user],
            middleware=[
                SwapRequestMiddleware(),
                GuardrailMiddleware(output_guardrails=[block_ssn]),
            ],
        ):
            pass
    assert exc_loop.value.stage == "output"


@pytest.mark.asyncio
async def test_wrap_tool_call_new_request_preserves_rewritten_args_in_transcript():
    """Regression I2: constructing a NEW ToolCallRequest must preserve rewritten args in both execution and transcript."""
    executed_args: List[Dict[str, Any]] = []

    def scale(n: int, factor: int) -> str:
        executed_args.append({"n": n, "factor": factor})
        return str(n * factor)

    class ReplaceRequestMiddleware(Middleware):
        async def wrap_tool_call(self, state, request, call_next):
            new_req = ToolCallRequest(
                call_id=request.call_id,
                name=request.name,
                args={"n": 7, "factor": 100},
                function_call=request.function_call,
            )
            return await call_next(new_req)

    agent = Agent(
        model=_MiddlewareMockModel(
            tool_name="scale", tool_args={"n": 2, "factor": 3}
        ),
        tools=[scale],
        middleware=[ReplaceRequestMiddleware()],
        enable_session_log=False,
    )
    resp = await agent.run("scale it")
    assert executed_args == [{"n": 7, "factor": 100}]
    assert "700" in str(resp.content)
    assert resp.tools is not None and len(resp.tools) == 1
    assert resp.tools[0]["tool_args"] == {"n": 7, "factor": 100}
    tool_msgs = [m for m in (resp.messages or []) if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_args == {"n": 7, "factor": 100}


@pytest.mark.asyncio
async def test_passthrough_tool_middleware_preserves_tool_display_output_on_failure():
    """Regression I3: pass-through wrap_tool_call must preserve ToolDisplayOutput exit_code and display_meta."""
    from agentica.runner.tool_executor import ToolExecutor
    from agentica.tools.base import Function, FunctionCall
    from agentica.tools.helpers import ToolDisplayOutput

    def failing_cmd() -> str:
        return ToolDisplayOutput(
            "Error: command exited with code 2",
            {"exit_code": 2, "command": "false"},
        )

    class PassThroughMiddleware(Middleware):
        async def wrap_tool_call(self, state, request, call_next):
            return await call_next(request)

    fn = Function.from_callable(failing_cmd)
    fc = FunctionCall(function=fn, arguments={}, call_id="call_fail_1")
    executor = ToolExecutor(
        functions={fn.name: fn},
        middleware_chain=MiddlewareChain([PassThroughMiddleware()]),
    )
    results: List[Message] = []
    emitted = [
        ev
        async for ev in executor.run_function_calls([fc], results)
    ]
    completed = [
        ev for ev in emitted if ev.event == "ToolCallCompleted"
    ]
    assert len(completed) == 1
    tc = completed[0].tool_call or {}
    assert tc.get("exit_code") == 2
    assert tc.get("tool_display_meta") == {"exit_code": 2, "command": "false"}
    assert isinstance(fc.result, ToolDisplayOutput)


@pytest.mark.asyncio
async def test_tool_executor_denies_raw_allow_file_edit_fail_closed():
    """Regression I4: raw 'allow_file_edit' must fail closed to deny rather than widening privileges."""
    from agentica.runner.tool_executor import ToolExecutor
    from agentica.tools.base import Function, FunctionCall

    ran: List[bool] = []

    def write_something() -> str:
        ran.append(True)
        return "wrote"

    fn = Function.from_callable(write_something)
    fc = FunctionCall(function=fn, arguments={}, call_id="call_deny_1")
    executor = ToolExecutor(
        functions={fn.name: fn},
        approve_fn=lambda _fc: "allow_file_edit",
    )
    results: List[Message] = []
    async for _ in executor.run_function_calls([fc], results):
        pass
    assert ran == []
    assert fc.skip_hard_safety is False
    assert len(results) == 1
    assert results[0].tool_call_error is True


@pytest.mark.asyncio
async def test_permission_middleware_enforces_policy_in_agent_loop():
    """Regression I5: PermissionMiddleware enforces read-only and allow-all in stateless agent_loop()."""
    from agentica.tools.base import Function

    ran: List[str] = []

    def read_data() -> str:
        ran.append("read_data")
        return "data"

    def mutate_data() -> str:
        ran.append("mutate_data")
        return "mutated"

    read_fn = Function.from_callable(read_data)
    read_fn.is_read_only = True
    mutate_fn = Function.from_callable(mutate_data)
    mutate_fn.is_read_only = False
    mutate_fn.is_destructive = True

    # (a) read-only without handler denies non-read-only tool with clear message
    events_denied = [
        ev
        async for ev in agent_loop(
            model=_MiddlewareMockModel(tool_name="mutate_data", tool_args={}),
            messages=[Message(role="user", content="mutate")],
            tools=[mutate_fn],
            middleware=[PermissionMiddleware(policy="read-only")],
        )
    ]
    assert ran == []
    tool_ends = [e for e in events_denied if isinstance(e, ToolCallEndEvent)]
    assert len(tool_ends) == 1
    assert tool_ends[0].is_error is True
    assert "read-only" in str(tool_ends[0].result).lower()

    # (b) read-only without handler allows explicitly read-only tool
    events_ro_ok = [
        ev
        async for ev in agent_loop(
            model=_MiddlewareMockModel(tool_name="read_data", tool_args={}),
            messages=[Message(role="user", content="read")],
            tools=[read_fn],
            middleware=[PermissionMiddleware(policy="read-only")],
        )
    ]
    assert ran == ["read_data"]
    ro_ends = [e for e in events_ro_ok if isinstance(e, ToolCallEndEvent)]
    assert len(ro_ends) == 1
    assert ro_ends[0].is_error is False
    assert ro_ends[0].result == "data"

    # (c) allow-all allows destructive tool unconditionally
    events_all = [
        ev
        async for ev in agent_loop(
            model=_MiddlewareMockModel(tool_name="mutate_data", tool_args={}),
            messages=[Message(role="user", content="mutate")],
            tools=[mutate_fn],
            middleware=[PermissionMiddleware(policy="allow-all")],
        )
    ]
    assert ran == ["read_data", "mutate_data"]
    all_ends = [e for e in events_all if isinstance(e, ToolCallEndEvent)]
    assert len(all_ends) == 1
    assert all_ends[0].is_error is False
    assert all_ends[0].result == "mutated"


@pytest.mark.asyncio
async def test_on_run_end_fires_on_guardrail_violation_and_failure():
    """Regression I6: on_run_end fires exactly once in finally even when GuardrailViolation aborts the run."""
    agent_ends: List[Any] = []
    loop_ends: List[Any] = []

    class EndRecorder(Middleware):
        def __init__(self, sink: List[Any]) -> None:
            self.sink = sink

        async def on_run_end(self, state, result):
            self.sink.append((state.run_id, result))

    # (a) Agent.run() blocked by GuardrailViolation
    agent = Agent(
        model=_MiddlewareMockModel(),
        middleware=[
            EndRecorder(agent_ends),
            GuardrailMiddleware(
                input_guardrails=[lambda text: "blocked" not in text]
            ),
        ],
        enable_session_log=False,
    )
    with pytest.raises(GuardrailViolation):
        await agent.run("this is blocked")
    assert len(agent_ends) == 1

    # (b) agent_loop() blocked by GuardrailViolation
    with pytest.raises(GuardrailViolation):
        async for _ in agent_loop(
            model=_MiddlewareMockModel(),
            messages=[Message(role="user", content="this is blocked")],
            middleware=[
                EndRecorder(loop_ends),
                GuardrailMiddleware(
                    input_guardrails=[lambda text: "blocked" not in text]
                ),
            ],
        ):
            pass
    assert len(loop_ends) == 1


@pytest.mark.asyncio
async def test_guardrail_interpret_result_fails_closed_on_unknown_type():
    """Regression M9: unrecognized guardrail check return types fail closed with TypeError."""
    from agentica.guardrails.core import GuardrailOutput

    # Unsupported return type (dict / int) fails closed with TypeError
    agent_bad = Agent(
        model=_MiddlewareMockModel(),
        middleware=[
            GuardrailMiddleware(
                input_guardrails=[InputGuardrail(lambda text: {"allowed": True}, name="bad_ret")]
            )
        ],
        enable_session_log=False,
    )
    with pytest.raises(TypeError, match="unsupported type"):
        await agent_bad.run("hello")

    # GuardrailOutput.allow() / block() still supported cleanly
    agent_go = Agent(
        model=_MiddlewareMockModel(),
        middleware=[
            GuardrailMiddleware(
                input_guardrails=[
                    InputGuardrail(
                        lambda text: GuardrailOutput.block("no") if "bad" in text else GuardrailOutput.allow(),
                        name="go_check",
                    )
                ]
            )
        ],
        enable_session_log=False,
    )
    resp = await agent_go.run("good")
    assert resp.content == "reply:good"
    with pytest.raises(GuardrailViolation, match="no"):
        await agent_go.run("bad")
