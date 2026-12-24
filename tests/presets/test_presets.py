# -*- coding: utf-8 -*-
"""Comprehensive tests for SDK v2 agentica.presets and surface migrations (Phase 3C)."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List, Optional

import pytest

from agentica.agent import Agent
from agentica.agent.deep import DeepAgent
from agentica.agent.config import SandboxConfig, ToolConfig
from agentica.cli.runtime import active_tool_names, get_model
from agentica.llm import Model
from agentica.middleware import (
    CompactionMiddleware,
    EvolutionMiddleware,
    GitSnapshotMiddleware,
    MemoryMiddleware,
    Middleware,
    PermissionMiddleware,
    ToolCallRequest,
)
from agentica.model.message import Message
from agentica.model.response import ModelResponse
from agentica.presets import coding_agent, deep_agent, workspace_agent
from agentica.run import (
    RunFinishedEvent,
    RunStartedEvent,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    run,
    stream,
)
from agentica.sandbox import SandboxPolicy
from agentica.tools.decorators import tool
from agentica.toolsets import (
    FileToolset,
    MemoryToolset,
    ShellToolset,
    SkillToolset,
    SubagentToolset,
    TodoToolset,
    VisionToolset,
    WebToolset,
)
from agentica.workspace import Workspace


class _PresetMockModel(Model):
    """Deterministic async mock model supporting run() and stream() + tool calls."""

    id: str = "mock-preset-model"
    name: str = "PresetMockModel"
    provider: str = "mock"

    def __init__(
        self,
        *,
        tool_name: Optional[str] = None,
        tool_args: Optional[Dict[str, Any]] = None,
        reply_text: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._tool_name = tool_name
        self._tool_args = dict(tool_args or {})
        self._reply_text = reply_text
        self._turn = 0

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
        if (
            self._turn == 1
            and self._tool_name
            and self._tool_name in (self.functions or {})
        ):
            calls = [
                {
                    "id": "call_preset_1",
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
        if (
            self._turn == 1
            and self._tool_name
            and self._tool_name in (self.functions or {})
        ):
            calls = [
                {
                    "id": "call_preset_1",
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


class _AuditMiddleware(Middleware):
    """Records transform_messages and on_run_end invocations."""

    def __init__(self) -> None:
        self.transformed = 0
        self.ended_results: List[Any] = []

    async def transform_messages(self, state: Any, messages: List[Message]) -> List[Message]:
        self.transformed += 1
        return messages

    async def on_run_end(self, state: Any, result: Any) -> None:
        self.ended_results.append(result)


# ---------------------------------------------------------------------------
# 1. coding_agent() construction, toolsets, middleware, sandbox & validation
# ---------------------------------------------------------------------------


def test_coding_agent_with_provider_spec_string(tmp_path):
    agent = coding_agent(
        "openai:gpt-4o",
        work_dir=str(tmp_path),
        enable_session_log=False,
    )
    assert isinstance(agent, Agent)
    assert agent.model is not None
    assert agent.model.id == "gpt-4o"
    assert agent.work_dir == str(tmp_path.resolve())
    # Plain coding_agent does NOT implicitly attach ~/.agentica/workspace
    assert agent.workspace is None

    # Mounted toolsets
    tool_types = tuple(type(t) for t in (agent.tools or []))
    for expected_cls in (
        FileToolset,
        ShellToolset,
        TodoToolset,
        WebToolset,
        VisionToolset,
        SubagentToolset,
        SkillToolset,
    ):
        assert any(issubclass(cls, expected_cls) for cls in tool_types), (
            f"Expected {expected_cls.__name__} in {tool_types}"
        )
    assert not any(issubclass(cls, MemoryToolset) for cls in tool_types)

    # Mounted middleware
    mw_types = tuple(type(m) for m in agent.middleware)
    assert CompactionMiddleware in mw_types
    assert PermissionMiddleware in mw_types
    assert GitSnapshotMiddleware in mw_types
    assert MemoryMiddleware not in mw_types
    assert EvolutionMiddleware not in mw_types
    assert agent.tool_config.permission_mode == "auto"


def test_coding_agent_optional_toggles_and_memory_evolution(tmp_path):
    ws = Workspace(str(tmp_path / "ws"), user_id="u1")
    agent = coding_agent(
        _PresetMockModel(),
        work_dir=str(tmp_path),
        workspace=ws,
        user_id="u1",
        permission="read-only",
        include_web=False,
        include_vision=False,
        include_subagents=False,
        include_skills=False,
        include_memory=True,
        include_evolution=True,
        enable_session_log=False,
    )
    tool_types = tuple(type(t) for t in (agent.tools or []))
    assert any(issubclass(cls, FileToolset) for cls in tool_types)
    assert any(issubclass(cls, ShellToolset) for cls in tool_types)
    assert any(issubclass(cls, TodoToolset) for cls in tool_types)
    assert any(issubclass(cls, MemoryToolset) for cls in tool_types)
    assert not any(issubclass(cls, WebToolset) for cls in tool_types)
    assert not any(issubclass(cls, VisionToolset) for cls in tool_types)
    assert not any(issubclass(cls, SubagentToolset) for cls in tool_types)
    assert not any(issubclass(cls, SkillToolset) for cls in tool_types)

    mw_types = tuple(type(m) for m in agent.middleware)
    assert MemoryMiddleware in mw_types
    assert EvolutionMiddleware in mw_types
    assert agent.enable_long_term_memory is True
    assert agent.enable_experience_capture is True
    assert agent.tool_config.permission_mode == "read-only"
    assert agent.workspace is ws


def test_coding_agent_shared_sandbox_and_permission_flip(tmp_path):
    agent = coding_agent(
        _PresetMockModel(),
        work_dir=str(tmp_path),
        permission="auto",
        enable_session_log=False,
    )
    file_ts = next(t for t in agent.tools if isinstance(t, FileToolset))
    shell_ts = next(t for t in agent.tools if isinstance(t, ShellToolset))
    assert agent.sandbox_config is file_ts._sandbox_config
    assert agent.sandbox_config is shell_ts._sandbox_config
    assert agent.sandbox_config.enabled is True

    agent.set_permission_mode("allow-all")
    assert agent.sandbox_config.enabled is False
    assert file_ts._sandbox_config.enabled is False
    assert shell_ts._sandbox_config.enabled is False


def test_coding_agent_sandbox_policy_and_conflict_validation(tmp_path):
    policy = SandboxPolicy.workspace_write([str(tmp_path)], os_sandbox=True, network_access=True)
    agent = coding_agent(
        _PresetMockModel(),
        work_dir=str(tmp_path),
        sandbox_policy=policy,
        enable_session_log=False,
    )
    assert isinstance(agent.sandbox_config, SandboxConfig)
    assert agent.sandbox_config.enabled is True
    assert agent.sandbox_config.os_sandbox is True
    assert agent.sandbox_config.network_access is True

    # os_sandbox=True alone enables OS sandbox
    os_agent = coding_agent(
        _PresetMockModel(),
        work_dir=str(tmp_path),
        os_sandbox=True,
        enable_session_log=False,
    )
    assert os_agent.sandbox_config.os_sandbox is True
    assert os_agent.sandbox_config.enabled is True

    # Conflicting os_sandbox=True + sandbox_policy fails loud
    with pytest.raises(ValueError, match="Conflicting sandbox arguments"):
        coding_agent(
            _PresetMockModel(),
            work_dir=str(tmp_path),
            os_sandbox=True,
            sandbox_policy=SandboxPolicy.workspace_write([str(tmp_path)], os_sandbox=False),
        )

    # Invalid permission mode fails loud
    with pytest.raises(ValueError):
        coding_agent(_PresetMockModel(), work_dir=str(tmp_path), permission="invalid-tier")  # type: ignore[arg-type]

    # Conflicting kwargs fail loud
    with pytest.raises(ValueError, match="extra_tools"):
        coding_agent(_PresetMockModel(), work_dir=str(tmp_path), tools=[])
    with pytest.raises(ValueError, match="extra_middleware"):
        coding_agent(_PresetMockModel(), work_dir=str(tmp_path), middleware=[])
    with pytest.raises(ValueError, match="permission"):
        coding_agent(_PresetMockModel(), work_dir=str(tmp_path), permission_mode="auto")
    with pytest.raises(ValueError, match="sandbox_policy"):
        coding_agent(_PresetMockModel(), work_dir=str(tmp_path), sandbox_config=SandboxConfig())
    with pytest.raises(ValueError, match="tool_config"):
        coding_agent(_PresetMockModel(), work_dir=str(tmp_path), tool_config=ToolConfig())
    with pytest.raises(TypeError, match="SandboxPolicy"):
        coding_agent(_PresetMockModel(), work_dir=str(tmp_path), sandbox_policy="bad")  # type: ignore[arg-type]


def test_coding_agent_approval_handler_wired(tmp_path):
    seen: List[ToolCallRequest] = []

    def handler(req: ToolCallRequest) -> bool:
        seen.append(req)
        return True

    agent = coding_agent(
        _PresetMockModel(),
        work_dir=str(tmp_path),
        approval_handler=handler,
        enable_session_log=False,
    )
    assert callable(agent.approve)


# ---------------------------------------------------------------------------
# 2. workspace_agent() construction & isolation
# ---------------------------------------------------------------------------


def test_workspace_agent_defaults_and_no_shell_or_file(tmp_path):
    ws_path = str(tmp_path / "workspace")
    agent = workspace_agent(
        "openai:gpt-4o",
        workspace=ws_path,
        user_id="alice",
        enable_session_log=False,
    )
    assert isinstance(agent, Agent)
    assert agent.model is not None
    assert agent.model.id == "gpt-4o"
    assert agent.user_id == "alice"
    assert agent.enable_long_term_memory is True

    tool_types = tuple(type(t) for t in (agent.tools or []))
    assert any(issubclass(cls, MemoryToolset) for cls in tool_types)
    assert not any(issubclass(cls, FileToolset) for cls in tool_types)
    assert not any(issubclass(cls, ShellToolset) for cls in tool_types)
    assert not any(issubclass(cls, WebToolset) for cls in tool_types)

    mw_types = tuple(type(m) for m in agent.middleware)
    assert CompactionMiddleware in mw_types
    assert MemoryMiddleware in mw_types
    assert PermissionMiddleware in mw_types


def test_workspace_agent_extra_options_and_validation(tmp_path):
    ws = Workspace(str(tmp_path / "ws"), user_id="bob")
    audit = _AuditMiddleware()

    @tool
    def ping(msg: str) -> str:
        """Echo message."""
        return f"pong:{msg}"

    agent = workspace_agent(
        _PresetMockModel(),
        workspace=ws,
        include_web=True,
        include_skills=True,
        extra_tools=[ping],
        extra_middleware=[audit],
        enable_session_log=False,
    )
    tool_types = tuple(type(t) for t in (agent.tools or []))
    assert any(issubclass(cls, WebToolset) for cls in tool_types)
    assert any(issubclass(cls, SkillToolset) for cls in tool_types)
    assert audit in agent.middleware
    assert "ping" in active_tool_names(agent)

    with pytest.raises(ValueError, match="extra_tools"):
        workspace_agent(_PresetMockModel(), workspace=ws, tools=[])
    with pytest.raises(ValueError, match="extra_middleware"):
        workspace_agent(_PresetMockModel(), workspace=ws, middleware=[])
    with pytest.raises(ValueError, match="tool_config"):
        workspace_agent(_PresetMockModel(), workspace=ws, tool_config=ToolConfig())
    with pytest.raises(ValueError, match="sandbox_config"):
        workspace_agent(_PresetMockModel(), workspace=ws, sandbox_config=SandboxConfig())


# ---------------------------------------------------------------------------
# 3. deep_agent() product parity factory
# ---------------------------------------------------------------------------


def test_deep_agent_factory_with_spec_and_v2_options(tmp_path):
    ws = Workspace(str(tmp_path / "ws"), user_id="dev")
    audit = _AuditMiddleware()

    @tool
    def custom_ping() -> str:
        """Ping."""
        return "ok"

    agent = deep_agent(
        "openai:gpt-4o",
        work_dir=str(tmp_path),
        workspace=ws,
        permission="auto",
        sandbox_policy=SandboxPolicy.workspace_write([str(tmp_path)]),
        extra_tools=[custom_ping],
        extra_middleware=[audit],
        enable_session_log=False,
    )
    assert isinstance(agent, DeepAgent)
    assert isinstance(agent, Agent)
    assert agent.model.id == "gpt-4o"
    assert agent.tool_config.permission_mode == "auto"
    assert agent.sandbox_config.enabled is True
    assert audit in agent.middleware
    assert "custom_ping" in active_tool_names(agent)


def test_deep_agent_conflict_validation(tmp_path):
    ws = Workspace(str(tmp_path / "ws"))
    with pytest.raises(ValueError, match="permission"):
        deep_agent(
            _PresetMockModel(),
            work_dir=str(tmp_path),
            workspace=ws,
            permission="auto",
            permission_mode="read-only",
        )
    with pytest.raises(ValueError, match="sandbox"):
        deep_agent(
            _PresetMockModel(),
            work_dir=str(tmp_path),
            workspace=ws,
            os_sandbox=True,
            sandbox_policy=SandboxPolicy.workspace_write([str(tmp_path)]),
        )
    with pytest.raises(ValueError, match="sandbox_config"):
        deep_agent(
            _PresetMockModel(),
            work_dir=str(tmp_path),
            workspace=ws,
            sandbox_policy=SandboxPolicy.workspace_write([str(tmp_path)]),
            sandbox_config=SandboxConfig(),
        )
    with pytest.raises(ValueError, match="tool_config"):
        deep_agent(
            _PresetMockModel(),
            work_dir=str(tmp_path),
            workspace=ws,
            approval_handler=lambda req: True,
            tool_config=ToolConfig(),
        )
    with pytest.raises(ValueError, match="PermissionMiddleware"):
        deep_agent(
            _PresetMockModel(),
            work_dir=str(tmp_path),
            workspace=ws,
            approval_handler=lambda req: True,
            extra_middleware=[PermissionMiddleware(policy="auto")],
        )


# ---------------------------------------------------------------------------
# 4. End-to-end run() and stream() on presets
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_coding_agent_end_to_end_run_and_stream_with_extra_tool_and_middleware(tmp_path):
    audit = _AuditMiddleware()

    @tool(read_only=True)
    def double_num(x: int) -> str:
        """Double an integer."""
        return str(x * 2)

    mock_model = _PresetMockModel(tool_name="double_num", tool_args={"x": 21})
    agent = coding_agent(
        mock_model,
        work_dir=str(tmp_path),
        permission="allow-all",
        include_web=False,
        include_vision=False,
        include_subagents=False,
        include_skills=False,
        extra_tools=[double_num],
        extra_middleware=[audit],
        enable_session_log=False,
    )

    result = await run(agent, "Compute 21*2")
    assert result.content is not None
    assert "42" in result.content
    assert audit.transformed >= 1
    assert len(audit.ended_results) == 1

    # Stream execution on a fresh mock model
    stream_audit = _AuditMiddleware()
    stream_agent = coding_agent(
        _PresetMockModel(tool_name="double_num", tool_args={"x": 7}),
        work_dir=str(tmp_path),
        permission="allow-all",
        include_web=False,
        include_vision=False,
        include_subagents=False,
        include_skills=False,
        extra_tools=[double_num],
        extra_middleware=[stream_audit],
        enable_session_log=False,
    )
    events = [ev async for ev in stream(stream_agent, "Compute 7*2")]
    assert any(isinstance(ev, RunStartedEvent) for ev in events)
    assert any(isinstance(ev, ToolCallStartEvent) and ev.name == "double_num" for ev in events)
    assert any(isinstance(ev, ToolCallEndEvent) and ev.name == "double_num" for ev in events)
    text_out = "".join(ev.delta for ev in events if isinstance(ev, TextDeltaEvent))
    assert "14" in text_out
    assert isinstance(events[-1], RunFinishedEvent)
    assert stream_audit.transformed >= 1


@pytest.mark.asyncio
async def test_workspace_agent_end_to_end_run_and_stream(tmp_path):
    ws = Workspace(str(tmp_path / "ws"), user_id="u_stream")
    audit = _AuditMiddleware()
    agent = workspace_agent(
        _PresetMockModel(reply_text="Remembered your preference."),
        workspace=ws,
        auto_archive=False,
        auto_extract=False,
        extra_middleware=[audit],
        enable_session_log=False,
    )

    result = await run(agent, "I prefer dark mode.")
    assert result.content == "Remembered your preference."
    assert audit.transformed >= 1

    events = [ev async for ev in stream(agent, "What do I prefer?")]
    assert any(isinstance(ev, RunStartedEvent) for ev in events)
    text = "".join(ev.delta for ev in events if isinstance(ev, TextDeltaEvent))
    assert text == "Remembered your preference."
    assert isinstance(events[-1], RunFinishedEvent)


# ---------------------------------------------------------------------------
# 5. Surface helpers: active_tool_names & CLI get_model via agentica.llm
# ---------------------------------------------------------------------------


def test_active_tool_names_supports_toolsets_functions_and_callables(tmp_path):
    @tool
    def my_single_tool(q: str) -> str:
        """Single Function tool."""
        return q

    def plain_helper(x: str) -> str:
        """Plain callable."""
        return x

    agent = coding_agent(
        _PresetMockModel(),
        work_dir=str(tmp_path),
        include_web=False,
        include_vision=False,
        include_subagents=False,
        include_skills=False,
        extra_tools=[my_single_tool, plain_helper],
        enable_session_log=False,
    )
    names = active_tool_names(agent)
    assert "read_file" in names
    assert "execute" in names
    assert "write_todos" in names
    assert "my_single_tool" in names
    assert "plain_helper" in names


def test_cli_get_model_uses_llm_factory_for_compat_and_direct_providers():
    ds = get_model("deepseek", "deepseek-v4-flash", api_key="k")
    assert ds.id == "deepseek-v4-flash"
    assert ds.base_url == "https://api.deepseek.com"
    assert ds.context_window == 1_000_000
    assert ds.reasoning_effort == "max"

    ms = get_model("moonshot", "kimi-k2.5", api_key="k")
    assert ms.id == "kimi-k2.5"
    assert ms.base_url == "https://api.moonshot.cn/v1"

    zhipu = get_model("zhipuai", "glm-4.7-flash", api_key="k")
    assert zhipu.id == "glm-4.7-flash"
    assert zhipu.base_url == "https://open.bigmodel.cn/api/paas/v4"
