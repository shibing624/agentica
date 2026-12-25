#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test suite for Agentica ACP (Agent Client Protocol) implementation.

Guards against: LSP Content-Length framing returning to the stdio transport,
log lines corrupting the JSON-RPC stream, non-standard notification names or
initialize capabilities, and session/load losing a session when the client
starts a fresh agent process for the next turn.

Run with: python -m pytest tests/acp/test_acp.py -v
"""

import io
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentica.acp.types import (
    ACPRequest,
    ACPResponse,
    ACPTool,
    ACPToolCall,
    ACPToolResult,
    ACPErrorCode,
    ACPMethod,
    ACP_PROTOCOL_VERSION,
)
from agentica.acp.protocol import ACPProtocolHandler
from agentica.acp.handlers import ACPHandlers, prompt_text
from agentica.acp.session import SessionManager, ACPSession, SessionStatus


class TestACPTypes:
    """Test ACP data types"""

    def test_request_creation(self):
        request = ACPRequest(id=1, method="initialize", params={"protocolVersion": 1})
        assert request.method == "initialize"
        assert request.id == 1

    def test_request_serialization(self):
        request = ACPRequest(id=1, method="initialize", params={"version": "1.0"})
        req_dict = request.to_dict()
        assert req_dict["jsonrpc"] == "2.0"
        assert req_dict["id"] == 1
        assert req_dict["method"] == "initialize"

    def test_request_deserialization(self):
        data = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        req = ACPRequest.from_dict(data)
        assert req.method == "tools/list"
        assert req.id == 1

    def test_response_success(self):
        response = ACPResponse.create_success(id=1, result={"status": "ok"})
        assert response.result == {"status": "ok"}
        assert response.error is None

    def test_response_error(self):
        response = ACPResponse.create_error(
            id=1, code=ACPErrorCode.METHOD_NOT_FOUND, message="Method not found"
        )
        assert response.error is not None
        assert response.error["code"] == -32601
        assert response.result is None

    def test_tool_definition(self):
        tool = ACPTool(
            name="read_file",
            description="Read a file",
            inputSchema={"type": "object", "properties": {"file_path": {"type": "string"}}},
        )
        tool_dict = tool.to_dict()
        assert tool_dict["name"] == "read_file"
        assert tool_dict["description"] == "Read a file"

    def test_tool_call(self):
        call = ACPToolCall.from_dict({"name": "read_file", "arguments": {"file_path": "tmp.txt"}})
        assert call.name == "read_file"

    def test_tool_result(self):
        result = ACPToolResult(content="test content", isError=False)
        result_dict = result.to_dict()
        assert result_dict["content"] == "test content"
        assert result_dict["isError"] is False

    def test_session_update_is_the_standard_notification(self):
        assert ACPMethod.SESSION_UPDATE.value == "session/update"
        assert ACP_PROTOCOL_VERSION == 1


class TestACPSession:
    """Test ACP Session management"""

    def test_session_creation(self):
        session = ACPSession(mode="default")
        assert session.mode == "default"
        assert session.status == SessionStatus.CREATED
        assert len(session.messages) == 0

    def test_session_add_message(self):
        session = ACPSession()
        session.add_message("user", "Hello")
        session.add_message("assistant", "Hi there!")
        assert len(session.messages) == 2
        assert session.messages[0].role == "user"
        assert session.messages[1].role == "assistant"

    def test_session_status_update(self):
        session = ACPSession()
        session.update_status(SessionStatus.RUNNING)
        assert session.status == SessionStatus.RUNNING

    def test_session_to_dict(self):
        session = ACPSession(mode="chat")
        session.add_message("user", "test")
        data = session.to_dict()
        assert data["id"] == session.id
        assert data["mode"] == "chat"
        assert data["message_count"] == 1

    def test_storage_roundtrip_keeps_history(self):
        session = ACPSession(cwd="/tmp/work")
        session.add_message("user", "first")
        session.add_message("assistant", "second")
        restored = ACPSession.from_storage_dict(session.to_storage_dict())
        assert restored.id == session.id
        assert restored.cwd == "/tmp/work"
        assert [(m.role, m.content) for m in restored.messages] == [
            ("user", "first"),
            ("assistant", "second"),
        ]


class TestSessionManager:
    """Test SessionManager"""

    def test_create_session(self):
        manager = SessionManager()
        session = manager.create_session(mode="default")
        assert session.id is not None
        assert session.mode == "default"
        assert session.id in manager._sessions

    def test_get_session(self):
        manager = SessionManager()
        session = manager.create_session()
        assert manager.get_session(session.id) == session
        assert manager.get_session("nonexistent") is None

    def test_list_sessions(self):
        manager = SessionManager()
        manager.create_session(mode="default")
        manager.create_session(mode="chat")
        assert len(manager.list_sessions()) == 2

    def test_delete_session(self):
        manager = SessionManager()
        session = manager.create_session()
        assert manager.delete_session(session.id) is True
        assert manager.get_session(session.id) is None
        assert manager.delete_session("nonexistent") is False

    def test_cancel_session(self):
        manager = SessionManager()
        session = manager.create_session()
        session.update_status(SessionStatus.RUNNING)
        assert manager.cancel_session(session.id) is True
        assert session.status == SessionStatus.CANCELLED

    def test_get_stats(self):
        manager = SessionManager()
        session = manager.create_session()
        session.update_status(SessionStatus.RUNNING)
        stats = manager.get_stats()
        assert stats["total"] == 1
        assert stats["running"] == 1

    def test_restore_session_from_another_process(self, tmp_path):
        first = SessionManager(storage_dir=str(tmp_path))
        session = first.create_session(cwd="/tmp/project")
        session.add_message("user", "remember me")
        first.save_session(session)

        second = SessionManager(storage_dir=str(tmp_path))
        restored = second.restore_session(session.id, cwd="/tmp/other")
        assert restored is not None
        assert restored.messages[0].content == "remember me"
        assert restored.cwd == "/tmp/other"

    def test_restore_unknown_session_returns_none(self, tmp_path):
        manager = SessionManager(storage_dir=str(tmp_path))
        assert manager.restore_session("never-created") is None

    def test_delete_removes_stored_metadata(self, tmp_path):
        manager = SessionManager(storage_dir=str(tmp_path))
        session = manager.create_session()
        assert (tmp_path / f"{session.id}.json").exists()
        manager.delete_session(session.id)
        assert not (tmp_path / f"{session.id}.json").exists()


class TestACPProtocol:
    """stdio transport: exactly one JSON-RPC frame per line on stdout"""

    def test_send_success_writes_one_json_line(self):
        out = io.StringIO()
        protocol = ACPProtocolHandler(in_stream=io.StringIO(), out_stream=out)
        protocol.send_success(1, {"message": "test"})
        lines = out.getvalue().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0]) == {
            "jsonrpc": "2.0", "id": 1, "result": {"message": "test"}
        }

    def test_send_error_writes_one_json_line(self):
        out = io.StringIO()
        protocol = ACPProtocolHandler(in_stream=io.StringIO(), out_stream=out)
        protocol.send_error(2, ACPErrorCode.INVALID_PARAMS, "Invalid params")
        frame = json.loads(out.getvalue().strip())
        assert frame["error"]["code"] == -32602

    def test_notification_has_method_params_and_no_id(self):
        out = io.StringIO()
        protocol = ACPProtocolHandler(in_stream=io.StringIO(), out_stream=out)
        protocol.send_notification("session/update", {"sessionId": "s1"})
        frame = json.loads(out.getvalue().strip())
        assert frame == {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": "s1"},
        }

    def test_read_message_parses_one_line(self):
        frame = json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": 1},
        }) + "\n"
        protocol = ACPProtocolHandler(in_stream=io.StringIO(frame))
        request = protocol.read_message()
        assert request.method == "initialize"
        assert request.params["protocolVersion"] == 1
        assert protocol.read_message() is None

    def test_read_message_skips_blank_and_invalid_lines(self):
        frame = '{"jsonrpc":"2.0","id":2,"method":"ping"}\n'
        protocol = ACPProtocolHandler(in_stream=io.StringIO("\nnot json\n" + frame))
        assert protocol.read_message().method == "ping"

    def test_no_content_length_framing(self):
        out = io.StringIO()
        protocol = ACPProtocolHandler(in_stream=io.StringIO(), out_stream=out)
        protocol.send_success(1, {})
        assert "Content-Length" not in out.getvalue()


class TestACPHandlers:
    """Test ACP method handlers"""

    @pytest.fixture
    def handlers(self):
        return ACPHandlers(protocol=Mock())

    def test_handle_initialize(self, handlers):
        result = handlers.handle_initialize({
            "protocolVersion": 1,
            "clientInfo": {"name": "test-client", "version": "1.0.0"},
        })
        assert result["protocolVersion"] == 1
        assert result["agentCapabilities"]["loadSession"] is True
        assert result["agentInfo"]["name"] == "agentica"
        assert len(result["authMethods"]) == 1
        assert result["authMethods"][0]["type"] == "terminal"
        assert handlers._initialized is True

    def test_initialize_is_version_1_even_for_older_clients(self, handlers):
        result = handlers.handle_initialize({"protocolVersion": "2024-11-05"})
        assert result["protocolVersion"] == 1

    def test_handle_tools_list(self, handlers):
        handlers._initialized = True
        result = handlers.handle_tools_list({})
        assert "tools" in result
        assert "apply_patch" in {tool["name"] for tool in result["tools"]}
        tool = result["tools"][0]
        assert "name" in tool
        assert "description" in tool
        assert "inputSchema" in tool

    def test_handle_session_new(self, handlers):
        handlers._initialized = True
        result = handlers.handle_session_new({"cwd": "/tmp/work"})
        assert "sessionId" in result
        assert result["modes"]["currentModeId"] == "auto"
        assert [m["id"] for m in result["modes"]["availableModes"]] == ["auto", "read-only", "allow-all"]
        option_ids = {opt["id"] for opt in result["configOptions"]}
        assert {"model", "mode"} <= option_ids

    def test_handle_session_prompt(self, handlers):
        handlers._initialized = True
        session_id = handlers.handle_session_new({"cwd": "."})["sessionId"]
        handlers._agent = FakeAgent(["你好", "，世界"])

        result = handlers.handle_session_prompt({
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": "说点什么"}],
        })
        assert result == {"stopReason": "end_turn"}
        session = handlers._session_manager.get_session(session_id)
        assert [m.role for m in session.messages] == ["user", "assistant"]
        assert session.messages[1].content == "你好，世界"

    def test_handle_session_prompt_rejects_plain_string(self, handlers):
        handlers._initialized = True
        session_id = handlers.handle_session_new({})["sessionId"]
        with pytest.raises(ValueError, match="content blocks"):
            handlers.handle_session_prompt({"sessionId": session_id, "prompt": "plain text"})

    def test_handle_session_list(self, handlers):
        handlers._initialized = True
        handlers.handle_session_new({"mode": "default"})
        handlers.handle_session_new({"mode": "chat"})
        result = handlers.handle_session_list({})
        assert "sessions" in result
        assert "stats" in result
        assert len(result["sessions"]) == 2


class FakeAgent:
    """Minimal streaming agent: yields incremental text chunks."""

    def __init__(self, chunks):
        self._chunks = chunks

    def cancel(self):
        pass

    def set_permission_mode(self, mode):
        pass

    async def run_stream(self, prompt=None, config=None, **_kwargs):
        from agentica.run.response import RunEvent, RunResponse

        for chunk in self._chunks:
            yield RunResponse(event=RunEvent.run_response.value, content=chunk)


class TestACPStdioContract:
    """Frames a third-party client (Zed, agent-autoloop bridge) relies on."""

    def test_streaming_sends_standard_session_updates(self):
        protocol = Mock()
        handlers = ACPHandlers(protocol=protocol)
        handlers.handle_initialize({"protocolVersion": 1})
        session_id = handlers.handle_session_new({})["sessionId"]
        handlers._agent = FakeAgent(["你", "好"])

        handlers.handle_session_prompt({
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": "说两个字"}],
        })

        calls = [call.args for call in protocol.send_notification.call_args_list]
        assert len(calls) == 2
        for method, params in calls:
            assert method == "session/update"
            assert params["sessionId"] == session_id
            update = params["update"]
            assert update["sessionUpdate"] == "agent_message_chunk"
            assert update["content"]["type"] == "text"
        assert "".join(params["update"]["content"]["text"] for _, params in calls) == "你好"

    def test_prompt_text_merges_text_blocks(self):
        assert prompt_text([
            {"type": "text", "text": "first"},
            {"type": "image", "data": "ignored"},
            {"type": "text", "text": "second"},
        ]) == "first\nsecond"

    def test_prompt_text_rejects_invalid_input(self):
        with pytest.raises(ValueError):
            prompt_text("plain string")
        with pytest.raises(ValueError):
            prompt_text([{"type": "text", "text": "  "}])

    def test_session_load_survives_a_new_process(self, tmp_path):
        first = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path))
        first.handle_initialize({"protocolVersion": 1})
        session_id = first.handle_session_new({"cwd": "/tmp/project"})["sessionId"]

        second = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path))
        second.handle_initialize({"protocolVersion": 1})
        loaded = second.handle_session_load({"sessionId": session_id, "cwd": "/tmp/project"})
        assert loaded["sessionId"] == session_id
        assert second._session_manager.get_session(session_id).cwd == "/tmp/project"

    def test_session_load_rejects_unknown_id(self, tmp_path):
        handlers = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path))
        handlers.handle_initialize({"protocolVersion": 1})
        with pytest.raises(RuntimeError, match="Session not found"):
            handlers.handle_session_load({"sessionId": "unknown", "cwd": "."})

    def test_prompt_persists_history_for_next_process(self, tmp_path):
        handlers = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path))
        handlers.handle_initialize({"protocolVersion": 1})
        session_id = handlers.handle_session_new({"cwd": "."})["sessionId"]
        handlers._agent = FakeAgent(["done"])
        handlers.handle_session_prompt({
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": "go"}],
        })

        later = SessionManager(storage_dir=str(tmp_path))
        restored = later.restore_session(session_id)
        assert [(m.role, m.content) for m in restored.messages] == [
            ("user", "go"),
            ("assistant", "done"),
        ]


class TestACPIntegration:
    """Integration tests for ACP"""

    def test_full_session_flow(self):
        handlers = ACPHandlers(protocol=Mock())
        init_result = handlers.handle_initialize({
            "protocolVersion": 1,
            "clientInfo": {"name": "test", "version": "1.0.0"},
        })
        assert init_result["protocolVersion"] == 1

        session_id = handlers.handle_session_new({"cwd": "."})["sessionId"]
        assert session_id is not None
        assert len(handlers.handle_session_list({})["sessions"]) == 1
        assert handlers.handle_session_load({"sessionId": session_id})["sessionId"] == session_id
        assert handlers.handle_session_delete({"sessionId": session_id})["deleted"] is True

    def test_tool_execution_flow(self):
        handlers = ACPHandlers(protocol=Mock())
        handlers._initialized = True
        assert len(handlers.handle_tools_list({})["tools"]) > 0


class TestT3CodeACPCompatibility:
    """Contract checks required by external ACP v1 clients such as t3code."""

    def test_initialize_advertises_valid_acp_v1_prompt_and_session_capabilities(self):
        handlers = ACPHandlers(protocol=Mock())
        result = handlers.handle_initialize({"protocolVersion": 2})
        assert result["protocolVersion"] == 1
        caps = result["agentCapabilities"]
        assert caps["loadSession"] is True
        assert caps["promptCapabilities"] == {"image": False, "audio": False, "embeddedContext": True}
        assert "text" not in caps["promptCapabilities"]
        assert caps["sessionCapabilities"] == {"list": {}}

    def test_session_list_returns_acp_session_info_and_filters_by_cwd(self, tmp_path):
        proj_a = tmp_path / "a"
        proj_b = tmp_path / "b"
        proj_a.mkdir()
        proj_b.mkdir()
        handlers = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path / "sessions"))
        handlers.handle_initialize({"protocolVersion": 1})
        sa = handlers.handle_session_new({"cwd": str(proj_a)})["sessionId"]
        sb = handlers.handle_session_new({"cwd": str(proj_b)})["sessionId"]
        handlers._session_manager.get_session(sa).add_message("user", "fix auth")

        listed_all = handlers.handle_session_list({})["sessions"]
        assert {s["sessionId"] for s in listed_all} == {sa, sb}
        info_a = next(s for s in listed_all if s["sessionId"] == sa)
        assert info_a["cwd"] == str(proj_a.resolve())
        assert info_a["title"] == "fix auth"
        assert "updatedAt" in info_a

        listed_a = handlers.handle_session_list({"cwd": str(proj_a)})["sessions"]
        assert [s["sessionId"] for s in listed_a] == [sa]

    def test_prompt_text_supports_resource_and_resource_link_blocks(self):
        text = prompt_text([
            {"type": "text", "text": "check this"},
            {"type": "resource", "resource": {"uri": "file:///a.py", "text": "x = 1"}},
            {"type": "resource_link", "uri": "file:///b.py", "name": "b.py"},
        ])
        assert "check this" in text
        assert "[Resource: file:///a.py]\nx = 1" in text
        assert "[Resource link: b.py (file:///b.py)]" in text

    def test_set_mode_and_config_option_update_live_agent_and_rebuild_on_model_change(self, tmp_path):
        handlers = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path))
        handlers.handle_initialize({"protocolVersion": 1})
        sid = handlers.handle_session_new({"cwd": str(tmp_path)})["sessionId"]
        fake_agent = SimpleNamespace(set_permission_mode=Mock())
        handlers._agents[sid] = fake_agent

        handlers.handle_session_set_mode({"sessionId": sid, "modeId": "read-only"})
        fake_agent.set_permission_mode.assert_called_once_with("read-only")
        assert handlers._session_manager.get_session(sid).mode == "read-only"

        with pytest.raises(ValueError, match="Unsupported ACP mode"):
            handlers.handle_session_set_mode({"sessionId": sid, "modeId": "bogus-mode"})

        with pytest.raises(ValueError, match="configId"):
            handlers.handle_session_set_config_option({"sessionId": sid, "configId": "unknown", "value": "x"})

        res = handlers.handle_session_set_config_option({
            "sessionId": sid,
            "configId": "model",
            "value": "fast",
        })
        assert sid not in handlers._agents
        model_opt = next(o for o in res["configOptions"] if o["id"] == "model")
        assert model_opt["currentValue"] == "fast"

    def test_streaming_emits_thoughts_tool_calls_and_usage(self, tmp_path):
        from agentica import Agent
        from agentica.llm import CostTracker, OpenAIModel
        from agentica.run.response import RunEvent, RunResponse, ToolCallInfo

        protocol = Mock()
        handlers = ACPHandlers(protocol=protocol, session_dir=str(tmp_path))
        handlers.handle_initialize({"protocolVersion": 1})
        sid = handlers.handle_session_new({"cwd": str(tmp_path)})["sessionId"]

        ct = CostTracker()
        ct.record("gpt-4o-mini", input_tokens=80, output_tokens=20, cache_read_tokens=500)
        ct.record("gpt-4o-mini", input_tokens=20, output_tokens=10, cache_read_tokens=500)
        agent = Agent(model=OpenAIModel("gpt-4o-mini", api_key="fake_key"), enable_session_log=False)
        agent.model.context_window = 128000
        agent.run_response = RunResponse(cost_tracker=ct)

        observed_started = []

        async def _fake_stream(*_a, **_k):
            import asyncio

            # Lifecycle run_started / updating_memory / run_completed must be filtered out.
            yield RunResponse(event=RunEvent.run_started.value, content="Run started", reasoning_content="dup")
            yield RunResponse(event=RunEvent.run_response.value, reasoning_content="thinking...")
            yield RunResponse(
                event=RunEvent.tool_call_started.value,
                tool_call=ToolCallInfo(tool_call_id="tc1", tool_name="read_file", tool_args={"file_path": "a.py"}),
            )
            await asyncio.sleep(0)
            # Verify tool_call in_progress is emitted immediately when started, before completion.
            observed_started.extend(
                c.args[1]["update"]["sessionUpdate"] for c in protocol.send_notification.call_args_list
            )
            yield RunResponse(
                event=RunEvent.tool_call_completed.value,
                tool_call=ToolCallInfo(tool_call_id="tc1", tool_name="read_file", content="ok"),
            )
            yield RunResponse(event=RunEvent.run_response.value, content="done!")
            yield RunResponse(event=RunEvent.updating_memory.value, content="Updating memory", reasoning_content="thinking...")
            yield RunResponse(event=RunEvent.run_completed.value, content="done!", reasoning_content="thinking...")

        agent.run_stream = _fake_stream
        handlers._agent = agent

        res = handlers.handle_session_prompt({
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "read a.py"}],
        })
        assert res["stopReason"] == "end_turn"
        assert "tool_call" in observed_started
        # Fresh input only (80 + 20 = 100), not double-counting cached tokens.
        assert res["usage"]["inputTokens"] == 100
        assert res["usage"]["cachedReadTokens"] == 1000
        assert handlers._session_manager.get_session(sid).messages[-1].content == "done!"
        updates = [c.args[1]["update"] for c in protocol.send_notification.call_args_list]
        assert [u["sessionUpdate"] for u in updates] == [
            "agent_thought_chunk",
            "tool_call",
            "tool_call_update",
            "agent_message_chunk",
            "usage_update",
        ]
        assert updates[1]["kind"] == "read"
        assert updates[2]["status"] == "completed"
        # Latest request occupancy (20 fresh + 500 cached = 520), not cumulative 1100.
        assert updates[4]["used"] == 520

    def test_emit_chunk_handles_all_typed_events_without_error(self, tmp_path):
        from agentica.run.events import (
            CompactionStartEvent,
            ReasoningDeltaEvent,
            RunFinishedEvent,
            RunStartedEvent,
            SubagentEvent,
            TextDeltaEvent,
            ToolCallEndEvent,
            ToolCallStartEvent,
        )

        protocol = Mock()
        handlers = ACPHandlers(protocol=protocol, session_dir=str(tmp_path))
        handlers.handle_initialize({"protocolVersion": 1})
        sid = handlers.handle_session_new({"cwd": str(tmp_path)})["sessionId"]
        session = handlers._session_manager.get_session(sid)

        chunks = []
        seen_tools = set()
        # Non-rendered lifecycle typed events must be ignored cleanly (no AttributeError).
        handlers._emit_chunk(session, RunStartedEvent(run_id="r1"), chunks, seen_tools)
        handlers._emit_chunk(session, CompactionStartEvent(reason="auto"), chunks, seen_tools)
        handlers._emit_chunk(session, SubagentEvent(subagent_run_id="s1", kind="subagent.start"), chunks, seen_tools)
        # Rendered typed events emit the expected ACP session updates.
        handlers._emit_chunk(session, ReasoningDeltaEvent(delta="plan"), chunks, seen_tools)
        handlers._emit_chunk(
            session,
            ToolCallStartEvent(call_id="c1", name="read_file", args={"file_path": "x.py"}),
            chunks,
            seen_tools,
        )
        handlers._emit_chunk(
            session,
            ToolCallEndEvent(call_id="c1", name="read_file", result="ok", is_error=False),
            chunks,
            seen_tools,
        )
        handlers._emit_chunk(session, TextDeltaEvent(delta="hello"), chunks, seen_tools)
        handlers._emit_chunk(session, RunFinishedEvent(run_id="r1"), chunks, seen_tools)

        assert chunks == ["hello"]
        updates = [c.args[1]["update"] for c in protocol.send_notification.call_args_list]
        assert [u["sessionUpdate"] for u in updates] == [
            "agent_thought_chunk",
            "tool_call",
            "tool_call_update",
            "agent_message_chunk",
        ]
        assert updates[1]["toolCallId"] == "c1"
        assert updates[2]["status"] == "completed"
        assert updates[3]["content"]["text"] == "hello"

    @pytest.mark.asyncio
    async def test_failed_prompt_cleans_up_session_and_preserves_partial(self, tmp_path):
        handlers = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path))
        handlers.handle_initialize({"protocolVersion": 1})
        sid = handlers.handle_session_new({"cwd": str(tmp_path)})["sessionId"]

        class _CrashingAgent:
            def cancel(self):
                pass

            async def run_stream(self, prompt=None, config=None, **_kwargs):
                from agentica.run.response import RunEvent, RunResponse

                yield RunResponse(event=RunEvent.run_response.value, content="partial ")
                raise RuntimeError("upstream 500")

        handlers._agent = _CrashingAgent()
        with pytest.raises(RuntimeError, match="upstream 500"):
            await handlers.handle_session_prompt_async({
                "sessionId": sid,
                "prompt": [{"type": "text", "text": "go"}],
            })
        session = handlers._session_manager.get_session(sid)
        assert session.status == SessionStatus.ERROR
        assert session.active_run_id is None
        assert session.messages[-1].content == "partial "

    @pytest.mark.asyncio
    async def test_overlapping_prompts_serialize_after_cancelling_first(self, tmp_path):
        import asyncio

        handlers = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path))
        handlers.handle_initialize({"protocolVersion": 1})
        sid = handlers.handle_session_new({"cwd": str(tmp_path)})["sessionId"]
        order = []

        class _OrderedAgent:
            def __init__(self):
                self.turn = 0
                self._cancelled = False

            def cancel(self):
                self._cancelled = True
                order.append("cancel")

            async def run_stream(self, prompt=None, config=None, **_kwargs):
                from agentica.run.response import RunEvent, RunResponse

                self._cancelled = False
                self.turn += 1
                idx = self.turn
                order.append(f"start-{idx}")
                await asyncio.sleep(0.05)
                if self._cancelled:
                    return
                yield RunResponse(event=RunEvent.run_response.value, content=f"reply-{idx}")
                order.append(f"end-{idx}")

        handlers._agent = _OrderedAgent()
        t1 = asyncio.create_task(handlers.handle_session_prompt_async({
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "first"}],
        }))
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(handlers.handle_session_prompt_async({
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "second"}],
        }))
        r1, r2 = await asyncio.gather(t1, t2)
        assert r1["stopReason"] == "cancelled"
        assert r2["stopReason"] == "end_turn"
        # Turn 2 must only start after turn 1 exits its run_stream loop.
        assert order == ["start-1", "cancel", "start-2", "end-2"]
        assert handlers._session_manager.get_session(sid).status == SessionStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_approve_applies_path_grant_to_live_file_tool_and_preserves_cwd_on_restore(self, tmp_path):
        from agentica.agent.config import SandboxConfig
        from agentica.model.base import Function, FunctionCall
        from agentica.toolsets import FileToolset

        wd = tmp_path / "proj"
        outside = tmp_path / "outside"
        wd.mkdir()
        outside.mkdir()
        target = outside / "note.txt"

        async def _fake_client(method, params):
            assert method == "session/request_permission"
            return {"outcome": {"outcome": "selected", "optionId": "allow_once"}}

        handlers = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path / "sessions"), client_requester=_fake_client)
        handlers.handle_initialize({"protocolVersion": 1})
        sid = handlers.handle_session_new({"cwd": str(wd), "mode": "auto"})["sessionId"]
        session = handlers._session_manager.get_session(sid)

        file_tool = FileToolset(
            work_dir=str(wd),
            sandbox_config=SandboxConfig(enabled=True, writable_dirs=[str(wd)]),
            permission_mode="auto",
        )
        handlers._agents[sid] = SimpleNamespace(tools=[file_tool], cancel=lambda: None, set_permission_mode=lambda _m: None)
        approve = handlers._make_approve(session)
        fc = FunctionCall(function=Function(name="write_file"), arguments={"file_path": str(target), "content": "hi"}, call_id="f1")
        assert await approve(fc) == "allow"
        res = await file_tool.write_file(str(target), "hi")
        assert target.read_text(encoding="utf-8") == "hi"
        assert "Error" not in res

        # Reloading in a fresh handler without cwd must keep the original project cwd.
        handlers2 = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path / "sessions"))
        handlers2.handle_initialize({"protocolVersion": 1})
        handlers2.handle_session_set_mode({"sessionId": sid, "modeId": "read-only"})
        assert handlers2._session_manager.get_session(sid).cwd == str(wd)

    @pytest.mark.asyncio
    async def test_real_agent_run_stream_filters_lifecycle_chunks(self, tmp_path):
        from agentica import Agent
        from agentica.llm import OpenAIModel
        from agentica.model.response import ModelResponse, ModelResponseEvent

        protocol = Mock()
        handlers = ACPHandlers(protocol=protocol, session_dir=str(tmp_path / "sessions"))
        handlers.handle_initialize({"protocolVersion": 1})
        sid = handlers.handle_session_new({"cwd": str(tmp_path)})["sessionId"]

        model = OpenAIModel("gpt-4o-mini", api_key="fake_key")
        model.context_window = 128000

        async def _fake_model_stream(*_args, **_kwargs):
            if model._cost_tracker is not None:
                model._cost_tracker.record("gpt-4o-mini", input_tokens=100, output_tokens=5, cache_read_tokens=300)
                model._cost_tracker.record("gpt-4o-mini", input_tokens=50, output_tokens=10, cache_read_tokens=400)
            yield ModelResponse(event=ModelResponseEvent.assistant_response.value, reasoning_content="think1")
            yield ModelResponse(event=ModelResponseEvent.assistant_response.value, reasoning_content="think2")
            yield ModelResponse(event=ModelResponseEvent.assistant_response.value, content="Hello ")
            yield ModelResponse(event=ModelResponseEvent.assistant_response.value, content="world")

        model.response_stream = _fake_model_stream
        handlers._agent = Agent(model=model, enable_session_log=False)

        res = await handlers.handle_session_prompt_async({
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "say hi"}],
        })
        assert res["stopReason"] == "end_turn"
        assert res["usage"]["inputTokens"] == 150
        assert res["usage"]["cachedReadTokens"] == 700
        updates = [c.args[1]["update"] for c in protocol.send_notification.call_args_list]
        thoughts = [u["content"]["text"] for u in updates if u["sessionUpdate"] == "agent_thought_chunk"]
        texts = [u["content"]["text"] for u in updates if u["sessionUpdate"] == "agent_message_chunk"]
        usage_updates = [u for u in updates if u["sessionUpdate"] == "usage_update"]
        assert thoughts == ["think1", "think2"]
        assert texts == ["Hello ", "world"]
        assert len(usage_updates) == 1
        assert usage_updates[0]["used"] == 450
        assert handlers._session_manager.get_session(sid).messages[-1].content == "Hello world"

    @pytest.mark.asyncio
    async def test_bidirectional_permission_and_concurrent_cancel_over_stdio(self, tmp_path):
        import asyncio
        from agentica.acp.server import ACPServer
        from agentica.model.base import Function, FunctionCall

        # Wire in-memory NDJSON frames through ACPServer._run_async.
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        server = ACPServer(session_dir=str(tmp_path))
        server._protocol = ACPProtocolHandler(
            in_stream=os.fdopen(in_r, "r", encoding="utf-8", buffering=1),
            out_stream=os.fdopen(out_w, "w", encoding="utf-8", buffering=1),
        )
        server._handlers._protocol = server._protocol
        client_in = os.fdopen(out_r, "r", encoding="utf-8", buffering=1)
        client_out = os.fdopen(in_w, "w", encoding="utf-8", buffering=1)

        def _send(obj):
            client_out.write(json.dumps(obj) + "\n")
            client_out.flush()

        async def _read():
            line = await asyncio.get_running_loop().run_in_executor(None, client_in.readline)
            return json.loads(line)

        server._running = True
        srv_task = asyncio.create_task(server._run_async())
        try:
            _send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
            init_resp = await _read()
            assert init_resp["result"]["protocolVersion"] == 1

            _send({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(tmp_path), "mode": "read-only"}})
            new_resp = await _read()
            sid = new_resp["result"]["sessionId"]
            session = server._handlers._session_manager.get_session(sid)

            # Exercise permission request while session/prompt is active, then cancel concurrently.
            approve = server._handlers._make_approve(session)
            fc = FunctionCall(function=Function(name="write_file"), arguments={"file_path": "/etc/hosts"}, call_id="c1")
            perm_task = asyncio.create_task(approve(fc))
            perm_req = await _read()
            assert perm_req["method"] == "session/request_permission"
            assert perm_req["params"]["sessionId"] == sid
            _send({
                "jsonrpc": "2.0",
                "id": perm_req["id"],
                "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}},
            })
            assert await perm_task == "allow"

            # Concurrent session/cancel notification interrupts an active prompt.
            class _SlowCancelAgent:
                def __init__(self):
                    self.cancelled = False

                def cancel(self):
                    self.cancelled = True

                async def run_stream(self, prompt=None, config=None, **_kwargs):
                    from agentica.run.response import RunEvent, RunResponse

                    yield RunResponse(event=RunEvent.run_response.value, content="part1")
                    for _ in range(50):
                        if self.cancelled:
                            return
                        await asyncio.sleep(0.02)

            server._handlers._agent = _SlowCancelAgent()
            _send({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "slow"}]},
            })
            chunk_notif = await _read()
            assert chunk_notif["method"] == "session/update"
            _send({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}})
            prompt_resp = await _read()
            assert prompt_resp["id"] == 3
            assert prompt_resp["result"]["stopReason"] == "cancelled"

            _send({"jsonrpc": "2.0", "method": "exit"})
            await srv_task
        finally:
            client_out.close()
            client_in.close()
            server._protocol._in.close()
            server._protocol._out.close()

    def test_initialize_advertises_terminal_auth_method_and_cli_accepts_setup_variants(self, monkeypatch):
        from agentica.cli.args import parse_args

        handlers = ACPHandlers(protocol=Mock())
        result = handlers.handle_initialize({"protocolVersion": 1})
        methods = result["authMethods"]
        assert len(methods) == 1
        assert methods[0]["id"] == "agentica-setup"
        assert methods[0]["type"] == "terminal"
        assert methods[0]["args"] == ["--setup"]
        assert methods[0]["_meta"]["terminal-auth"]["args"] == ["setup"]

        for argv in (
            ["agentica", "setup"],
            ["agentica", "--setup"],
            ["agentica", "acp", "setup"],
            ["agentica", "acp", "--setup"],
        ):
            monkeypatch.setattr(sys, "argv", argv)
            parsed = parse_args()
            assert parsed is not None and parsed.command == "setup"

        monkeypatch.setattr(sys, "argv", ["agentica", "acp"])
        assert parse_args() is None

    @pytest.mark.asyncio
    async def test_unauthenticated_authenticate_and_prompt_return_auth_required(self, tmp_path, monkeypatch):
        import asyncio
        from agentica.acp.server import ACPServer
        from agentica.model.defaults import _PROVIDER_ENV_VARS

        # Isolate HOME and clear all provider API keys so no profile or env key is visible.
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / ".agentica"))
        for primary, fallback in _PROVIDER_ENV_VARS.values():
            monkeypatch.delenv(primary, raising=False)
            if fallback:
                monkeypatch.delenv(fallback, raising=False)
        for extra in ("AGENTICA_MODEL_API_KEY", "AZURE_OPENAI_API_KEY", "OLLAMA_HOST"):
            monkeypatch.delenv(extra, raising=False)

        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        server = ACPServer(session_dir=str(tmp_path / "sessions"))
        server._protocol = ACPProtocolHandler(
            in_stream=os.fdopen(in_r, "r", encoding="utf-8", buffering=1),
            out_stream=os.fdopen(out_w, "w", encoding="utf-8", buffering=1),
        )
        server._handlers._protocol = server._protocol
        client_in = os.fdopen(out_r, "r", encoding="utf-8", buffering=1)
        client_out = os.fdopen(in_w, "w", encoding="utf-8", buffering=1)

        def _send(obj):
            client_out.write(json.dumps(obj) + "\n")
            client_out.flush()

        async def _read():
            line = await asyncio.get_running_loop().run_in_executor(None, client_in.readline)
            return json.loads(line)

        server._running = True
        srv_task = asyncio.create_task(server._run_async())
        try:
            _send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
            init_resp = await _read()
            assert init_resp["result"]["authMethods"][0]["type"] == "terminal"

            _send({"jsonrpc": "2.0", "id": 2, "method": "authenticate", "params": {"methodId": "agentica-setup"}})
            auth_resp = await _read()
            assert auth_resp["error"]["code"] == ACPErrorCode.AUTH_REQUIRED

            _send({"jsonrpc": "2.0", "id": 3, "method": "session/new", "params": {"cwd": str(tmp_path)}})
            new_resp = await _read()
            sid = new_resp["result"]["sessionId"]

            _send({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "hello"}]},
            })
            prompt_resp = await _read()
            assert prompt_resp["error"]["code"] == ACPErrorCode.AUTH_REQUIRED

            _send({"jsonrpc": "2.0", "method": "exit"})
            await srv_task
        finally:
            client_out.close()
            client_in.close()
            server._protocol._in.close()
            server._protocol._out.close()


class TestACPv2StreamingAndWorkDir:
    """Verify SDK v2 stream() integration and per-session work_dir binding in tools/call."""

    @pytest.mark.asyncio
    async def test_tools_call_binds_work_dir_to_session_cwd(self, tmp_path):
        import os
        from pathlib import Path

        project_dir = tmp_path / "isolated_project"
        project_dir.mkdir()
        assert str(project_dir.resolve()) != os.getcwd()

        handlers = ACPHandlers(protocol=Mock(), session_dir=str(tmp_path / "sessions"))
        handlers.handle_initialize({"protocolVersion": 1})
        sid = handlers.handle_session_new({"cwd": str(project_dir)})["sessionId"]

        write_res = await handlers.handle_tools_call({
            "sessionId": sid,
            "name": "write_file",
            "arguments": {"file_path": "note.txt", "content": "bound to session cwd"},
        })
        assert not write_res["isError"]
        assert (project_dir / "note.txt").read_text(encoding="utf-8") == "bound to session cwd"
        assert not (Path(os.getcwd()) / "note.txt").exists()

        read_res = await handlers.handle_tools_call({
            "sessionId": sid,
            "name": "read_file",
            "arguments": {"file_path": "note.txt"},
        })
        assert not read_res["isError"]
        assert "bound to session cwd" in read_res["content"]

        exec_res = await handlers.handle_tools_call({
            "sessionId": sid,
            "name": "execute",
            "arguments": {"command": "pwd"},
        })
        assert not exec_res["isError"]
        assert str(project_dir.resolve()) in exec_res["content"]

    @pytest.mark.asyncio
    async def test_session_prompt_streams_typed_events_via_stream(self, tmp_path):
        from unittest.mock import patch
        from agentica import Agent, RunResult
        from agentica.llm import CostTracker, OpenAIModel
        from agentica.run.events import (
            ReasoningDeltaEvent,
            RunFinishedEvent,
            RunStartedEvent,
            TextDeltaEvent,
            ToolCallEndEvent,
            ToolCallStartEvent,
        )

        protocol = Mock()
        handlers = ACPHandlers(protocol=protocol, session_dir=str(tmp_path / "sessions"))
        handlers.handle_initialize({"protocolVersion": 1})
        sid = handlers.handle_session_new({"cwd": str(tmp_path)})["sessionId"]

        ct = CostTracker()
        ct.record("gpt-4o-mini", input_tokens=40, output_tokens=15, cache_read_tokens=100)
        final_result = RunResult(content="all set", cost_tracker=ct)

        agent = Agent(model=OpenAIModel("gpt-4o-mini", api_key="fake_key"), enable_session_log=False)
        agent.model.context_window = 64000
        handlers._agent = agent

        async def _fake_stream(target_agent, prompt_arg, **_kwargs):
            assert target_agent is agent
            assert prompt_arg == "check status"
            yield RunStartedEvent(run_id="r1")
            yield ReasoningDeltaEvent(delta="inspecting")
            yield ToolCallStartEvent(call_id="c1", name="read_file", args={"file_path": "a.py"})
            yield ToolCallEndEvent(call_id="c1", name="read_file", args={"file_path": "a.py"}, result="ok")
            yield TextDeltaEvent(delta="all ")
            yield TextDeltaEvent(delta="set")
            yield RunFinishedEvent(result=final_result, run_id="r1")

        with patch("agentica.acp.handlers.stream", side_effect=_fake_stream):
            res = await handlers.handle_session_prompt_async({
                "sessionId": sid,
                "prompt": [{"type": "text", "text": "check status"}],
            })

        assert res["stopReason"] == "end_turn"
        assert res["usage"]["inputTokens"] == 40
        assert res["usage"]["outputTokens"] == 15
        assert res["usage"]["cachedReadTokens"] == 100
        assert handlers._session_manager.get_session(sid).messages[-1].content == "all set"
        updates = [c.args[1]["update"]["sessionUpdate"] for c in protocol.send_notification.call_args_list]
        assert updates == [
            "agent_thought_chunk",
            "tool_call",
            "tool_call_update",
            "agent_message_chunk",
            "agent_message_chunk",
            "usage_update",
        ]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
