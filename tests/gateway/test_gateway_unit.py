"""Unit tests for gateway services: ModelFactory, LRUCache, Router, ChannelManager, ResponseFormatter, Settings.

Requires the [gateway] extras:
    pip install agentica[gateway]
"""
import asyncio
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-real")

# Gateway tests require fastapi + lark-oapi etc. Skip cleanly if not installed.
pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")

from agentica.agent.base import Agent, SteerItem


class TestAgentServiceApprovalMode:
    """set_session_approval_mode uses the unified read-only/auto/allow-all
    vocabulary and mutates an already-cached Agent's permission mode in place."""

    def test_unknown_mode_raises_instead_of_silently_reinterpreting(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService

        svc = AgentService(workspace_path=str(tmp_path))
        assert svc._DEFAULT_APPROVAL_MODE == "auto"
        with pytest.raises(ValueError, match="Invalid permission mode"):
            svc.set_session_approval_mode("s1", "full")
        with pytest.raises(ValueError, match="Invalid permission mode"):
            svc.set_session_approval_mode("s1", "ask")

    def test_valid_modes_are_persisted(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService

        svc = AgentService(workspace_path=str(tmp_path))
        for mode in ("read-only", "auto", "allow-all"):
            svc.set_session_approval_mode("s1", mode)
            assert svc.get_session_approval_mode("s1") == mode

    def test_switches_cached_agent_permission_mode_in_place(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService

        svc = AgentService(workspace_path=str(tmp_path))
        agent = MagicMock()
        svc._cache.put(svc._sk("s1"), agent)

        svc.set_session_approval_mode("s1", "read-only")

        agent.set_permission_mode.assert_called_once_with("read-only")

    def test_run_options_no_longer_carries_enabled_tools(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService
        from agentica.run.context import RunSource

        svc = AgentService(workspace_path=str(tmp_path))
        svc.set_session_approval_mode("s1", "read-only")
        run_options = svc._run_options_for_session("s1", RunSource.gateway)
        assert run_options.enabled_tools is None
        assert run_options.to_run_config().enabled_tools is None


class TestAgentServiceSteer:
    """Web interrupt is Agent.steer on the cached session agent."""

    def _svc(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService
        return AgentService(workspace_path=str(tmp_path))

    def test_steer_session_forwards_to_cached_agent(self, tmp_path):
        svc = self._svc(tmp_path)
        agent = MagicMock()
        agent.user_id = svc._owner(None)
        agent.steer.return_value = True
        svc._cache.put(svc._sk("s1"), agent)
        assert svc.steer_session("s1", "don't rewrite tests") is True
        agent.steer.assert_called_once_with("don't rewrite tests", images=None)

    def test_steer_session_expands_skill_invocation(self, tmp_path):
        """A ``/skill`` steered mid-run reaches the model as the skill prompt,
        the same as when it starts a turn."""
        svc = self._svc(tmp_path)
        agent = MagicMock()
        agent.user_id = svc._owner(None)
        svc._cache.put(svc._sk("s1"), agent)
        registry = MagicMock()
        registry.expand_invocation.side_effect = (
            lambda text: "SKILL PROMPT for x" if text == "/review x" else None
        )
        with patch(
            "agentica_gateway.services.agent_service.get_skill_registry",
            return_value=registry,
        ):
            svc.steer_session("s1", "/review x")
        agent.steer.assert_called_once_with("SKILL PROMPT for x", images=None)

    def test_steer_session_missing_agent_is_false(self, tmp_path):
        svc = self._svc(tmp_path)
        assert svc.steer_session("missing", "hello") is False

    def test_steer_session_wrong_owner_is_false(self, tmp_path):
        svc = self._svc(tmp_path)
        agent = MagicMock()
        agent.user_id = "alice"
        agent.steer.return_value = True
        svc._cache.put(svc._sk("s1", "alice"), agent)
        assert svc.steer_session("s1", "x", owner="bob") is False
        agent.steer.assert_not_called()

    @pytest.mark.asyncio
    async def test_only_late_human_steer_returns_to_the_client(self, tmp_path, monkeypatch):
        svc = self._svc(tmp_path)
        agent = Agent(user_id=svc._owner(None))
        monkeypatch.setattr(svc, "_build_agent", lambda *args: agent)
        async with svc._session_lock_guard("s1", None):
            await svc._get_agent("s1", for_run=True)
            agent._begin_steer_window()
            assert agent.steer("late")
            assert agent.steer("/compact", automated=True, source="subagent", message_id="m1")
            agent._end_steer_window()
        assert svc.take_undelivered_steer("s1", owner="another") == []
        assert svc.take_undelivered_steer("s1") == [SteerItem("late")]
        assert svc.take_undelivered_steer("s1") == []
        log = svc.session_log_for("s1").path.read_text()
        assert '"automated": true' in log and "/compact" in log and "m1" in log

    @pytest.mark.asyncio
    async def test_a_steered_picture_reaches_the_model_as_vision(self, tmp_path):
        """A screenshot sent mid-run must arrive the way an idle turn's does.

        The base model sees images natively here, so media understanding keeps
        the picture rather than describing it: ``agent.steer`` receives the
        provider image dict, not ``images=None``.
        """
        from agentica_gateway.channels.base import InboundMedia

        svc = self._svc(tmp_path)
        agent = MagicMock()
        agent.user_id = svc._owner(None)
        agent.steer.return_value = True
        agent.model.supports_images = True
        agent.model.id = "vision-model"
        svc._cache.put(svc._sk("s1"), agent)

        ok = await svc.steer_session_media(
            "s1", "看这个", [InboundMedia(kind="image", data=b"\x89PNG", mime="image/png")],
        )

        assert ok is True
        images = agent.steer.call_args.kwargs["images"]
        assert len(images) == 1
        assert images[0]["url"].startswith("data:image/png;base64,")

    @pytest.mark.asyncio
    async def test_a_text_only_steer_does_not_touch_media_routing(self, tmp_path):
        svc = self._svc(tmp_path)
        agent = MagicMock()
        agent.user_id = svc._owner(None)
        agent.steer.return_value = True
        svc._cache.put(svc._sk("s1"), agent)
        assert await svc.steer_session_media("s1", "只改方向", None) is True
        agent.steer.assert_called_once_with("只改方向", images=None)

    def test_the_published_steer_event_carries_the_client_id(self, tmp_path):
        """The SSE echo must name the same steer the browser drew locally.

        Without the id the browser can only match by text, which fails for a
        steer carrying a picture (the server adds a `[图片: …]` marker) and
        would also swallow a deliberate repeat of the same sentence.
        """
        from unittest.mock import patch as _patch

        svc = self._svc(tmp_path)
        agent = MagicMock()
        agent.user_id = svc._owner(None)
        agent.steer.return_value = True
        svc._cache.put(svc._sk("s1"), agent)
        turn = MagicMock()
        with _patch.object(svc, "_owner", return_value=svc._owner(None)), \
                _patch("agentica_gateway.services.agent_service.execution._pkg") as pkg:
            pkg.return_value.live_turn.active.return_value = turn
            assert svc.steer_session("s1", "换个方向", steer_id="k-123") is True
        event = turn.publish.call_args.args[0]
        assert event["event"] == "steer"
        assert event["data"]["steer_id"] == "k-123"
        assert event["data"]["text"] == "换个方向"

    def test_an_older_client_without_an_id_publishes_no_steer_id(self, tmp_path):
        from unittest.mock import patch as _patch

        svc = self._svc(tmp_path)
        agent = MagicMock()
        agent.user_id = svc._owner(None)
        agent.steer.return_value = True
        svc._cache.put(svc._sk("s1"), agent)
        turn = MagicMock()
        with _patch.object(svc, "_owner", return_value=svc._owner(None)), \
                _patch("agentica_gateway.services.agent_service.execution._pkg") as pkg:
            pkg.return_value.live_turn.active.return_value = turn
            svc.steer_session("s1", "老客户端")
        assert "steer_id" not in turn.publish.call_args.args[0]["data"]


class TestAgentServiceRunSource:
    """AgentService passes gateway/cron run source into RunOptions -> RunConfig."""

    def test_chat_uses_gateway_source_by_default(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService
        from agentica.run.context import RunSource

        svc = AgentService(workspace_path=str(tmp_path))
        svc._ensure_initialized = AsyncMock()
        svc._workspace = None
        agent = MagicMock()
        agent.run = AsyncMock(return_value=MagicMock(content="ok", tools=[]))
        svc._get_agent = AsyncMock(return_value=agent)

        asyncio.run(svc.chat("hello", session_id="s1", user_id="u1"))

        config = agent.run.call_args.kwargs["config"]
        assert config.source == RunSource.gateway

    def test_chat_accepts_cron_source_override(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService
        from agentica.run.context import RunSource

        svc = AgentService(workspace_path=str(tmp_path))
        svc._ensure_initialized = AsyncMock()
        svc._workspace = None
        agent = MagicMock()
        agent.run = AsyncMock(return_value=MagicMock(content="ok", tools=[]))
        svc._get_agent = AsyncMock(return_value=agent)

        asyncio.run(svc.chat("hello", session_id="s1", user_id="u1", source=RunSource.cron))

        config = agent.run.call_args.kwargs["config"]
        assert config.source == RunSource.cron


class TestAgentServiceChatMedia:
    """chat() routes inbound media: base-capable payloads attach to the run,
    fallback descriptions become text parts, and notes reach the reply."""

    def _svc_with_agent(self, tmp_path, agent):
        from agentica_gateway.services.agent_service import AgentService

        svc = AgentService(workspace_path=str(tmp_path))
        svc._ensure_initialized = AsyncMock()
        svc._workspace = None
        svc._get_agent = AsyncMock(return_value=agent)
        return svc

    def test_base_capable_image_attaches_to_run(self, tmp_path):
        from agentica_gateway.channels.base import InboundMedia

        agent = MagicMock()
        agent.model = SimpleNamespace(id="gpt-4o", supports_images=True)
        agent.run = AsyncMock(return_value=MagicMock(content="看到了", tools=[]))
        svc = self._svc_with_agent(tmp_path, agent)

        result = asyncio.run(svc.chat(
            "这是什么", session_id="s1", user_id="u1",
            media=[InboundMedia(kind="image", data=b"\xff\xd8\xff\xe0xx")],
        ))

        images = agent.run.call_args.kwargs["images"]
        assert len(images) == 1
        assert images[0]["url"].startswith("data:image/jpeg;base64,")
        assert agent.run.call_args.kwargs["audio"] is None
        assert agent.run.call_args.kwargs["message"] == "这是什么"
        assert result.media_notes == []

    def test_fallback_voice_transcript_appended_and_noted(self, tmp_path, monkeypatch):
        from agentica_gateway.channels.base import InboundMedia
        from agentica_gateway.services import chat_audio, media_understanding as mu

        monkeypatch.setattr(chat_audio, "AGENTICA_HOME", str(tmp_path))
        class _FakeModel:
            async def response(self, messages):
                return SimpleNamespace(content="你好，世界")

        monkeypatch.setattr(mu, "get_setting", lambda key, default=None: {
            "model_provider": "openai",
            "model_name": "gemini-3.6-flash",
            "api_key": "k",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        } if key == "media_model" else default)
        monkeypatch.setattr(
            "agentica_gateway.services.agent_service.media_understanding",
            mu.MediaUnderstandingService(create_model_fn=lambda *a, **kw: _FakeModel()),
        )

        agent = MagicMock()
        agent.model = SimpleNamespace(id="deepseek-v4-flash", supports_images=False)
        agent.run = AsyncMock(return_value=MagicMock(content="好的", tools=[]))
        svc = self._svc_with_agent(tmp_path, agent)

        result = asyncio.run(svc.chat(
            "", session_id="s1", user_id="u1",
            media=[InboundMedia(kind="voice", data=b"RIFF" + b"\x00" * 40)],
        ))

        sent_message = agent.run.call_args.kwargs["message"]
        assert "[语音: " in sent_message
        assert "[语音转写]\n你好，世界" in sent_message
        assert agent.run.call_args.kwargs["audio"] is None
        assert result.media_notes
        assert "gemini-3.6-flash" in result.media_notes[0]

    def test_no_media_keeps_plain_call(self, tmp_path):
        agent = MagicMock()
        agent.model = SimpleNamespace(id="deepseek-v4-flash", supports_images=False)
        agent.run = AsyncMock(return_value=MagicMock(content="ok", tools=[]))
        svc = self._svc_with_agent(tmp_path, agent)

        result = asyncio.run(svc.chat("hi", session_id="s1", user_id="u1"))

        assert agent.run.call_args.kwargs["images"] is None
        assert agent.run.call_args.kwargs["audio"] is None
        assert result.media_notes == []


class TestAgentServiceStreamToolDispatch:
    """Each tool callback must fire once, for its OWN tool.

    A parallel batch is announced up front and completed in call order, all
    events carrying the same cumulative ``tools`` list — so the stream handler
    must read ``chunk.tool_call`` (the subject of the event) instead of guessing
    by position.
    """

    @staticmethod
    def _parallel_batch_chunks():
        from agentica.run.response import RunEvent, RunResponse, ToolCallInfo

        calls = [
            ("c1", "read_file", {"file_path": "a.py"}, "ALPHA"),
            ("c2", "execute", {"command": "ls"}, "BETA"),
            ("c3", "grep", {"pattern": "x"}, "GAMMA"),
        ]
        tools = [{"tool_call_id": cid, "tool_name": n, "tool_args": a} for cid, n, a, _ in calls]
        chunks = [
            RunResponse(event=RunEvent.tool_call_started.value, tools=tools,
                        tool_call=ToolCallInfo(tool_call_id=cid, tool_name=n, tool_args=a))
            for cid, n, a, _ in calls
        ]
        for cid, n, a, content in calls:
            for t in tools:
                if t["tool_call_id"] == cid:
                    t["content"] = content
            chunks.append(RunResponse(
                event=RunEvent.tool_call_completed.value, tools=tools,
                tool_call=ToolCallInfo(tool_call_id=cid, tool_name=n, tool_args=a,
                                       content=content),
            ))
        chunks.append(RunResponse(event=RunEvent.run_response.value, content="done"))
        return chunks

    def _run(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService

        chunks = self._parallel_batch_chunks()

        async def fake_run_stream(*args, **kwargs):
            for c in chunks:
                yield c

        svc = AgentService(workspace_path=str(tmp_path))
        svc._ensure_initialized = AsyncMock()
        svc._workspace = None
        agent = MagicMock()
        agent.run_stream = fake_run_stream
        svc._get_agent = AsyncMock(return_value=agent)

        started, results = [], []

        async def on_tool_call(name, args, tool_call_id=""):
            started.append((name, tool_call_id))

        async def on_tool_result(name, result, extra=None):
            results.append((name, result))

        with patch(
            "agentica_gateway.services.agent_service.usage_payload",
            AsyncMock(return_value=None),
        ):
            result = asyncio.run(svc.chat_stream(
                "go", session_id="s1", user_id="u1",
                on_tool_call=on_tool_call, on_tool_result=on_tool_result,
            ))
        return started, results, result

    def test_each_tool_reports_once_in_call_order(self, tmp_path):
        started, results, chat_result = self._run(tmp_path)
        assert started == [("read_file", "c1"), ("execute", "c2"), ("grep", "c3")]
        assert [n for n, _ in results] == ["read_file", "execute", "grep"]
        assert chat_result.tool_calls == 3

    def test_each_result_belongs_to_its_own_tool(self, tmp_path):
        _, results, _ = self._run(tmp_path)
        assert results == [
            ("read_file", "ALPHA"),
            ("execute", "BETA"),
            ("grep", "GAMMA"),
        ]

    def test_streamed_turn_passes_the_im_channel_down(self, tmp_path):
        """``channel`` must reach the run config, not die at the call boundary.

        ``chat_stream`` takes it, but the run config is built inside the locked
        impl, so dropping it on the way through raised ``NameError: channel``
        for *every* streamed turn — the whole reply became "Error: ...".
        """
        from agentica_gateway.services.agent_service import AgentService

        seen = {}
        svc = AgentService(workspace_path=str(tmp_path))
        svc._ensure_initialized = AsyncMock()
        svc._workspace = None
        agent = MagicMock()

        async def fake_run_stream(*args, **kwargs):
            seen["config"] = kwargs.get("config")
            if False:  # empty async generator
                yield None

        agent.run_stream = fake_run_stream
        svc._get_agent = AsyncMock(return_value=agent)

        with patch(
            "agentica_gateway.services.agent_service.usage_payload",
            AsyncMock(return_value=None),
        ):
            result = asyncio.run(svc.chat_stream(
                "go", session_id="s1", user_id="u1", channel="wechat",
            ))

        assert not result.content.startswith("Error:"), result.content
        assert seen["config"].channel == "wechat"

    def test_write_file_completed_carries_unified_diff(self):
        from agentica.run.events import ToolCallEndEvent
        from agentica_gateway.services.agent_service import dispatch_stream_event

        extras = []

        async def on_tool_result(name, result, extra=None):
            extras.append(extra)

        ev = ToolCallEndEvent(
            name="write_file",
            result="Created file, absolute path: hello.py",
            display_meta={"files": [{
                "path": "hello.py", "action": "add", "before": "", "after": "hi\n",
            }]},
        )
        asyncio.run(dispatch_stream_event(ev, on_tool_result=on_tool_result))
        assert extras[0]["diff"].startswith("diff -- hello.py")
        assert "+hi" in extras[0]["diff"]

    def test_browser_navigation_uses_successful_structured_results_only(self):
        from agentica.run.events import ToolCallEndEvent
        from agentica_gateway.routes.chat import _sse_stream_hooks
        from agentica_gateway.services.agent_service import dispatch_stream_event

        events = []
        _, _, on_result, _ = _sse_stream_hooks(events.append)

        async def run():
            for url, failed in [
                (None, False),
                ("about:blank", False),
                ("https://user:secret@example.test/page", False),
                ("https://example.test/start", True),
                ("https://example.test/start", False),
                ("https://example.test/start", False),
                ("http://localhost:3000/done?mode=demo", False),
                ("https://example.test/start", False),
            ]:
                await dispatch_stream_event(ToolCallEndEvent(
                    name="browser_observe",
                    result="url=https://ignored.test/",
                    display_meta={"browser_url": url},
                    is_error=failed,
                ), on_tool_result=on_result)

        asyncio.run(run())
        assert [ev["data"] for ev in events if ev["event"] == "browser_navigate"] == [
            {"url": "https://example.test/start"},
            {"url": "http://localhost:3000/done?mode=demo"},
            {"url": "https://example.test/start"},
        ]
        results = [ev["data"] for ev in events if ev["event"] == "tool_result"]
        assert len(results) == 8
        assert results[0]["result"] == "url=https://ignored.test/"
        assert all("browser_url" not in result for result in results)


def test_gateway_browser_tool_is_opt_in_and_isolated_by_owner_and_session(tmp_path, monkeypatch):
    from agentica_gateway.config import Settings, settings
    from agentica_gateway.services.agent_service import AgentService

    from agentica.tools.browser_tool import BrowserTool

    monkeypatch.delenv("GATEWAY_BROWSER_TOOL", raising=False)
    assert Settings.from_env().browser_tool_enabled is False
    monkeypatch.setenv("GATEWAY_BROWSER_TOOL", "true")
    assert Settings.from_env().browser_tool_enabled is True

    svc = AgentService(workspace_path=str(tmp_path))
    svc._workspace = None
    with patch("agentica_gateway.services.agent_service.create_model"), \
         patch("agentica_gateway.services.agent_service.deep_agent") as build:
        build.return_value._session_log = None

        def browser_tools(session_id, owner):
            svc._build_agent(session_id, owner)
            return [tool for tool in build.call_args.kwargs["tools"] if isinstance(tool, BrowserTool)]

        monkeypatch.setattr(settings, "browser_tool_enabled", False)
        assert browser_tools("s1", "owner1") == []
        monkeypatch.setattr(settings, "browser_tool_enabled", True)
        drivers = [browser_tools(sid, owner)[0].driver for sid, owner in [("s1", "owner1"), ("s2", "owner1"), ("s1", "owner2")]]
        assert len({driver.session for driver in drivers}) == 3
        assert all(len(driver.session.encode()) <= 32 for driver in drivers)
        assert all(driver.isolated and not driver.restore and not driver.profile for driver in drivers)


def test_browser_tool_url_reaches_the_frontend_as_a_navigation_event():
    """display_meta -> format_tool_result -> SSE browser_navigate."""
    from agentica.run.events import ToolCallEndEvent
    from agentica.tools.browser_tool import BrowserTool
    from agentica.tools.helpers import ToolDisplayOutput
    from agentica_gateway.routes.chat import _sse_stream_hooks
    from agentica_gateway.services.agent_service import dispatch_stream_event

    class Driver:
        async def run(self, *args):
            return {
                "open": "ok",
                "snapshot": '- link "Next" [ref=e1]',
                "get": "https://example.test/done",
            }.get(args[0], "ok")

        async def close(self):
            pass

    tool = BrowserTool(driver=Driver())
    observed = asyncio.run(tool.browser_observe("https://example.test/start"))
    assert isinstance(observed, ToolDisplayOutput)

    events = []
    _, _, on_result, _ = _sse_stream_hooks(events.append)
    asyncio.run(dispatch_stream_event(ToolCallEndEvent(
        name="browser_observe",
        result=str(observed),
        display_meta=observed.display_meta,
    ), on_tool_result=on_result))

    assert [ev["data"] for ev in events if ev["event"] == "browser_navigate"] == [
        {"url": "https://example.test/done"}
    ]
    assert all("browser_url" not in ev["data"] for ev in events if ev["event"] == "tool_result")


def test_browser_daemons_are_released_when_agents_leave_the_cache(tmp_path):
    from agentica.tools.browser_tool import BrowserTool
    from agentica_gateway.services.agent_service import AgentService
    from agentica_gateway.services.agent_service.types import LRUAgentCache

    # Fake agents carry no `tools` attribute; cleanup must not depend on it.
    released = []
    cache = LRUAgentCache(max_size=1, on_evict=released.append)
    with patch("agentica_gateway.services.agent_service.types._cache_key_is_pinned", return_value=False):
        cache.put("a", SimpleNamespace())
        cache.put("b", SimpleNamespace())
    assert released == ["a"]
    assert cache.delete("b") is True
    assert released == ["a", "b"]

    def make_tool():
        return BrowserTool(driver=MagicMock(close=AsyncMock()))

    tool_a, tool_b, active_tool = make_tool(), make_tool(), make_tool()
    svc = AgentService(workspace_path=str(tmp_path))
    svc._browser_tools["a"] = tool_a
    svc._browser_tools["b"] = tool_b
    svc._released_agent_keys.extend(["a"])
    asyncio.run(svc.close_browser_sessions())
    tool_a.driver.close.assert_awaited_once()
    tool_b.driver.close.assert_awaited_once()

    # A rebuilt session keeps its daemon: the key is back in the cache.
    svc._browser_tools["live"] = active_tool
    svc._cache.put("live", SimpleNamespace())
    svc._released_agent_keys.extend(["live"])
    asyncio.run(svc._drain_released_agents())
    active_tool.driver.close.assert_not_awaited()


class TestAgentServiceCronUsesAuxiliaryModel:
    """A conversation runs on its own model whatever delivered the turn; the
    auxiliary model never becomes a session's main model."""

    def test_interactive_session_ignores_auxiliary_model_shortcut(self, tmp_path):
        from agentica.llm import OpenAIModel
        from agentica_gateway.services.agent_service import AgentService
        from agentica_gateway.config import settings

        svc = AgentService(workspace_path=str(tmp_path))
        svc._workspace = None
        with patch.object(settings, "auxiliary_model_provider", "zhipuai"), \
             patch.object(settings, "auxiliary_model_name", "glm-4.7-flash"), \
             patch("agentica_gateway.services.agent_service.create_model") as mock_create:
            mock_create.return_value = OpenAIModel(id="gpt-4o", api_key="test")
            svc._build_agent("chat123")

        assert mock_create.call_args_list[0].args == (svc.model_provider, svc.model_name)

    def test_interactive_session_passes_responses_protocol(self, tmp_path):
        from agentica.llm import OpenAIModel
        from agentica_gateway.services.agent_service import AgentService
        from agentica_gateway.config import settings

        svc = AgentService(workspace_path=str(tmp_path))
        svc._workspace = None
        with patch.object(settings, "model_provider", "openai"), \
             patch.object(settings, "model_name", "gpt-5.6-sol"), \
             patch.object(settings, "model_wire_api", "responses"), \
             patch.object(settings, "model_reasoning", "high"), \
             patch.object(settings, "model_reasoning_effort", ""), \
             patch.object(settings, "auxiliary_model_name", ""), \
             patch("agentica_gateway.services.agent_service.create_model") as mock_create:
            mock_create.return_value = OpenAIModel(id="gpt-5.6-sol", api_key="test")
            svc._build_agent("chat123")

        kwargs = mock_create.call_args.kwargs
        assert kwargs["wire_api"] == "responses"
        assert kwargs["reasoning"] == "high"
        assert kwargs["reasoning_effort"] == ""


class TestAgentServiceNumHistoryTurns:
    """_build_agent must read num_history_turns from settings — the same
    single source of truth for both the interactive agent and any agent
    rebuilt after a model/profile switch invalidates the cache — never a
    separate hardcoded literal."""

    def test_build_agent_uses_settings_num_history_turns(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService
        from agentica_gateway.config import settings

        svc = AgentService(workspace_path=str(tmp_path))
        svc._workspace = None
        with patch.object(settings, "num_history_turns", 9), \
             patch("agentica_gateway.services.agent_service.create_model"), \
             patch("agentica_gateway.services.agent_service.deep_agent") as mock_agent_cls:
            mock_agent_cls.return_value = MagicMock(tools=[])
            svc._build_agent("chat123")

        assert mock_agent_cls.call_args.kwargs["num_history_turns"] == 9

    def test_rebuild_after_model_switch_stays_aligned_with_settings(self, tmp_path):
        """Simulates a model switch (settings.num_history_turns changed at
        runtime) followed by an agent rebuild — the rebuilt agent must pick
        up the new value, not a stale hardcoded one."""
        from agentica_gateway.services.agent_service import AgentService
        from agentica_gateway.config import settings

        svc = AgentService(workspace_path=str(tmp_path))
        svc._workspace = None
        with patch.object(settings, "num_history_turns", 3), \
             patch("agentica_gateway.services.agent_service.create_model"), \
             patch("agentica_gateway.services.agent_service.deep_agent") as mock_agent_cls:
            mock_agent_cls.return_value = MagicMock(tools=[])
            svc._build_agent("chat123")
        assert mock_agent_cls.call_args.kwargs["num_history_turns"] == 3

        with patch.object(settings, "num_history_turns", 12), \
             patch("agentica_gateway.services.agent_service.create_model"), \
             patch("agentica_gateway.services.agent_service.deep_agent") as mock_agent_cls:
            mock_agent_cls.return_value = MagicMock(tools=[])
            svc._build_agent("chat123")
        assert mock_agent_cls.call_args.kwargs["num_history_turns"] == 12


class TestGetContextWindow:
    """The web ring divides occupancy by this value, so it must be the budget
    the session actually compacts against — not the model's hard limit."""

    def _svc_with_model(self, tmp_path, *, provider_window, cap):
        from agentica_gateway.services.agent_service import AgentService

        svc = AgentService(workspace_path=str(tmp_path))
        model = SimpleNamespace(context_window=provider_window)
        tool_config = SimpleNamespace(compact_token_limit=cap)
        agent = SimpleNamespace(model=model, tool_config=tool_config)
        svc._cache.put(svc._sk("s1", None), agent)
        return svc

    def test_returns_the_working_window_when_a_cap_is_set(self, tmp_path):
        svc = self._svc_with_model(tmp_path, provider_window=1_000_000, cap=512_000)
        assert svc.get_context_window("s1") == 512_000

    def test_returns_the_model_limit_when_no_cap_is_set(self, tmp_path):
        svc = self._svc_with_model(tmp_path, provider_window=128_000, cap=None)
        assert svc.get_context_window("s1") == 128_000

    def test_a_cap_above_the_model_limit_cannot_raise_it(self, tmp_path):
        svc = self._svc_with_model(tmp_path, provider_window=128_000, cap=2_000_000)
        assert svc.get_context_window("s1") == 128_000

    def test_unknown_session_falls_back_to_the_default(self, tmp_path):
        svc = self._svc_with_model(tmp_path, provider_window=1_000_000, cap=512_000)
        assert svc.get_context_window("nope") == 128_000


class TestAgentServiceRunCron:
    """Per-job sessions of the old isolated scheduled runs stay out of the
    sidebar; runs now land in real conversations (see TestGatewayCronRunner)."""

    def test_list_sessions_includes_every_project(self, tmp_path):
        """The web sidebar is grouped by work dir; listing only settings.base_dir
        dropped a just-finished chat after opening its trace."""
        from agentica_gateway.services.agent_service import AgentService
        from agentica.session.log import SessionLog

        dir_a = tmp_path / "repo-a"
        dir_b = tmp_path / "repo-b"
        dir_a.mkdir()
        dir_b.mkdir()
        SessionLog("sess-a", work_dir=str(dir_a), user_id="default").append("user", "hello a")
        SessionLog("sess-b", work_dir=str(dir_b), user_id="default").append("user", "hello b")
        SessionLog("sess-a", work_dir=str(dir_a), user_id="default").set_source("gateway")
        SessionLog("sess-b", work_dir=str(dir_b), user_id="default").set_source("gateway")

        svc = AgentService(workspace_path=str(tmp_path))
        sessions = svc.list_sessions(owner="default")
        by_id = {s["session_id"]: s for s in sessions}
        assert set(by_id) >= {"sess-a", "sess-b"}
        assert by_id["sess-a"]["work_dir"] == str(dir_a)
        assert by_id["sess-b"]["work_dir"] == str(dir_b)

    def test_list_sessions_real_files_keep_creation_order(self, tmp_path):
        """jsonl mtime follows the last write; web order must follow the first line."""
        from agentica_gateway.services.agent_service import AgentService
        from agentica.session.log import SessionLog

        d = tmp_path / "repo"
        d.mkdir()
        SessionLog("older", work_dir=str(d), user_id="default").append(
            "user", "first", timestamp="2026-01-01T00:00:00.000Z",
        )
        SessionLog("newer", work_dir=str(d), user_id="default").append(
            "user", "second", timestamp="2026-01-02T00:00:00.000Z",
        )
        SessionLog("older", work_dir=str(d), user_id="default").append(
            "user", "later on older", timestamp="2026-01-03T00:00:00.000Z",
        )
        SessionLog("older", work_dir=str(d), user_id="default").set_source("gateway")
        SessionLog("newer", work_dir=str(d), user_id="default").set_source("gateway")

        svc = AgentService(workspace_path=str(tmp_path))
        sessions = [
            s for s in svc.list_sessions(owner="default")
            if s["session_id"] in {"older", "newer"}
        ]
        assert [s["session_id"] for s in sessions] == ["newer", "older"]
        assert sessions[0]["first_timestamp"] == "2026-01-02T00:00:00.000Z"
        assert sessions[1]["first_timestamp"] == "2026-01-01T00:00:00.000Z"

    def test_session_log_for_finds_other_project_after_restart(self, tmp_path, monkeypatch):
        """View trace used settings.base_dir after a restart, so a chat that
        lived in another project 404'd even though the jsonl was on disk."""
        from agentica_gateway.config import settings
        from agentica_gateway.services.agent_service import AgentService
        from agentica.session.log import SessionLog

        default_dir = tmp_path / "default-cwd"
        other = tmp_path / "other-repo"
        default_dir.mkdir()
        other.mkdir()
        log = SessionLog("s_trace1", work_dir=str(other), user_id="default")
        log.append("user", "hello from other")

        monkeypatch.setattr(settings, "base_dir", default_dir)
        svc = AgentService(workspace_path=str(tmp_path))
        assert svc._session_work_dirs == {}
        found = svc.session_log_for("s_trace1", owner="default")
        assert found.path.exists()
        assert found.path == log.path
        assert svc.get_session_work_dir("s_trace1") == str(other)

    def test_rebinding_keeps_one_transcript_and_restores_workspace_after_restart(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService

        original = tmp_path / "original"
        bound = tmp_path / "bound"
        original.mkdir()
        bound.mkdir()
        owner = "default"
        svc = AgentService(workspace_path=str(tmp_path))
        svc.set_session_work_dir("s-bind-history", str(original), owner)
        first = svc.session_log_for("s-bind-history", owner)
        first.set_source("gateway")
        first.append("user", "old turn")
        svc.set_session_work_dir("s-bind-history", str(bound), owner)
        with patch("agentica_gateway.services.agent_service.create_model"), \
             patch("agentica_gateway.services.agent_service.deep_agent") as build:
            build.return_value._session_log = None
            svc._build_agent("s-bind-history", owner)
        assert build.call_args.kwargs["session_base_dir"] == str(first.base_dir)
        assert build.call_args.kwargs["work_dir"] == str(bound)
        second = svc.session_log_for("s-bind-history", owner)
        assert second.path == first.path
        second.append("assistant", "new turn")

        restarted = AgentService(workspace_path=str(tmp_path))
        assert restarted.get_session_work_dir("s-bind-history", owner) == str(bound)
        reloaded = restarted.session_log_for("s-bind-history", owner)
        assert reloaded.path == first.path
        assert [msg["content"] for msg in reloaded.load()] == ["old turn", "new turn"]
        row = next(row for row in restarted.list_sessions(owner=owner) if row["session_id"] == "s-bind-history")
        assert (row["project_dir"], row["work_dir"]) == (str(original), str(bound))
        assert restarted.get_session_work_dir("s-bind-history", "another-account") != str(bound)
        bound.rmdir()
        with pytest.raises(FileNotFoundError, match="working directory no longer exists"):
            restarted._build_agent("s-bind-history", owner)

    def test_session_log_for_skips_empty_stub_in_default_dir(self, tmp_path, monkeypatch):
        """A 0-byte jsonl in settings.base_dir is the pre-append touch stub, not
        the transcript. After restart, _locate_session used to return that stub
        (is_file() is True) and never search other projects — title became
        Chat and View trace was empty while localStorage still had the chat."""
        from agentica_gateway.config import settings
        from agentica_gateway.services.agent_service import AgentService
        from agentica.session.log import SessionLog

        default_dir = tmp_path / "default-cwd"
        other = tmp_path / "other-repo"
        default_dir.mkdir()
        other.mkdir()
        real = SessionLog("s_xk47", work_dir=str(other), user_id="default")
        real.append("user", "写个v1版本的纠错代码，用pycorrector")
        real.append("assistant", "ok")

        monkeypatch.setattr(settings, "base_dir", default_dir)
        stub = SessionLog("s_xk47", work_dir=str(default_dir), user_id="default")
        stub.path.parent.mkdir(parents=True, exist_ok=True)
        stub.path.touch()
        assert stub.path.stat().st_size == 0

        svc = AgentService(workspace_path=str(tmp_path))
        found = svc.session_log_for("s_xk47", owner="default")
        assert found.path == real.path
        assert found.path.stat().st_size > 0
        assert svc.get_session_work_dir("s_xk47") == str(other)
        assert not stub.path.exists()

    def test_new_session_log_lands_in_remembered_work_dir(self, tmp_path, monkeypatch):
        """Touch-before-append must create the jsonl under the session's work
        dir, not settings.base_dir. Otherwise the Agent writes the real log
        next to Temp/ and the sidebar lists an empty stub next to agentica/."""
        from agentica_gateway.config import settings
        from agentica_gateway.routes.chat import _touch_session_log
        from agentica_gateway.services.agent_service import AgentService
        from agentica.config.project import project_base_dir

        default_dir = tmp_path / "agentica-checkout"
        other = tmp_path / "Temp"
        default_dir.mkdir()
        other.mkdir()
        monkeypatch.setattr(settings, "base_dir", default_dir)

        svc = AgentService(workspace_path=str(tmp_path))
        svc.set_session_work_dir("s_new1", str(other), owner="default")
        _touch_session_log(svc, "s_new1", "default")

        expected = Path(project_base_dir(str(other), user_id="default")) / "s_new1.jsonl"
        shadow = Path(project_base_dir(str(default_dir), user_id="default")) / "s_new1.jsonl"
        assert expected.is_file()
        assert expected.stat().st_size == 0
        assert not shadow.exists()

    def test_list_sessions_prefers_real_log_over_empty_stub(self, tmp_path, monkeypatch):
        """Same session_id in two project dirs: the empty default-cwd stub
        must not overwrite the real transcript's title with Chat."""
        from agentica_gateway.config import settings
        from agentica_gateway.services.agent_service import AgentService
        from agentica.session.log import SessionLog

        default_dir = tmp_path / "default-cwd"
        other = tmp_path / "other-repo"
        default_dir.mkdir()
        other.mkdir()
        SessionLog("s_dup", work_dir=str(other), user_id="default").append(
            "user", "写个v1版本的纠错代码，用pycorrector",
        )
        SessionLog("s_dup", work_dir=str(other), user_id="default").set_source("gateway")
        stub = SessionLog("s_dup", work_dir=str(default_dir), user_id="default")
        stub.path.parent.mkdir(parents=True, exist_ok=True)
        stub.path.touch()

        monkeypatch.setattr(settings, "base_dir", default_dir)
        svc = AgentService(workspace_path=str(tmp_path))
        rows = [s for s in svc.list_sessions(owner="default") if s["session_id"] == "s_dup"]
        assert len(rows) == 1
        assert rows[0]["name"].startswith("写个v1版本")
        assert rows[0]["work_dir"] == str(other)
        assert rows[0]["size_bytes"] > 0


class TestAgentServiceOwnerPartition:
    """Cache, lock, live_turn and list_sessions are per-account, not bare session_id."""

    def test_delete_does_not_drop_another_owners_run(self, tmp_path):
        from agentica_gateway.services import live_turn
        from agentica_gateway.services.agent_service import AgentService

        live_turn.reset()
        live_turn.start("s1", owner="alice")
        svc = AgentService(workspace_path=str(tmp_path))
        alice_agent = MagicMock()
        alice_agent.user_id = "alice"
        svc._cache.put(svc._sk("s1", "alice"), alice_agent)
        lock = svc._get_session_lock("s1", "alice")

        assert svc.delete_session("s1", owner="bob") is False
        assert live_turn.active("s1", owner="alice") is not None
        assert svc._cache.contains(svc._sk("s1", "alice"))
        assert svc._session_locks.get(svc._sk("s1", "alice")) is lock
        live_turn.reset()

    def test_list_sessions_includes_live_run_before_jsonl(self, tmp_path):
        from agentica_gateway.services import live_turn
        from agentica_gateway.services.agent_service import AgentService

        live_turn.reset()
        live_turn.start("brand-new-live", owner="default")
        svc = AgentService(workspace_path=str(tmp_path))
        sessions = svc.list_sessions(owner="default")
        by_id = {s["session_id"]: s for s in sessions}
        assert "brand-new-live" in by_id
        assert by_id["brand-new-live"]["running"] is True
        live_turn.reset()

    def test_list_sessions_unread_when_activity_is_after_last_read(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService
        from agentica.session.log import SessionLog

        work = tmp_path / "repo"
        work.mkdir()
        log = SessionLog("s-unread", work_dir=str(work), user_id="default")
        log.append("user", "hello", timestamp="2026-01-01T00:00:00.000Z")
        log.set_last_read_at("2026-01-01T00:00:00.000Z")
        log.append("assistant", "world", timestamp="2026-01-01T00:01:00.000Z")

        svc = AgentService(workspace_path=str(tmp_path))
        by_id = {s["session_id"]: s for s in svc.list_sessions(owner="default")}
        assert by_id["s-unread"]["unread"] is True
        assert by_id["s-unread"]["running"] is False

        svc.mark_session_read("s-unread", owner="default")
        by_id = {s["session_id"]: s for s in svc.list_sessions(owner="default")}
        assert by_id["s-unread"]["unread"] is False

    def test_list_sessions_cli_without_last_read_is_not_unread(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService
        from agentica.session.log import SessionLog

        work = tmp_path / "repo"
        work.mkdir()
        log = SessionLog("s-old", work_dir=str(work), user_id="default")
        log.append("user", "hello", timestamp="2026-01-01T00:00:00.000Z")
        log.set_source("cli")
        svc = AgentService(workspace_path=str(tmp_path))
        by_id = {s["session_id"]: s for s in svc.list_sessions(owner="default", scope="all", include_cli=True)}
        assert by_id["s-old"]["unread"] is False

    def test_same_session_id_locks_do_not_collide_across_owners(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService

        svc = AgentService(workspace_path=str(tmp_path))
        a = svc._get_session_lock("s1", "alice")
        b = svc._get_session_lock("s1", "bob")
        assert a is not b


# ============== TestSettings ==============

class TestSettings:
    """Test Settings configuration class."""

    def test_from_env_defaults(self):
        """Settings.from_env() with no env vars uses sensible defaults."""
        from agentica_gateway.config import Settings
        with patch.dict(os.environ, {}, clear=True):
            with patch("agentica_gateway.config.apply_global_config", return_value={}):
                s = Settings.from_env()
        # Loopback, not 0.0.0.0: reaching this API is enough to run tools as
        # the user, so exposing it to the LAN has to be asked for.
        assert s.host == "127.0.0.1"
        assert s.port == 8881
        assert s.debug is False
        assert s.parent_pid == 0
        assert s.wechat_token_file.endswith("wxbot_token.json")
        assert s.wechat_allowed_users == []

    def test_from_env_custom(self):
        """Settings.from_env() reads custom env vars (profile mocked empty)."""
        from agentica_gateway.config import Settings
        env = {
            "HOST": "127.0.0.1",
            "PORT": "9000",
            "DEBUG": "true",
            "AGENTICA_MODEL_PROVIDER": "openai",
            "AGENTICA_MODEL_NAME": "gpt-4o",
            "AGENTICA_MODEL_THINKING": "enabled",
            "AGENTICA_REASONING_EFFORT": "max",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch("agentica_gateway.config.apply_global_config", return_value={}):
                s = Settings.from_env()
        assert s.host == "127.0.0.1"
        assert s.port == 9000
        assert s.debug is True
        assert s.model_provider == "openai"
        assert s.model_name == "gpt-4o"
        assert s.model_thinking == "enabled"
        assert s.model_reasoning_effort == "max"

    def test_from_env_responses_profile_ignores_chat_effort_env(self):
        from agentica_gateway.config import Settings
        profile = {
            "model_provider": "openai",
            "model_name": "gpt-5.6-sol",
            "wire_api": "responses",
            "reasoning": "high",
        }
        with patch.dict(os.environ, {"AGENTICA_REASONING_EFFORT": "max"}, clear=False):
            with patch("agentica_gateway.config.apply_global_config", return_value=profile):
                s = Settings.from_env()
        assert s.model_wire_api == "responses"
        assert s.model_reasoning == "high"
        assert s.model_reasoning_effort == ""

    def test_mutable_model_fields(self):
        """model_provider, model_name, model_thinking should be mutable."""
        from agentica_gateway.config import Settings
        s = Settings()
        s.model_provider = "anthropic"
        s.model_name = "claude-3.5"
        s.model_thinking = "auto"
        s.model_reasoning_effort = "high"
        assert s.model_provider == "anthropic"
        assert s.model_name == "claude-3.5"
        assert s.model_thinking == "auto"
        assert s.model_reasoning_effort == "high"

    def test_base_dir_mutable(self):
        """base_dir should be settable as both str and Path."""
        from pathlib import Path
        from agentica_gateway.config import Settings
        s = Settings()
        s.base_dir = "/tmp/test_dir"
        assert s.base_dir == Path("/tmp/test_dir")
        s.base_dir = Path("/tmp/other")
        assert s.base_dir == Path("/tmp/other")


class TestWebPrefsClean:
    """A stored tier the selector wrote before the rename keeps its meaning."""

    def test_a_saved_ask_tier_maps_to_read_only(self):
        # Dropping it would let ``approval_mode_pref`` fall back to the
        # gateway default (auto/Workspace Write), one tier looser than chosen.
        from agentica_gateway.routes.settings import _clean_prefs
        assert _clean_prefs({"approval_mode": "ask"})["approval_mode"] == "read-only"

    def test_every_reader_maps_a_retired_tier_the_same_way(self):
        # One function decides; a reader that compared ``== "ask"`` exactly
        # dropped ``"ASK"`` and fell back to a looser default.
        from agentica.config.prefs import normalize_cli_prefs
        from agentica.cron.jobs import CronJob
        from agentica_gateway.models import SessionApprovalModeRequest
        from agentica_gateway.routes.settings import _clean_prefs

        for stored in ("ask", "ASK", "  ask "):
            assert _clean_prefs({"approval_mode": stored})["approval_mode"] == "read-only"
            assert normalize_cli_prefs({"permissions": stored}) == {"permissions": "read-only"}
            assert SessionApprovalModeRequest(approval_mode=stored).approval_mode == "read-only"
            job = CronJob.from_dict({"id": "j", "prompt": "p", "permission_mode": stored,
                                     "schedule": {"kind": "every", "every_ms": 60000}})
            assert job.permission_mode == "read-only"

    def test_current_tiers_pass_through_and_junk_is_dropped(self):
        from agentica_gateway.routes.settings import _clean_prefs
        for mode in ("read-only", "auto", "allow-all"):
            assert _clean_prefs({"approval_mode": mode})["approval_mode"] == mode
        assert "approval_mode" not in _clean_prefs({"approval_mode": "strict"})


# ============== TestUploadFile ==============

class TestUploadFile:
    """Upload endpoint: streamed size limit + workspace path containment."""

    def _make_upload(self, content, filename):
        import io
        from starlette.datastructures import UploadFile
        return UploadFile(io.BytesIO(content), filename=filename)

    def _settings(self, tmp_path, max_mb=1):
        s = MagicMock()
        s.upload_max_size_mb = max_mb
        s.workspace_path = tmp_path
        return s

    def test_oversized_upload_rejected_with_mb_unit(self, tmp_path):
        from fastapi import HTTPException
        from agentica_gateway.routes import chat
        up = self._make_upload(b"x" * (2 * 1024 * 1024), "big.txt")
        with patch.object(chat, "settings", self._settings(tmp_path, max_mb=1)):
            with pytest.raises(HTTPException) as ei:
                asyncio.run(chat.upload_file(file=up, target_dir=""))
        assert ei.value.status_code == 413
        # Error message must use MB consistently (the old KB-vs-MB bug).
        assert "1MB" in ei.value.detail and "KB" not in ei.value.detail

    def test_valid_upload_written_to_workspace(self, tmp_path):
        from agentica_gateway.routes import chat
        up = self._make_upload(b"hello", "note.txt")
        with patch.object(chat, "settings", self._settings(tmp_path)):
            result = asyncio.run(chat.upload_file(file=up, target_dir=""))
        assert result["status"] == "ok"
        assert (tmp_path / "note.txt").read_bytes() == b"hello"

    def test_target_dir_outside_workspace_rejected(self, tmp_path):
        from fastapi import HTTPException
        from agentica_gateway.routes import chat
        up = self._make_upload(b"hi", "x.txt")
        outside = str(tmp_path.parent)  # parent dir escapes the workspace root
        with patch.object(chat, "settings", self._settings(tmp_path)):
            with pytest.raises(HTTPException) as ei:
                asyncio.run(chat.upload_file(file=up, target_dir=outside))
        assert ei.value.status_code == 400


# ============== TestLRUAgentCache ==============

class TestLRUAgentCache:
    """Test LRU cache for agent instances."""

    def test_put_and_get(self):
        from agentica_gateway.services.agent_service import LRUAgentCache
        cache = LRUAgentCache(max_size=3)
        mock_agent = MagicMock()
        cache.put("s1", mock_agent)
        assert cache.get("s1") is mock_agent
        assert cache.get("nonexistent") is None

    def test_eviction(self):
        """Oldest entry is evicted when cache exceeds max_size."""
        from agentica_gateway.services.agent_service import LRUAgentCache
        cache = LRUAgentCache(max_size=2)
        cache.put("s1", MagicMock())
        cache.put("s2", MagicMock())
        cache.put("s3", MagicMock())
        assert cache.get("s1") is None  # evicted
        assert cache.get("s2") is not None
        assert cache.get("s3") is not None

    def test_access_refreshes_lru_order(self):
        """Accessing an entry moves it to the end (most recent)."""
        from agentica_gateway.services.agent_service import LRUAgentCache
        cache = LRUAgentCache(max_size=2)
        cache.put("s1", MagicMock())
        cache.put("s2", MagicMock())
        cache.get("s1")  # refresh s1
        cache.put("s3", MagicMock())  # should evict s2, not s1
        assert cache.get("s1") is not None
        assert cache.get("s2") is None

    def test_delete(self):
        from agentica_gateway.services.agent_service import LRUAgentCache
        cache = LRUAgentCache(max_size=5)
        cache.put("s1", MagicMock())
        assert cache.delete("s1") is True
        assert cache.delete("s1") is False
        assert cache.get("s1") is None

    def test_clear(self):
        from agentica_gateway.services.agent_service import LRUAgentCache
        cache = LRUAgentCache(max_size=5)
        cache.put("s1", MagicMock())
        cache.put("s2", MagicMock())
        cache.clear()
        assert len(cache) == 0

    def test_keys(self):
        from agentica_gateway.services.agent_service import LRUAgentCache
        cache = LRUAgentCache(max_size=5)
        cache.put("s1", MagicMock())
        cache.put("s2", MagicMock())
        assert set(cache.keys()) == {"s1", "s2"}

    def test_pending_approval_pins_entry_against_eviction(self):
        """A LiveTurn with pending approvals is not LRU-evicted."""
        from agentica.agent.approvals import PendingApproval
        from agentica_gateway.services import live_turn
        from agentica_gateway.services.agent_service import AgentService, LRUAgentCache

        async def _run():
            live_turn.reset()
            turn = live_turn.start("s1", owner="alice")
            turn.approvals.wait(PendingApproval(
                tool_call_id="t1", name="execute", arguments={},
                question="q", preview="",
            ))
            cache = LRUAgentCache(max_size=1)
            pinned = MagicMock()
            cache.put(AgentService._sk("s1", "alice"), pinned)
            cache.put(AgentService._sk("s2", "alice"), MagicMock())
            assert cache.get(AgentService._sk("s1", "alice")) is pinned
            live_turn.reset()

        asyncio.run(_run())


# ============== TestMessageRouter ==============

class TestMessageRouter:
    """Test message routing rules and priority."""

    def _make_message(self, channel="feishu", channel_id="chat1", sender_id="user1"):
        from agentica_gateway.channels.base import ChannelType, Message
        return Message(
            channel=ChannelType(channel),
            channel_id=channel_id,
            sender_id=sender_id,
            sender_name="Test User",
            content="hello",
            message_id="msg1",
        )

    def test_default_route(self):
        """No rules → default agent."""
        from agentica_gateway.services.router import MessageRouter
        router = MessageRouter(default_agent="main")
        msg = self._make_message()
        assert router.route(msg) == "main"

    def test_sender_match(self):
        """Exact sender_id match routes to specific agent."""
        from agentica_gateway.services.router import MessageRouter, RoutingRule
        from agentica_gateway.channels.base import ChannelType
        router = MessageRouter(default_agent="main")
        router.add_rule(RoutingRule(agent_id="vip_agent", sender_id="user1"))
        msg = self._make_message(sender_id="user1")
        assert router.route(msg) == "vip_agent"

    def test_channel_match(self):
        """Channel type match."""
        from agentica_gateway.services.router import MessageRouter, RoutingRule
        from agentica_gateway.channels.base import ChannelType
        router = MessageRouter(default_agent="main")
        router.add_rule(RoutingRule(agent_id="tg_agent", channel=ChannelType.TELEGRAM))
        msg = self._make_message(channel="telegram")
        assert router.route(msg) == "tg_agent"

    def test_priority_ordering(self):
        """Higher priority rules are checked first."""
        from agentica_gateway.services.router import MessageRouter, RoutingRule
        from agentica_gateway.channels.base import ChannelType
        router = MessageRouter(default_agent="main")
        router.add_rule(RoutingRule(agent_id="low", channel=ChannelType.FEISHU, priority=1))
        router.add_rule(RoutingRule(agent_id="high", channel=ChannelType.FEISHU, priority=10))
        msg = self._make_message(channel="feishu")
        assert router.route(msg) == "high"

    def test_no_match_falls_to_default(self):
        """Non-matching rules fall through to default."""
        from agentica_gateway.services.router import MessageRouter, RoutingRule
        from agentica_gateway.channels.base import ChannelType
        router = MessageRouter(default_agent="main")
        router.add_rule(RoutingRule(agent_id="tg_agent", channel=ChannelType.TELEGRAM))
        msg = self._make_message(channel="feishu")
        assert router.route(msg) == "main"

    def test_session_id_format(self):
        """Session ID has deterministic format."""
        from agentica_gateway.services.router import MessageRouter
        router = MessageRouter()
        msg = self._make_message(channel="feishu", channel_id="chat123")
        sid = router.get_session_id(msg, "agent1")
        assert sid == "agent:agent1:feishu:chat123"

    def test_remove_rule(self):
        """Removing a rule by agent_id."""
        from agentica_gateway.services.router import MessageRouter, RoutingRule
        from agentica_gateway.channels.base import ChannelType
        router = MessageRouter(default_agent="main")
        router.add_rule(RoutingRule(agent_id="x", channel=ChannelType.FEISHU))
        router.remove_rule("x")
        assert len(router.rules) == 0

    def test_list_rules(self):
        """list_rules returns serialized dicts."""
        from agentica_gateway.services.router import MessageRouter, RoutingRule
        from agentica_gateway.channels.base import ChannelType
        router = MessageRouter()
        router.add_rule(RoutingRule(agent_id="a", channel=ChannelType.FEISHU, priority=5))
        rules = router.list_rules()
        assert len(rules) == 1
        assert rules[0]["agent_id"] == "a"
        assert rules[0]["channel"] == "feishu"
        assert rules[0]["priority"] == 5


# ============== TestChannelManager ==============

class TestChannelManager:
    """Test channel manager lifecycle and dispatch."""

    def _make_channel(self, channel_type_str="feishu", connected=True):
        from agentica_gateway.channels.base import ChannelType
        from unittest.mock import AsyncMock
        ch = MagicMock()
        ch.channel_type = ChannelType(channel_type_str)
        ch.is_connected = connected
        ch.send = AsyncMock(return_value=True)
        ch.connect = AsyncMock()
        ch.disconnect = AsyncMock()
        ch.set_handler = MagicMock()
        return ch

    def test_register_and_list(self):
        from agentica_gateway.services.channel_manager import ChannelManager
        mgr = ChannelManager()
        ch = self._make_channel("feishu")
        mgr.register(ch)
        assert mgr.list_channels() == ["feishu"]
        ch.set_handler.assert_called_once()

    def test_get_status(self):
        from agentica_gateway.services.channel_manager import ChannelManager
        mgr = ChannelManager()
        ch = self._make_channel("telegram", connected=True)
        mgr.register(ch)
        status = mgr.get_status()
        assert "telegram" in status
        assert status["telegram"]["connected"] is True

    def test_send_unknown_channel_type(self):
        from agentica_gateway.services.channel_manager import ChannelManager
        mgr = ChannelManager()
        result = asyncio.run(mgr.send("nonexistent", "chat1", "hello"))
        assert result is False

    def test_send_channel_not_registered(self):
        from agentica_gateway.services.channel_manager import ChannelManager
        from agentica_gateway.channels.base import ChannelType
        mgr = ChannelManager()
        result = asyncio.run(mgr.send(ChannelType.FEISHU, "chat1", "hello"))
        assert result is False

    def test_get_channel(self):
        from agentica_gateway.services.channel_manager import ChannelManager
        from agentica_gateway.channels.base import ChannelType
        mgr = ChannelManager()
        ch = self._make_channel("feishu")
        mgr.register(ch)
        assert mgr.get_channel(ChannelType.FEISHU) is ch
        assert mgr.get_channel(ChannelType.TELEGRAM) is None


class TestChannelCatalog:
    """Personal Assistant page payload: every entry, live status."""

    def test_web_always_on_and_wechat_listed(self):
        from agentica_gateway.channels.catalog import CATALOG, channel_overview
        data = channel_overview(
            None, host="127.0.0.1", port=8881,
            web_url="http://127.0.0.1:8881/chat",
        )
        assert data["web_url"] == "http://127.0.0.1:8881/chat"
        assert data["listen"]["loopback"] is True
        ids = [c["id"] for c in data["catalog"]]
        assert ids[0] == "web"
        assert "wechat" in ids and "qq" in ids
        assert len(ids) == len(CATALOG)
        web = data["catalog"][0]
        assert web["connected"] is True and web["configured"] is True
        wechat = next(c for c in data["catalog"] if c["id"] == "wechat")
        assert wechat["recommended"] is True
        assert wechat["configured"] is False
        assert wechat["env"][0]["name"] == "WECHAT_TOKEN_FILE"

    def test_registered_im_is_configured(self):
        from agentica_gateway.channels.base import ChannelType
        from agentica_gateway.channels.catalog import channel_overview
        from agentica_gateway.services.channel_manager import ChannelManager
        mgr = ChannelManager()
        ch = MagicMock()
        ch.channel_type = ChannelType.WECHAT
        ch.is_connected = True
        ch.set_handler = MagicMock()
        mgr.register(ch)
        data = channel_overview(
            mgr, host="0.0.0.0", port=8881,
            web_url="http://192.168.1.8:8881/chat",
        )
        wechat = next(c for c in data["catalog"] if c["id"] == "wechat")
        assert wechat["configured"] is True
        assert wechat["connected"] is True
        assert data["listen"]["loopback"] is False
        assert data["channels"] == ["wechat"]


# ============== TestResponseFormatter ==============

class TestResponseFormatter:
    """Test response formatting utilities."""

    def test_format_write_file_keeps_full_content(self):
        from agentica_gateway.services.response_formatter import format_tool_call_args
        result = format_tool_call_args("write_file", {
            "file_path": "new.py",
            "content": "import os\nimport sys\n",
        })
        assert result["file_path"] == "new.py"
        assert result["content"] == "import os\nimport sys\n"

    def test_format_read_file_truncates_a_long_non_path_argument(self):
        from agentica_gateway.services.response_formatter import format_tool_call_args
        long_str = "x" * 200
        result = format_tool_call_args("grep", {"pattern": long_str, "path": "/tmp", "offset": 0})
        assert result["pattern"].endswith("...")
        assert len(result["pattern"]) == 103
        assert result["path"] == "/tmp"

    def test_format_read_file_keeps_a_long_path_intact(self):
        """The Web row/card opens this value; a clipped path is a dead link.

        Regression: a 145-char tool-results path was cut to 100 + "...", so the
        side panel requested a file whose name literally ended in the ellipsis.
        """
        from agentica_gateway.services.response_formatter import format_tool_call_args
        long_path = (
            "/Users/xuming/.agentica/projects/default/"
            "-Users-xuming-Documents-Codes-agentica-2037c358/"
            "s_ur0a9hbamwgdip99/tool-results/execute-4cf6936a9fc1.txt"
        )
        assert len(long_path) > 100
        result = format_tool_call_args("read_file", {"file_path": long_path, "offset": 0})
        assert result["file_path"] == long_path
        assert result["offset"] == 0

        globbed = format_tool_call_args("glob", {"pattern": "**/*.py", "path": long_path})
        assert globbed["path"] == long_path

    def test_format_execute_keeps_full_command(self):
        from agentica_gateway.services.response_formatter import format_tool_call_args
        cmd = "python3 /tmp/bubble_sort.py --n 10000 --seed 1"
        result = format_tool_call_args("execute", {"command": cmd, "timeout": 300})
        assert result["command"] == cmd
        assert result["timeout"] == 300

    def test_format_tool_result_keeps_read_glob_grep(self):
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        for tool_name, body in (
            ("read_file", "     1\tline one\n     2\tline two"),
            ("glob", '["a.py", "b.py"]'),
            ("grep", "a.py:1:match"),
        ):
            name, result_str, extra = format_tool_result(
                ToolCallInfo(tool_name=tool_name, content=body)
            )
            assert name == tool_name
            assert result_str == body
            assert extra == {}

    def test_format_tool_result_includes_tool_call_id(self):
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        _, _, extra = format_tool_result(
            ToolCallInfo(tool_name="execute", content="ok", tool_call_id="c9")
        )
        assert extra["tool_call_id"] == "c9"

    def test_format_tool_result_includes_cached_images(self):
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        cached = {"/tmp/page-6.png": "/api/sessions/s1/cua/frames/abcdef0123456789"}
        _, _, extra = format_tool_result(
            ToolCallInfo(
                tool_name="analyze_image",
                content="looked",
                tool_display_meta={"cached_images": {**cached, "": "/ignored", "/x.png": ""}},
            )
        )
        assert extra["cachedImages"] == cached

    def test_format_tool_result_keeps_write_and_search(self):
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        for name, body in (
            ("write_file", "Wrote 12 lines to foo.py"),
            ("apply_patch", "Successfully applied patch to foo.py"),
            ("write_todos", "Updated 3 todos"),
            ("web_search", "1. example.com — hello"),
            ("fetch_url", "<html>ok</html>"),
            ("save_memory", "Saved to memory"),
            ("search_memory", "- note about bubble sort"),
        ):
            _, result_str, extra = format_tool_result(
                ToolCallInfo(tool_name=name, content=body)
            )
            assert result_str == body, name
            assert extra == {}

    def test_format_tool_result_write_file_includes_unified_diff(self):
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        name, result_str, extra = format_tool_result(ToolCallInfo(
            tool_name="write_file",
            content="Created file, absolute path: /tmp/a.py",
            tool_display_meta={"files": [{
                "path": "a.py", "action": "add", "before": "", "after": "print(1)\n",
            }]},
        ))
        assert name == "write_file"
        assert "Created file" in result_str
        assert extra["diff"].startswith("diff -- a.py")
        assert "+print(1)" in extra["diff"]

    def test_format_tool_result_apply_patch_multi_file_diff(self):
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        _, _, extra = format_tool_result(ToolCallInfo(
            tool_name="apply_patch",
            content="Successfully applied patch to 2 files",
            tool_display_meta={"files": [
                {"path": "a.py", "action": "update", "before": "old\n", "after": "new\n"},
                {"path": "b.py", "action": "delete", "before": "gone\n", "after": None},
            ]},
        ))
        assert "diff -- a.py" in extra["diff"]
        assert "-old" in extra["diff"]
        assert "+new" in extra["diff"]
        assert "diff -- b.py" in extra["diff"]
        assert "-gone" in extra["diff"]

    def test_format_tool_result_execute_keeps_full_output(self):
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        body = ("sorted ok\n" * 80)  # well past the old 500-char clip
        name, result_str, extra = format_tool_result(
            ToolCallInfo(tool_name="execute", content=body, exit_code=1)
        )
        assert name == "execute"
        assert result_str == body
        assert extra == {"isError": False, "exitCode": 1}

    def test_format_tool_result_empty(self):
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        name, result_str, extra = format_tool_result(
            ToolCallInfo(tool_name="execute", content="")
        )
        assert result_str == "(no output)"
        assert extra == {"isError": False, "exitCode": None}

    def test_format_tool_result_error(self):
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        name, result_str, extra = format_tool_result(
            ToolCallInfo(tool_name="execute", content="permission denied", is_error=True)
        )
        assert result_str.startswith("Error: ")
        assert extra == {"isError": True, "exitCode": None}

    def test_format_tool_result_read_file_error_still_shown(self):
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        _, result_str, _ = format_tool_result(
            ToolCallInfo(tool_name="read_file", content="no such file", is_error=True)
        )
        assert "no such file" in result_str
        assert result_str.startswith("Error: ")

    def test_format_tool_result_task_keeps_detail(self):
        import json
        from agentica_gateway.services.response_formatter import format_tool_result
        from agentica.run.response import ToolCallInfo
        payload = {
            "success": True,
            "subagent_type": "explore",
            "subagent_name": "explore-1",
            "result": "Found foo in bar.py",
            "tool_calls_summary": [
                {"name": "read_file", "info": "bar.py"},
                {"name": "grep", "info": "foo"},
            ],
            "execution_time": 1.5,
            "tool_count": 2,
        }
        name, result_str, extra = format_tool_result(
            ToolCallInfo(tool_name="task", content=json.dumps(payload))
        )
        assert name == "task"
        # The raw payload rides along for the Web's task card.
        assert extra == {"task": payload}
        assert "Found foo in bar.py" in result_str
        assert "read_file bar.py" in result_str
        assert "grep foo" in result_str
        assert "explore-1" in result_str

    def test_extract_metrics_none(self):
        from agentica_gateway.services.response_formatter import extract_metrics
        assert extract_metrics(None) is None

    def test_extract_metrics_with_data(self):
        from agentica_gateway.services.response_formatter import extract_metrics
        agent = MagicMock()
        agent.run_response.metrics = {"input_tokens": [100], "output_tokens": [50]}
        result = extract_metrics(agent)
        assert result["input_tokens"] == [100]

    def test_apply_patch_keeps_full_patch(self):
        from agentica_gateway.services.response_formatter import format_tool_call_args
        patch = """*** Begin Patch
*** Update File: app.py
@@
-OLD = 1
+NEW = 1
*** End Patch"""
        result = format_tool_call_args("apply_patch", {"patch": patch})
        assert result["patch"] == patch


# ============== TestModelFactory ==============

class TestModelFactory:
    """Test model factory provider dispatch."""

    def test_unknown_provider_raises(self):
        from agentica_gateway.services.model_factory import create_model
        with pytest.raises(ValueError, match="Unknown model_provider"):
            create_model("nonexistent_provider", "some-model")

    def test_openai_provider(self):
        from agentica_gateway.services.model_factory import create_model
        model = create_model("openai", "gpt-4o-mini")
        assert model.__class__.__name__ == "OpenAIChat"

    def test_openai_responses_wire_api(self):
        from agentica_gateway.services.model_factory import create_model
        model = create_model(
            "openai",
            "gpt-5.6-sol",
            wire_api="responses",
            reasoning="high",
        )
        assert model.__class__.__name__ == "OpenAIResponses"
        assert model.reasoning == "high"

    def test_reasoning_does_not_implicitly_select_responses(self):
        from agentica_gateway.services.model_factory import create_model
        with pytest.raises(ValueError, match="requires wire_api='responses'"):
            create_model("openai", "gpt-5.6-sol", reasoning="high")

    def test_kimi_provider(self):
        from agentica_gateway.services.model_factory import create_model
        model = create_model("kimi", "moonshot-v1")
        assert model.__class__.__name__ == "KimiChat"

    def test_claude_with_effort_gets_adaptive_thinking_not_a_fixed_budget(self):
        """The gateway always passes thinking="enabled". For a Claude profile
        with reasoning_effort that used to send {"type": "enabled",
        "budget_tokens": 8000}, which claude-opus-5-5 rejects with a 400 and
        which overrode the effort. It must be adaptive thinking, with the
        summarized display so thinking actually streams."""
        from agentica_gateway.services.model_factory import create_model
        model = create_model("anthropic", "claude-opus-5-5", api_key="k", reasoning_effort="medium", thinking="enabled")
        kwargs = model.request_kwargs
        assert kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert kwargs["extra_body"]["output_config"] == {"effort": "medium"}

    def test_claude_without_effort_leaves_thinking_to_the_model(self):
        from agentica_gateway.services.model_factory import create_model
        model = create_model("anthropic", "claude-sonnet-5-5", api_key="k", thinking="enabled")
        assert "thinking" not in model.request_kwargs

    def test_claude_disabled_thinking_carries_no_budget(self):
        from agentica_gateway.services.model_factory import create_model
        model = create_model("anthropic", "claude-opus-4-8", api_key="k", thinking="disabled")
        assert model.request_kwargs["thinking"] == {"type": "disabled"}

    def test_zero_sampling_values_reach_the_request_and_unset_ones_do_not(self):
        from agentica_gateway.services.agent_service.types import _profile_model_config
        from agentica_gateway.services.model_factory import create_model
        base = {"model_provider": "openai", "model_name": "gpt-4o"}
        for wire_api in ("chat_completions", "responses"):
            cfg = _profile_model_config("p", {**base, "temperature": 0, "top_p": 0})
            kwargs = create_model("openai", "gpt-4o", api_key="k", wire_api=wire_api,
                                  temperature=cfg["temperature"], top_p=cfg["top_p"]).request_kwargs
            assert (kwargs["temperature"], kwargs["top_p"]) == (0, 0)
            cfg = _profile_model_config("p", base)
            kwargs = create_model("openai", "gpt-4o", api_key="k", wire_api=wire_api,
                                  temperature=cfg["temperature"], top_p=cfg["top_p"]).request_kwargs
            assert "temperature" not in kwargs and "top_p" not in kwargs

    def test_openai_request_kwargs_fit_the_installed_sdk_signatures(self):
        import inspect
        from openai.resources.chat.completions import AsyncCompletions
        from openai.resources.responses import AsyncResponses
        from agentica_gateway.services.model_factory import create_model
        tuning = dict(api_key="k", max_tokens=100, temperature=0.2, top_p=0.9)
        chat = create_model("openai", "gpt-4o", reasoning_effort="low", **tuning).request_kwargs
        assert set(chat) <= set(inspect.signature(AsyncCompletions.create).parameters)
        assert chat["max_tokens"] == 100 and chat["reasoning_effort"] == "low"
        resp = create_model("openai", "gpt-4o", wire_api="responses", reasoning="low", **tuning).request_kwargs
        assert set(resp) <= set(inspect.signature(AsyncResponses.create).parameters)
        assert resp["max_output_tokens"] == 100 and "max_tokens" not in resp
        assert resp["reasoning"]["effort"] == "low"

    def test_openai_compat_provider(self):
        """OpenAI-compatible providers (e.g. deepseek) should be created via the factory dispatch."""
        from agentica_gateway.services.model_factory import create_model
        from agentica.llm.factory import _OPENAI_COMPAT_PRESETS
        provider_name = next(iter(_OPENAI_COMPAT_PRESETS))
        model = create_model(provider_name, "test-model")
        assert model is not None

    def test_deepseek_provider_uses_v4_flash_thinking_defaults(self):
        """No thinking/reasoning args -> plain model with no reasoning_effort / extra_body.

        Thinking is opt-in only via the ``thinking`` / ``reasoning_effort`` args.
        Empty args -> plain model so user-side ``extra_body`` won't conflict.
        """
        from agentica_gateway.services.model_factory import create_model

        model = create_model("deepseek", "deepseek-v4-flash")

        assert model.id == "deepseek-v4-flash"
        assert model.base_url == "https://api.deepseek.com"
        assert model.context_window == 1_000_000
        assert model.reasoning_effort is None
        assert model.extra_body is None

    def test_deepseek_provider_respects_gateway_reasoning_effort(self):
        """reasoning_effort arg should override DeepSeek provider defaults."""
        from agentica_gateway.services.model_factory import create_model

        model = create_model("deepseek", "deepseek-v4-flash", reasoning_effort="max")

        assert model.reasoning_effort == "max"

    def test_gateway_reasoning_effort_is_not_an_enum(self):
        from agentica_gateway.services.model_factory import create_model

        model = create_model(
            "openai", "openai/Kimi-k3", api_key="sk-x", reasoning_effort="max",
        )
        assert model.reasoning_effort == "max"

        model = create_model(
            "openai", "openai/Kimi-k3", api_key="sk-x", reasoning_effort="extra-high",
        )
        assert model.reasoning_effort == "extra-high"

    def test_custom_registered_provider_override_takes_precedence_over_llm_preset(self):
        from agentica.model import providers as pr
        from agentica_gateway.services.model_factory import create_model

        sentinel = object()
        captured: dict = {}

        def custom_factory(**kwargs):
            captured.update(kwargs)
            return sentinel

        prev_factory = pr.get_provider_factory("zhipuai")
        was_explicit = "zhipuai" in pr._EXPLICIT_PROVIDERS
        try:
            pr.register_provider("zhipuai", custom_factory, overwrite=True)
            result = create_model("zhipuai", "glm-proxy-model", api_key="sk-proxy")
            assert result is sentinel
            assert captured["id"] == "glm-proxy-model"
            assert captured["api_key"] == "sk-proxy"
        finally:
            if prev_factory is not None:
                pr._REGISTRY["zhipuai"] = prev_factory
            else:
                pr._REGISTRY.pop("zhipuai", None)
            if was_explicit:
                pr._EXPLICIT_PROVIDERS.add("zhipuai")
            else:
                pr._EXPLICIT_PROVIDERS.discard("zhipuai")


# ============== TestChannelBase ==============

class TestChannelBase:
    """Test Channel base class shared utilities."""

    def test_split_text_normal(self):
        from agentica_gateway.channels.base import Channel
        chunks = Channel.split_text("abcdefgh", 3)
        assert chunks == ["abc", "def", "gh"]

    def test_split_text_empty(self):
        from agentica_gateway.channels.base import Channel
        assert Channel.split_text("", 100) == [""]

    def test_split_text_short(self):
        from agentica_gateway.channels.base import Channel
        assert Channel.split_text("hi", 100) == ["hi"]

    def test_check_allowlist_empty_allows_all(self):
        from agentica_gateway.channels.base import Channel
        # Create a concrete subclass for testing
        class _TestChannel(Channel):
            @property
            def channel_type(self):
                from agentica_gateway.channels.base import ChannelType
                return ChannelType.WEB
            async def connect(self): return True
            async def disconnect(self): pass
            async def send(self, channel_id, content, **kw): return True

        ch = _TestChannel(allowed_users=[])
        assert ch.check_allowlist("anyone") is True

    def test_check_allowlist_filters(self):
        from agentica_gateway.channels.base import Channel, ChannelType
        class _TestChannel(Channel):
            @property
            def channel_type(self):
                return ChannelType.WEB
            async def connect(self): return True
            async def disconnect(self): pass
            async def send(self, channel_id, content, **kw): return True

        ch = _TestChannel(allowed_users=["user1", "user2"])
        assert ch.check_allowlist("user1") is True
        assert ch.check_allowlist("user3") is False


class TestGatewayStartupLogPath:
    def test_home_path_uses_tilde(self, tmp_path):
        from agentica_gateway.main import _display_home_path

        home = Path.home()
        assert _display_home_path(str(home / ".agentica/logs/20260814-65634.log")) == (
            "~/.agentica/logs/20260814-65634.log"
        )
        assert _display_home_path(str(tmp_path / "x.log")) == str(tmp_path / "x.log")


class TestCompactSession:
    def _svc(self, tmp_path, agent):
        from agentica_gateway.services.agent_service import AgentService
        svc = AgentService(workspace_path=str(tmp_path))
        svc._ensure_initialized = AsyncMock()
        svc._workspace = None
        svc._get_agent = AsyncMock(return_value=agent)
        return svc

    def test_empty_history_is_not_an_error_payload_ok_false(self, tmp_path):
        agent = MagicMock()
        agent.working_memory.messages = []
        svc = self._svc(tmp_path, agent)
        result = asyncio.run(svc.compact_session("s1"))
        assert result["ok"] is False
        assert "No messages" in result["error"]

    def test_local_compact_collapses_runs(self, tmp_path):
        messages = [MagicMock(), MagicMock(), MagicMock()]
        agent = MagicMock()
        agent.working_memory.messages = messages
        agent.model.supports_native_compaction = False
        agent.model.id = "gpt-4o-mini"
        # Idle session: the per-run slot is empty, the agent's own hooks
        # (memory extraction, experience capture) are its defaults.
        agent._run_hooks = None
        agent._default_run_hooks.on_pre_compact = AsyncMock()
        agent._default_run_hooks.on_post_compact = AsyncMock()
        agent._session_log = None
        agent.tool_config.compression_manager.auto_compact = AsyncMock(return_value=True)
        agent.get_messages_for_notes = AsyncMock(return_value=messages)
        agent.run_response = None
        agent.model.usage = None
        # usage_payload walks working_memory + measure_context; stub the live
        # agent enough that compact's return path can call it.
        svc = self._svc(tmp_path, agent)
        with patch(
            "agentica_gateway.services.agent_service.usage_payload",
            AsyncMock(return_value={"context_tokens": 12}),
        ):
            result = asyncio.run(svc.compact_session("s1"))
        assert result["ok"] is True
        assert result["native"] is False
        assert result["messages_before"] == 3
        agent.working_memory.collapse_runs.assert_called_once()
        agent.tool_config.compression_manager.auto_compact.assert_awaited_once()
        agent._default_run_hooks.on_pre_compact.assert_awaited_once()
        agent._default_run_hooks.on_post_compact.assert_awaited_once()
        # No session log → no notes file; the fields are still there.
        assert result["notes"] == "" and result["notes_path"] == ""

    def test_compact_notes_read_with_home_shortened(self, tmp_path, monkeypatch):
        from agentica_gateway.services.agent_service import _read_compact_notes

        monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
        log = MagicMock()
        log.path = tmp_path / "proj" / "s1.jsonl"
        log.path.parent.mkdir()
        agent = MagicMock()
        agent._session_log = log
        assert _read_compact_notes(agent) == ("", "~/proj/s1.notes.md")
        (tmp_path / "proj" / "s1.notes.md").write_text("## Goal\n- ship", encoding="utf-8")
        assert _read_compact_notes(agent) == ("## Goal\n- ship", "~/proj/s1.notes.md")

    def test_compact_refused_when_session_locked(self, tmp_path):
        agent = MagicMock()
        svc = self._svc(tmp_path, agent)
        busy_lock = MagicMock()
        busy_lock.locked.return_value = True
        svc._get_session_lock = MagicMock(return_value=busy_lock)
        with pytest.raises(RuntimeError, match="already has an active run"):
            asyncio.run(svc.compact_session("s1"))


class TestGoalEventPayload:
    def test_formats_token_progress(self):
        from agentica_gateway.services.agent_service import goal_event_payload
        d = goal_event_payload({
            "status": "active",
            "objective": "ship it",
            "tokens_used": 1234,
            "token_budget": 80_000,
            "turns_used": 2,
            "turn_budget": 15,
        })
        assert d["progress"] == "tokens 1,234/80,000"
        assert d["objective"] == "ship it"
        assert d["status"] == "active"
        assert "turns" not in d["progress"]
        assert "wall" not in d["progress"]

    def test_unlimited_budget_is_bare_count(self):
        from agentica_gateway.services.agent_service import goal_event_payload
        d = goal_event_payload({"tokens_used": 10, "turns_used": 1})
        assert d["progress"] == "tokens 10"


class TestWebRunGoalBudgets:
    def _svc(self, tmp_path, agent):
        from agentica_gateway.services.agent_service import AgentService
        svc = AgentService(workspace_path=str(tmp_path))
        svc._ensure_initialized = AsyncMock()
        svc._workspace = None
        svc._get_agent = AsyncMock(return_value=agent)
        return svc

    def _agent(self):
        agent = MagicMock()
        agent.working_memory.get_messages.return_value = []
        result = MagicMock()
        result.status = "complete"
        result.reason = "done"
        result.response_content = "ok"
        result.turns_used = 1
        agent.run_goal = AsyncMock(return_value=result)
        return agent

    def test_default_is_unlimited_tokens_only(self, tmp_path):
        agent = self._agent()
        svc = self._svc(tmp_path, agent)
        asyncio.run(svc.run_goal("hi", "s1"))
        kwargs = agent.run_goal.call_args.kwargs
        assert kwargs["token_budget"] == -1
        assert "turn_budget" not in kwargs
        assert "wall_clock_budget_sec" not in kwargs

    def test_positive_token_budget_is_forwarded(self, tmp_path):
        agent = self._agent()
        svc = self._svc(tmp_path, agent)
        asyncio.run(svc.run_goal("hi", "s1", token_budget=500_000))
        assert agent.run_goal.call_args.kwargs["token_budget"] == 500_000

    def test_run_goal_always_passes_stream_chunks(self, tmp_path):
        agent = self._agent()
        svc = self._svc(tmp_path, agent)
        asyncio.run(svc.run_goal("hi", "s1"))
        kwargs = agent.run_goal.call_args.kwargs
        assert callable(kwargs["stream_chunks"])
        assert kwargs["isolate"] is False
        assert "seed_messages" not in kwargs



class TestAgentServiceMemoryIndex:
    """Settings page: ``GET /api/memory_index`` returns the parsed entries."""

    @pytest.mark.asyncio
    async def test_read_memory_index_returns_entries_not_a_coroutine(self, tmp_path):
        from agentica_gateway.services.agent_service import AgentService

        svc = AgentService(workspace_path=str(tmp_path))
        await svc._ensure_initialized()
        index = svc._switch_workspace_user("default").memory_index_path()
        index.write_text(
            "- [user_city](memory/user_city.md) — 用户住在北京\n", encoding="utf-8",
        )

        result = await svc.read_memory_index("default")

        assert result["entries"] == [
            {"title": "user_city", "filename": "user_city.md", "hook": "用户住在北京"},
        ]


class TestGatewayUpdateRoutes:
    """Web/Desktop sidebar version check and one-click auto-upgrade routes."""

    def test_check_update_reports_upgrade_availability_and_caches(self, monkeypatch):
        from fastapi.testclient import TestClient
        from agentica.cli import self_manage
        from agentica_gateway.main import app
        from agentica_gateway.routes import settings as settings_routes

        calls: list[int] = []
        monkeypatch.setattr(self_manage, "get_current_version", lambda: "1.5.0")

        def fake_latest():
            calls.append(1)
            return "1.5.2"

        monkeypatch.setattr(self_manage, "get_latest_version", fake_latest)
        settings_routes._update_cache["checked_at"] = 0.0
        settings_routes._update_cache["latest"] = None

        with TestClient(app) as client:
            r1 = client.get("/api/update/check")
            assert r1.status_code == 200
            assert r1.json() == {
                "current_version": "1.5.0",
                "latest_version": "1.5.2",
                "update_available": True,
            }
            assert len(calls) == 1

            # Cached lookup does not hit PyPI again unless force=true.
            r2 = client.get("/api/update/check")
            assert r2.status_code == 200
            assert len(calls) == 1

            r3 = client.get("/api/update/check?force=true")
            assert r3.status_code == 200
            assert len(calls) == 2

    def test_apply_update_upgrades_both_packages_and_schedules_restart(self, monkeypatch):
        from fastapi.testclient import TestClient
        from agentica.cli import self_manage
        from agentica_gateway import main as gw_main
        from agentica_gateway.main import app

        calls: list[tuple[tuple, str | None]] = []
        monkeypatch.setattr(self_manage, "get_current_version", lambda: "1.5.0")
        monkeypatch.setattr(self_manage, "get_latest_version", lambda: "1.5.2")

        def fake_pip(target="agentica", pre=False, index_url=None):
            calls.append((tuple(target) if not isinstance(target, str) else (target,), index_url))
            return 0, "Successfully installed agentica-1.5.2 agentica-gateway-1.5.2"

        monkeypatch.setattr(self_manage, "run_pip_upgrade", fake_pip)
        monkeypatch.setattr(
            self_manage,
            "get_installed_versions",
            lambda packages=("agentica", "agentica-gateway"): {"agentica": "1.5.2", "agentica-gateway": "1.5.2"},
        )
        fake_server = MagicMock()
        fake_server.should_exit = False
        monkeypatch.setattr(gw_main, "_server", fake_server)
        monkeypatch.setattr(gw_main, "_restart_requested", False)

        with TestClient(app) as client:
            resp = client.post("/api/update/apply")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert body["previous_version"] == "1.5.0"
            assert body["version"] == "1.5.2"
            assert body["restarting"] is True
            assert calls == [(("agentica", "agentica-gateway"), None)]

        assert gw_main.request_restart() is True
        assert gw_main._restart_requested is True
        assert fake_server.should_exit is True

    def test_apply_update_falls_back_to_official_pypi_when_mirror_lags(self, monkeypatch):
        from fastapi.testclient import TestClient
        from agentica.cli import self_manage
        from agentica_gateway import main as gw_main
        from agentica_gateway.main import app

        calls: list[str | None] = []
        monkeypatch.setattr(self_manage, "get_current_version", lambda: "1.6.3")
        monkeypatch.setattr(self_manage, "get_latest_version", lambda: "1.6.4")

        def fake_pip(target="agentica", pre=False, index_url=None):
            calls.append(index_url)
            return 0, "ok"

        monkeypatch.setattr(self_manage, "run_pip_upgrade", fake_pip)
        monkeypatch.setattr(
            self_manage,
            "get_installed_versions",
            lambda packages=("agentica", "agentica-gateway"): (
                {"agentica": "1.6.3", "agentica-gateway": "1.6.3"}
                if len(calls) == 1
                else {"agentica": "1.6.4", "agentica-gateway": "1.6.4"}
            ),
        )
        fake_server = MagicMock()
        fake_server.should_exit = False
        monkeypatch.setattr(gw_main, "_server", fake_server)
        monkeypatch.setattr(gw_main, "_restart_requested", False)

        with TestClient(app) as client:
            resp = client.post("/api/update/apply")
            assert resp.status_code == 200
            assert resp.json()["version"] == "1.6.4"
            assert calls == [None, "https://pypi.org/simple"]

    def test_apply_update_refuses_fake_success_when_disk_stays_old(self, monkeypatch):
        from fastapi.testclient import TestClient
        from agentica.cli import self_manage
        from agentica_gateway import main as gw_main
        from agentica_gateway.main import app

        monkeypatch.setattr(self_manage, "get_current_version", lambda: "1.6.3")
        monkeypatch.setattr(self_manage, "get_latest_version", lambda: "1.6.4")
        monkeypatch.setattr(self_manage, "run_pip_upgrade", lambda target="agentica", pre=False, index_url=None: (0, "Requirement already satisfied"))
        monkeypatch.setattr(
            self_manage,
            "get_installed_versions",
            lambda packages=("agentica", "agentica-gateway"): {"agentica": "1.6.3", "agentica-gateway": "1.6.3"},
        )
        fake_server = MagicMock()
        fake_server.should_exit = False
        monkeypatch.setattr(gw_main, "_server", fake_server)
        monkeypatch.setattr(gw_main, "_restart_requested", False)

        with TestClient(app) as client:
            resp = client.post("/api/update/apply")
            assert resp.status_code == 502
            assert "1.6.3" in resp.json()["detail"]
            assert "1.6.4" in resp.json()["detail"]

        assert gw_main._restart_requested is False
        assert fake_server.should_exit is False

    def test_apply_update_surfaces_pip_failure(self, monkeypatch):
        from fastapi.testclient import TestClient
        from agentica.cli import self_manage
        from agentica_gateway.main import app

        monkeypatch.setattr(
            self_manage, "run_pip_upgrade", lambda target="agentica", pre=False, index_url=None: (1, "ERROR: network unreachable")
        )
        with TestClient(app) as client:
            resp = client.post("/api/update/apply")
            assert resp.status_code == 500
            assert "network unreachable" in resp.json()["detail"]


def test_an_evicted_idle_session_drops_its_report_thread_and_keeps_its_bindings(tmp_path):
    """Leaving the LRU cache used to release only the browser daemon: the
    session lock and the background registry (one daemon thread each) stayed
    for the life of the process. The work dir and tier stay on purpose: a
    session with no transcript yet has its binding nowhere else."""
    import json
    import time
    from agentica.tools.background_processes import BackgroundProcessRegistry
    from agentica_gateway.services.agent_service import AgentService

    svc = AgentService(workspace_path=str(tmp_path))
    owed = tmp_path / "owed"
    owed.mkdir()
    (owed / "term_1.json").write_text(json.dumps({
        "id": "term_1", "session_id": "owed", "status": "exited", "returncode": 0,
        "finished_at": time.time(), "delivered_at": None, "command": "true",
    }), encoding="utf-8")
    for key in ("idle", "busy", "job", "owed"):
        svc._session_work_dirs[key] = "/w"
        svc._session_approval_modes[key] = "read-only"
        svc._session_locks[key] = asyncio.Lock()
        svc._session_background[key] = BackgroundProcessRegistry(
            session_id=key, records_dir=owed if key == "owed" else tmp_path / key,
        )
    svc._session_background["job"].running_count = lambda **_: 1

    async def scenario():
        await svc._session_locks["busy"].acquire()
        svc._released_agent_keys.extend(["idle", "busy", "job", "owed"])
        await svc._drain_released_agents()

    asyncio.run(scenario())
    assert "idle" not in svc._session_locks and "idle" not in svc._session_background
    assert svc._background_registry_is_current("idle", None, BackgroundProcessRegistry()) is False
    assert (svc._session_work_dirs["idle"], svc._session_approval_modes["idle"]) == ("/w", "read-only")
    for kept in ("busy", "job", "owed"):
        assert kept in svc._session_background, kept


def test_switching_tier_mid_turn_ends_the_desktop_grant(tmp_path):
    from agentica_gateway.services import live_turn
    from agentica_gateway.services.agent_service import AgentService

    svc = AgentService(workspace_path=str(tmp_path))
    svc.set_session_approval_mode("s-tier", "auto")
    turn = live_turn.start("s-tier", svc._owner(None))
    try:
        turn.approvals.desktop_grants.add("desktop")
        svc.set_session_approval_mode("s-tier", "auto")  # every send repeats the tier
        assert turn.approvals.desktop_grants
        svc.set_session_approval_mode("s-tier", "read-only")
        svc.set_session_approval_mode("s-tier", "auto")
        assert not turn.approvals.desktop_grants
    finally:
        live_turn.drop("s-tier", svc._owner(None))


class TestGatewayEmptyResponseSurfacing:
    """Break reasons with empty reply must surface to ChatResult, SSE, and IM."""

    def test_chat_and_chat_stream_surface_break_error_when_content_empty(self, tmp_path):
        from agentica import RunBreakReason, RunResult
        from agentica.run.response import RunEvent
        from agentica_gateway.services.agent_service import AgentService

        svc = AgentService(workspace_path=str(tmp_path))
        break_msg = "No reply 4 times. Type continue or 继续."

        fake_agent = MagicMock()
        fake_agent.run_response = RunResult(
            content=None,
            break_reason=RunBreakReason.EMPTY_RESPONSE.value,
            break_message=break_msg,
        )

        async def _fake_run(*_args, **_kwargs):
            return fake_agent.run_response

        async def _fake_run_stream(*_args, **_kwargs):
            yield RunResult(
                event=RunEvent.run_completed.value,
                content=None,
                break_reason=RunBreakReason.EMPTY_RESPONSE.value,
                break_message=break_msg,
            )

        fake_agent.run = _fake_run
        fake_agent.run_stream = _fake_run_stream

        async def _scenario():
            with (
                patch.object(svc, "_get_agent", AsyncMock(return_value=fake_agent)),
                patch("agentica_gateway.services.agent_service.usage_payload", AsyncMock(return_value=None)),
                patch("agentica_gateway.services.agent_service.turn_usage_payload", return_value=None),
                patch("agentica_gateway.services.agent_service.extract_metrics", return_value={}),
            ):
                r_nonstream = await svc.chat("hi", session_id="s-break")
                r_stream = await svc.chat_stream("hi", session_id="s-break")
            return r_nonstream, r_stream

        r_nonstream, r_stream = asyncio.run(_scenario())
        for res in (r_nonstream, r_stream):
            assert res.content == ""
            assert res.break_reason == RunBreakReason.EMPTY_RESPONSE.value
            assert res.break_message == break_msg
            assert res.error == break_msg

    def test_sse_run_chat_turn_publishes_error_before_done_on_empty_break(self, tmp_path):
        from agentica_gateway.routes.chat import _chat_turn
        from agentica_gateway.services import live_turn
        from agentica_gateway.services.agent_service.types import ChatResult

        break_msg = "No reply 4 times. Type continue or 继续."
        fake_svc = MagicMock()
        fake_svc.chat_stream = AsyncMock(
            return_value=ChatResult(
                content="",
                session_id="s-sse",
                user_id="default",
                error=break_msg,
                break_reason="empty_response",
                break_message=break_msg,
            )
        )
        fake_svc.get_context_window.return_value = 128000
        fake_svc.session_log_for.return_value.path.exists.return_value = False

        published = []
        turn = live_turn.start("s-sse", "default", user_message="hi")
        orig_publish = turn.publish

        def capture(evt):
            published.append(evt)
            orig_publish(evt)

        turn.publish = capture
        try:
            with patch("agentica_gateway.routes.chat.deps.agent_service", fake_svc):
                runner = _chat_turn(
                    fake_svc,
                    session_id="s-sse",
                    account="default",
                    message="hi",
                    media=None,
                )
                asyncio.run(runner(turn))
        finally:
            live_turn.drop("s-sse", "default")

        events = [(e["event"], e["data"]) for e in published]
        assert ("error", break_msg) in events
        done_events = [d for ev, d in events if ev == "done"]
        assert len(done_events) == 1
        assert done_events[0]["error"] == break_msg
        assert done_events[0]["break_reason"] == "empty_response"
        assert done_events[0]["break_message"] == break_msg
        assert [ev for ev, _ in events].index("error") < [ev for ev, _ in events].index("done")

    def test_im_bot_sends_warning_instead_of_silence_on_empty_break(self, tmp_path):
        from agentica_gateway.services.agent_service.types import ChatResult
        from agentica_gateway.services.im_bot.controller import ImBotController
        from tests.gateway.test_gateway_im_bot import FakeChannel, FakeChannelManager, _msg

        break_msg = "No reply 4 times. Type continue or 继续."
        ch = FakeChannel()
        fake_svc = MagicMock()
        fake_svc.set_session_work_dir = MagicMock()
        fake_svc.seed_session_approval_mode = MagicMock()
        fake_svc.session_log_for.return_value = MagicMock()
        fake_svc.chat_stream = AsyncMock(
            return_value=ChatResult(
                content="",
                session_id="s-im",
                user_id="default",
                error=break_msg,
                break_reason="empty_response",
                break_message=break_msg,
            )
        )
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch),
            agent_service=fake_svc,
            state_file=tmp_path / "im_state.json",
        )
        state = bot.state_for(_msg("hello"))
        asyncio.run(bot._run_gateway_turn(state, str(tmp_path), "s-im", "hello", []))
        assert any(break_msg in text for _, text in ch.sent)

    def test_read_memory_index_reflects_builtin_memory_disabled(self, tmp_path, monkeypatch):
        from agentica_gateway.services.agent_service import AgentService

        home = tmp_path / "home"
        home.mkdir()
        (home / "config.yaml").write_text("settings:\n  builtin_memory: 'false'\n", encoding="utf-8")
        monkeypatch.setenv("AGENTICA_HOME", str(home))

        svc = AgentService(workspace_path=str(tmp_path / "ws"))
        doc = asyncio.run(svc.read_memory_index("default"))
        assert doc["builtin_memory"] is False
        assert doc["auto_extract"] is False


class TestGatewaySdkV2Integration:
    """Gateway chat_stream, IM turns, /api/tools, and /api/providers on SDK v2 primitives."""

    def test_chat_stream_consumes_typed_v2_events_and_maps_to_sse_wire(self, tmp_path, monkeypatch):
        from agentica import RunBreakReason, RunResult
        from agentica.run.events import (
            ReasoningDeltaEvent,
            RunFinishedEvent,
            TextDeltaEvent,
            ToolCallEndEvent,
            ToolCallStartEvent,
        )
        from agentica_gateway.routes.chat import _sse_stream_hooks
        from agentica_gateway.services.agent_service import AgentService
        from agentica_gateway.services.agent_service import execution as exec_mod

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))

        unsubscribed = []

        class _FakeAgent:
            def __init__(self):
                self.run_response = None  # Must NOT be read when RunFinishedEvent supplies result.

            def subscribe(self, cb, channel="main"):
                def _unsub():
                    unsubscribed.append(channel)
                return _unsub

        final_res = RunResult(
            content="All good.",
            break_reason=RunBreakReason.MAX_TURNS.value,
            break_message="Stopped at max turns.",
        )

        async def _fake_stream(agent, message, *, options=None, images=None, audio=None, **kw):
            assert options is not None
            yield ReasoningDeltaEvent(delta="checking files")
            yield ToolCallStartEvent(call_id="tc-1", name="read_file", args={"file_path": "README.md"})
            yield ToolCallEndEvent(
                call_id="tc-1",
                name="read_file",
                args={"file_path": "README.md"},
                result="1\thello",
                is_error=False,
                elapsed_s=0.05,
            )
            yield TextDeltaEvent(delta="All ")
            yield TextDeltaEvent(delta="good.")
            yield RunFinishedEvent(result=final_res, break_reason=RunBreakReason.MAX_TURNS.value)

        monkeypatch.setattr(exec_mod, "stream", _fake_stream)

        svc = AgentService(workspace_path=str(tmp_path / "ws"))
        svc._ensure_initialized = AsyncMock()
        svc._workspace = None
        svc._get_agent = AsyncMock(return_value=_FakeAgent())

        sse_events = []
        on_content, on_tool_call, on_tool_result, on_thinking = _sse_stream_hooks(sse_events.append)

        with (
            patch("agentica_gateway.services.agent_service.usage_payload", AsyncMock(return_value=None)),
            patch("agentica_gateway.services.agent_service.turn_usage_payload", return_value=None),
            patch("agentica_gateway.services.agent_service.extract_metrics", return_value={}),
        ):
            res = asyncio.run(svc.chat_stream(
                "check readme",
                session_id="s-v2",
                user_id="default",
                on_content=on_content,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result,
                on_thinking=on_thinking,
            ))

        assert res.content == "All good."
        assert res.reasoning == "checking files"
        assert res.tool_calls == 1
        assert res.tools_used == ["read_file"]
        assert res.break_reason == RunBreakReason.MAX_TURNS.value
        assert res.break_message == "Stopped at max turns."
        assert unsubscribed == ["main"]
        assert [e["event"] for e in sse_events] == [
            "thinking",
            "tool_call",
            "tool_result",
            "content",
            "content",
        ]
        assert sse_events[0]["data"] == "checking files"
        assert sse_events[1]["data"]["name"] == "read_file"
        assert sse_events[1]["data"]["tool_call_id"] == "tc-1"
        assert sse_events[2]["data"]["result"] == "1\thello"
        assert sse_events[3]["data"] == "All "
        assert sse_events[4]["data"] == "good."

    def test_chat_stream_handles_run_failed_and_run_cancelled_events(self, tmp_path, monkeypatch):
        from agentica.run.events import RunCancelledEvent, RunFailedEvent
        from agentica.run.response import AgentCancelledError
        from agentica_gateway.services.agent_service import AgentService
        from agentica_gateway.services.agent_service import execution as exec_mod

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))

        class _FakeAgent:
            def subscribe(self, cb, channel="main"):
                return lambda: None

        svc = AgentService(workspace_path=str(tmp_path / "ws"))
        svc._ensure_initialized = AsyncMock()
        svc._workspace = None
        svc._get_agent = AsyncMock(return_value=_FakeAgent())

        async def _fail_stream(*_a, **_k):
            yield RunFailedEvent(error="upstream 503")

        monkeypatch.setattr(exec_mod, "stream", _fail_stream)
        failed = asyncio.run(svc.chat_stream("hi", session_id="s-fail"))
        assert failed.error == "upstream 503"
        assert failed.content == "Error: upstream 503"

        async def _cancel_stream(*_a, **_k):
            yield RunCancelledEvent()

        monkeypatch.setattr(exec_mod, "stream", _cancel_stream)
        with pytest.raises(AgentCancelledError):
            asyncio.run(svc.chat_stream("hi", session_id="s-cancel"))

    def test_im_bot_turn_runs_through_v2_agent_service_stream(self, tmp_path, monkeypatch):
        from agentica import RunResult
        from agentica.run.events import RunFinishedEvent, TextDeltaEvent, ToolCallEndEvent, ToolCallStartEvent
        from agentica_gateway.services.agent_service import AgentService
        from agentica_gateway.services.agent_service import execution as exec_mod
        from agentica_gateway.services.im_bot.controller import ImBotController
        from tests.gateway.test_gateway_im_bot import FakeChannel, FakeChannelManager, _msg

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))

        class _FakeAgent:
            run_response = None

            def subscribe(self, cb, channel="main"):
                return lambda: None

        async def _fake_stream(agent, message, *, options=None, **kw):
            assert options is not None
            assert options.metadata.channel == "wechat"
            yield ToolCallStartEvent(call_id="im-tc-1", name="grep", args={"pattern": "foo"})
            yield ToolCallEndEvent(call_id="im-tc-1", name="grep", args={"pattern": "foo"}, result="a.py:1:foo")
            yield TextDeltaEvent(delta="Found foo in a.py.")
            yield RunFinishedEvent(result=RunResult(content="Found foo in a.py."))

        monkeypatch.setattr(exec_mod, "stream", _fake_stream)

        svc = AgentService(workspace_path=str(tmp_path / "ws"))
        svc._ensure_initialized = AsyncMock()
        svc._workspace = None
        svc._get_agent = AsyncMock(return_value=_FakeAgent())

        ch = FakeChannel()
        bot = ImBotController(
            channel_manager=FakeChannelManager(ch),
            agent_service=svc,
            state_file=tmp_path / "im_state.json",
        )
        work = tmp_path / "proj"
        work.mkdir()
        state = bot.state_for(_msg("find foo"))
        with (
            patch("agentica_gateway.services.agent_service.usage_payload", AsyncMock(return_value=None)),
            patch("agentica_gateway.services.agent_service.turn_usage_payload", return_value=None),
            patch("agentica_gateway.services.agent_service.extract_metrics", return_value={}),
        ):
            res = asyncio.run(bot._run_gateway_turn(state, str(work), "s-im-v2", "find foo", []))

        assert res.content == "Found foo in a.py."
        assert res.tool_calls == 1
        assert any("Found foo in a.py." in text for _, text in ch.sent)

    def test_plugins_tools_and_settings_providers_use_v2_registries(self):
        from agentica_gateway.routes.plugins import list_builtin_tools
        from agentica_gateway.routes.settings import list_providers_api

        tools_payload = asyncio.run(list_builtin_tools())
        names = {t["name"] for t in tools_payload["tools"]}
        assert {"read_file", "write_file", "apply_patch", "glob", "grep", "execute", "web_search", "fetch_url", "task", "analyze_image"} <= names

        providers_payload = asyncio.run(list_providers_api())
        providers = set(providers_payload["providers"])
        assert {"openai", "anthropic", "deepseek", "ollama", "litellm"} <= providers
