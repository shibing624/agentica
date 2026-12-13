"""Gateway ownership, final-inference races, and wake policy for background child runs."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")

from agentica.agent.base import Agent
from agentica.config import profiles
from agentica.model.openai import OpenAIChat
from agentica.model.response import ModelResponse
from agentica_gateway import deps, main
from agentica_gateway.services import live_turn
from agentica_gateway.services.agent_service import AgentService


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    service = AgentService(workspace_path=str(tmp_path / "ws"))
    monkeypatch.setattr(service, "_build_agent", lambda sid, owner, locked: Agent(user_id=owner))
    service.background_report_handler = AsyncMock()
    yield service
    live_turn.reset()


@pytest.mark.asyncio
async def test_finished_report_steers_once_or_wakes_original_session_after_last_inference(svc):
    done = asyncio.Event()
    svc.background_report_handler.side_effect = lambda *args: done.set()
    agent = await svc._get_agent("original", "alice")
    other = await svc._get_agent("other", "alice")
    other._begin_steer_window()
    async with svc._session_lock_guard("original", "alice"):
        agent._begin_steer_window()
        await asyncio.to_thread(agent._subagent_report_callback, "first")
        [seen] = agent._drain_steer()
        assert (seen.text, seen.automated, seen.relayed, seen.source) == ("first", True, True, "subagent")
        await asyncio.to_thread(agent._subagent_report_callback, "/compact")
        assert agent.steer("human")
        agent._end_steer_window()
        svc.background_report_handler.assert_not_called()
    # No browser or IM consumer is required to recover the automated steer.
    await asyncio.wait_for(done.wait(), 2)
    svc.background_report_handler.assert_awaited_once()
    sid, owner, item = svc.background_report_handler.await_args.args
    assert (sid, owner, item.text) == ("original", "alice", "/compact")
    assert item.automated and item.relayed and item.source == "subagent" and item.message_id
    assert [i.text for i in svc.take_undelivered_steer("original", "alice")] == ["human"]
    assert not other._drain_steer()
    other._end_steer_window()


@pytest.mark.asyncio
async def test_late_report_opens_one_automated_web_turn_without_command_dispatch(svc, tmp_path, monkeypatch):
    seen = []

    class Model(OpenAIChat):
        async def response_stream(self, messages, **kwargs):
            seen.append(messages[-1].content)
            yield ModelResponse(content="noted")

    agent = Agent(user_id="alice", session_id="s", session_base_dir=str(tmp_path),
                  model=Model(id="gpt-4o-mini", api_key="sk-test"))
    monkeypatch.setattr(svc, "_build_agent", lambda *args: agent)
    monkeypatch.setattr(svc, "expand_skill_invocation", lambda text: pytest.fail("automated commands are inert"))
    monkeypatch.setattr(deps, "im_bot", None)
    route = main._background_report_handler(svc)
    delivered = asyncio.Event()

    async def deliver(*args):
        await route(*args)
        delivered.set()

    svc.background_report_handler = deliver
    async with svc._session_lock_guard("s", "alice"):
        await svc._get_agent("s", "alice", for_run=True)
        agent._begin_steer_window()
        await asyncio.to_thread(agent._subagent_report_callback, "/review")
        agent._end_steer_window()
    await asyncio.wait_for(delivered.wait(), 5)
    turn = live_turn.get("s", "alice")
    await asyncio.wait_for(turn.task, 5)
    assert turn.automated_message == "/review" and not turn.user_message
    assert seen == ["/review"]
    rows = [json.loads(line) for line in agent._session_log.path.read_text().splitlines()]
    [notice] = [r for r in rows if r["type"] == "user"]
    assert notice["source"] == "subagent" and notice["message_id"]
    assert notice["automated"] and notice["relayed"]
    assert not svc.take_undelivered_steer("s", "alice")


@pytest.mark.asyncio
async def test_subagent_feed_has_owner_and_outlives_the_live_turn(svc):
    agent = await svc._get_agent("s", "alice")
    turn = live_turn.start("s", "alice")
    event = dict(agent_id="sa_a", run_id="r_1", parent_run_id="p", background=True)

    async def emit(kind, **data):
        await asyncio.to_thread(agent._subagent_event_callback, dict(event, type="subagent." + kind, **data))

    await emit("queued")
    await asyncio.to_thread(agent._subagent_event_callback, dict(event, type="compact.auto"))
    await emit("start", agent_name="Explore", model_id="test")
    await emit("tool_started", tool_name="read_file", info="demo", args={"private": "hidden"})
    await emit("tool_completed", tool_name="read_file", info="demo")
    await emit("message", message="ranking")
    await emit("input", message_id="i", delivery="steered")
    assert all(e["event"] == "subagent" for e in turn.events)
    assert [e["data"]["status"] for e in turn.events[:2]] == ["queued", "running"]
    assert "hidden" not in json.dumps(turn.events)
    turn.finish("completed")
    before = live_turn.pulse("alice")
    await emit("end", status="completed", response="answered")
    assert live_turn.pulse("alice") > before
    assert len(turn.events) == 6
    assert svc.list_subagent_runs("s", "bob") == []
    [snapshot] = svc.list_subagent_runs("s", "alice")
    assert snapshot.items() >= dict(
        event, status="completed", tool_name="read_file", info="demo", tool_count=1,
        response="answered", message="ranking", delivery="steered",
    ).items()
    svc.delete_session("s", "alice")
    await emit("message", message="stale")
    await asyncio.to_thread(agent._subagent_report_callback, "stale")
    assert svc.list_subagent_runs("s", "alice") == []
    svc.background_report_handler.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["quiet", "wakeup"])
async def test_idle_subagent_honors_quiet_and_shared_wake_budget(svc, monkeypatch, mode):
    settings = {"background_report_mode": mode, "background_report_max_wakes": 1}
    original = profiles.get_setting
    monkeypatch.setattr(profiles, "get_setting", lambda key, default=None: (
        settings[key] if key in settings else original(key, default)
    ))
    bot = AsyncMock()
    bot.deliver_background_report.return_value = True
    monkeypatch.setattr(deps, "im_bot", bot)
    delivered = asyncio.Queue()
    route = main._background_report_handler(svc)

    async def deliver(*args):
        await route(*args)
        delivered.put_nowait(args)

    svc.background_report_handler = deliver
    agent = await svc._get_agent("s", "alice")
    for text in ("one", "two"):
        await asyncio.to_thread(agent._subagent_report_callback, text)
        sid, owner, notice = await asyncio.wait_for(delivered.get(), 2)
        assert (sid, owner, notice.text) == ("s", "alice", text)
    rows = [json.loads(line) for line in svc.session_log_for("s", "alice").path.read_text().splitlines()]
    assert [r["content"] for r in rows] == (["one", "two"] if mode == "quiet" else ["two"])
    assert all(r["automated"] and r["relayed"] and r["source"] == "subagent" and r["message_id"] for r in rows)
    if mode == "quiet":
        bot.deliver_background_report.assert_not_called()
    else:
        bot.deliver_background_report.assert_awaited_once()
        assert bot.deliver_background_report.await_args.args == ("alice", "s", "one")
        assert bot.deliver_background_report.await_args.kwargs["input_meta"]["source"] == "subagent"
        assert svc.report_wake_allowed("s", "bob")
