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
@pytest.mark.parametrize("phase", ["active", "ended", "replaced"])
async def test_worker_auto_review_is_bound_to_the_original_live_turn(svc, monkeypatch, phase):
    from pathlib import Path

    from agentica.agent.reviewer import ReviewOutcome
    from agentica.tools.base import Function, FunctionCall

    agent = await svc._get_agent("s", "alice")
    svc.set_session_approval_mode("s", "auto", owner="alice")
    approve = svc._make_session_approve("s", "alice")
    turn = live_turn.start("s", "alice")
    if phase == "ended":
        turn.finish("completed")

    async def review(fc):
        if phase == "replaced":
            turn.finish("completed")
            live_turn.start("s", "alice")
        return ReviewOutcome(decision="allow", risk="medium", reason="requested edit")

    reviewer = AsyncMock(side_effect=review)
    monkeypatch.setattr(agent, "review_tool_call", reviewer)
    fc = FunctionCall(function=Function(name="write_file"), call_id="r_1_edit",
                      arguments={"file_path": str(Path.home() / "outside-review.txt")},
                      subagent={"agent_id": "sa_a", "run_id": "r_1", "role": "worker"})
    assert await asyncio.wait_for(approve(fc), 2) == ("allow" if phase == "active" else "deny")
    assert reviewer.await_count == (0 if phase == "ended" else 1)
    assert not turn.approvals.list()
    assert not live_turn.get("s", "alice").approvals.list()


@pytest.mark.asyncio
async def test_worker_approval_origin_replay_and_cancel(svc):
    from agentica.tools.base import Function, FunctionCall

    svc.set_session_approval_mode("s", "read-only", owner="alice")
    turn = live_turn.start("s", "alice")
    subagent = {"agent_id": "sa_a", "run_id": "r_1", "role": "worker"}
    fc = FunctionCall(function=Function(name="write_file"), arguments={"file_path": "a"},
                      call_id="r_1_card", subagent=subagent)
    approve = svc._make_session_approve("s", "alice")
    pending = asyncio.create_task(approve(fc))
    try:
        await asyncio.sleep(0)
        turn.republish_pending_approvals()
        assert [e["data"]["subagent"] for e in turn.events if e["event"] == "approval_request"] == [subagent] * 2
    finally:
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert not turn.approvals.list()
    assert turn.events[-1]["event"] == "approval_resolved"
    assert turn.events[-1]["data"]["tool_call_id"] == "r_1_card"
    turn.finish("completed")
    assert await approve(fc) == "deny"


@pytest.mark.asyncio
async def test_only_consumed_child_steers_reach_the_live_reply_without_a_wake(svc):
    from agentica.model.message import Message
    from agentica.runner import Runner

    agent = await svc._get_agent("s", "alice")
    turn = live_turn.start("s", "alice")
    agent._event_callback = svc._compaction_publisher(agent, "s", "alice")
    agent._begin_steer_window()
    agent.steer("human")
    agent.steer("other", automated=True, source="terminal")
    agent.steer("finding", automated=True, source="subagent", message_id="r_1:1")
    assert not turn.events
    messages = [Message(role="user", content="inspect")]
    Runner._inject_steering(messages, agent)
    Runner._inject_steering(messages, agent)
    assert [(e["event"], e["data"]["text"]) for e in turn.events] == [("subagent_report", "finding")]
    assert turn.events[0]["data"]["timestamp"]
    svc.background_report_handler.assert_not_called()


@pytest.mark.asyncio
async def test_subagent_feed_has_owner_and_outlives_the_live_turn(svc):
    agent = await svc._get_agent("s", "alice")
    turn = live_turn.start("s", "alice")
    event = dict(agent_id="sa_a", run_id="r_1", parent_run_id="p", background=True)

    async def emit(kind, **data):
        await asyncio.to_thread(agent._subagent_event_callback, dict(event, type="subagent." + kind, **data))

    await emit("queued", model_tier="auxiliary", timeout=60, max_turns=10)
    await asyncio.to_thread(agent._subagent_event_callback, dict(event, type="compact.auto"))
    await emit("start", agent_name="Explore", model_id="test", subagent_type="explore")
    await emit("tool_started", tool_name="read_file", info="demo", args={"private": "hidden"})
    await emit("tool_completed", tool_name="read_file", info="demo")
    await emit("message", message="ranking")
    await emit("input", message_id="i", delivery="steered")
    assert all(e["event"] == "subagent" for e in turn.events)
    assert [e["data"]["status"] for e in turn.events[:2]] == ["queued", "running"]
    assert turn.events[0]["data"]["model_tier"] == "auxiliary"
    assert turn.events[1]["data"]["timeout"] == 60
    assert "hidden" not in json.dumps(turn.events)
    turn.finish("completed")
    before = live_turn.pulse("alice")
    await emit("end", status="completed", response="answered")
    assert live_turn.pulse("alice") > before
    assert len(turn.events) == 6
    assert svc.list_subagent_runs("s", "bob") == []
    [snapshot] = svc.list_subagent_runs("s", "alice")
    assert snapshot["subagent_type"] == "explore"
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


@pytest.mark.asyncio
async def test_cache_invalidation_and_eviction_do_not_kill_active_subagents(svc, tmp_path, monkeypatch):
    from agentica.run.response import RunResponse
    from agentica.subagents import SubagentRegistry

    started = asyncio.Event()
    release = asyncio.Event()

    async def stream(child, prompt, config=None):
        started.set()
        while not release.is_set():
            await asyncio.sleep(0.01)
        yield RunResponse(content="child survived eviction")

    monkeypatch.setattr(Agent, "run_stream", stream)
    real_agent = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="sk-test"),
        user_id="alice",
        session_id="s-active",
        session_base_dir=str(tmp_path / "sess"),
    )
    monkeypatch.setattr(svc, "_build_agent", lambda sid, owner, locked: (
        real_agent if sid == "s-active" else Agent(user_id=owner, session_id=sid)
    ))
    delivered = asyncio.Event()
    received = []

    async def handler(sid, owner, item):
        received.append((sid, owner, item.text))
        delivered.set()

    svc.background_report_handler = handler
    agent = await svc._get_agent("s-active", "alice")
    registry = SubagentRegistry()
    await registry.spawn(agent, "long task", background=True)
    await asyncio.wait_for(started.wait(), 5)

    key = svc._sk("s-active", "alice")
    assert svc._is_cache_key_pinned(key)

    # Real LRU eviction must skip the session with an active subagent.
    svc._cache.max_size = 1
    await svc._get_agent("s-other", "alice")
    assert svc._cache.contains(key)
    assert registry.list_active(agent)

    # Invalidating cache or session must mark stale, not drop feed or cancel child.
    await svc._invalidate_cache()
    svc.invalidate_session_agent("s-active", "alice")
    assert svc._cache.contains(key)
    assert key in svc._subagent_feeds
    assert registry.list_active(agent)

    # Even if a replacement agent is built and put into cache, the old agent is not closed mid-child.
    replacement = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key="sk-test"),
        user_id="alice",
        session_id="s-active",
        session_base_dir=str(tmp_path / "sess"),
    )
    replacement._session_model_selection = agent._session_model_selection
    svc._subagent_feeds[key].bind(replacement)
    svc._cache.put(key, replacement)
    await svc._drain_released_agents()
    assert registry.list_active(agent)

    release.set()
    await asyncio.wait_for(delivered.wait(), 5)
    assert received and "child survived eviction" in received[0][2]
    assert not registry.list_active(agent)
    await svc._drain_released_agents()
    await replacement.close()


@pytest.mark.asyncio
async def test_failed_report_delivery_falls_back_to_quiet_log(svc, tmp_path, monkeypatch):
    agent = Agent(user_id="alice", session_id="s-dur", session_base_dir=str(tmp_path))
    monkeypatch.setattr(svc, "_build_agent", lambda *args: agent)
    attempts = 0

    async def broken_handler(sid, owner, item):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("wake failed")

    svc.background_report_handler = broken_handler
    monkeypatch.setattr(
        "agentica_gateway.services.agent_service.subagents._REPORT_RETRY_DELAY_S",
        0.01,
        raising=False,
    )
    await svc._get_agent("s-dur", "alice")
    await asyncio.to_thread(agent._subagent_report_callback, "important finding")
    log_path = svc.session_log_for("s-dur", "alice").path
    for _ in range(100):
        if log_path.exists():
            break
        await asyncio.sleep(0.02)
    assert attempts >= 2
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert any(r.get("content") == "important finding" and r.get("source") == "subagent" for r in rows)


@pytest.mark.asyncio
async def test_feed_retains_a_full_batch_of_completions_plus_active_runs(svc):
    agent = await svc._get_agent("burst", "alice")
    feed = svc._subagent_feeds[svc._sk("burst", "alice")]
    try:
        feed._publish(dict(type="subagent.start", agent_id="live", run_id="live", parent_run_id="p", background=True))
        for i in range(17):
            feed._publish(dict(type="subagent.end", agent_id=f"sa_{i}", run_id=f"r_{i}", parent_run_id="p",
                               background=True, status="completed", response="ok"))
        assert set(feed.runs) == {"live"} | {f"r_{i}" for i in range(1, 17)}
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_subagent_feed_assigns_strictly_increasing_timestamps(svc):
    agent = await svc._get_agent("s-ts", "alice")
    feed = svc._subagent_feeds[svc._sk("s-ts", "alice")]
    # Force identical nanosecond timestamps to simulate same-microsecond batching.
    import agentica_gateway.services.agent_service.subagents as sub_mod
    orig_ns = sub_mod.time.time_ns
    sub_mod.time.time_ns = lambda: 1_000_000_000_000
    try:
        feed._publish({"type": "subagent.start", "agent_id": "sa_1", "run_id": "r_1", "parent_run_id": "p", "background": True})
        t1 = feed.runs["r_1"]["updated_us"]
        feed._publish({"type": "subagent.tool_started", "agent_id": "sa_1", "run_id": "r_1", "parent_run_id": "p", "background": True, "tool_name": "glob"})
        t2 = feed.runs["r_1"]["updated_us"]
        assert t2 > t1
    finally:
        sub_mod.time.time_ns = orig_ns
        await agent.close()


@pytest.mark.asyncio
async def test_subagent_history_only_returns_the_requested_parents_public_summary(svc, tmp_path, monkeypatch):
    from datetime import datetime

    from agentica.subagents.runtime import SubagentRegistry, SubagentRun
    from agentica.subagents.session import Owner, SubagentSession

    monkeypatch.setattr(svc, "_locate_session", lambda sid, owner: (str(tmp_path), str(tmp_path)))
    owner = Owner("alice", str(tmp_path), "chat", str(tmp_path))
    aid = "sa_" + "a" * 16
    child = SubagentRegistry._child_session_id("chat", aid)
    session = SubagentSession(aid, owner, "explore", "model", None, "auxiliary", 60, 10,
                              child, str(tmp_path / "subagents" / f"{child}.jsonl"))
    log = session.open_log()
    for n in (1, 2):
        run = SubagentRun(f"r_{n}", "explore", "parent", "audit", "input", datetime.now(), agent_id=aid)
        session.begin(log, run, [])
        run.unavailable_tools = [f"unavailable_{n}"]
        run.tool_calls_summary = [{"name": "glob", "info": "*.py", "output_path": "private"}]
        run.status, run.ended_at, run.result = "completed", datetime.now(), f"answer {n}"
        run.finish_log(log)

    read = svc.subagent_history
    assert read("chat", "bob", aid, "r_1") is None
    assert read("other", "alice", aid, "r_1") is None
    assert read("chat", "alice", aid, "r_3") is None
    snap = read("chat", "alice", aid, "r_1")
    assert snap["task"] == "input"
    assert snap["response"] == "answer 1" and snap["activity"][0]["info"] == "*.py"
    assert snap["subagent_type"] == "explore" and snap["model_tier"] == "auxiliary"
    assert snap["timeout"] == 60 and snap["max_turns"] == 10
    assert snap["unavailable_tools"] == ["unavailable_1"]
    assert "private" not in json.dumps(snap)


@pytest.mark.asyncio
async def test_subagent_trace_returns_full_redacted_tool_args_and_outputs(svc, tmp_path, monkeypatch):
    from datetime import datetime

    from agentica.subagents.runtime import SubagentRegistry, SubagentRun
    from agentica.subagents.session import Owner, SubagentSession

    monkeypatch.setattr(svc, "_locate_session", lambda sid, owner: (str(tmp_path), str(tmp_path)))
    owner = Owner("alice", str(tmp_path), "chat", str(tmp_path))
    aid = "sa_" + "b" * 16
    child = SubagentRegistry._child_session_id("chat", aid)
    session = SubagentSession(
        aid, owner, "worker", "gemini-4-neon", None, "main", 0, 200,
        child, str(tmp_path / "subagents" / f"{child}.jsonl"),
    )
    log = session.open_log()
    run = SubagentRun("r_1", "worker", "parent", "build paper", "build paper", datetime.now(), agent_id=aid)
    session.begin(log, run, [])
    log.append(
        "assistant",
        "Preparing workspace",
        reasoning_content="Need to create directory first",
        tool_calls=[{
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "execute",
                "arguments": json.dumps({"command": "mkdir -p /very/long/path/source && ls -la"}),
            },
        }],
    )
    log.append("tool", "created ok", tool_call_id="call_1", tool_name="execute", exit_code=0, elapsed_ms=1090)
    log.append(
        "assistant",
        "",
        tool_calls=[{
            "id": "call_2",
            "type": "function",
            "function": {"name": "edit_file", "arguments": json.dumps({"file_path": "a.py", "old_string": "x=1", "new_string": "x=2"})},
        }],
    )
    log.append("tool", "ok", tool_call_id="call_2", tool_name="edit_file", diff="--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n-x=1\n+x=2")
    run.status, run.ended_at, run.result = "completed", datetime.now(), "done"
    run.finish_log(log)

    assert svc.subagent_trace("chat", "bob", aid, "r_1") is None
    assert svc.subagent_trace("other", "alice", aid, "r_1") is None
    trace = svc.subagent_trace("chat", "alice", aid, "r_1")
    assert trace is not None
    assert trace["child_session_id"] == child
    assert [i["kind"] for i in trace["items"]] == ["thinking", "assistant", "tool", "tool"]
    tool_item = trace["items"][2]
    assert tool_item["name"] == "execute"
    assert "/very/long/path/source && ls -la" in tool_item["args"]
    assert tool_item["result"] == "created ok"
    assert tool_item["elapsed_ms"] == 1090
    assert tool_item["status"] == "completed"
    assert trace["items"][3]["diff"].startswith("--- a/a.py")


def test_trace_tool_call_summary_prefers_execute_description():
    from agentica.session.trace import _tool_call_summary

    raw = json.dumps({"command": "sleep 90 && tmux ls", "description": "Wait 90s then check tmux"})
    assert _tool_call_summary("execute", raw) == "execute Wait 90s then check tmux"
    raw_no_desc = json.dumps({"command": "git status -s"})
    assert _tool_call_summary("execute", raw_no_desc) == f"execute {raw_no_desc}"


@pytest.mark.asyncio
async def test_save_download_writes_unique_file_in_downloads(tmp_path, monkeypatch):
    from pathlib import Path

    from agentica_gateway.routes import settings as settings_routes
    from starlette.requests import Request

    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))

    def _req(body: bytes) -> Request:
        sent = False
        async def receive():
            nonlocal sent
            if sent:
                return {"type": "http.request", "body": b"", "more_body": False}
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return Request({"type": "http", "method": "POST", "path": "/api/downloads/save", "headers": []}, receive)

    r1 = await settings_routes.save_download(_req(b"\x89PNGdata1"), filename="../evil/chart.png")
    r2 = await settings_routes.save_download(_req(b"\x89PNGdata2"), filename="chart.png")
    p1 = Path(r1["path"])
    p2 = Path(r2["path"])
    assert p1.parent == tmp_path / "Downloads"
    assert p1.name == "chart.png"
    assert p2.name == "chart (1).png"
    assert p1.read_bytes() == b"\x89PNGdata1"
    assert p2.read_bytes() == b"\x89PNGdata2"

@pytest.mark.asyncio
async def test_long_subagent_activity_is_bounded_and_counts_omitted_steps(svc):
    agent = await svc._get_agent("long", "alice")
    feed = svc._subagent_feeds[svc._sk("long", "alice")]
    for i in range(70):
        for phase in ("started", "completed"):
            feed._publish(dict(type="subagent.tool_" + phase, agent_id="sa_a", run_id="r", parent_run_id="p",
                               background=True, tool_call_id=str(i), tool_name="grep", info=str(i)))
    [snap] = svc.list_subagent_runs("long", "alice")
    assert snap["tool_count"] == 70 and snap["omitted"] == 6
    assert [s["info"] for s in snap["activity"]] == [str(i) for i in range(6, 70)]
    await agent.close()


@pytest.mark.asyncio
async def test_activity_is_ordered_without_replaying_the_whole_history_in_sse(svc):
    agent = await svc._get_agent("activity", "alice")
    feed = svc._subagent_feeds[svc._sk("activity", "alice")]
    turn = live_turn.start("activity", "alice")

    def emit(kind, **fields):
        feed._publish(dict(type="subagent." + kind, agent_id="sa_a", run_id="r_a", parent_run_id="p",
                           background=True, parent_call_id="spawn", label="Audit", **fields))

    emit("start", task="Inspect two files", model_tier="main", timeout=0, max_turns=200,
         subagent_type="worker", unavailable_tools=["unavailable_query"])
    emit("tool_started", tool_call_id="a", tool_name="read_file", info="a.py", args={"private": "hidden"})
    emit("message", message="Progress one")
    emit("tool_started", tool_call_id="b", tool_name="read_file", info="b.py")
    emit("tool_completed", tool_call_id="b", tool_name="read_file", info="failed", is_error=True)
    emit("input", message="Check tests too")
    emit("tool_completed", tool_call_id="a", tool_name="read_file", info="Read a.py", elapsed=0.3)
    emit("message", message="Progress two")
    emit("end", status="completed", response="Done", total_tokens=321)
    [snap] = svc.list_subagent_runs("activity", "alice")
    assert [a["info"] for a in snap.get("activity", [])] == [
        "Read a.py", "Progress one", "failed", "Check tests too", "Progress two",
    ]
    assert snap["parent_call_id"] == "spawn" and snap["label"] == "Audit"
    assert snap["model_tier"] == "main" and snap["timeout"] == 0 and snap["max_turns"] == 200
    assert snap["unavailable_tools"] == ["unavailable_query"]
    assert snap["total_tokens"] == 321 and snap["started_ms"] <= snap["ended_ms"]
    assert snap["activity"][0]["elapsed_ms"] == 300
    assert snap["activity"][2]["status"] == "error"
    assert snap["tool_count"] == 2
    assert all("activity" not in e["data"] for e in turn.events)
    assert turn.events[1]["data"]["step"]["status"] == "running"
    assert "hidden" not in json.dumps([turn.events, snap])
    turn.finish("completed")
    await agent.close()


@pytest.mark.asyncio
async def test_subagent_feed_preserves_task_and_followup_input(svc):
    agent = await svc._get_agent("s-task", "alice")
    feed = svc._subagent_feeds[svc._sk("s-task", "alice")]
    try:
        feed._publish({
            "type": "subagent.queued",
            "agent_id": "sa_1",
            "run_id": "r_1",
            "parent_run_id": "p",
            "background": True,
            "agent_name": "explore",
            "task": "short label",
        })
        assert feed.runs["r_1"]["task"] == "short label"
        feed._publish({
            "type": "subagent.start",
            "agent_id": "sa_1",
            "run_id": "r_1",
            "parent_run_id": "p",
            "background": True,
            "agent_name": "explore",
            "model_id": "gpt-6.3-astra",
            "task": "Inspect gateway subagent feed and list missing fields",
        })
        feed._publish({
            "type": "subagent.input",
            "agent_id": "sa_1",
            "run_id": "r_1",
            "parent_run_id": "p",
            "background": True,
            "delivery": "steered",
            "message_id": "m_1",
            "message": "Also check BackgroundJobs.tsx",
        })
        snap = svc.list_subagent_runs("s-task", "alice")[0]
        assert snap["task"] == "Inspect gateway subagent feed and list missing fields"
        assert snap["input_message"] == "Also check BackgroundJobs.tsx"
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_delete_session_after_work_dir_rebind_cleans_subagents_and_blocks_active(tmp_path, monkeypatch):
    """Issue 4: changing work_dir must neither orphan finished subagents nor allow deleting active ones."""
    from pathlib import Path

    from agentica.compression.tool_result_storage import get_tool_results_dir
    from agentica.run.response import RunResponse
    from agentica.subagents import SubagentRegistry
    from agentica_gateway.services.agent_service import AgentService

    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    dir_a = tmp_path / "repo_a"
    dir_b = tmp_path / "repo_b"
    dir_a.mkdir()
    dir_b.mkdir()

    svc = AgentService(workspace_path=str(dir_a))
    await svc._ensure_initialized()
    registry = SubagentRegistry()
    started = asyncio.Event()
    release = asyncio.Event()

    async def stream(child, prompt, config=None):
        started.set()
        while not release.is_set():
            await asyncio.sleep(0.01)
        yield RunResponse(content="done")

    monkeypatch.setattr(Agent, "run_stream", stream)

    svc.set_session_work_dir("rebind-done", str(dir_a), "alice")
    agent_done = await svc._get_agent("rebind-done", "alice")
    ticket_done = await registry.spawn(agent_done, "run in A", background=True)
    await asyncio.wait_for(started.wait(), 5)
    release.set()
    done_snap = await registry.get_task_result(agent_done, ticket_done["agent_id"], ticket_done["run_id"], wait=True, timeout=5)
    spill = Path(get_tool_results_dir(str(dir_a), done_snap["child_session_id"], user_id="alice"))
    spill.mkdir(parents=True, exist_ok=True)
    (spill / "out.txt").write_text("data", encoding="utf-8")

    svc.set_session_work_dir("rebind-done", str(dir_b), "alice")
    svc.invalidate_session_agent("rebind-done", "alice")
    await svc._get_agent("rebind-done", "alice")
    svc.delete_session("rebind-done", "alice")
    assert not Path(done_snap["transcript_path"]).exists()
    assert not spill.exists()

    started.clear()
    release.clear()
    svc.set_session_work_dir("rebind-live", str(dir_a), "alice")
    agent_live = await svc._get_agent("rebind-live", "alice")
    ticket_live = await registry.spawn(agent_live, "live in A", background=True)
    await asyncio.wait_for(started.wait(), 5)
    svc.set_session_work_dir("rebind-live", str(dir_b), "alice")
    svc.invalidate_session_agent("rebind-live", "alice")
    await svc._get_agent("rebind-live", "alice")
    with pytest.raises(BlockingIOError):
        svc.delete_session("rebind-live", "alice")
    release.set()
    await registry.get_task_result(agent_live, ticket_live["agent_id"], ticket_live["run_id"], wait=True, timeout=5)
    svc.delete_session("rebind-live", "alice")
