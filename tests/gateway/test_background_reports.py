# -*- coding: utf-8 -*-
"""A finished background command reports back on its own, as in the CLI.

Web, Desktop and IM had no way to learn that a detached command ended: the
agent only found out when someone asked. Now the session's registry is drained
like the CLI's and each report runs as an automated turn once the session is
idle — in the IM chat bound to it, else as a live web run.
"""
import asyncio
import json
import sys
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")

from agentica_gateway.services import live_turn
from agentica_gateway.services import agent_service as svc_mod
from agentica_gateway.services.agent_service import AgentService


@pytest.fixture(autouse=True)
def _fast_background_poll(monkeypatch):
    """Shorten the idle-poll interval the deferred-report worker sleeps in."""
    from agentica_gateway.services.agent_service import sessions as sessions_mod

    monkeypatch.setattr(sessions_mod, "BACKGROUND_IDLE_POLL_SECONDS", 0.02)


def _svc(tmp_path, handler):
    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    svc.background_report_handler = handler
    return svc


def _run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=20))


def test_a_finished_command_is_reported_with_its_output(tmp_path):
    got = []

    async def scenario():
        done = asyncio.Event()

        async def handler(session_id, owner, report):
            got.append((session_id, owner, report))
            done.set()

        svc = _svc(tmp_path, handler)
        await svc._ensure_initialized()
        registry = svc._background_registry("s1", "alice")
        assert registry.delivers_results is True
        registry.start(f"{sys.executable} -c 'print(\"eval done: 0.91\"); raise SystemExit(2)'", cwd=str(tmp_path))
        await asyncio.wait_for(done.wait(), timeout=15)
        svc.stop_all_background_jobs()

    _run(scenario())
    (session_id, owner, report), = got
    assert (session_id, owner) == ("s1", "alice")
    assert "failed: exit 2" in report
    assert "eval done: 0.91" in report


def test_a_command_the_user_stopped_is_not_reported(tmp_path):
    got = []

    async def scenario():
        async def handler(*args):
            got.append(args)

        svc = _svc(tmp_path, handler)
        await svc._ensure_initialized()
        registry = svc._background_registry("s1", None)
        item = registry.start(f"{sys.executable} -c 'import time; time.sleep(60)'", cwd=str(tmp_path))
        await asyncio.to_thread(registry.stop, item.id)
        await asyncio.sleep(0.2)

    _run(scenario())
    assert got == []


def test_a_job_that_outlived_its_gateway_is_still_reported(tmp_path):
    """The gateway that started the job died before the job ended: nobody was
    left to record an exit code, but the record on disk says the job ended. The
    user is told so, with the output tail, instead of the record being marked
    delivered with nothing sent."""
    got = []
    records_dir = tmp_path / "records"

    async def scenario():
        nonlocal records_dir
        done = asyncio.Event()

        async def handler(session_id, owner, report):
            got.append(report)
            done.set()

        svc = _svc(tmp_path, handler)
        await svc._ensure_initialized()
        records_dir = svc._session_bg_records_dir("s1", None)
        records_dir.mkdir(parents=True)
        output = tmp_path / "job.log"
        output.write_text("$ train.sh\n\nverify epoch 3 done\n", encoding="utf-8")
        (records_dir / "term_1.json").write_text(json.dumps({
            "id": "term_1", "num": 1, "pid": 999_999, "owner_pid": 4242, "session_id": "s1",
            "ticket_id": "", "delivered_at": None, "delivery_owner": None, "delivery_attempts": 0,
            "kind": "command", "label": "", "command": "train.sh", "cwd": str(tmp_path),
            "log_path": str(output), "started_at": time.time() - 60, "finished_at": time.time() - 30,
            "returncode": None, "stop_requested": False,
        }), encoding="utf-8")
        # A new gateway process binds the session: nothing is in memory, the
        # record is all that is left.
        svc._background_registry("s1", None)
        await asyncio.wait_for(done.wait(), timeout=20)
        svc.stop_all_background_jobs()

    _run(scenario())
    assert len(got) == 1, got
    report, = got
    assert "ended while nobody was watching" in report
    assert "epoch 3 done" in report
    assert json.loads((records_dir / "term_1.json").read_text(encoding="utf-8"))["delivered_at"]


def test_the_report_waits_until_the_session_is_idle(tmp_path):
    """Starting a second run on a busy session would be refused; the report
    is held until the turn in flight ends, then runs."""
    times = {}

    async def scenario():
        done = asyncio.Event()

        async def handler(*_):
            times["reported"] = asyncio.get_running_loop().time()
            done.set()

        svc = _svc(tmp_path, handler)
        await svc._ensure_initialized()
        lock = svc._get_session_lock("s1", None)
        await lock.acquire()
        registry = svc._background_registry("s1", None)
        registry.start(f"{sys.executable} -c 'pass'", cwd=str(tmp_path))
        await asyncio.sleep(0.3)
        assert not done.is_set()
        times["released"] = asyncio.get_running_loop().time()
        lock.release()
        await asyncio.wait_for(done.wait(), timeout=10)

    _run(scenario())
    assert times["reported"] >= times["released"]


def test_without_a_handler_the_tool_says_reports_do_not_come_back(tmp_path):
    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    assert svc._background_registry("s1", None).delivers_results is False


def test_deleting_the_chat_while_its_report_waits_voids_the_report(tmp_path):
    """The report waited for a busy session; the user deleted the chat. It
    must not run and rebuild the deleted log."""
    got = []

    async def scenario():
        async def handler(*args):
            got.append(args)

        svc = _svc(tmp_path, handler)
        await svc._ensure_initialized()
        lock = svc._get_session_lock("s1", None)
        await lock.acquire()
        registry = svc._background_registry("s1", None)
        registry.start(f"{sys.executable} -c 'pass'", cwd=str(tmp_path))
        await asyncio.sleep(0.2)
        svc.delete_session("s1")
        await asyncio.sleep(0.3)

    _run(scenario())
    assert got == []


def test_a_failing_handler_is_retried_and_later_reports_still_arrive(tmp_path):
    """Delivery is at-least-once now that the record is the source.

    A handler that raises means the user probably never got the report, so the
    same record is offered again on the next sweep instead of being dropped as
    it was when the only copy of the event was this process's queue. The
    trade-off is explicit: a failure may be reported twice, a success never is.
    """
    seen = []

    async def scenario():
        second = asyncio.Event()

        async def handler(session_id, owner, report):
            seen.append(report)
            if len(seen) == 1:
                raise RuntimeError("channel down")
            second.set()

        svc = _svc(tmp_path, handler)
        await svc._ensure_initialized()
        registry = svc._background_registry("s1", None)
        registry.start(f"{sys.executable} -c 'print(1)'", cwd=str(tmp_path))
        await asyncio.sleep(0.3)
        registry.start(f"{sys.executable} -c 'print(2)'", cwd=str(tmp_path))
        await asyncio.wait_for(second.wait(), timeout=15)

    _run(scenario())
    # The failed report came back once and succeeded; the other was delivered
    # once and never repeated.
    assert sum("print(1)" in report for report in seen) == 2
    assert sum("print(2)" in report for report in seen) == 1


def test_an_automated_turn_does_not_name_the_chat(tmp_path, monkeypatch):
    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    named = []
    monkeypatch.setattr(svc, "_schedule_title", lambda *a: named.append(a))

    class Agent:
        tools = []

        def subscribe(self, *_a, **_k):
            return lambda: None

        async def run_stream(self, *_a, **_k):
            if False:
                yield None

    async def scenario():
        monkeypatch.setattr(svc, "_get_agent", lambda *a, **k: asyncio.sleep(0, Agent()))
        monkeypatch.setattr(svc_mod, "usage_payload", lambda *a, **k: asyncio.sleep(0, None))
        monkeypatch.setattr(svc_mod, "turn_usage_payload", lambda *a: None)
        monkeypatch.setattr(svc_mod, "extract_metrics", lambda *a: {})
        await svc.chat_stream("[Background terminal #1 ...]", "s1", automated=True)
        await svc.chat_stream("what changed?", "s1")

    _run(scenario())
    assert [a[2] for a in named] == ["what changed?"]


# ---------------------------------------------------------------- IM side

class _FakeService:
    def __init__(self, reply="评测跑完了：0.91，比基线高 3 点。"):
        self.calls = []
        self.reply = reply

    def set_session_work_dir(self, *a, **k): ...
    def seed_session_approval_mode(self, *a, **k): ...
    def is_session_active(self, *a, **k): return False
    def take_undelivered_steer(self, *a, **k): return []
    def list_background_jobs(self, *a, **k): return []
    def background_job_output(self, *a, **k): return None
    async def stop_background_job(self, *a, **k): return None
    async def stop_all_session_background_jobs(self, *a, **k): return []

    async def chat_stream(self, **kw):
        from agentica_gateway.services.agent_service.types import ChatResult

        self.calls.append(kw)
        return ChatResult(content=self.reply)


class _FakeChannels:
    def __init__(self, connected=("wechat",)):
        self.sent = []
        self.connected = set(connected)

    def get_channel(self, channel):
        return SimpleNamespace(is_connected=True) if channel.value in self.connected else None

    async def send(self, channel, channel_id, text):
        self.sent.append((channel_id, text))
        return True


def _bot(tmp_path, svc, channels, chats=(("k1", "u1"),), session="s1"):
    from agentica_gateway.channels.base import ChannelType
    from agentica_gateway.services.im_bot import ImBotController, ImChatState

    bot = ImBotController(channel_manager=channels, agent_service=svc, state_file=tmp_path / "im.json",
                          user_id_provider=lambda: "home")
    for key, cid in chats:
        bot._states[key] = ImChatState(chat_key=key, channel=ChannelType.WECHAT, channel_id=cid,
                                       work_dir=str(tmp_path), session_id=session)
    bot.find_live_cli_peer = lambda sid: None
    return bot


def test_the_im_chats_bound_to_the_session_get_the_report_answer(tmp_path):
    svc, channels = _FakeService(), _FakeChannels()

    async def scenario():
        bot = _bot(tmp_path, svc, channels, chats=(("k1", "u1"), ("k2", "u2")))
        assert await bot.deliver_background_report("home", "s1", "[Background terminal #1 ...]") is True
        await asyncio.wait_for(bot._turn_tasks["s1"], timeout=10)

    _run(scenario())
    (kw,) = svc.calls
    assert kw["automated"] is True and kw["message"].startswith("[Background terminal #1")
    assert sorted(cid for cid, _ in channels.sent) == ["u1", "u2"]
    assert all(text.startswith("🔔 后台任务已结束") for _, text in channels.sent)
    assert live_turn.active("s1", "home") is None


def test_another_accounts_report_never_reaches_the_im_chat(tmp_path):
    """IM chats belong to the home account; alice's session id may collide."""
    svc, channels = _FakeService(), _FakeChannels()

    async def scenario():
        bot = _bot(tmp_path, svc, channels)
        assert await bot.deliver_background_report("alice", "s1", "secret output") is False

    _run(scenario())
    assert svc.calls == [] and channels.sent == []


def test_a_gateway_without_the_channel_hands_the_report_back(tmp_path):
    """A standby gateway loads the same chat bindings but has no WeChat; it
    must say no so the report runs on the web instead of vanishing."""
    svc, channels = _FakeService(), _FakeChannels(connected=())

    async def scenario():
        bot = _bot(tmp_path, svc, channels)
        assert await bot.deliver_background_report("home", "s1", "report") is False

    _run(scenario())
    assert svc.calls == []


def test_a_session_the_terminal_took_over_gets_the_report_through_its_mailbox(tmp_path, monkeypatch):
    from agentica_gateway.services import im_bot as im_mod

    svc, channels, mailed = _FakeService(), _FakeChannels(), []
    monkeypatch.setattr(im_mod, "send_peer_message", lambda peer, **kw: mailed.append((peer.name, kw)))

    async def scenario():
        bot = _bot(tmp_path, svc, channels)
        bot.find_live_cli_peer = lambda sid: SimpleNamespace(name="cli-1")
        assert await bot.deliver_background_report("home", "s1", "report text") is True

    _run(scenario())
    assert svc.calls == []
    assert mailed == [("cli-1", {"text": "report text", "from_name": "gateway",
                                 "from_peer_id": "gateway"})]
    assert "终端 [cli-1]" in channels.sent[0][1]


def test_a_report_with_no_text_answer_still_tells_the_phone(tmp_path):
    svc, channels = _FakeService(reply=""), _FakeChannels()

    async def scenario():
        bot = _bot(tmp_path, svc, channels)
        await bot.deliver_background_report("home", "s1", "report")
        await asyncio.wait_for(bot._turn_tasks["s1"], timeout=10)

    _run(scenario())
    assert len(channels.sent) == 1 and channels.sent[0][1].startswith("🔔 后台任务已结束")


def test_a_report_queued_behind_user_lines_runs_as_its_own_turn(tmp_path):
    from agentica_gateway.services.im_bot import QueuedTurn

    svc, channels = _FakeService(), _FakeChannels()

    async def scenario():
        bot = _bot(tmp_path, svc, channels)
        state = bot._states["k1"]
        q = asyncio.Queue()
        for item in (
            QueuedTurn(state, str(tmp_path), "s1", "line one"),
            QueuedTurn(state, str(tmp_path), "s1", "line two"),
            QueuedTurn(state, str(tmp_path), "s1", "REPORT", automated=True),
            QueuedTurn(state, str(tmp_path), "s1", "line three"),
        ):
            q.put_nowait(item)
        await bot._drain_session_queue("s1", q)
        await asyncio.wait_for(q.join(), timeout=5)

    _run(scenario())
    assert [(c["message"], c["automated"]) for c in svc.calls] == [
        ("line one\n\nline two", False), ("REPORT", True), ("line three", False),
    ]


# ------------------------------------------------------------ main wiring

def test_main_runs_the_report_on_the_web_when_no_im_chat_takes_it(tmp_path, monkeypatch):
    from agentica_gateway import deps, main
    from agentica_gateway.routes import chat

    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    started = []

    def start(svc, sid, owner, rep):
        turn = live_turn.LiveTurn(sid, owner)
        turn.automated_message = rep
        started.append((sid, owner, rep))

        async def run():
            await asyncio.sleep(0.05)
            svc.session_log_for(sid, owner=owner).append("user", rep, automated=True)
            turn.user_logged.set()
            await asyncio.sleep(0.05)
            turn.finish("completed")

        turn.task = asyncio.create_task(run())
        return turn

    monkeypatch.setattr(chat, "start_background_report_run", start)

    class Bot:
        def __init__(self, takes):
            self.takes, self.asked = takes, []

        async def deliver_background_report(self, owner, sid, rep):
            self.asked.append((owner, sid))
            return self.takes

    deliver = main._background_report_handler(svc)
    for takes in (True, False):
        monkeypatch.setattr(deps, "im_bot", Bot(takes))
        _run(deliver("s1", "alice", "r"))
        assert deps.im_bot.asked == [("alice", "s1")]
    assert started == [("s1", "alice", "r")]
    entries = [json.loads(line) for line in svc.session_log_for("s1", owner="alice").path.read_text(encoding="utf-8").splitlines()]
    assert [(e["type"], e["automated"], e["content"]) for e in entries] == [("user", True, "r")]


def test_a_spent_wake_budget_records_the_report_without_a_turn(tmp_path, monkeypatch):
    """``background_report_max_wakes`` bounds how many turns reports may open in
    a row while nobody is asking anything. Past it the report is only recorded,
    so a loop of jobs that finish and wake each other cannot run unattended
    forever; a person starting a turn ends the streak."""
    from agentica.config import profiles
    from agentica_gateway import deps, main
    from agentica_gateway.routes import chat

    real_setting = profiles.get_setting
    monkeypatch.setattr(
        profiles, "get_setting",
        lambda key, default=None: 1 if key == "background_report_max_wakes" else real_setting(key, default),
    )

    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    started = []

    def start(svc_arg, sid, owner, rep):
        turn = live_turn.LiveTurn(sid, owner)
        turn.automated_message = rep
        started.append(rep)

        async def run():
            svc_arg.session_log_for(sid, owner=owner).append("user", rep, automated=True)
            turn.user_logged.set()
            turn.finish("completed")

        turn.task = asyncio.create_task(run())
        return turn

    monkeypatch.setattr(chat, "start_background_report_run", start)

    class Bot:
        async def deliver_background_report(self, owner, sid, rep):
            return False

    monkeypatch.setattr(deps, "im_bot", Bot())
    deliver = main._background_report_handler(svc)

    _run(deliver("s1", "alice", "first"))
    _run(deliver("s1", "alice", "second"))
    assert started == ["first"]
    entries = [json.loads(line) for line in svc.session_log_for("s1", owner="alice").path.read_text(encoding="utf-8").splitlines()]
    assert [(e["type"], e["automated"], e["content"]) for e in entries] == [
        ("user", True, "first"), ("user", True, "second"),
    ]

    # A person asking something ends the streak: reports may wake again.
    async def fake_chat_stream_impl(*args, **kwargs):
        return SimpleNamespace(content="ok", metrics={})

    monkeypatch.setattr(svc, "_chat_stream_impl", fake_chat_stream_impl)
    # Automated turns must NOT reset the streak.
    _run(svc.chat_stream("auto", session_id="s1", owner="alice", automated=True))
    _run(deliver("s1", "alice", "still-held"))
    assert started == ["first"]

    # A human turn through chat_stream resets the streak, so the next report wakes.
    _run(svc.chat_stream("hi", session_id="s1", owner="alice", automated=False))
    _run(deliver("s1", "alice", "third"))
    assert started == ["first", "third"]


def test_a_failed_report_run_does_not_spend_wake_budget(tmp_path, monkeypatch):
    """If the report turn dies before persisting its entry, the sweep will
    retry it — it must not have burned a wake slot."""
    from agentica.config import profiles
    from agentica_gateway import deps, main
    from agentica_gateway.routes import chat

    real_setting = profiles.get_setting
    monkeypatch.setattr(
        profiles, "get_setting",
        lambda key, default=None: 1 if key == "background_report_max_wakes" else real_setting(key, default),
    )

    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    attempts = 0

    def start(svc_arg, sid, owner, rep):
        nonlocal attempts
        attempts += 1
        turn = live_turn.LiveTurn(sid, owner)

        async def run():
            if attempts == 1:
                turn.finish("failed")
                return
            svc_arg.session_log_for(sid, owner=owner).append("user", rep, automated=True)
            turn.user_logged.set()
            turn.finish("completed")

        turn.task = asyncio.create_task(run())
        return turn

    monkeypatch.setattr(chat, "start_background_report_run", start)

    class Bot:
        async def deliver_background_report(self, owner, sid, rep):
            return False

    monkeypatch.setattr(deps, "im_bot", Bot())
    deliver = main._background_report_handler(svc)

    with pytest.raises(RuntimeError):
        _run(deliver("s1", "alice", "retry-me"))
    # Budget=1 is still unspent, so the retry still wakes a turn.
    _run(deliver("s1", "alice", "retry-me"))
    assert attempts == 2


def test_the_web_report_is_waited_for_in_the_log_and_not_forever(tmp_path, monkeypatch):
    """The record is marked delivered when the handler returns. It must not
    return before the user entry is logged, it does not wait for the model's
    reply, it fails immediately if the run dies early, and on timeout it cancels
    the stalled turn so it cannot double-deliver later."""
    from agentica_gateway import deps, main
    from agentica_gateway.routes import chat

    class Bot:
        async def deliver_background_report(self, owner, sid, rep):
            return False

    monkeypatch.setattr(deps, "im_bot", Bot())

    async def scenario():
        svc = AgentService(workspace_path=str(tmp_path / "ws"))
        await svc._ensure_initialized()
        deliver = main._background_report_handler(svc)

        # 1. Unblocks once user_logged fires, even while the model turn keeps running.
        reply_gate = asyncio.Event()

        def start_slow_reply(svc_arg, sid, owner, rep):
            turn = live_turn.start(sid, owner)
            turn.automated_message = rep

            async def run():
                try:
                    await reply_gate.wait()
                    turn.finish("completed")
                except asyncio.CancelledError:
                    turn.finish("cancelled")

            turn.task = asyncio.create_task(run())
            return turn

        slow_turn = []
        monkeypatch.setattr(chat, "start_background_report_run", lambda *a: (t := start_slow_reply(*a), slow_turn.append(t), t)[0])
        pending = asyncio.ensure_future(deliver("s1", "alice", "the report"))
        await asyncio.sleep(0.05)
        assert not pending.done()
        slow_turn[0].user_logged.set()
        await asyncio.wait_for(pending, timeout=5)
        assert not slow_turn[0].task.done()
        reply_gate.set()
        await slow_turn[0].task

        # 2. Fails immediately if the turn exits before persisting (no 45s hang).
        def start_early_fail(svc_arg, sid, owner, rep):
            turn = live_turn.start(sid, owner)
            turn.automated_message = rep

            async def run():
                turn.finish("failed")

            turn.task = asyncio.create_task(run())
            return turn

        monkeypatch.setattr(chat, "start_background_report_run", start_early_fail)
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(deliver("s2", "alice", "early fail"), timeout=1.0)

        # 3. On timeout, cancels the stalled turn so it cannot log a duplicate later.
        stalled_turns = []

        def start_stalled(svc_arg, sid, owner, rep):
            turn = live_turn.start(sid, owner)
            turn.automated_message = rep

            async def run():
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    turn.finish("cancelled")
                    raise

            turn.task = asyncio.create_task(run())
            stalled_turns.append(turn)
            return turn

        monkeypatch.setattr(chat, "start_background_report_run", start_stalled)
        monkeypatch.setattr(main, "REPORT_LOGGED_TIMEOUT_S", 0.1)
        with pytest.raises(RuntimeError):
            await deliver("s3", "alice", "stalled")
        assert stalled_turns[0].done and stalled_turns[0].status == "cancelled"
        live_turn.reset()

    _run(scenario())


def test_chat_stream_fires_on_user_logged_before_llm_reply_finishes(tmp_path, monkeypatch):
    """End-to-end wiring: Runner._persist_and_notify_user_message fires the
    RunMetadata.on_user_logged callback right when SessionLog appends the report,
    while the model call itself is still suspended."""
    from agentica.llm import OpenAIModel
    from agentica.model.response import ModelResponse

    monkeypatch.setattr(svc_mod, "get_profiles", lambda: {})
    monkeypatch.setattr(svc_mod, "get_project_profile", lambda wd: None)
    monkeypatch.setattr(svc_mod, "get_active_profile_name", lambda: "")
    monkeypatch.setattr(svc_mod, "get_profile", lambda name: None)
    monkeypatch.setattr(svc_mod, "usage_payload", lambda *a, **k: asyncio.sleep(0, None))
    monkeypatch.setattr(svc_mod, "turn_usage_payload", lambda *a: None)
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))

    llm_gate = asyncio.Event()

    async def _wait_response_stream(messages, **kwargs):
        await llm_gate.wait()
        yield ModelResponse(content="ok")

    async def scenario():
        svc = AgentService(workspace_path=str(tmp_path / "ws"))
        svc.model_provider = "openai"
        svc.model_name = "gpt-4o-mini"
        svc.api_key = "sk-test"
        await svc._ensure_initialized()

        work = tmp_path / "proj"
        work.mkdir()
        svc.set_session_work_dir("s-wire", str(work))
        agent = await svc._get_agent("s-wire", for_run=True)
        wait_model = OpenAIModel(model="gpt-4o-mini", api_key="sk-test")
        monkeypatch.setattr(wait_model, "response_stream", _wait_response_stream)
        agent.model = wait_model
        agent.auxiliary_model = agent.model

        logged = asyncio.Event()
        task = asyncio.create_task(svc.chat_stream(
            "[Background terminal #1 (term_1) finished]",
            "s-wire",
            automated=True,
            on_user_logged=logged.set,
        ))
        await asyncio.wait_for(logged.wait(), timeout=10)
        assert not task.done()
        rows = [json.loads(line) for line in agent._session_log.path.read_text(encoding="utf-8").splitlines()]
        assert any(r.get("type") == "user" and r.get("automated") is True for r in rows)
        llm_gate.set()
        await asyncio.wait_for(task, timeout=10)

    _run(scenario())


def test_a_gateway_that_loses_the_im_lock_never_connects_a_channel(monkeypatch):
    """The one line that stops duplicate IM replies: no claim, no channels."""
    from agentica_gateway import main, runtime

    connected = []
    monkeypatch.setattr(runtime, "claim_im_channels", lambda: False)
    monkeypatch.setattr(main, "_setup_channels", lambda: asyncio.sleep(0, connected.append(1)))
    assert _run(main._claim_and_start_im()) is False
    assert connected == []


def test_a_standby_gateway_takes_over_im_when_the_owner_exits(monkeypatch):
    from agentica_gateway import main, runtime

    claims = iter([False, False, True])
    connected = []
    monkeypatch.setattr(runtime, "claim_im_channels", lambda: next(claims))
    monkeypatch.setattr(main, "_setup_channels", lambda: asyncio.sleep(0, connected.append(1)))
    monkeypatch.setattr(main, "IM_TAKEOVER_POLL_S", 0.01)
    _run(main._take_over_im_when_free())
    assert connected == [1]


def test_gateway_reconciles_suspended_watch_after_restart_and_delivers_result(tmp_path, monkeypatch):
    """A watch running during Gateway shutdown is suspended (not user-stopped) and
    automatically re-attached on the next Gateway startup to report completion."""
    import shutil
    import tempfile
    from pathlib import Path

    short_root = tempfile.mkdtemp(prefix="ag-watch-")
    try:
        projects_dir = Path(short_root) / "projects"
        monkeypatch.setenv("AGENTICA_HOME", short_root)
        monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(projects_dir))

        marker = tmp_path / "remote.exit"
        done_cmd = f"test -f '{marker}'"
        result_cmd = f"echo 'eval_acc=0.95'; exit $(cat '{marker}')"
        watch_cmd = (
            f"{sys.executable} -m agentica.tools.job_watch "
            f"--interval 0.05 --done \"{done_cmd}\" --result \"{result_cmd}\""
        )

        async def scenario():
            # 1. Start a live watch under Gateway #1, then cleanly shut down Gateway #1.
            svc1 = _svc(tmp_path, lambda *args: asyncio.sleep(0))
            await svc1._ensure_initialized()
            reg1 = svc1._background_registry("s-reattach", "alice")
            item = reg1.start(watch_cmd, cwd=str(tmp_path), label="gpu-watch")
            rec_path = Path(item.record_path)

            # Wait until `agentica watch` self-registers `watch_spec` in its handoff file.
            deadline = time.monotonic() + 5.0
            spec_path = Path(item.watch_spec_path)
            while time.monotonic() < deadline:
                if spec_path.is_file():
                    break
                await asyncio.sleep(0.05)
            assert spec_path.is_file()

            # Clean Gateway shutdown stops the local watch child without closing the job record.
            await asyncio.to_thread(svc1.stop_all_background_jobs)
            rec_after_stop = json.loads(rec_path.read_text(encoding="utf-8"))
            assert rec_after_stop["finished_at"] is None
            assert rec_after_stop["stop_requested"] is False
            assert isinstance(rec_after_stop.get("watch_spec"), dict)

            # 2. Gateway #2 starts up and reconciles orphaned watches.
            got = []
            done = asyncio.Event()

            async def handler2(session_id, owner, report):
                got.append((session_id, owner, report))
                done.set()

            svc2 = _svc(tmp_path, handler2)
            await svc2._ensure_initialized()
            # Owner filter isolates accounts; matching owner reconciles directly.
            assert await svc2.reconcile_background_watches(owner="bob") == 0
            reattached = await svc2.reconcile_background_watches(owner="alice")
            assert reattached == 1
            # Calling again while already attached returns 0.
            assert await svc2.reconcile_background_watches(owner="alice") == 0

            # Now the remote job writes its exit marker while Gateway #2 is watching.
            marker.write_text("0", encoding="utf-8")
            await asyncio.wait_for(done.wait(), timeout=15)
            await asyncio.to_thread(svc2.stop_all_background_jobs)
            return got, Path(rec_after_stop["log_path"]).read_text(encoding="utf-8")

        got, log_text = _run(scenario())
        assert len(got) == 1
        sid, owner, report = got[0]
        assert (sid, owner) == ("s-reattach", "alice")
        assert "eval_acc=0.95" in report
        assert "[watch reattached after host restart]" in log_text
        assert "finished: exit 0" in report
    finally:
        shutil.rmtree(short_root, ignore_errors=True)


def test_user_stopped_watch_is_not_resurrected_by_reconcile(tmp_path, monkeypatch):
    import shutil
    import tempfile
    from pathlib import Path

    short_root = tempfile.mkdtemp(prefix="ag-watch-stop-")
    try:
        projects_dir = Path(short_root) / "projects"
        monkeypatch.setenv("AGENTICA_HOME", short_root)
        monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(projects_dir))

        async def scenario():
            svc = _svc(tmp_path, lambda *args: asyncio.sleep(0))
            await svc._ensure_initialized()
            reg = svc._background_registry("s-stopped", "alice")
            watch_cmd = f"{sys.executable} -m agentica.tools.job_watch --interval 0.1 --done 'exit 1'"
            item = reg.start(watch_cmd, cwd=str(tmp_path), label="stopped-watch")
            rec_path = Path(item.record_path)
            spec_path = Path(item.watch_spec_path)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if spec_path.is_file():
                    break
                await asyncio.sleep(0.05)
            assert spec_path.is_file()
            await asyncio.to_thread(reg.stop, item.id)
            assert json.loads(rec_path.read_text(encoding="utf-8"))["stop_requested"] is True
            # Verify with a brand-new AgentService (not cached registry).
            svc_fresh = _svc(tmp_path, lambda *args: asyncio.sleep(0))
            await svc_fresh._ensure_initialized()
            assert await svc_fresh.reconcile_background_watches(owner="alice") == 0

        _run(scenario())
    finally:
        shutil.rmtree(short_root, ignore_errors=True)


def test_reconcile_background_watches_preserves_sandbox_policy_and_env(tmp_path, monkeypatch):
    """Direct disk orphan with sandbox_policy + env is re-attached with wrap_command and env."""
    import shutil
    import tempfile
    from pathlib import Path
    from agentica.tools import os_sandbox

    short_root = tempfile.mkdtemp(prefix="ag-watch-sbx-")
    try:
        projects_dir = Path(short_root) / "projects"
        monkeypatch.setenv("AGENTICA_HOME", short_root)
        monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(projects_dir))
        bg_dir = projects_dir / "alice" / "unknown-proj" / "s-sbx" / "background"
        bg_dir.mkdir(parents=True)
        watch_log = Path(short_root) / "watch.log"
        watch_log.write_text("$ agentica watch\n", encoding="utf-8")
        (bg_dir / "term_1.json").write_text(json.dumps({
            "id": "term_1",
            "num": 1,
            "pid": 999_999,
            "owner_pid": 999_998,
            "user_id": "alice",
            "session_id": "s-sbx",
            "kind": "watch",
            "label": "sbx-watch",
            "command": "agentica watch --done 'exit 1'",
            "cwd": str(tmp_path),
            "log_path": str(watch_log),
            "started_at": time.time() - 10,
            "finished_at": None,
            "returncode": None,
            "stop_requested": False,
            "delivered_at": None,
            "watch_spec": {"done": "exit 1", "interval": 0.5},
            "env": {"CUSTOM_WATCH_ENV": "keep-me"},
            "sandbox_policy": {
                "writable_roots": [str(tmp_path)],
                "read_only_paths": [],
                "blocked_components": [".ssh"],
                "network_access": False,
            },
        }), encoding="utf-8")

        wrapped = []
        monkeypatch.setattr(os_sandbox, "wrap_command", lambda cmd, pol: wrapped.append((cmd, pol)) or [
            sys.executable, "-c", "import os, time; print('ENV=' + os.environ.get('CUSTOM_WATCH_ENV', ''), flush=True); time.sleep(10)"
        ])

        async def scenario():
            svc = _svc(tmp_path, lambda *args: asyncio.sleep(0))
            await svc._ensure_initialized()
            assert await svc.reconcile_background_watches(owner="alice") == 1
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if "ENV=keep-me" in watch_log.read_text(encoding="utf-8"):
                    break
                await asyncio.sleep(0.05)
            await asyncio.to_thread(svc.stop_all_background_jobs)

        _run(scenario())
        assert len(wrapped) == 1
        assert wrapped[0][1].network_access is False
        assert wrapped[0][1].blocked_components == (".ssh",)
        assert "ENV=keep-me" in watch_log.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(short_root, ignore_errors=True)


def test_gateway_still_delivers_crashed_watch_report_after_job_list_viewed_first(tmp_path, monkeypatch):
    """Viewing job list before Gateway startup must not swallow Gateway reconcile + report delivery."""
    import os
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path
    from agentica.tools.background_processes import load_session_job_views
    from agentica.tools.job_watch import AGENTICA_BG_WATCH_SPEC_ENV

    short_root = tempfile.mkdtemp(prefix="ag-view-deliver-")
    try:
        projects_dir = Path(short_root) / "projects"
        monkeypatch.setenv("AGENTICA_HOME", short_root)
        monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(projects_dir))
        bg_dir = projects_dir / "alice" / "unknown-proj" / "s-view-gw" / "background"
        bg_dir.mkdir(parents=True)
        spec_path = Path(short_root) / "handoff.json"
        watch_log = Path(short_root) / "watch.log"
        watch_log.write_text("$ agentica watch\n", encoding="utf-8")

        env = dict(os.environ)
        env[AGENTICA_BG_WATCH_SPEC_ENV] = str(spec_path)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "agentica.tools.job_watch",
                "--interval",
                "0.05",
                "--done",
                "exit 0",
                "--result",
                "echo 'remote done'; exit 75",
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 75

        (bg_dir / "term_1.json").write_text(json.dumps({
            "id": "term_1",
            "num": 1,
            "pid": 999_999,
            "owner_pid": 999_998,
            "user_id": "alice",
            "session_id": "s-view-gw",
            "kind": "watch",
            "label": "view-gw",
            "command": "agentica watch --done 'exit 0' --result '...'",
            "cwd": str(tmp_path),
            "log_path": str(watch_log),
            "started_at": time.time() - 5,
            "finished_at": None,
            "returncode": None,
            "stop_requested": False,
            "delivered_at": None,
            "delivery_owner": None,
            "delivery_attempts": 0,
            "sandbox_policy": None,
            "watch_spec_path": str(spec_path),
            "watch_spec": {"done": "exit 0", "result": "echo 'remote done'; exit 75", "interval": 0.05},
        }), encoding="utf-8")

        # 1. Inspect job views BEFORE Gateway starts.
        views = load_session_job_views(bg_dir)
        assert views[0]["status"] == "failed"
        assert views[0]["exit_code"] == 75

        # 2. Gateway starts up and reconciles; report MUST still be delivered.
        got = []
        delivered = asyncio.Event()

        async def handler(session_id, owner, report):
            got.append((session_id, owner, report))
            delivered.set()

        async def scenario():
            svc = _svc(tmp_path, handler)
            await svc._ensure_initialized()
            assert await svc.reconcile_background_watches(owner="alice") == 0
            await asyncio.wait_for(delivered.wait(), timeout=15)
            await asyncio.to_thread(svc.stop_all_background_jobs)

        _run(scenario())
        assert len(got) == 1
        assert got[0][0] == "s-view-gw"
        assert "failed: exit 75" in got[0][2]
        assert "lost contact" not in got[0][2]
    finally:
        shutil.rmtree(short_root, ignore_errors=True)
