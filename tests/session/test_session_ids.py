# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Canonical s_<rand><ts> session id across CLI, Gateway, IM and Web.
"""

import re
import sys
import os
from types import SimpleNamespace

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SESSION_ID_RE = re.compile(r"^s_[0-9a-z]{8}[0-9a-z]+$")


def test_new_session_id_shape_matches_web_format():
    from agentica.session.ids import SESSION_ID_PREFIX, new_session_id

    ids = {new_session_id() for _ in range(50)}
    assert len(ids) == 50, "ids must be unique"
    for sid in ids:
        assert sid.startswith(SESSION_ID_PREFIX)
        assert SESSION_ID_RE.fullmatch(sid), sid
        assert len(sid) <= 24


def test_new_session_id_encodes_timestamp_suffix():
    from agentica.session.ids import new_session_id

    sid = new_session_id(now_ms=36 ** 3)  # "1000" in base36
    assert SESSION_ID_RE.fullmatch(sid)
    assert sid.endswith("1000")


def test_cli_generate_session_id_uses_canonical_format():
    from agentica.cli.runtime import _generate_session_id

    assert SESSION_ID_RE.fullmatch(_generate_session_id())


def test_cron_cli_runner_session_id_is_canonical():
    from agentica.cron.cli_runner import _new_session_id

    assert SESSION_ID_RE.fullmatch(_new_session_id())


def test_cli_session_is_writable_and_resumable_with_s_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.cli.runtime import _generate_session_id
    from agentica.session.log import SessionLog

    work_dir = tmp_path / "proj"
    work_dir.mkdir()
    sid = _generate_session_id()
    log = SessionLog(sid, work_dir=str(work_dir), user_id="default")
    log.append("user", "hello from cli")

    found = SessionLog.find_sessions(sid, user_id="default")
    assert [m["session_id"] for m in found] == [sid]


def test_gateway_fork_mints_canonical_session_id(tmp_path, monkeypatch):
    pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")
    from agentica_gateway.services.agent_service import AgentService
    from agentica.session.log import SessionLog

    os.environ.setdefault("OPENAI_API_KEY", "fake_openai_key")
    work_dir = tmp_path / "proj"
    work_dir.mkdir()
    log = SessionLog("web_origin", work_dir=str(work_dir), user_id="default")
    log.append("user", "original question")
    log.append("assistant", "original answer")

    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    new_id = svc.fork_session("web_origin", owner="default")
    assert SESSION_ID_RE.fullmatch(new_id), new_id


def test_show_cli_sessions_defaults_on_and_can_be_turned_off():
    pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")
    from agentica_gateway.routes import settings as settings_routes

    # Stored prefs only carry an explicit choice; the default lives in the reader.
    assert "show_cli_sessions" not in settings_routes._clean_prefs({})
    assert settings_routes._clean_prefs({"show_cli_sessions": False})["show_cli_sessions"] is False

    saved = {}
    original = settings_routes._read_prefs
    try:
        settings_routes._read_prefs = lambda _uid: saved
        assert settings_routes.show_cli_sessions_pref("default") is True
        saved = {"show_cli_sessions": False}
        assert settings_routes.show_cli_sessions_pref("default") is False
    finally:
        settings_routes._read_prefs = original


def test_legacy_session_ids_stay_resumable(tmp_path, monkeypatch):
    """Unifying the format must not orphan sessions minted before it."""
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.session.log import SessionLog

    work_dir = tmp_path / "proj"
    work_dir.mkdir()
    legacy = [
        "c1392649-f07d-4f05-808b-f852c3190236",  # uuid4 (pre-unification CLI / gateway)
        "agent:main:wechat:wxid_abc",  # deterministic IM router fallback
        "scheduled_20251201_090000",  # cron runs from before conversations
    ]
    for sid in legacy:
        SessionLog(sid, work_dir=str(work_dir), user_id="default").append("user", f"hello from {sid}")

    for sid in legacy:
        found = SessionLog.find_sessions(sid, user_id="default")
        assert [m["session_id"] for m in found] == [sid], sid
        by_prefix = SessionLog.find_sessions(sid[:8], user_id="default")
        assert any(m["session_id"] == sid for m in by_prefix), sid


def test_im_default_session_id_is_canonical(tmp_path, monkeypatch):
    pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")
    from agentica_gateway.services.im_bot import controller as controller_mod

    ctl = controller_mod.ImBotController(
        channel_manager=None, agent_service=None, state_file=tmp_path / "im_state.json",
    )
    monkeypatch.setattr(controller_mod, "list_live_peers", lambda: [])
    monkeypatch.setattr(ctl, "_collect_session_items", lambda work_dir: ([], []))
    assert SESSION_ID_RE.fullmatch(ctl._default_session_id(str(tmp_path)))


def test_gateway_scheduler_mints_canonical_session_id(monkeypatch):
    pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")
    from agentica_gateway.services import scheduler_service as sched_mod

    monkeypatch.setattr(sched_mod, "is_job_running", lambda job_id: False)
    sched = sched_mod.GatewayScheduler(runner=object())
    spawned = []
    monkeypatch.setattr(sched, "_spawn", lambda job, session_id: spawned.append(session_id))
    job = SimpleNamespace(id="job_1", target="new", session_id="", delivery_session_id=lambda: "")

    out = sched.run_now(job)
    assert SESSION_ID_RE.fullmatch(out["session_id"]), out
    assert spawned == [out["session_id"]]
