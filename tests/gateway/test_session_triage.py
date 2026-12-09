# -*- coding: utf-8 -*-
"""Tests for session triage sidecar metadata, catalog classification, and organize API."""

import time

import pytest

pytest.importorskip("agentica_gateway", reason="gateway package not installed")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agentica.session.catalog import LiveState, list_catalog
from agentica.session.log import SessionLog, iso_timestamp
from agentica_gateway import deps
from agentica_gateway.auth import Principal
from agentica_gateway.routes.chat import router as chat_router


def test_session_log_triage_lifecycle_and_auto_reactivation(tmp_path):
    base = tmp_path / "sessions"
    log = SessionLog(session_id="s1", base_dir=str(base))
    log.set_source("gateway")
    log.append("user", "Initial question")
    log.append("assistant", "Initial answer")

    # 1. Settle
    res = SessionLog.organize_session("s1", "settle", base_dir=str(base))
    assert res["settled"] is True
    assert res["settled_at"] is not None
    assert res["snoozed"] is False

    # 2. Appending a new turn automatically reactivates (clears settled_at)
    log.append("user", "Follow-up")
    entries = SessionLog.list_sessions(base_dir=str(base))
    assert len(entries) == 1
    assert entries[0]["settled_at"] is None
    assert entries[0]["snoozed_until"] is None

    # 3. Snooze into the future
    future_iso = iso_timestamp(time.time() + 3600)
    res_snooze = SessionLog.organize_session(
        "s1", "snooze", snoozed_until=future_iso, base_dir=str(base)
    )
    assert res_snooze["snoozed"] is True
    assert res_snooze["snoozed_until"] == future_iso
    assert res_snooze["settled"] is False

    # 4. Mark unread clears snooze and sets marked_unread
    res_unread = SessionLog.organize_session("s1", "mark_unread", base_dir=str(base))
    assert res_unread["marked_unread"] is True
    assert res_unread["snoozed"] is False
    assert res_unread["snoozed_until"] is None

    # 5. Mark read clears marked_unread
    res_read = SessionLog.organize_session("s1", "mark_read", base_dir=str(base))
    assert res_read["marked_unread"] is False
    assert res_read["last_read_at"] is not None


def test_catalog_triage_state_and_snooze_expiry(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    work = tmp_path / "repo"
    work.mkdir()

    def make_session(sid: str, text: str) -> SessionLog:
        slog = SessionLog(session_id=sid, work_dir=str(work), user_id="u1")
        slog.set_source("gateway")
        slog.append("user", text)
        slog.append("assistant", "done")
        return slog

    make_session("s_active", "Active task")
    s_settled = make_session("s_settled", "Settled task")
    s_settled.set_settled(True)

    now = 1_800_000_000.0
    s_snoozed = make_session("s_snoozed", "Snoozed task")
    s_snoozed.set_snoozed_until(iso_timestamp(now + 1800))

    s_expired = make_session("s_expired", "Expired snooze")
    s_expired.set_snoozed_until(iso_timestamp(now - 60))

    s_unread = make_session("s_unread", "Unread task")
    s_unread.set_last_read_at(iso_timestamp(now + 10))
    s_unread.set_marked_unread(True)

    s_needs = make_session("s_needs", "Waiting approval")
    s_needs.set_settled(True)  # live approval must override settled

    s_working = make_session("s_working", "Running now")
    s_working.set_snoozed_until(iso_timestamp(now + 1800))  # live run overrides snooze

    cat = list_catalog(
        user_id="u1",
        work_dir=str(work),
        scope="all",
        now=now,
        live=LiveState(
            running={"s_working", "s_needs"},
            pending_approvals={"s_needs": "execute"},
        ),
    )
    by_id = {r["session_id"]: r for r in cat.rows}

    assert by_id["s_active"]["triage_state"] == "active"
    assert by_id["s_settled"]["triage_state"] == "settled"
    assert by_id["s_settled"]["settled"] is True

    assert by_id["s_snoozed"]["triage_state"] == "snoozed"
    assert by_id["s_snoozed"]["snoozed"] is True

    # Expired snooze automatically returns to active
    assert by_id["s_expired"]["triage_state"] == "active"
    assert by_id["s_expired"]["snoozed"] is False

    # Manually marked unread lights up unread even if last_read_at >= last_timestamp
    assert by_id["s_unread"]["marked_unread"] is True
    assert by_id["s_unread"]["unread"] is True

    # Live work overrides settled / snoozed
    assert by_id["s_needs"]["triage_state"] == "needs_you"
    assert by_id["s_needs"]["settled"] is False
    assert by_id["s_working"]["triage_state"] == "working"
    assert by_id["s_working"]["snoozed"] is False


def test_organize_route_actions_and_validation(tmp_path):
    base = tmp_path / "sessions"
    log = SessionLog(session_id="s-route", base_dir=str(base))
    log.set_source("gateway")
    log.append("user", "Hello")

    class _StubService:
        def organize_session(self, session_id, action, *, snoozed_until=None, owner=None):
            return SessionLog.organize_session(
                session_id, action, snoozed_until=snoozed_until, base_dir=str(base)
            )

    app = FastAPI()

    @app.middleware("http")
    async def _attach_principal(request, call_next):
        request.state.principal = Principal(user_id="default", kind="token")
        return await call_next(request)

    app.include_router(chat_router)
    app.dependency_overrides[deps.get_agent_service] = lambda: _StubService()

    client = TestClient(app)

    r_settle = client.post("/api/sessions/s-route/organize", json={"action": "settle"})
    assert r_settle.status_code == 200
    assert r_settle.json()["settled"] is True

    future = iso_timestamp(time.time() + 7200)
    r_snooze = client.post(
        "/api/sessions/s-route/organize",
        json={"action": "snooze", "snoozed_until": future},
    )
    assert r_snooze.status_code == 200
    assert r_snooze.json()["snoozed"] is True
    assert r_snooze.json()["settled"] is False

    # Missing snoozed_until -> 400
    r_bad_snooze = client.post("/api/sessions/s-route/organize", json={"action": "snooze"})
    assert r_bad_snooze.status_code == 400

    # Unknown action -> 400
    r_unknown = client.post("/api/sessions/s-route/organize", json={"action": "teleport"})
    assert r_unknown.status_code == 400
