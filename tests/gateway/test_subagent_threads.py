"""Tests for persistent multi-turn subagent thread listing and detail APIs."""
from datetime import datetime, timedelta
import json

import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")

from fastapi.testclient import TestClient

from agentica.subagents.runtime import SubagentRegistry, SubagentRun
from agentica.subagents.session import Owner, SubagentSession
from agentica_gateway import deps, main
from agentica_gateway.services.agent_service import AgentService
from agentica_gateway.services.agent_service.subagents import SubagentFeed


def _write_multi_turn_session(tmp_path, session_id: str, owner_id: str, aid: str):
    owner = Owner(owner_id, str(tmp_path), session_id, str(tmp_path))
    child = SubagentRegistry._child_session_id(session_id, aid)
    session = SubagentSession(
        aid, owner, "worker", "gemini-4-neon", None, "main", 0, 200,
        child, str(tmp_path / "subagents" / f"{child}.jsonl"),
    )
    log = session.open_log()
    t0 = datetime(2026, 12, 27, 3, 0, 0)

    run1 = SubagentRun("r_turn1", "worker", "parent_1", "inspect bug", "inspect bug thoroughly", t0, agent_id=aid)
    session.begin(log, run1, [])
    log.append("user", "inspect bug thoroughly")
    log.append(
        "assistant",
        "Checking logs",
        reasoning_content="Start with failing test",
        tool_calls=[{
            "id": "c1",
            "type": "function",
            "function": {"name": "execute", "arguments": json.dumps({"command": "pytest -q"})},
        }],
    )
    log.append("tool", "1 failed", tool_call_id="c1", tool_name="execute", exit_code=1, elapsed_ms=320)
    log.append("assistant", "Found root cause in parser.py")
    run1.status = "completed"
    run1.ended_at = t0 + timedelta(seconds=10)
    run1.result = "Found root cause in parser.py"
    run1.tool_calls_summary = [{"name": "execute", "info": "pytest -q"}]
    run1.token_usage = {"input_tokens": 1200, "output_tokens": 300}
    run1.finish_log(log)

    t1 = t0 + timedelta(seconds=30)
    run2 = SubagentRun(
        "r_turn2", "worker", "parent_2", "fix it", "apply the minimal fix", t1,
        agent_id=aid, continued_from="r_turn1",
    )
    session.begin(log, run2, [])
    log.append("user", "apply the minimal fix")
    log.append("user", "also add a regression test")
    log.append(
        "assistant",
        "Applying patch",
        tool_calls=[{
            "id": "c2",
            "type": "function",
            "function": {"name": "edit_file", "arguments": json.dumps({"file_path": "parser.py"})},
        }],
    )
    log.append("tool", "patched", tool_call_id="c2", tool_name="edit_file", diff="--- a/parser.py\n+++ b/parser.py")
    run2.status = "completed"
    run2.ended_at = t1 + timedelta(seconds=8)
    run2.result = "Patched and verified"
    run2.tool_calls_summary = [{"name": "edit_file", "info": "parser.py"}]
    run2.token_usage = {"input_tokens": 900, "output_tokens": 200}
    run2.finish_log(log)
    return session


def test_list_and_load_multi_turn_subagent_threads(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    monkeypatch.setattr(svc, "_locate_session", lambda sid, owner: (str(tmp_path), str(tmp_path)))

    aid = "sa_" + "1" * 16
    session = _write_multi_turn_session(tmp_path, "chat_1", "alice", aid)

    threads = svc.list_subagent_threads("chat_1", "alice")
    assert len(threads) == 1
    row = threads[0]
    assert row["agent_id"] == aid
    assert row["child_session_id"] == session.child_session_id
    assert row["run_count"] == 2
    assert row["tool_count"] == 2
    assert row["total_tokens"] == 2600
    assert row["live"] is False
    assert row["status"] == "completed"
    assert [r["run_id"] for r in row["runs"]] == ["r_turn1", "r_turn2"]
    assert row["runs"][0]["continued_by_run_id"] == "r_turn2"

    detail = svc.subagent_thread("chat_1", "alice", aid)
    assert detail is not None
    assert len(detail["turns"]) == 2
    turn1, turn2 = detail["turns"]
    assert turn1["run_id"] == "r_turn1"
    assert turn1["continued_by_run_id"] == "r_turn2"
    assert [i["kind"] for i in turn1["items"]] == ["thinking", "assistant", "tool", "assistant"]
    assert turn1["items"][2]["result"] == "1 failed"
    assert turn1["items"][2]["exit_code"] == 1
    assert turn1["items"][2]["elapsed_ms"] == 320

    assert turn2["run_id"] == "r_turn2"
    assert turn2["continued_from"] == "r_turn1"
    assert [i["kind"] for i in turn2["items"]] == ["input", "assistant", "tool"]
    assert turn2["items"][0]["text"] == "also add a regression test"
    assert turn2["items"][2]["diff"].startswith("--- a/parser.py")

    # Single-run trace keeps its existing contract (no mid-turn input items).
    trace = svc.subagent_trace("chat_1", "alice", aid, "r_turn2")
    assert trace is not None
    assert [i["kind"] for i in trace["items"]] == ["assistant", "tool"]

    # Invalid / missing ids return None.
    assert svc.subagent_thread("chat_1", "alice", "bad-id") is None
    assert svc.subagent_thread("chat_1", "alice", "sa_" + "f" * 16) is None


@pytest.mark.asyncio
async def test_live_feed_overlay_and_orphan_running_is_not_live(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    monkeypatch.setattr(svc, "_locate_session", lambda sid, owner: (str(tmp_path), str(tmp_path)))

    aid_done = "sa_" + "a" * 16
    _write_multi_turn_session(tmp_path, "chat_2", "alice", aid_done)

    # Orphaned crashed run on disk without subagent.end must NOT report live=True.
    aid_orphan = "sa_" + "c" * 16
    owner = Owner("alice", str(tmp_path), "chat_2", str(tmp_path))
    child = SubagentRegistry._child_session_id("chat_2", aid_orphan)
    orphan_sess = SubagentSession(
        aid_orphan, owner, "explore", "glm-5.3", None, "auxiliary", 60, 20,
        child, str(tmp_path / "subagents" / f"{child}.jsonl"),
    )
    olog = orphan_sess.open_log()
    orphan_sess.begin(
        olog,
        SubagentRun("r_orphan", "explore", "p", "hang", "hang", datetime(2026, 12, 27, 2, 0, 0), agent_id=aid_orphan),
        [],
    )

    # Fresh live run only in SubagentFeed (not yet flushed to disk).
    aid_live = "sa_" + "d" * 16
    feed = SubagentFeed(svc, "chat_2", "alice")
    feed.runs["r_live_1"] = {
        "agent_id": aid_live,
        "run_id": "r_live_1",
        "parent_run_id": "parent_live",
        "subagent_type": "code",
        "model_id": "gemini-4-neon",
        "label": "analyze live",
        "task": "analyze live diff",
        "status": "running",
        "tool_count": 1,
        "started_ms": 1_800_000_000_000,
        "updated_us": 1_800_000_000_000_000,
        "activity": [{"kind": "tool", "call_id": "call_live", "name": "grep", "info": "foo", "status": "running"}],
    }
    svc._subagent_feeds[svc._sk("chat_2", "alice")] = feed

    threads = svc.list_subagent_threads("chat_2", "alice")
    assert threads[0]["agent_id"] == aid_live
    assert threads[0]["live"] is True
    by_id = {t["agent_id"]: t for t in threads}
    assert by_id[aid_orphan]["live"] is False
    assert by_id[aid_orphan]["status"] == "interrupted"
    assert by_id[aid_done]["live"] is False

    live_detail = svc.subagent_thread("chat_2", "alice", aid_live)
    assert live_detail is not None
    assert live_detail["live"] is True
    assert live_detail["turns"][0]["items"][0]["name"] == "grep"
    assert live_detail["turns"][0]["items"][0]["status"] == "running"

    orphan_detail = svc.subagent_thread("chat_2", "alice", aid_orphan)
    assert orphan_detail is not None
    assert orphan_detail["live"] is False
    assert orphan_detail["status"] == "interrupted"
    assert orphan_detail["turns"][0]["status"] == "interrupted"


def test_subagent_thread_http_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    monkeypatch.setattr(svc, "_locate_session", lambda sid, owner: (str(tmp_path), str(tmp_path)))
    aid = "sa_" + "2" * 16
    _write_multi_turn_session(tmp_path, "chat_http", "default", aid)

    prev = main.app.dependency_overrides.get(deps.get_agent_service)
    main.app.dependency_overrides[deps.get_agent_service] = lambda: svc
    try:
        client = TestClient(main.app)

        res_list = client.get("/api/sessions/chat_http/subagents")
        assert res_list.status_code == 200
        data = res_list.json()
        assert len(data["subagents"]) == 1
        assert data["subagents"][0]["agent_id"] == aid
        assert data["subagents"][0]["run_count"] == 2

        res_detail = client.get(f"/api/sessions/chat_http/subagents/{aid}")
        assert res_detail.status_code == 200
        detail = res_detail.json()
        assert detail["agent_id"] == aid
        assert len(detail["turns"]) == 2

        res_missing = client.get("/api/sessions/chat_http/subagents/sa_" + "9" * 16)
        assert res_missing.status_code == 404
    finally:
        if prev is None:
            main.app.dependency_overrides.pop(deps.get_agent_service, None)
        else:
            main.app.dependency_overrides[deps.get_agent_service] = prev
