# -*- coding: utf-8 -*-
import asyncio
import json
import sys

import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")

from agentica_gateway.services.agent_service import AgentService
from agentica.supervision.store import create_task, get_task


def _run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=20))


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))


def test_gateway_ingests_watch_telemetry_without_waking_for_progress(tmp_path):
    calls = []

    async def handler(*args):
        calls.append(args)

    async def scenario():
        svc = AgentService(workspace_path=str(tmp_path / "ws"))
        svc.background_report_handler = handler
        await svc._ensure_initialized()
        registry = svc._background_registry("s1", "alice")
        task = create_task(name="long", goal="finish", session_id="s1", user_id="alice")
        item = registry.start(f"{sys.executable} -c 'import time; time.sleep(60)'", cwd=str(tmp_path), kind="watch", label="probe")
        rec = registry.records_dir / f"{item.id}.json"
        for _ in range(20):
            if rec.exists():
                break
            await asyncio.sleep(0.02)
        data = json.loads(rec.read_text())
        data["kind"] = "watch"
        data["watch_spec"] = {"done": "done", "progress": "progress", "structured": True}
        data["telemetry"] = {"events": [{"kind": "resource_available", "id": "gpu0", "at": 12.0}], "completed": 3}
        data["supervision_task_id"] = task.id
        rec.write_text(json.dumps(data), encoding="utf-8")
        for _ in range(40):
            current = get_task(task.id, "alice")
            if current and any(e.monitor_id for e in current.events):
                break
            await asyncio.sleep(0.05)
        svc.stop_all_background_jobs()
        return task.id

    task_id = _run(scenario())
    assert calls == []
    task = get_task(task_id, "alice")
    assert [e.kind for e in task.events if e.monitor_id] == ["resource_available"]


def test_gateway_still_reports_final_completion_after_supervision_ingest(tmp_path):
    calls = []

    async def handler(*args):
        calls.append(args)

    async def scenario():
        svc = AgentService(workspace_path=str(tmp_path / "ws"))
        svc.background_report_handler = handler
        await svc._ensure_initialized()
        registry = svc._background_registry("s1", "alice")
        task = create_task(name="long", goal="finish", session_id="s1", user_id="alice")
        item = registry.start(f"{sys.executable} -c 'import time; time.sleep(.2); print(" + '"done"' + ")'", cwd=str(tmp_path), kind="watch")
        rec = registry.records_dir / f"{item.id}.json"
        for _ in range(40):
            if rec.exists():
                data = json.loads(rec.read_text())
                data["kind"] = "watch"
                data["watch_spec"] = {"done": "done", "structured": True}
                data["supervision_task_id"] = task.id
                rec.write_text(json.dumps(data), encoding="utf-8")
                break
            await asyncio.sleep(0.02)
        for _ in range(80):
            if calls:
                break
            await asyncio.sleep(0.05)
        svc.stop_all_background_jobs()
        return task.id

    task_id = _run(scenario())
    assert calls and calls[0][0] == "s1"
    task = get_task(task_id, "alice")
    assert any(e.kind in {"completed", "failed"} for e in task.events)
