# -*- coding: utf-8 -*-
import json
import time

import pytest


def _record(path, **overrides):
    data = {
        "id": "term_1",
        "num": 1,
        "kind": "watch",
        "pid": 0,
        "owner_pid": 0,
        "session_id": "s1",
        "user_id": "u",
        "label": "watch",
        "command": "agentica watch --done done",
        "cwd": "",
        "log_path": "",
        "started_at": 1.0,
        "finished_at": time.time(),
        "returncode": 0,
        "delivered_at": None,
        "delivery_attempts": 0,
        "watch_spec": {"done": "done", "structured": True},
        "sandbox_policy": None,
    }
    data.update(overrides)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_live_watch_views_use_handoff_without_leaking_probe_or_mutating_record(tmp_path, monkeypatch):
    import os
    from agentica.tools import background_processes as bp
    from agentica.supervision.store import create_task, get_task

    monkeypatch.setenv('AGENTICA_HOME', str(tmp_path / 'home'))
    task = create_task(name='run', goal='finish', session_id='s1', user_id='u')
    handoff = tmp_path / 'handoff'
    stats = {'completed': 0, 'total': 30, 'eta_seconds': 65, 'health': 'stalled', 'heartbeat': 123}
    handoff.write_text(json.dumps({'done': 'private', 'telemetry': {
        **stats, 'metrics': {'private': 5}, 'events': [{'kind': 'stalled', 'id': 'one'}],
    }}))
    path = tmp_path / 'term_1.json'
    _record(path, pid=os.getpid(), finished_at=None, returncode=None, watch_spec_path=str(handoff),
            supervision_task_id=task.id)
    original = path.read_bytes()
    registry = bp.BackgroundProcessRegistry(session_id='s1', records_dir=tmp_path)
    registry._items['term_1'] = bp.BackgroundProcess(
        'term_1', 1, type('Process', (), {'pid': os.getpid()})(), 'watch', None, '', 1,
        kind='watch', watch_spec_path=str(handoff),
    )
    for source in (None, registry):
        view, = bp.load_session_job_views(tmp_path, source)
        assert view['telemetry'] == stats
    bp.ingest_supervision_records(tmp_path, owner='u')
    bp.ingest_supervision_records(tmp_path, owner='u')
    assert [e.kind for e in get_task(task.id, 'u').events] == ['created', 'stalled']
    assert path.read_bytes() == original and handoff.exists()


def test_running_supervision_events_are_ingested_without_terminal_report(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    from agentica.supervision.store import create_task, get_task
    from agentica.tools.background_processes import ingest_supervision_record

    task = create_task(name="run", goal="finish", session_id="s1", user_id="u")
    rec = {
        "id": "term_1",
        "supervision_task_id": task.id,
        "telemetry": {"events": [{"kind": "resource_available", "id": "gpu", "at": 1.5}]},
    }
    assert ingest_supervision_record(rec, owner="u") is True
    assert [e.kind for e in get_task(task.id, "u").events if e.monitor_id] == ["resource_available"]


def test_deliver_undelivered_jobs_reports_terminal_supervised_job(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    from agentica.supervision.store import create_task, get_task
    from agentica.tools.background_processes import deliver_undelivered_jobs

    task = create_task(name="run", goal="finish", session_id="s1", user_id="u")
    log = tmp_path / "run.log"
    log.write_text("$ cmd\n\nfinished\n", encoding="utf-8")
    rec = tmp_path / "term_1.json"
    _record(
        rec,
        supervision_task_id=task.id,
        log_path=str(log),
        telemetry={"events": [{"kind": "resource_available", "id": "gpu", "at": 1.5}]},
    )
    seen = []
    assert deliver_undelivered_jobs(tmp_path, lambda _rec, report: seen.append(report), owner="u") == 1
    assert seen and "finished" in seen[0]
    kinds = [e.kind for e in get_task(task.id, "u").events if e.monitor_id]
    assert kinds == ["resource_available", "completed"]


def test_tag_supervision_record_links_attach_to_background_record(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("AGENTICA_HOME", str(home))
    from agentica.supervision.store import create_task
    from agentica.tools.background_processes import _background_root, tag_supervision_record

    task = create_task(name="run", goal="finish", session_id="s1", user_id="u")
    records = _background_root(str(tmp_path), "u").parent / "s1" / "background"
    records.mkdir(parents=True)
    rec = records / "term_9.json"
    _record(rec, id="term_9", finished_at=None, returncode=None)
    assert tag_supervision_record(session_id="s1", monitor_id="term_9", task_id=task.id, user_id="u") is True
    assert json.loads(rec.read_text())["supervision_task_id"] == task.id


def test_corrupt_supervision_store_does_not_raise_from_ingest(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    from agentica.tools.background_processes import ingest_supervision_records
    root = tmp_path / "records"
    root.mkdir()
    rec = root / "term_1.json"
    _record(rec, supervision_task_id="sv_aaaaaaaaaaaa", finished_at=None, returncode=None)
    task_dir = tmp_path / "home" / "supervision" / "u"
    task_dir.mkdir(parents=True)
    (task_dir / "sv_aaaaaaaaaaaa.json").write_text('{"id":"sv_aaaaaaaaaaaa","name":"x","goal":"g","created_at_ms":"bad"}', encoding="utf-8")
    ingest_supervision_records(root, owner="u")


def test_ingest_failure_does_not_block_delivery(tmp_path, monkeypatch):
    from agentica.tools import background_processes as bp

    log = tmp_path / "run.log"
    log.write_text("$ cmd\n\nfinished\n", encoding="utf-8")
    rec = tmp_path / "term_1.json"
    _record(rec, log_path=str(log), supervision_task_id="sv_badbadbadbad")
    monkeypatch.setattr(bp, "ingest_supervision_record", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))
    seen = []
    assert bp.deliver_undelivered_jobs(tmp_path, lambda _rec, report: seen.append(report), owner="u") == 1
    assert seen and "finished" in seen[0]


@pytest.mark.parametrize(('code', 'status', 'detail'), [
    (0, 'completed', 'exit 0'), (1, 'failed', 'exit 1'), (139, 'failed', 'exit 139'),
    (-11, 'failed', 'SIGSEGV'), (-15, 'stopped', 'SIGTERM'), (143, 'stopped', 'SIGTERM'),
    (-2, 'stopped', 'SIGINT'), (130, 'stopped', 'SIGINT'),
    (-9, 'killed', 'SIGKILL'), (137, 'killed', 'SIGKILL'), (124, 'failed', 'exit 124'),
])
def test_terminal_outcome_matches_job_view_and_history(tmp_path, monkeypatch, code, status, detail):
    from agentica.supervision.store import attach_monitor, create_task, get_task, list_tasks
    from agentica.tools import background_processes as bp

    monkeypatch.setenv('AGENTICA_HOME', str(tmp_path / 'home'))
    task = create_task(name='run', goal='finish', session_id='s1', user_id='u')
    attach_monitor(task.id, monitor_id='term_1', user_id='u')
    path = tmp_path / 'term_1.json'
    _record(path, returncode=code, watch_outcome='finished', supervision_task_id=task.id)
    bp.ingest_supervision_records(tmp_path)
    bp.ingest_supervision_records(tmp_path)
    task = get_task(task.id, 'u')
    view, = bp.load_session_job_views(tmp_path, None)
    assert view['status'] == task.monitor_status['term_1'] == task.status == status
    assert view['exit_code'] == code
    assert not list_tasks(user_id='u')
    assert len(task.events) == 3
    event = task.events[-1]
    assert event.kind == status and event.payload['exit_code'] == code
    assert detail in event.summary


def test_stop_request_overrides_sigkill_but_not_another_monitors_failure(tmp_path, monkeypatch):
    from agentica.supervision.store import attach_monitor, create_task, get_task
    from agentica.tools.background_processes import ingest_supervision_record

    monkeypatch.setenv('AGENTICA_HOME', str(tmp_path))
    task = create_task(name='run', goal='finish', session_id='s1', user_id='u')
    for mid in ('term_1', 'term_2'):
        attach_monitor(task.id, monitor_id=mid, kind='command', user_id='u')
    rec = dict(kind='command', user_id='u', supervision_task_id=task.id, finished_at=1.0)
    ingest_supervision_record(dict(rec, id='term_1', returncode=-9, stop_requested=True))
    assert get_task(task.id, 'u').status == 'running'
    ingest_supervision_record(dict(rec, id='term_2', returncode=2))
    task = get_task(task.id, 'u')
    assert task.status == 'failed'
    assert task.monitor_status == {'term_1': 'stopped', 'term_2': 'failed'}
    assert task.events[-2].payload['exit_code'] == -9


@pytest.mark.parametrize(('code', 'outcome', 'kind'), [(124, 'unknown', 'result_unknown'),
                                                     (-15, '', 'stopped'), (-9, '', 'killed')])
def test_losing_the_observer_is_not_a_remote_job_result(tmp_path, monkeypatch, code, outcome, kind):
    from agentica.supervision.store import attach_monitor, create_task, get_task
    from agentica.tools.background_processes import ingest_supervision_record

    monkeypatch.setenv('AGENTICA_HOME', str(tmp_path))
    task = create_task(name='run', goal='finish', session_id='s1', user_id='u')
    attach_monitor(task.id, monitor_id='term_1', user_id='u')
    ingest_supervision_record(dict(id='term_1', kind='watch', user_id='u', supervision_task_id=task.id,
                                   finished_at=1.0, returncode=code, watch_outcome=outcome))
    task = get_task(task.id, 'u')
    assert task.events[-1].kind == kind
    assert task.status == ('running' if outcome == 'unknown' else 'paused')


def test_watch_lost_and_stopped_do_not_mark_task_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    from agentica.supervision.store import create_task, attach_monitor, get_task
    from agentica.tools.background_processes import ingest_supervision_record

    task = create_task(name="run", goal="finish", session_id="s1", user_id="u")
    attach_monitor(task.id, monitor_id="term_1", user_id="u")
    ingest_supervision_record({"id": "term_1", "user_id": "u", "supervision_task_id": task.id,
                               "finished_at": 1.0, "returncode": 75, "watch_outcome": "lost"})
    assert get_task(task.id, "u").status == "running"
    ingest_supervision_record({"id": "term_1", "user_id": "u", "supervision_task_id": task.id,
                               "finished_at": 2.0, "returncode": None, "stop_requested": True})
    assert get_task(task.id, "u").status == "paused"


@pytest.mark.parametrize(('terminal_code', 'expected_status'), [
    (0, 'completed'),
    (-9, 'killed'),
    (-15, 'stopped'),
])
def test_stopping_watch_observer_does_not_leave_terminated_task_paused(tmp_path, monkeypatch, terminal_code, expected_status):
    """Issue 6: observer_only paused monitor must not override completed/killed/stopped job status."""
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    from agentica.supervision.store import TERMINAL_STATUSES, attach_monitor, create_task, get_task
    from agentica.tools.background_processes import ingest_supervision_record
    from agentica.tools.supervise_cli import main as supervise_main

    task = create_task(name="run", goal="finish", session_id="s1", user_id="u")
    attach_monitor(task.id, monitor_id="term_1", kind="command", user_id="u")
    attach_monitor(task.id, monitor_id="term_2", kind="watch", user_id="u")
    ingest_supervision_record({
        "id": "term_1", "kind": "command", "user_id": "u", "supervision_task_id": task.id,
        "finished_at": 1.0, "returncode": terminal_code,
    })
    ingest_supervision_record({
        "id": "term_2", "kind": "watch", "user_id": "u", "supervision_task_id": task.id,
        "finished_at": 2.0, "returncode": -15, "stop_requested": True,
    })
    updated = get_task(task.id, "u")
    assert updated.status == expected_status
    assert updated.status in TERMINAL_STATUSES
    assert supervise_main(["done", task.id, "--user", "u"]) == 0


def test_watch_telemetry_blocked_event_marks_task_blocked(tmp_path, monkeypatch):
    """Issue 7: telemetry blocked event (with monitor_id) must persist task.status == 'blocked'."""
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    from agentica.supervision.store import attach_monitor, create_task, get_task, record_event
    from agentica.tools.background_processes import ingest_supervision_record

    task = create_task(name="run", goal="finish", session_id="s1", user_id="u")
    attach_monitor(task.id, monitor_id="term_1", kind="watch", user_id="u")
    ingest_supervision_record({
        "id": "term_1",
        "kind": "watch",
        "user_id": "u",
        "supervision_task_id": task.id,
        "telemetry": {"events": [{"kind": "blocked", "id": "b1", "at": 10.0}]},
    })
    assert get_task(task.id, "u").status == "blocked"
    for i in range(205):
        record_event(task.id, kind="progress", monitor_id="term_1", summary=f"step {i}", user_id="u")
    assert get_task(task.id, "u").status == "blocked"
