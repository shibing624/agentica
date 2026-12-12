# -*- coding: utf-8 -*-
import json


def test_supervise_is_different_from_task_and_todos_and_persists(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.tools.supervise_tool import SuperviseTool

    agent = type("A", (), {"session_id": "s1", "user_id": "alice@example.com"})()
    tool = SuperviseTool()
    created = json.loads(tool.supervise(
        action="create",
        name="correction_learnability",
        goal="finish two-day experiment and draft",
        notify="exception",
        review_interval_seconds=3600,
        agent=agent,
    ))
    assert created["success"] is True
    tid = created["task"]["id"]
    assert "supervise" in tool.functions
    assert "task" not in tool.functions and "write_todos" not in tool.functions

    attached = json.loads(tool.supervise(action="attach", task_id=tid, monitor_id="term_83", kind="watch", agent=agent))
    assert attached["task"]["monitors"][0]["id"] == "term_83"

    listed = json.loads(SuperviseTool().supervise(action="list", agent=agent))
    assert [t["id"] for t in listed["tasks"]] == [tid]
    assert listed["tasks"][0]["session_id"] == "s1"


def test_supervision_store_deduplicates_events_and_enforces_done_filter(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.supervision.store import create_task, record_event, list_tasks

    task = create_task(name="long run", goal="finish", session_id="s", user_id="u")
    record_event(task.id, kind="resource_available", event_id="evt-1", user_id="u")
    again = record_event(task.id, kind="resource_available", event_id="evt-1", user_id="u")
    assert [e.id for e in again.events].count("evt-1") == 1
    record_event(task.id, kind="completed", user_id="u")
    assert list_tasks(user_id="u") == []
    assert list_tasks(user_id="u", include_done=True)[0].status == "completed"


def test_monitor_completion_does_not_finish_multi_monitor_task(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.supervision.store import create_task, attach_monitor, record_event, get_task

    task = create_task(name="multi", goal="finish both", session_id="s", user_id="u")
    attach_monitor(task.id, monitor_id="term_1", user_id="u")
    attach_monitor(task.id, monitor_id="term_2", user_id="u")
    record_event(task.id, kind="completed", monitor_id="term_1", event_id="done-1", user_id="u")
    assert get_task(task.id, "u").status == "running"
    for i in range(210):
        record_event(task.id, kind="progress", monitor_id="term_2", event_id=f"p-{i}", user_id="u")
    assert get_task(task.id, "u").monitor_status == {"term_1": "completed"}
    record_event(task.id, kind="completed", monitor_id="term_2", event_id="done-2", user_id="u")
    assert get_task(task.id, "u").status == "completed"


def test_session_filter_applies_before_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.supervision.store import create_task, list_tasks

    for i in range(6):
        create_task(name=f"other-{i}", goal="x", session_id="other", user_id="u")
    wanted = create_task(name="wanted", goal="x", session_id="s", user_id="u")
    assert [t.id for t in list_tasks(user_id="u", include_done=True, limit=1, session_id="s")] == [wanted.id]


def test_supervision_rejects_path_traversal_task_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.supervision.store import get_task, update_task

    assert get_task("../bad", "u") is None
    try:
        update_task("../bad", status="running", user_id="u")
    except ValueError:
        pass
    else:
        raise AssertionError("expected invalid task id")
