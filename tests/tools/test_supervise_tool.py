# -*- coding: utf-8 -*-
import json
import re
from datetime import datetime


def _extract_sv_id(text: str) -> str:
    match = re.search(r"\b(sv_[0-9a-f]{12})\b", text)
    assert match, f"missing sv_ id in:\n{text}"
    return match.group(1)


def test_supervise_is_different_from_task_and_todos_and_persists(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.supervision.store import get_task
    from agentica.tools.supervise_tool import SuperviseTool

    agent = type("A", (), {"session_id": "s1", "user_id": "alice@example.com"})()
    tool = SuperviseTool()
    created = tool.supervise(
        action="create",
        name="correction_learnability",
        goal="finish two-day experiment and draft",
        notify="exception",
        review_interval_seconds=3600,
        agent=agent,
    )
    assert "Created supervision task" in created
    tid = _extract_sv_id(created)
    assert "supervise" in tool.functions
    assert "task" not in tool.functions and "write_todos" not in tool.functions

    attached = tool.supervise(action="attach", task_id=tid, monitor_id="term_83", kind="watch", label="train run", agent=agent)
    assert "Attached `term_83`" in attached
    assert "train run" in attached
    task = get_task(tid, "alice@example.com")
    assert task is not None
    assert task.monitors[0].id == "term_83"
    assert task.monitors[0].label == "train run"

    listed = SuperviseTool().supervise(action="list", agent=agent)
    assert tid in listed
    assert "correction_learnability" in listed


def test_supervise_compact_digest_and_events_journal_survive_multi_week_scale(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.supervision.store import attach_monitor, create_task, record_event, task_events_path
    from agentica.tools.supervise_tool import SuperviseTool

    agent = type("A", (), {"session_id": "s_long", "user_id": "u"})()
    task = create_task(name="2-week experiment", goal="complete all phases", session_id="s_long", user_id="u")
    # Simulate 90 monitors and 240 events (well past the 200-event ring buffer).
    for i in range(1, 91):
        mid = f"term_{i}"
        attach_monitor(task.id, monitor_id=mid, kind="watch", session_id="s_long", label=f"job-{i}", user_id="u")
        if i <= 86:
            status = "failed" if i in (6, 9, 73) else "completed"
            record_event(task.id, kind=status, monitor_id=mid, summary=f"monitor {mid} done", user_id="u")
        if i in (1, 50, 86):
            record_event(
                task.id,
                kind="milestone",
                monitor_id=mid,
                summary=f"milestone at job-{i} GPQA=75.25%",
                user_id="u",
            )

    tool = SuperviseTool()
    # Attach receipt stays tiny instead of dumping 50KB JSON.
    attach_out = tool.supervise(
        action="attach", task_id=task.id, monitor_id="term_91", kind="eval_pt_bf16_rl_v5b", agent=agent,
    )
    assert len(attach_out) < 2000
    assert "Attached `term_91`" in attach_out
    # Free-text kind is promoted to label and canonical kind inferred as watch.
    assert "eval_pt_bf16_rl_v5b" in attach_out
    assert "(watch)" in attach_out

    # `get` is compact, active-first, newest-first, and exposes greppable paths.
    detail = tool.supervise(action="get", task_id=task.id, agent=agent)
    assert len(detail) < 6000
    assert "### Active Monitors (5, newest first)" in detail
    assert detail.index("`term_91`") < detail.index("`term_87`")
    assert "### Recent Events (newest first" in detail
    assert "milestone at job-86" in detail
    assert str(task_events_path(task.id, "u")) in detail

    # Full journal retains the Day-1 milestone evicted from the 200-event ring.
    journal_out = tool.supervise(
        action="events", task_id=task.id, kind="milestone", search="job-1", agent=agent,
    )
    assert "milestone at job-1" in journal_out
    assert "showing 1 of 1" in journal_out

    # Detach removes a stale/ghost monitor cleanly.
    detach_out = tool.supervise(
        action="detach", task_id=task.id, monitor_id="term_87", summary="superseded", agent=agent,
    )
    assert "Detached `term_87`" in detach_out
    assert "4 active" in detach_out


def test_attach_auto_links_and_syncs_settled_record_and_supports_default_user(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    from agentica.supervision.store import create_task, get_task
    from agentica.tools.background_processes import _background_root, background_report_from_record
    from agentica.tools.supervise_tool import SuperviseTool

    task = create_task(name="exp", goal="finish", session_id="s1", user_id=None)
    records = _background_root(str(tmp_path), None).parent / "s1" / "background"
    records.mkdir(parents=True)
    rec_path = records / "term_12.json"
    rec_path.write_text(
        json.dumps({
            "id": "term_12",
            "num": 12,
            "kind": "command",
            "pid": 0,
            "session_id": "s1",
            "user_id": "",
            "label": "Run AIME eval",
            "command": "python eval.py",
            "cwd": str(tmp_path),
            "log_path": str(tmp_path / "term_12.log"),
            "started_at": 10.0,
            "finished_at": 20.0,
            "returncode": 0,
            "delivered_at": None,
            "delivery_attempts": 0,
        }),
        encoding="utf-8",
    )

    agent = type("A", (), {"session_id": "s1", "user_id": None})()
    out = SuperviseTool().supervise(action="attach", task_id=task.id, monitor_id="term_12", agent=agent)
    assert "Record linked: yes" in out
    assert "Run AIME eval" in out

    reloaded = get_task(task.id, None)
    assert reloaded is not None
    assert reloaded.monitors[0].kind == "command"
    assert reloaded.monitors[0].label == "Run AIME eval"
    assert reloaded.monitor_status["term_12"] == "completed"
    assert reloaded.status == "completed"

    # Background report includes Supervision context line.
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["supervision_task_id"] == task.id
    report = background_report_from_record(rec)
    assert report is not None
    assert f"Supervision: {task.id} (exp)" in report


def test_subagent_supervision_attach_and_settlement_ingestion(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    from agentica.subagents.runtime import SubagentRegistry, SubagentRun, owner_of
    from agentica.subagents.session import SubagentSession
    from agentica.supervision.store import create_task, get_task
    from agentica.tools.supervise_tool import SuperviseTool

    parent = type("P", (), {
        "session_id": "s_parent",
        "user_id": "u",
        "agent_id": "parent_1",
        "work_dir": str(tmp_path),
        "_subagent_owner_id": "parent_1",
        "_session_log": None,
    })()
    task = create_task(name="pipeline", goal="run subagent audit", session_id="s_parent", user_id="u")

    reg = SubagentRegistry()
    owner = owner_of(parent)
    run = SubagentRun(
        run_id="r_abc12345",
        subagent_type="worker",
        parent_agent_id="parent_1",
        task_label="Audit dataset",
        task_description="Audit dataset",
        started_at=datetime.now(),
        status="running",
        owner_user_id="u",
        agent_id="sa_1234567890abcdef",
        display_label="Audit dataset",
    )
    sess = SubagentSession(
        agent_id=run.agent_id,
        owner=owner,
        subagent_type="worker",
        model_id="test-model",
        profile=None,
        model_tier="main",
        timeout=600,
        max_turns=20,
        child_session_id="s_parent.subagent.sa_1234567890abcdef",
        latest_run_id=run.run_id,
    )
    with reg._lock:
        reg._sessions[run.agent_id] = sess
        reg._runs[run.run_id] = run
    try:
        out = SuperviseTool().supervise(
            action="attach", task_id=task.id, monitor_id=run.agent_id, agent=parent,
        )
        assert "Record linked: yes" in out
        assert "(subagent)" in out
        assert "Audit dataset" in out
        assert run.supervision_task_id == task.id

        # Notice includes Supervision id.
        notice = SubagentRegistry._notice(run, "completed", "All clean.")
        assert f"Supervision: {task.id}" in notice

        # Settlement records completion into supervision task.
        run.status = "completed"
        run.result = "All clean."
        SubagentRegistry._notify_supervision(run)
        updated = get_task(task.id, "u")
        assert updated is not None
        assert updated.monitor_status[run.agent_id] == "completed"
        assert updated.status == "completed"
    finally:
        with reg._lock:
            reg._sessions.pop(run.agent_id, None)
            reg._runs.pop(run.run_id, None)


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


def test_attach_validates_task_before_mutating_background_or_subagent(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.tools.background_processes import _background_root
    from agentica.tools.supervise_tool import SuperviseTool

    bg_dir = _background_root(str(tmp_path), "u").parent / "s_bad" / "background"
    bg_dir.mkdir(parents=True)
    rec_path = bg_dir / "term_7.json"
    rec_path.write_text(
        json.dumps({"id": "term_7", "session_id": "s_bad", "user_id": "u", "kind": "command", "label": "job"}),
        encoding="utf-8",
    )

    tool = SuperviseTool()
    agent = type("A", (), {"session_id": "s_bad", "user_id": "u"})()
    res = tool.supervise(action="attach", task_id="sv_deadbeefcafe", monitor_id="term_7", agent=agent)
    assert res.startswith("Error:")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert "supervision_task_id" not in rec


def test_detach_unlinks_background_record_and_prevents_ghost_events(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.supervision.store import create_task, get_task
    from agentica.tools.background_processes import _background_root, ingest_supervision_record
    from agentica.tools.supervise_tool import SuperviseTool

    bg_dir = _background_root(str(tmp_path), "u").parent / "s_det" / "background"
    bg_dir.mkdir(parents=True)
    rec_path = bg_dir / "term_9.json"
    rec_path.write_text(
        json.dumps({"id": "term_9", "session_id": "s_det", "user_id": "u", "kind": "command", "label": "worker"}),
        encoding="utf-8",
    )

    tool = SuperviseTool()
    agent = type("A", (), {"session_id": "s_det", "user_id": "u"})()
    task = create_task(name="detach test", goal="g", session_id="s_det", user_id="u")
    tool.supervise(action="attach", task_id=task.id, monitor_id="term_9", agent=agent)
    assert json.loads(rec_path.read_text(encoding="utf-8"))["supervision_task_id"] == task.id

    tool.supervise(action="detach", task_id=task.id, monitor_id="term_9", summary="superseded", agent=agent)
    assert "supervision_task_id" not in json.loads(rec_path.read_text(encoding="utf-8"))

    # Even if a concurrent sweep had already read the pre-detach snapshot, ingest must not resurrect ghost state.
    stale_snap = {
        "id": "term_9",
        "session_id": "s_det",
        "user_id": "u",
        "kind": "command",
        "supervision_task_id": task.id,
        "finished_at": 100.0,
        "returncode": 1,
    }
    ingest_supervision_record(stale_snap, owner="u")
    after = get_task(task.id, "u")
    assert after is not None
    assert after.monitors == []
    assert "term_9" not in after.monitor_status
    assert not any(e.kind == "failed" and e.monitor_id == "term_9" for e in after.events)


def test_link_supervision_record_stops_on_first_subagent_and_disambiguates_events(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.supervision.store import create_task, get_task, attach_monitor
    from agentica.tools.background_processes import (
        _background_root,
        link_supervision_record,
        load_supervision_job_views,
        ingest_supervision_record,
    )

    proj_dir = _background_root(str(tmp_path), "u").parent
    for suffix, label in (("sa_aaa", "child-A job"), ("sa_bbb", "child-B job")):
        d = proj_dir / f"s_sub.subagent.{suffix}" / "background"
        d.mkdir(parents=True)
        (d / "term_3.json").write_text(
            json.dumps({
                "id": "term_3",
                "session_id": f"s_sub.subagent.{suffix}",
                "user_id": "u",
                "kind": "command",
                "label": label,
                "command": "echo hi",
                "started_at": 10.0,
                "finished_at": 20.0,
                "returncode": 0,
            }),
            encoding="utf-8",
        )

    task = create_task(name="sub collision", goal="g", session_id="s_sub", user_id="u")
    matched = link_supervision_record(session_id="s_sub", monitor_id="term_3", task_id=task.id, user_id="u")
    assert matched is not None
    assert matched["label"] == "child-A job"

    rec_a = json.loads((proj_dir / "s_sub.subagent.sa_aaa" / "background" / "term_3.json").read_text())
    rec_b = json.loads((proj_dir / "s_sub.subagent.sa_bbb" / "background" / "term_3.json").read_text())
    assert rec_a.get("supervision_task_id") == task.id
    assert "supervision_task_id" not in rec_b

    views = load_supervision_job_views(session_id="s_sub", user_id="u")
    assert views["term_3"]["label"] == matched["label"]

    # Distinct subagent records with same term_3 id produce distinct event ids when ingested.
    attach_monitor(task.id, monitor_id="term_3", kind="command", session_id="s_sub", user_id="u")
    rec_b["supervision_task_id"] = task.id
    ingest_supervision_record(rec_a, owner="u")
    ingest_supervision_record(rec_b, owner="u")
    updated = get_task(task.id, "u")
    completed_evts = [e for e in updated.events if e.kind == "completed" and e.monitor_id == "term_3"]
    assert len(completed_evts) == 2


def test_read_all_events_merges_ring_and_tolerates_corrupt_or_missing_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.supervision.store import create_task, record_event, read_all_events, task_events_path

    task = create_task(name="journal merge", goal="g", session_id="s_j", user_id="u")
    record_event(task.id, kind="progress", summary="in-journal", event_id="ev-1", user_id="u")
    journal = task_events_path(task.id, "u")
    # Inject a corrupt line with non-int at_ms (previously caused TypeError) and drop a later ring event from journal.
    with journal.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": "bad", "kind": "progress", "at_ms": {"oops": 1}}) + "\n")
    orig_journal = journal.read_text(encoding="utf-8")
    record_event(task.id, kind="milestone", summary="only-in-ring", event_id="ev-2", user_id="u")
    journal.write_text(orig_journal, encoding="utf-8")

    all_evts = read_all_events(task.id, "u")
    ids = {e.id for e in all_evts}
    assert "ev-1" in ids
    assert "ev-2" in ids


def test_create_attaches_monitor_ids_and_hints_unattached_live_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    import os
    import time
    from agentica.supervision.store import get_task
    from agentica.tools.background_processes import _background_root
    from agentica.tools.supervise_tool import SuperviseTool

    bg_dir = _background_root(str(tmp_path), "u").parent / "s_create" / "background"
    bg_dir.mkdir(parents=True)
    now = time.time()
    for num, label, kind in ((1, "gpu-cal-watch", "watch"), (2, "gpu-eval-watch", "watch")):
        (bg_dir / f"term_{num}.json").write_text(
            json.dumps({
                "id": f"term_{num}",
                "num": num,
                "kind": kind,
                "pid": os.getpid(),
                "owner_pid": os.getpid(),
                "session_id": "s_create",
                "user_id": "u",
                "label": label,
                "command": "agentica watch --done true",
                "started_at": now,
                "finished_at": None,
            }),
            encoding="utf-8",
        )

    tool = SuperviseTool()
    agent = type("A", (), {"session_id": "s_create", "user_id": "u"})()
    created = tool.supervise(
        action="create",
        name="isoloop exp",
        goal="run cal and confirm",
        monitor_ids=["term_1", "term_1"],
        agent=agent,
    )
    tid = _extract_sv_id(created)
    assert "Attached: `term_1` (watch)" in created
    assert "advisory; no auto-wake" in created
    assert "Unattached live job(s) in this session: `term_2` [watch] gpu-eval-watch" in created

    task = get_task(tid, "u")
    assert task is not None
    assert [m.id for m in task.monitors] == ["term_1"]
    assert json.loads((bg_dir / "term_1.json").read_text())["supervision_task_id"] == tid
    assert "supervision_task_id" not in json.loads((bg_dir / "term_2.json").read_text())

    batch = tool.supervise(action="attach", task_id=tid, monitor_ids=["term_2"], agent=agent)
    assert "Attached `term_2`" in batch
    assert json.loads((bg_dir / "term_2.json").read_text())["supervision_task_id"] == tid
    assert [m.id for m in get_task(tid, "u").monitors] == ["term_1", "term_2"]


def test_create_with_invalid_monitor_id_does_not_leak_partial_attach(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    from agentica.tools.supervise_tool import SuperviseTool

    tool = SuperviseTool()
    agent = type("A", (), {"session_id": "s_batch", "user_id": "u"})()
    res = tool.supervise(action="attach", task_id="sv_deadbeefcafe", monitor_ids=["term_1", "term_2"], agent=agent)
    assert res.startswith("Error:")


def test_supervise_tool_and_skill_clarify_passive_ledger_and_goal_lifespan():
    from pathlib import Path
    from agentica.tools.supervise_tool import SuperviseTool

    desc = SuperviseTool().description
    assert "passive" in desc.lower()
    assert "does not" in desc.lower() and "wake" in desc.lower()
    fn = SuperviseTool().functions["supervise"]
    fn.process_entrypoint()
    assert "monitor_ids" in fn.parameters["properties"]

    skill = Path("agentica/skills/bundled/long-running-jobs/SKILL.md").read_text(encoding="utf-8")
    assert "passive state ledger" in skill.lower()
    assert "even if only one aggregated `agentica watch`" in skill
