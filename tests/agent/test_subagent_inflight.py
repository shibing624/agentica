# -*- coding: utf-8 -*-
"""The child's sidecar says whether a run is in flight.

A surface that only reads the session list (Web sidebar) cannot see another
process's subagent, so a parent waiting on a background child looked merely
"unread" and its dot re-lit on every row the child caused.
"""
import dataclasses
import time
from datetime import datetime

from agentica.session.log import SessionLog
from agentica.subagents.runtime import SubagentRun
from agentica.subagents.session import Owner, SubagentSession, inflight_child_runs

PARENT = "s_parent"


def _child(tmp_path):
    base = tmp_path / "proj"
    log = SessionLog(f"{PARENT}.subagent.sa_1", base_dir=str(base / "subagents"),
                     work_dir=str(base), user_id="default")
    session = SubagentSession(
        agent_id="sa_1", owner=Owner(user="default", project=str(base), parent=PARENT, base=str(base)),
        subagent_type="worker", model_id="m", profile=None, model_tier="main", timeout=60, max_turns=5,
        child_session_id=f"{PARENT}.subagent.sa_1", transcript_path=str(log.path),
    )
    run = SubagentRun(
        "r1", "worker", "sa_1", "task", "task input", datetime.now(),
        agent_id="sa_1", parent_run_id="p1", owner_user_id="default",
        child_session_id=session.child_session_id, transcript_path=str(log.path),
    )
    return log, session, run


def _finished(run, run_id=None):
    return dataclasses.replace(run, run_id=run_id or run.run_id, status="completed", ended_at=datetime.now())


def test_begin_marks_the_run_in_flight_and_finish_clears_it(tmp_path):
    log, session, run = _child(tmp_path)
    transcripts = log.path.parent
    assert inflight_child_runs(transcripts, PARENT) == 0

    session.begin(log, run, [])
    assert inflight_child_runs(transcripts, PARENT) == 1

    _finished(run).finish_log(log)
    assert inflight_child_runs(transcripts, PARENT) == 0


def test_a_finished_run_does_not_clear_a_successor_in_flight(tmp_path):
    log, session, run = _child(tmp_path)
    session.begin(log, run, [])
    successor = dataclasses.replace(run, run_id="r2")
    session.begin(log, successor, [])

    _finished(run).finish_log(log)

    assert inflight_child_runs(log.path.parent, PARENT) == 1, "the successor is still running"
    _finished(successor).finish_log(log)
    assert inflight_child_runs(log.path.parent, PARENT) == 0


def test_an_abandoned_flag_expires_with_the_idle_window(tmp_path):
    """A process that died before ``subagent.end`` must not pin the parent to
    "working" forever."""
    log, session, run = _child(tmp_path)
    session.begin(log, run, [])

    assert inflight_child_runs(log.path.parent, PARENT, now=time.time() + 3600) == 0


def test_another_parents_children_are_not_counted(tmp_path):
    log, session, run = _child(tmp_path)
    session.begin(log, run, [])

    assert inflight_child_runs(log.path.parent, "s_someone_else") == 0
