# -*- coding: utf-8 -*-
"""Durable delivery of a background job's report.

The report used to be an event in the memory of the process that started the
job. A job that outlived that process ended silently. These tests pin the
replacement contract:

* a finished record with no ``delivered_at`` is owed, whoever owns it;
* the claim makes sure only one process pays it;
* the marker makes a second pass a no-op;
* a job that was stopped is settled, not left permanently "pending".
"""
from __future__ import annotations

import json
import os
import sys
import time

from agentica.ticket import ticket_scope
from agentica.tools.background_processes import (
    BackgroundProcessRegistry,
    claim_job_delivery,
    deliver_undelivered_jobs,
    delivery_owner,
    load_session_job_views,
    mark_job_delivered,
    record_is_settled,
    stop_session_job,
    undelivered_job_records,
)

DEAD_PID = 999_999


def write_record(
    records_dir,
    job_id="term_1",
    *,
    num=1,
    finished=True,
    returncode=0,
    stop_requested=False,
    delivered_at=None,
    ticket_id="",
    age=1.0,
    command="echo hello",
    log_text="hello\n",
):
    """A record exactly as ``BackgroundProcessRegistry`` writes one."""
    records_dir.mkdir(parents=True, exist_ok=True)
    log_path = records_dir / f"{job_id}.log"
    log_path.write_text(f"$ {command}\n\n{log_text}", encoding="utf-8")
    now = time.time()
    record = {
        "id": job_id,
        "num": num,
        "pid": DEAD_PID,
        "owner_pid": DEAD_PID,
        "session_id": "s1",
        "ticket_id": ticket_id,
        "delivered_at": delivered_at,
        "delivery_owner": None,
        "delivery_attempts": 0,
        "kind": "command",
        "label": "",
        "command": command,
        "cwd": str(records_dir),
        "log_path": str(log_path),
        "started_at": now - age - 2,
        "finished_at": (now - age) if finished else None,
        "returncode": returncode if finished else None,
        "stop_requested": stop_requested,
    }
    path = records_dir / f"{job_id}.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def read_record(path):
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# The claim
# --------------------------------------------------------------------------

def test_only_one_claimer_wins(tmp_path):
    path = write_record(tmp_path)
    assert claim_job_delivery(path, "owner-a") is True
    assert claim_job_delivery(path, "owner-b") is False


def test_a_claim_from_a_dead_process_is_stealable(tmp_path):
    path = write_record(tmp_path)
    claim = path.with_suffix(".claim")
    claim.write_text(json.dumps({"owner": "gone", "pid": DEAD_PID, "at": time.time()}), encoding="utf-8")
    assert claim_job_delivery(path, "owner") is True


def test_a_claim_whose_owner_is_alive_is_never_stolen(tmp_path):
    """Age must not decide this.

    A delivery legitimately waits on a terminal that is mid-turn, which is
    minutes, so an age-based expiry would hand the same record to a second
    process and deliver the report twice. The owner being alive is the signal.
    """
    path = write_record(tmp_path)
    claim = path.with_suffix(".claim")
    claim.write_text(
        json.dumps({"owner": "slow", "pid": os.getpid(), "at": time.time() - 10_000}),
        encoding="utf-8",
    )
    assert claim_job_delivery(path, "owner", ttl=1.0) is False


def test_a_claim_that_was_never_written_is_not_stolen_before_the_ttl(tmp_path):
    """The O_CREAT..os.write window must not read as "abandoned"."""
    path = write_record(tmp_path)
    path.with_suffix(".claim").write_text("", encoding="utf-8")
    assert claim_job_delivery(path, "owner") is False


def test_a_half_written_claim_is_left_alone_until_it_ages_out(tmp_path):
    path = write_record(tmp_path)
    claim = path.with_suffix(".claim")
    claim.write_text('{"owner": "tor', encoding="utf-8")
    assert claim_job_delivery(path, "owner") is False


def test_the_claim_file_is_not_read_as_a_job_record(tmp_path):
    """``*.json`` is the job-record glob; a claim must never join it."""
    path = write_record(tmp_path)
    claim_job_delivery(path, "owner")
    assert [p.name for p in tmp_path.glob("*.json")] == ["term_1.json"]
    assert [v["id"] for v in load_session_job_views(tmp_path)] == ["term_1"]


# --------------------------------------------------------------------------
# Delivery
# --------------------------------------------------------------------------

def test_a_finished_undelivered_job_is_delivered_once_and_marked(tmp_path):
    path = write_record(tmp_path)
    seen = []
    assert deliver_undelivered_jobs(tmp_path, lambda rec, report: seen.append(report)) == 1
    assert len(seen) == 1
    assert "echo hello" in seen[0]
    assert read_record(path)["delivered_at"]
    assert read_record(path)["delivery_owner"]

    # Second pass: nothing owed.
    assert deliver_undelivered_jobs(tmp_path, lambda rec, report: seen.append(report)) == 0
    assert len(seen) == 1


def test_a_record_marked_delivered_is_not_owed(tmp_path):
    path = write_record(tmp_path)
    mark_job_delivered(path, "someone")
    assert undelivered_job_records(tmp_path) == []
    seen = []
    assert deliver_undelivered_jobs(tmp_path, lambda rec, report: seen.append(report)) == 0
    assert seen == []


def test_a_stopped_job_is_settled_without_a_report(tmp_path):
    """"Pending" means someone still owes this. Nobody owes a stopped job."""
    path = write_record(tmp_path, stop_requested=True)
    seen = []
    assert deliver_undelivered_jobs(tmp_path, lambda rec, report: seen.append(report)) == 0
    assert seen == []
    assert read_record(path)["delivered_at"], "it must stop being counted as owed"


def test_a_running_job_is_not_owed_yet(tmp_path):
    write_record(tmp_path, finished=False)
    assert undelivered_job_records(tmp_path) == []


def test_a_report_older_than_the_horizon_is_not_replayed(tmp_path):
    write_record(tmp_path, age=48 * 3600)
    assert undelivered_job_records(tmp_path) == []


def test_the_report_survives_the_process_that_started_the_job(tmp_path):
    """The whole point: nobody from the original process is here to deliver it."""
    path = write_record(tmp_path, ticket_id="tk_dead")
    registry = BackgroundProcessRegistry(session_id="s1", records_dir=tmp_path)
    assert registry.list(include_finished=True) == []

    seen = []
    assert deliver_undelivered_jobs(tmp_path, lambda rec, report: seen.append(report)) == 1
    assert "echo hello" in seen[0]
    assert read_record(path)["delivered_at"]


def test_one_poisoned_record_does_not_block_the_next(tmp_path):
    write_record(tmp_path, "term_1")
    write_record(tmp_path, "term_2", num=2, command="echo second")

    delivered = []

    def handler(rec, report):
        if rec["id"] == "term_1":
            raise RuntimeError("boom")
        delivered.append(rec["id"])

    deliver_undelivered_jobs(tmp_path, handler)
    assert delivered == ["term_2"]
    # The failed one is retried rather than lost, and its counter records why.
    assert read_record(tmp_path / "term_1.json")["delivered_at"] is None
    assert read_record(tmp_path / "term_1.json")["delivery_attempts"] == 1


def test_a_record_that_keeps_failing_stops_being_retried(tmp_path):
    path = write_record(tmp_path)
    for _ in range(3):
        deliver_undelivered_jobs(tmp_path, lambda rec, report: (_ for _ in ()).throw(RuntimeError("x")))
    assert read_record(path)["delivery_attempts"] == 3
    assert undelivered_job_records(tmp_path) == []


def test_the_sweep_delivers_at_most_a_handful_per_pass(tmp_path):
    for n in range(1, 8):
        write_record(tmp_path, f"term_{n}", num=n)
    seen = []
    assert deliver_undelivered_jobs(tmp_path, lambda rec, report: seen.append(rec["id"]), max_reports=5) == 5
    assert len(seen) == 5
    assert deliver_undelivered_jobs(tmp_path, lambda rec, report: seen.append(rec["id"]), max_reports=5) == 2


# --------------------------------------------------------------------------
# Ticket stamping
# --------------------------------------------------------------------------

def test_starting_a_job_stamps_the_current_dispatch(tmp_path):
    with ticket_scope("tk_turn"):
        registry = BackgroundProcessRegistry(session_id="s1", records_dir=tmp_path)
        item = registry.start(f"{sys.executable} -c 'pass'", cwd=str(tmp_path))
        assert item.finished.wait(15)

    record = read_record(tmp_path / "term_1.json")
    assert record["ticket_id"] == "tk_turn"
    views = load_session_job_views(tmp_path, registry)
    assert views[0]["ticket_id"] == "tk_turn"


def test_a_job_started_outside_any_dispatch_is_unmanaged(tmp_path):
    registry = BackgroundProcessRegistry(session_id="s1", records_dir=tmp_path)
    item = registry.start(f"{sys.executable} -c 'pass'", cwd=str(tmp_path))
    assert item.finished.wait(15)
    assert read_record(tmp_path / "term_1.json")["ticket_id"] == ""


# --------------------------------------------------------------------------
# Cross-process stop
# --------------------------------------------------------------------------

def test_a_job_this_process_never_started_can_be_stopped_by_id(tmp_path):
    path = write_record(tmp_path, finished=False)
    rec = read_record(path)
    rec["pid"] = DEAD_PID
    path.write_text(json.dumps(rec), encoding="utf-8")

    view = stop_session_job(tmp_path, "term_1", None, user_id="default")
    assert view is not None
    assert view["status"] == "stopped"
    assert read_record(path)["stop_requested"] is True


def test_the_same_owner_string_is_stable_enough_to_compare(tmp_path):
    assert delivery_owner("cli").endswith(f"pid:{os.getpid()}")
    assert delivery_owner("cli") != delivery_owner("gateway")


# --------------------------------------------------------------------------
# The two failure modes the sweep cannot see
# --------------------------------------------------------------------------

def test_record_is_settled_requires_the_completion_write(tmp_path):
    """A record that exists but never recorded its end can't be adopted.

    The start-time record is written too, and the completion write is
    best-effort, so "the file is there" is not "the report is owed here".
    """
    assert record_is_settled(tmp_path, "term_1") is False
    write_record(tmp_path, finished=False)
    assert record_is_settled(tmp_path, "term_1") is False
    write_record(tmp_path, finished=True)
    assert record_is_settled(tmp_path, "term_1") is True
    assert record_is_settled(None, "term_1") is False


def test_a_marker_that_cannot_be_written_keeps_the_claim(tmp_path, monkeypatch):
    """An unverified marker would re-deliver on the next poll.

    ``_write_json_atomic`` swallows OSError, so the marker is read back. When it
    did not land the claim stays, which spaces the retry by the TTL instead of
    by the poll interval.
    """
    import agentica.tools.background_processes as bp

    path = write_record(tmp_path)
    assert claim_job_delivery(path, "owner") is True
    monkeypatch.setattr(bp, "_write_json_atomic", lambda *a, **k: None)
    assert mark_job_delivered(path, "owner") is False
    assert path.with_suffix(".claim").exists()
    assert read_record(path)["delivered_at"] is None


def test_a_record_from_before_delivery_state_is_never_replayed(tmp_path):
    """Upgrading must not re-deliver every report the old path already handled.

    A pre-upgrade record has no ``delivered_at`` key at all. Its report was
    delivered (or lost) by the in-memory path and there is no way to tell which,
    so it is treated as settled — the same rule as a missing ticket.
    """
    path = write_record(tmp_path)
    raw = read_record(path)
    for key in ("delivered_at", "delivery_owner", "delivery_attempts"):
        raw.pop(key, None)
    path.write_text(json.dumps(raw), encoding="utf-8")

    assert undelivered_job_records(tmp_path) == []
    seen = []
    assert deliver_undelivered_jobs(tmp_path, lambda rec, report: seen.append(report)) == 0
    assert seen == []


def test_a_job_whose_owner_died_still_gets_a_report(tmp_path):
    """The job outlived the process that started it; nobody wrote an exit code.

    Silence is the bug this whole module exists to remove, so an orphan is
    reported as "ended while nobody was watching" rather than quietly settled.
    """
    path = write_record(tmp_path)
    raw = read_record(path)
    raw["returncode"] = None  # the watcher died before it could record one
    path.write_text(json.dumps(raw), encoding="utf-8")

    seen = []
    assert deliver_undelivered_jobs(tmp_path, lambda rec, report: seen.append(report)) == 1
    assert "ended while nobody was watching" in seen[0]
    assert "echo hello" in seen[0]
    assert "hello" in seen[0], "the log tail is the only evidence left"
    assert read_record(path)["delivered_at"]


def test_a_stopped_orphan_still_has_nothing_to_say(tmp_path):
    write_record(tmp_path, stop_requested=True, returncode=None)
    seen = []
    assert deliver_undelivered_jobs(tmp_path, lambda rec, report: seen.append(report)) == 0
    assert seen == []


# --------------------------------------------------------------------------
# Batched hand-over
# --------------------------------------------------------------------------

class TestBatchedHandover:
    """Printing stays per job; only the agent hand-over is folded.

    Several jobs settling in one pass used to queue one agent turn each, so a
    fan-out of parallel commands cost N turns to say what N printed blocks
    already said.
    """

    def test_the_batch_callback_runs_once_for_the_whole_pass(self, tmp_path):
        for n in (1, 2, 3):
            write_record(tmp_path, f"term_{n}", num=n)

        per_record, batches = [], []
        delivered = deliver_undelivered_jobs(
            tmp_path,
            lambda rec, report: per_record.append(rec["id"]),
            deliver_batch=lambda pairs: batches.append([rec["id"] for rec, _ in pairs]),
        )

        assert delivered == 3
        assert per_record == ["term_1", "term_2", "term_3"], "display stays per term"
        assert batches == [["term_1", "term_2", "term_3"]], "hand-over is one call"

    def test_a_batch_marks_every_record_delivered(self, tmp_path):
        paths = [write_record(tmp_path, f"term_{n}", num=n) for n in (1, 2)]

        deliver_undelivered_jobs(tmp_path, deliver_batch=lambda pairs: None)

        for path in paths:
            assert read_record(path)["delivered_at"]
        assert undelivered_job_records(tmp_path) == []

    def test_a_failed_batch_leaves_the_whole_batch_owed(self, tmp_path):
        """Half-reporting is worse than not reporting: the user would be told
        about jobs they were already shown, and the rest would be lost."""
        for n in (1, 2):
            write_record(tmp_path, f"term_{n}", num=n)

        def explode(pairs):
            raise RuntimeError("gateway down")

        delivered = deliver_undelivered_jobs(tmp_path, deliver_batch=explode)

        assert delivered == 0
        assert len(undelivered_job_records(tmp_path)) == 2

    def test_a_single_record_still_reaches_the_batch_callback(self, tmp_path):
        write_record(tmp_path)
        batches = []

        deliver_undelivered_jobs(tmp_path, deliver_batch=lambda pairs: batches.append(len(pairs)))

        assert batches == [1]

    def test_records_with_nothing_to_say_never_reach_the_batch(self, tmp_path):
        write_record(tmp_path, "term_1")
        write_record(tmp_path, "term_2", num=2, stop_requested=True)
        batches = []

        deliver_undelivered_jobs(tmp_path, deliver_batch=lambda pairs: batches.append(len(pairs)))

        assert batches == [1], "a stopped job is settled, not reported"


def test_list_all_job_views_and_jobs_main_are_read_only_and_show_unwatched(tmp_path, monkeypatch, capsys):
    from agentica.tools.background_processes import jobs_main, list_all_job_views

    proj_root = tmp_path / "projects"
    bg_dir = proj_root / "default" / "proj" / "sess-abc123" / "background"
    bg_dir.mkdir(parents=True)
    watch_log = tmp_path / "watch.log"
    watch_log.write_text("$ agentica watch\n\nepoch 4/10\n", encoding="utf-8")
    rec_file = bg_dir / "term_1.json"
    rec_file.write_text(json.dumps({
        "id": "term_1",
        "num": 1,
        "pid": 999_999,
        "session_id": "sess-abc123",
        "kind": "watch",
        "label": "train-qwen",
        "command": "agentica watch --done ...",
        "cwd": str(tmp_path),
        "log_path": str(watch_log),
        "started_at": time.time() - 30,
        "finished_at": None,
        "returncode": None,
        "stop_requested": False,
        "delivered_at": None,
        "watch_spec": {"done": "test -f done", "interval": 10},
    }), encoding="utf-8")

    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(proj_root))
    views = list_all_job_views(running_only=True)
    assert len(views) == 1
    assert views[0]["status"] == "unwatched"
    assert views[0]["has_watch_spec"] is True
    # Read-only scan must never mutate finished_at on disk.
    assert json.loads(rec_file.read_text(encoding="utf-8"))["finished_at"] is None

    assert jobs_main(["--json", "--running"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed[0]["id"] == "term_1"
    assert parsed[0]["status"] == "unwatched"
    assert parsed[0]["progress"] == "epoch 4/10"


def test_load_session_job_views_does_not_mutate_unfinished_watch_record(tmp_path):
    from agentica.tools.background_processes import BackgroundProcessRegistry, load_session_job_views

    watch_log = tmp_path / "watch.log"
    watch_log.write_text("$ agentica watch\n\nepoch 2/10\n", encoding="utf-8")
    rec_path = tmp_path / "term_1.json"
    rec_path.write_text(json.dumps({
        "id": "term_1",
        "num": 1,
        "pid": 999_999,
        "owner_pid": 999_998,
        "session_id": "s1",
        "kind": "watch",
        "label": "train",
        "command": "agentica watch --done 'exit 0'",
        "cwd": str(tmp_path),
        "log_path": str(watch_log),
        "started_at": time.time() - 20,
        "finished_at": None,
        "returncode": None,
        "stop_requested": False,
        "delivered_at": None,
        "sandbox_policy": None,
        "watch_spec": {"done": "exit 0", "interval": 0.1},
    }), encoding="utf-8")

    views = load_session_job_views(tmp_path)
    assert len(views) == 1
    assert views[0]["status"] == "unwatched"
    assert views[0]["progress"] == "epoch 2/10"
    assert json.loads(rec_path.read_text(encoding="utf-8"))["finished_at"] is None

    reg = BackgroundProcessRegistry(session_id="s1", records_dir=tmp_path)
    assert reg.reconcile_watches() == 1
    reg.stop("all")


def test_hard_crash_alive_watch_with_dead_owner_is_reconciled(tmp_path):
    import subprocess
    import sys
    from agentica.tools.background_processes import (
        BackgroundProcessRegistry,
        is_job_pid_alive,
        load_session_job_views,
        scan_orphaned_watch_records,
    )

    proj_root = tmp_path / "projects"
    bg_dir = proj_root / "default" / "proj" / "s-crash" / "background"
    bg_dir.mkdir(parents=True)
    watch_log = tmp_path / "watch.log"
    watch_log.write_text("$ agentica watch\n\nepoch 7\n", encoding="utf-8")
    old_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        rec_path = bg_dir / "term_1.json"
        rec_path.write_text(json.dumps({
            "id": "term_1",
            "num": 1,
            "pid": old_proc.pid,
            "owner_pid": 999_999,  # Dead previous host
            "user_id": "default",
            "session_id": "s-crash",
            "kind": "watch",
            "label": "crash-watch",
            "command": "agentica watch --done 'exit 1'",
            "cwd": str(tmp_path),
            "log_path": str(watch_log),
            "started_at": time.time() - 20,
            "finished_at": None,
            "returncode": None,
            "stop_requested": False,
            "delivered_at": None,
            "sandbox_policy": None,
            "watch_spec": {"done": "exit 1", "interval": 0.2},
        }), encoding="utf-8")

        assert len(scan_orphaned_watch_records(root=proj_root, user_id="default")) == 1
        views = load_session_job_views(bg_dir)
        assert views[0]["status"] == "unwatched"

        reg = BackgroundProcessRegistry(session_id="s-crash", records_dir=bg_dir)
        assert reg.reconcile_watches() == 1
        old_proc.wait(timeout=5)
        assert not is_job_pid_alive(old_proc.pid)
        new_rec = json.loads(rec_path.read_text(encoding="utf-8"))
        assert new_rec["pid"] != old_proc.pid
        assert new_rec["owner_pid"] == os.getpid()
        reg.stop("all")
    finally:
        if old_proc.poll() is None:
            old_proc.kill()
            old_proc.wait()


def test_concurrent_reconcile_watches_across_two_registries_spawns_once(tmp_path):
    import threading
    from agentica.tools.background_processes import BackgroundProcessRegistry

    watch_log = tmp_path / "watch.log"
    watch_log.write_text("$ agentica watch\n", encoding="utf-8")
    (tmp_path / "term_1.json").write_text(json.dumps({
        "id": "term_1",
        "num": 1,
        "pid": 999_999,
        "owner_pid": 999_998,
        "session_id": "s-race",
        "kind": "watch",
        "label": "race",
        "command": "agentica watch --done 'exit 1'",
        "cwd": str(tmp_path),
        "log_path": str(watch_log),
        "started_at": time.time() - 5,
        "finished_at": None,
        "returncode": None,
        "stop_requested": False,
        "delivered_at": None,
        "sandbox_policy": None,
        "watch_spec": {"done": "exit 1", "interval": 0.5},
    }), encoding="utf-8")

    reg1 = BackgroundProcessRegistry(session_id="s-race", records_dir=tmp_path)
    reg2 = BackgroundProcessRegistry(session_id="s-race", records_dir=tmp_path)
    barrier = threading.Barrier(2)
    counts: list[int] = []

    def _worker(reg):
        barrier.wait(timeout=5)
        counts.append(reg.reconcile_watches())

    t1 = threading.Thread(target=_worker, args=(reg1,))
    t2 = threading.Thread(target=_worker, args=(reg2,))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    try:
        assert sorted(counts) == [0, 1]
    finally:
        reg1.stop("all")
        reg2.stop("all")


def test_immediate_shutdown_on_watch_start_and_natural_exit_not_swallowed(tmp_path):
    import sys
    from pathlib import Path
    from agentica.tools.background_processes import BackgroundProcessRegistry

    reg1 = BackgroundProcessRegistry(session_id="s-imm", records_dir=tmp_path)
    item1 = reg1.start(
        f"{sys.executable} -m agentica.tools.job_watch --interval 1 --done 'exit 1'",
        cwd=str(tmp_path),
    )
    assert item1.kind == "watch"
    # Immediate shutdown before child finishes importing must not mark stop_requested=True.
    reg1.stop_on_shutdown()
    rec1 = json.loads(Path(item1.record_path).read_text(encoding="utf-8"))
    assert rec1["stop_requested"] is False
    assert rec1["finished_at"] is None

    # Natural 0 exit even if suspend_on_shutdown raced must NOT be swallowed.
    reg2 = BackgroundProcessRegistry(session_id="s-nat", records_dir=tmp_path)
    item2 = reg2.start(f"{sys.executable} -c 'import time; time.sleep(0.15)'", cwd=str(tmp_path))
    item2.suspend_on_shutdown = True
    assert item2.finished.wait(timeout=5)
    rec2 = json.loads(Path(item2.record_path).read_text(encoding="utf-8"))
    assert rec2["finished_at"] is not None
    assert rec2["returncode"] == 0


def test_real_os_sandbox_watch_registers_spec_via_temp_handoff(tmp_path):
    import sys
    from pathlib import Path
    import pytest
    from agentica.tools.background_processes import BackgroundProcessRegistry
    from agentica.tools.os_sandbox import SandboxPolicy, unsupported_reason, wrap_command, writable_temp_roots

    if unsupported_reason() is not None:
        pytest.skip("OS sandbox unavailable in this environment")

    proj = tmp_path / "proj"
    proj.mkdir()
    records_dir = tmp_path / "records_outside_sandbox"
    records_dir.mkdir()

    policy = SandboxPolicy(
        writable_roots=(str(proj.resolve()), *writable_temp_roots()),
        read_only_paths=(),
        blocked_components=(".ssh",),
        network_access=False,
    )
    cmd = f"{sys.executable} -m agentica.tools.job_watch --interval 0.05 --done 'exit 0'"
    argv = wrap_command('eval "unset AGENTICA_COMMAND; $AGENTICA_COMMAND"', policy)
    reg = BackgroundProcessRegistry(session_id="s-sbx-real", records_dir=records_dir)
    item = reg.start(cmd, cwd=str(proj), argv=argv, env={"AGENTICA_COMMAND": cmd})
    assert item.finished.wait(timeout=10)
    rec = json.loads(Path(item.record_path).read_text(encoding="utf-8"))
    # Watch ran inside OS sandbox without direct write access to records_dir, yet
    # `_watch_process` synced `watch_spec` from the temp handoff file and cleaned it up.
    assert rec["kind"] == "watch"
    assert rec["watch_spec"]["done"] == "exit 0"
    assert rec["returncode"] == 0
    if item.watch_spec_path:
        assert not Path(item.watch_spec_path).exists()


def test_legacy_watch_record_without_sandbox_policy_key_is_not_reattached(tmp_path):
    """Legacy records missing ``sandbox_policy`` must not auto-reattach unsandboxed."""
    from agentica.tools.background_processes import (
        BackgroundProcessRegistry,
        load_session_job_views,
        scan_orphaned_watch_records,
    )

    proj_root = tmp_path / "projects"
    bg_dir = proj_root / "default" / "proj" / "s-legacy" / "background"
    bg_dir.mkdir(parents=True)
    watch_log = tmp_path / "watch.log"
    watch_log.write_text("$ agentica watch\n", encoding="utf-8")
    (bg_dir / "term_1.json").write_text(json.dumps({
        "id": "term_1",
        "num": 1,
        "pid": 999_999,
        "owner_pid": 999_998,
        "user_id": "default",
        "session_id": "s-legacy",
        "kind": "watch",
        "label": "legacy-watch",
        "command": "agentica watch --done 'exit 0'",
        "cwd": str(tmp_path),
        "log_path": str(watch_log),
        "started_at": time.time() - 10,
        "finished_at": None,
        "returncode": None,
        "stop_requested": False,
        "delivered_at": None,
        "watch_spec": {"done": "exit 0", "interval": 0.1},
    }), encoding="utf-8")

    assert scan_orphaned_watch_records(root=proj_root, user_id="default") == []
    reg = BackgroundProcessRegistry(session_id="s-legacy", records_dir=bg_dir)
    assert reg.reconcile_watches() == 0
    views = load_session_job_views(bg_dir)
    assert views[0]["status"] == "unwatched"

    # New explicit unsandboxed starts record ``"sandbox_policy": None`` explicitly.
    import sys
    item = reg.start(f"{sys.executable} -c 'pass'", cwd=str(tmp_path))
    assert item.finished.wait(timeout=5)
    rec = json.loads((bg_dir / f"{item.id}.json").read_text(encoding="utf-8"))
    assert "sandbox_policy" in rec
    assert rec["sandbox_policy"] is None


def test_watch_exit_before_record_write_does_not_duplicate_result_on_reconcile(tmp_path, monkeypatch):
    """Second reconciler must not re-run --result while owner is finalizing completion."""
    import subprocess
    import sys
    import threading
    from agentica.tools import background_processes as bp

    marker = tmp_path / "result_runs.txt"
    reg1 = bp.BackgroundProcessRegistry(session_id="s-win", records_dir=tmp_path)
    # Pause _watch_process right after process.wait() returns (child PID already dead)
    # and BEFORE _watch_process acquires _record_lock to write finished_at.
    exited_before_lock = threading.Event()
    allow_finish = threading.Event()
    orig_popen = bp.subprocess.Popen

    def wrapped_popen(*args, **kwargs):
        proc = orig_popen(*args, **kwargs)
        orig_wait = proc.wait

        def delayed_wait(*wargs, **wkwargs):
            rc = orig_wait(*wargs, **wkwargs)
            if threading.current_thread().name.endswith("_watcher") and not exited_before_lock.is_set():
                exited_before_lock.set()
                allow_finish.wait(timeout=5)
            return rc

        proc.wait = delayed_wait
        return proc

    monkeypatch.setattr(bp.subprocess, "Popen", wrapped_popen)
    cmd = (
        f"{sys.executable} -m agentica.tools.job_watch --interval 0.05 "
        f"--done 'exit 0' --result '{sys.executable} -c \"open(\\\"{marker}\\\", \\\"a\\\").write(\\\"1\\\\n\\\")\"'"
    )
    item = reg1.start(cmd, cwd=str(tmp_path))
    assert exited_before_lock.wait(timeout=10)
    assert not bp.is_job_pid_alive(item.pid)
    assert json.loads((tmp_path / f"{item.id}.json").read_text(encoding="utf-8"))["finished_at"] is None

    # Same-process second registry AND separate OS process both attempt reconcile while
    # the watch PID has already exited and finished_at is still None on disk.
    reg2 = bp.BackgroundProcessRegistry(session_id="s-win", records_dir=tmp_path)
    assert reg2.reconcile_watches() == 0
    sub = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; "
                "from agentica.tools.background_processes import BackgroundProcessRegistry; "
                f"r = BackgroundProcessRegistry(session_id='s-win', records_dir=Path({str(tmp_path)!r})); "
                "print(r.reconcile_watches())"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert sub.stdout.strip() == "0"

    allow_finish.set()
    assert item.finished.wait(timeout=10)
    assert marker.read_text(encoding="utf-8").splitlines() == ["1"]


def test_stop_and_reconcile_share_record_lock_preventing_stale_overwrite(tmp_path, monkeypatch):
    """Concurrent reconcile holding lock cannot let stale snapshot overwrite stop_requested."""
    import threading
    from agentica.tools import background_processes as bp

    watch_log = tmp_path / "watch.log"
    watch_log.write_text("$ agentica watch\n", encoding="utf-8")
    rec_path = tmp_path / "term_1.json"
    rec_path.write_text(json.dumps({
        "id": "term_1",
        "num": 1,
        "pid": 999_999,
        "owner_pid": 999_998,
        "session_id": "s-stop-race",
        "kind": "watch",
        "label": "stop-race",
        "command": "agentica watch --done 'exit 1'",
        "cwd": str(tmp_path),
        "log_path": str(watch_log),
        "started_at": time.time() - 5,
        "finished_at": None,
        "returncode": None,
        "stop_requested": False,
        "delivered_at": None,
        "sandbox_policy": None,
        "watch_spec": {"done": "exit 1", "interval": 1.0},
    }), encoding="utf-8")

    in_popen = threading.Event()
    release_popen = threading.Event()
    orig_popen = bp.subprocess.Popen

    def blocking_popen(*args, **kwargs):
        in_popen.set()
        release_popen.wait(timeout=5)
        return orig_popen(*args, **kwargs)

    monkeypatch.setattr(bp.subprocess, "Popen", blocking_popen)
    reg = bp.BackgroundProcessRegistry(session_id="s-stop-race", records_dir=tmp_path)
    reconcile_done = threading.Event()
    t = threading.Thread(target=lambda: (reg.reconcile_watches(), reconcile_done.set()))
    t.start()
    assert in_popen.wait(timeout=5)

    stop_result = []
    stop_thread = threading.Thread(
        target=lambda: stop_result.append(bp.stop_session_job(tmp_path, "term_1", reg))
    )
    stop_thread.start()
    # stop_session_job must wait for reconcile's _record_lock rather than racing ahead.
    time.sleep(0.1)
    assert not reconcile_done.is_set()
    assert stop_result == []

    release_popen.set()
    t.join(timeout=10)
    stop_thread.join(timeout=10)
    assert len(stop_result) == 1
    assert stop_result[0]["status"] == "stopped"
    final_rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert final_rec["stop_requested"] is True
    reg.stop("all")


def test_reconcile_child_registration_cannot_revert_parent_pid_or_owner_pid(tmp_path):
    """Child job_watch only writes watch_spec_path, never clobbering host pid/owner_pid."""
    import sys
    from agentica.tools.background_processes import BackgroundProcessRegistry

    watch_log = tmp_path / "watch.log"
    watch_log.write_text("$ agentica watch\n", encoding="utf-8")
    rec_path = tmp_path / "term_1.json"
    spec_path = tmp_path / "handoff.json"
    rec_path.write_text(json.dumps({
        "id": "term_1",
        "num": 1,
        "pid": 0,
        "owner_pid": 0,
        "session_id": "s-single-writer",
        "kind": "watch",
        "label": "single-writer",
        "command": "agentica watch --done 'exit 1'",
        "cwd": str(tmp_path),
        "log_path": str(watch_log),
        "started_at": time.time() - 5,
        "finished_at": None,
        "returncode": None,
        "stop_requested": False,
        "delivered_at": None,
        "sandbox_policy": None,
        "watch_spec_path": str(spec_path),
        "watch_spec": {"done": "exit 1", "interval": 0.2},
    }), encoding="utf-8")

    reg = BackgroundProcessRegistry(session_id="s-single-writer", records_dir=tmp_path)
    assert reg.reconcile_watches() == 1
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not spec_path.is_file():
            time.sleep(0.02)
        assert spec_path.is_file()
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        item = reg.get("term_1")
        assert item is not None
        assert rec["pid"] == item.pid
        assert rec["owner_pid"] == os.getpid()
    finally:
        reg.stop("all")


def test_host_crash_after_watch_result_settles_record_without_rerunning_result(tmp_path):
    """If child wrote outcome/returncode/finished_at to handoff before host crashed, reconcile settles without re-spawning."""
    import subprocess
    import sys
    from agentica.tools.background_processes import (
        BackgroundProcessRegistry,
        deliver_undelivered_jobs,
    )
    from agentica.tools.job_watch import AGENTICA_BG_WATCH_SPEC_ENV

    marker = tmp_path / "result_runs.txt"
    spec_path = tmp_path / "handoff.json"
    watch_log = tmp_path / "watch.log"
    watch_log.write_text("$ agentica watch\n", encoding="utf-8")

    # Run real job_watch subprocess directly (simulating child running under crashed host).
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
            f"{sys.executable} -c \"open({str(marker)!r}, 'a').write('1\\n'); raise SystemExit(75)\"",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 75
    assert marker.read_text(encoding="utf-8").splitlines() == ["1"]
    assert spec_path.is_file()

    # Host record never got finished_at written before crash.
    rec_path = tmp_path / "term_1.json"
    rec_path.write_text(json.dumps({
        "id": "term_1",
        "num": 1,
        "pid": proc.args and 999_999,
        "owner_pid": 999_998,
        "session_id": "s-crash-after-result",
        "kind": "watch",
        "label": "crash-after-result",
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
        "watch_spec": {"done": "exit 0", "result": "should not rerun", "interval": 0.05},
    }), encoding="utf-8")

    reg = BackgroundProcessRegistry(session_id="s-crash-after-result", records_dir=tmp_path)
    assert reg.reconcile_watches() == 0
    # --result must NOT have been re-run.
    assert marker.read_text(encoding="utf-8").splitlines() == ["1"]
    assert not spec_path.exists()

    settled = json.loads(rec_path.read_text(encoding="utf-8"))
    assert settled["finished_at"] is not None
    assert settled["returncode"] == 75
    assert settled["watch_outcome"] == "finished"

    delivered = []
    assert deliver_undelivered_jobs(tmp_path, deliver=lambda rec, rep: delivered.append((rec, rep))) == 1
    assert "failed: exit 75" in delivered[0][1]
    assert "lost contact" not in delivered[0][1]


def test_write_failure_preserves_watch_handoff_and_retry_settles_without_rerunning_result(tmp_path, monkeypatch):
    """If settling the ledger fails (e.g. ENOSPC), keep handoff intact so a retry settles without re-running --result."""
    import errno
    import subprocess
    import sys
    from agentica.tools import background_processes as bp
    from agentica.tools.job_watch import AGENTICA_BG_WATCH_SPEC_ENV

    marker = tmp_path / "result_runs.txt"
    spec_path = tmp_path / "handoff.json"
    watch_log = tmp_path / "watch.log"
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
            f"{sys.executable} -c \"open({str(marker)!r}, 'a').write('1\\n'); raise SystemExit(76)\"",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 76
    assert marker.read_text(encoding="utf-8").splitlines() == ["1"]
    assert spec_path.is_file()

    rec_path = tmp_path / "term_1.json"
    rec_path.write_text(json.dumps({
        "id": "term_1",
        "num": 1,
        "pid": 999_999,
        "owner_pid": 999_998,
        "session_id": "s-enospc",
        "kind": "watch",
        "label": "enospc-retry",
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
        "watch_spec": {"done": "exit 0", "result": "should not rerun", "interval": 0.05},
    }), encoding="utf-8")

    orig_replace = bp.os.replace
    fail_write = True

    def failing_replace(src, dst):
        if fail_write and str(dst) == str(rec_path):
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_replace(src, dst)

    monkeypatch.setattr(bp.os, "replace", failing_replace)
    reg = bp.BackgroundProcessRegistry(session_id="s-enospc", records_dir=tmp_path)
    assert reg.reconcile_watches() == 0
    # Ledger write failed, so finished_at is still None AND handoff MUST still exist.
    assert json.loads(rec_path.read_text(encoding="utf-8"))["finished_at"] is None
    assert spec_path.is_file()
    assert marker.read_text(encoding="utf-8").splitlines() == ["1"]

    # Once disk space recovers, retry settles from preserved handoff without re-running --result.
    fail_write = False
    assert reg.reconcile_watches() == 0
    assert not spec_path.exists()
    settled = json.loads(rec_path.read_text(encoding="utf-8"))
    assert settled["finished_at"] is not None
    assert settled["returncode"] == 76
    assert settled["watch_outcome"] == "finished"
    assert marker.read_text(encoding="utf-8").splitlines() == ["1"]


def test_viewing_jobs_before_reconcile_does_not_suppress_settlement_or_delivery(tmp_path):
    """load_session_job_views is read-only for watches: it shows settled status without mutating disk or hiding from scan."""
    import subprocess
    import sys
    from agentica.tools.background_processes import (
        BackgroundProcessRegistry,
        load_session_job_views,
        scan_orphaned_watch_records,
    )
    from agentica.tools.job_watch import AGENTICA_BG_WATCH_SPEC_ENV

    proj_root = tmp_path / "projects"
    bg_dir = proj_root / "default" / "proj" / "s-view-first" / "background"
    bg_dir.mkdir(parents=True)
    spec_path = tmp_path / "handoff.json"
    watch_log = tmp_path / "watch.log"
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
            "exit 75",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 75

    rec_path = bg_dir / "term_1.json"
    rec_path.write_text(json.dumps({
        "id": "term_1",
        "num": 1,
        "pid": 999_999,
        "owner_pid": 999_998,
        "user_id": "default",
        "session_id": "s-view-first",
        "kind": "watch",
        "label": "view-first",
        "command": "agentica watch --done 'exit 0' --result 'exit 75'",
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
        "watch_spec": {"done": "exit 0", "result": "exit 75", "interval": 0.05},
    }), encoding="utf-8")

    # Reading job views first must report the true settled status ("failed", exit 75),
    # NOT "unwatched", and must leave disk record & handoff untouched for reconcile.
    views = load_session_job_views(bg_dir)
    assert len(views) == 1
    assert views[0]["status"] == "failed"
    assert views[0]["exit_code"] == 75
    assert json.loads(rec_path.read_text(encoding="utf-8"))["finished_at"] is None
    assert spec_path.is_file()
    assert len(scan_orphaned_watch_records(root=proj_root, user_id="default")) == 1

    reg = BackgroundProcessRegistry(session_id="s-view-first", records_dir=bg_dir)
    assert reg.reconcile_watches() == 0
    assert json.loads(rec_path.read_text(encoding="utf-8"))["finished_at"] is not None
    assert not spec_path.exists()
