# -*- coding: utf-8 -*-
"""`agentica watch` decisions, with probes stubbed.

The contract is exit codes and streamed progress, and the loop implementing it
is pure bookkeeping. The previous suite launched real shell jobs and waited
seconds per scenario; the probe runner is the seam that matters.
"""
from agentica.tools import job_watch
from agentica.tools.job_watch import (
    LOST_CONTACT_EXIT,
    RESULT_UNKNOWN_EXIT,
    STALL_ALERT_EXIT,
    new_lines,
    watch,
)
from agentica.tools.background_processes import BackgroundProcessCompleted, background_result_for_agent


def _probes(monkeypatch, queues):
    """Answer each probe from a per-command queue; the last reply repeats."""
    calls = []

    def fake_run(command, timeout):
        calls.append(command)
        queue = queues.get(command) or [(0, "")]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(job_watch, "_run", fake_run)
    monkeypatch.setattr(job_watch.time, "sleep", lambda seconds: None)
    return calls


def _spec(**overrides):
    spec = {"done": "done", "progress": "progress", "result": "result", "interval": 0.001}
    spec.update(overrides)
    return spec


def test_structured_progress_ignores_changing_timestamps_and_recovers(monkeypatch, tmp_path):
    import json
    from agentica.tools.background_processes import build_watch_argv

    path = tmp_path / 'handoff'
    monkeypatch.setenv(job_watch.AGENTICA_BG_WATCH_SPEC_ENV, str(path))
    _probes(monkeypatch, {
        'done': [(1, '')] * 3 + [(0, '')],
        'progress': [(0, json.dumps({'completed': n, 'total': 10, 'timestamp': i}))
                     for i, n in enumerate((2, 2, 3))],
    })
    clock = [100]
    monkeypatch.setattr(job_watch.time, 'time', lambda: clock[0])
    monkeypatch.setattr(job_watch.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0] + delay))
    spec = _spec(structured=True, interval=10, stall_seconds=9)
    assert '--structured' in build_watch_argv(spec)
    job_watch._register_watch_record(spec)
    assert watch(spec) == 0
    telemetry = json.loads(path.read_text())['telemetry']
    assert telemetry['completed'] == 3 and telemetry['eta_seconds'] > 0
    assert [e['kind'] for e in telemetry['events']] == ['stalled', 'recovered']


def test_structured_contact_is_not_failure_and_probe_events_survive(monkeypatch, tmp_path):
    import json
    path = tmp_path / 'handoff'
    monkeypatch.setenv(job_watch.AGENTICA_BG_WATCH_SPEC_ENV, str(path))
    sample = json.dumps({'completed': 2, 'event': 'resource_available', 'event_id': 'node-1'})
    _probes(monkeypatch, {'done': [(255, '')] * 3 + [(1, '')] * 2 + [(0, '')], 'progress': [(0, sample)]})
    spec = _spec(structured=True, max_failures=2)
    job_watch._register_watch_record(spec)
    assert watch(spec) == 0
    telemetry = json.loads(path.read_text())['telemetry']
    assert [e['kind'] for e in telemetry['events']] == ['contact_lost', 'contact_restored', 'resource_available']


def test_watch_main_keeps_legacy_zero_interval_compat(monkeypatch):
    _probes(monkeypatch, {"done": [(0, "")]})
    assert job_watch.main(["--done", "done", "--interval", "0"]) == 0


def test_ends_with_the_observed_job_exit_code_and_streams_progress(monkeypatch, capsys):
    calls = _probes(monkeypatch, {
        "done": [(1, ""), (0, "")],
        "progress": [(0, "step 1\nstep 2\n")],
        "result": [(3, "boom\n")],
    })

    assert watch(_spec()) == 3

    out = capsys.readouterr().out
    assert out.count("step 1") == 1 and out.count("step 2") == 1
    assert "[result]" in out and "boom" in out
    assert "[job finished: exit 3]" in out
    assert calls.count("done") == 2


def test_overlapping_progress_tails_print_each_line_once(monkeypatch, capsys):
    _probes(monkeypatch, {
        "done": [(1, ""), (1, ""), (0, "")],
        "progress": [(0, "a\nb\n"), (0, "b\nc\n")],
        "result": [(0, "")],
    })

    assert watch(_spec()) == 0
    out = capsys.readouterr().out
    assert out.splitlines().count("b") == 1
    assert out.index("a") < out.index("b") < out.index("c")


def test_repeated_probe_failures_end_as_lost_contact_without_running_the_result(monkeypatch, capsys):
    calls = _probes(monkeypatch, {"done": [(255, "ssh: connect failed")]})

    assert watch(_spec(max_failures=2)) == LOST_CONTACT_EXIT
    out = capsys.readouterr().out
    assert "lost contact" in out
    assert "result" not in calls


def test_a_result_probe_timeout_is_unknown_not_success(monkeypatch, capsys):
    _probes(monkeypatch, {"done": [(0, "")], "result": [(None, "partial\n")]})

    assert watch(_spec()) == RESULT_UNKNOWN_EXIT
    out = capsys.readouterr().out
    assert "result probe timed out" in out
    assert "partial" in out


def test_without_a_result_command_the_watch_ends_zero(monkeypatch, capsys):
    _probes(monkeypatch, {"done": [(0, "")]})
    assert watch(_spec(result="")) == 0
    assert "[job finished]" in capsys.readouterr().out


def test_the_default_poll_interval_is_thirty_seconds(monkeypatch):
    sleeps = []
    _probes(monkeypatch, {"done": [(1, ""), (0, "")]})
    monkeypatch.setattr(job_watch.time, "sleep", sleeps.append)

    watch({"done": "done", "result": "", "interval": 0})

    assert sleeps == [30.0]


# ---------------------------------------------------------------- new_lines


def test_new_lines_strips_the_previous_tail():
    assert new_lines(["a", "b"], ["b", "c"]) == ["c"]
    assert new_lines(["a"], ["x", "y"]) == ["x", "y"]
    assert new_lines([], ["x"]) == ["x"]
    assert new_lines(["a"], ["a"]) == []


def test_stall_seconds_alerts_when_progress_stops_advancing(monkeypatch, capsys):
    clock = iter([0.0, 5.0, 16.0])
    monkeypatch.setattr(job_watch.time, "monotonic", lambda: next(clock, 16.0))
    calls = _probes(monkeypatch, {
        "done": [(1, ""), (1, ""), (1, "")],
        "progress": [(0, "step 1\n"), (0, "step 1\n")],
        "result": [(0, "should not run")],
    })

    assert watch(_spec(stall_seconds=10)) == STALL_ALERT_EXIT
    out = capsys.readouterr().out
    assert "stall alert" in out
    assert "result" not in calls


def test_stall_seconds_resets_when_new_progress_lines_arrive(monkeypatch, capsys):
    clock = iter([0.0, 4.0, 8.0, 12.0])
    monkeypatch.setattr(job_watch.time, "monotonic", lambda: next(clock, 12.0))
    _probes(monkeypatch, {
        "done": [(1, ""), (1, ""), (0, "")],
        "progress": [(0, "step 1\n"), (0, "step 2\n")],
        "result": [(0, "ok\n")],
    })

    assert watch(_spec(stall_seconds=6)) == 0
    out = capsys.readouterr().out
    assert "stall alert" not in out
    assert "[job finished: exit 0]" in out


def test_result_signal_survives_the_watch_process_exit_boundary(monkeypatch):
    for code in (-2, -9, -15):
        _probes(monkeypatch, {"result": [(code, "")]})
        assert watch(_spec()) == 128 - code


def test_watch_main_registers_spec_into_record_file(tmp_path, monkeypatch):
    import json

    rec_path = tmp_path / "term_1.json"
    rec_path.write_text(json.dumps({"id": "term_1", "kind": "command"}), encoding="utf-8")
    monkeypatch.setenv(job_watch.AGENTICA_BG_RECORD_ENV, str(rec_path))
    _probes(monkeypatch, {"done": [(0, "")]})

    rc = job_watch.main(["--done", "done", "--progress", "tail -n 3 log", "--stall-seconds", "120"])
    assert rc == 0
    saved = json.loads(rec_path.read_text(encoding="utf-8"))
    assert saved["kind"] == "watch"
    assert saved["watch_spec"]["done"] == "done"
    assert saved["watch_spec"]["stall_seconds"] == 120.0


def test_background_report_formats_stall_exit_without_calling_job_failed(tmp_path):
    log = tmp_path / "watch.log"
    log.write_text("$ agentica watch\n\n[stall alert: no new progress for 600s; the job itself was not stopped]\n", encoding="utf-8")
    event = BackgroundProcessCompleted(
        id="term_1",
        num=1,
        pid=1234,
        command="agentica watch --done ...",
        cwd=str(tmp_path),
        log_path=str(log),
        started_at=100.0,
        completed_at=700.0,
        returncode=STALL_ALERT_EXIT,
        kind="watch",
    )
    report = background_result_for_agent(event)
    assert "stalled:" in report
    assert "job itself was not stopped" in report


def test_stall_seconds_fires_when_progress_probe_keeps_failing_or_timing_out(monkeypatch, capsys):
    clock = iter([0.0, 5.0, 12.0])
    monkeypatch.setattr(job_watch.time, "monotonic", lambda: next(clock, 12.0))
    calls = _probes(monkeypatch, {
        "done": [(1, ""), (1, ""), (1, "")],
        "progress": [(1, "file missing\n"), (None, "")],
        "result": [(0, "should not run")],
    })

    assert watch(_spec(stall_seconds=10)) == STALL_ALERT_EXIT
    out = capsys.readouterr().out
    assert "stall alert" in out
    assert "progress probe failed" in out
    assert "result" not in calls


def test_watch_outcome_parity_across_view_single_batch_and_no_stdout_false_positive(tmp_path):
    from agentica.tools.background_processes import render_batch_report

    log = tmp_path / "cmd.log"
    log.write_text("$ echo\n\n[stall alert: fake text]\n", encoding="utf-8")

    # Normal command exiting 0 whose stdout prints "[stall alert:" must NOT be labeled stalled.
    normal_ev = BackgroundProcessCompleted(
        id="term_1",
        num=1,
        pid=100,
        command="echo '[stall alert: fake text]'",
        cwd=str(tmp_path),
        log_path=str(log),
        started_at=10.0,
        completed_at=12.0,
        returncode=0,
        kind="command",
    )
    assert "finished:" in background_result_for_agent(normal_ev)
    assert "stalled:" not in background_result_for_agent(normal_ev)

    # Batch report agrees with single report for watch exit 76.
    watch_ev = BackgroundProcessCompleted(
        id="term_2",
        num=2,
        pid=101,
        command="agentica watch --done ...",
        cwd=str(tmp_path),
        log_path=str(log),
        started_at=10.0,
        completed_at=70.0,
        returncode=STALL_ALERT_EXIT,
        kind="watch",
    )
    batch = render_batch_report([normal_ev, watch_ev])
    assert "#1 (term_1) finished:" in batch
    assert "#2 (term_2) stalled:" in batch


def test_watch_main_writes_handoff_spec_even_when_record_path_unwritable(tmp_path, monkeypatch):
    import json

    spec_path = tmp_path / "handoff.json"
    monkeypatch.setenv(job_watch.AGENTICA_BG_WATCH_SPEC_ENV, str(spec_path))
    monkeypatch.setenv(job_watch.AGENTICA_BG_RECORD_ENV, str(tmp_path / "missing_dir" / "term_1.json"))
    _probes(monkeypatch, {"done": [(0, "")]})

    assert job_watch.main(["--done", "done", "--interval", "5"]) == 0
    saved = json.loads(spec_path.read_text(encoding="utf-8"))
    assert saved["done"] == "done"
    assert saved["interval"] == 5.0


def test_remote_result_exit_codes_75_76_124_not_confused_with_watch_alerts(tmp_path):
    """Real --result exit 75/76/124 must report as failed with that exit code, not lost/stalled/unknown."""
    import json
    import sys
    from agentica.tools.background_processes import (
        BackgroundProcessRegistry,
        background_result_for_agent,
        completed_from_record,
        load_session_job_views,
        render_batch_report,
    )

    for code in (LOST_CONTACT_EXIT, STALL_ALERT_EXIT, RESULT_UNKNOWN_EXIT):
        sub_dir = tmp_path / f"case_{code}"
        sub_dir.mkdir()
        reg = BackgroundProcessRegistry(session_id=f"s-{code}", records_dir=sub_dir)
        cmd = f"{sys.executable} -m agentica.tools.job_watch --interval 0.05 --done 'exit 0' --result 'exit {code}'"
        item = reg.start(cmd, cwd=str(sub_dir))
        assert item.finished.wait(timeout=10)
        views = load_session_job_views(sub_dir, reg)
        assert views[0]["status"] == "failed"
        assert views[0]["exit_code"] == code
        rec = json.loads((sub_dir / f"{item.id}.json").read_text(encoding="utf-8"))
        assert rec["watch_outcome"] == "finished"
        ev = completed_from_record(rec)
        assert ev is not None
        report = background_result_for_agent(ev)
        assert f"failed: exit {code}" in report
        assert "lost contact" not in report
        assert "stalled:" not in report
        assert "result unknown" not in report
        batch = render_batch_report([ev, ev])
        assert f"failed: exit {code}" in batch
