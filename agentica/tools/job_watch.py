# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: `agentica watch`: track a job agentica did not start, until it ends.

A tmux session, a ``nohup`` job, a run over ssh, a queue entry: none of them
is a child of agentica, so nothing reports their end. Run this command with
``execute(background=True)`` and the job gets what a background command gets:
a card with its latest output, ``/ps``, Stop, and a completion report.

The contract is carried by exit codes, never by reading output:

- ``--done`` runs every ``--interval`` seconds. Exit 0: the job has finished.
  Exit 1: still running. Anything else (ssh's 255, a timeout): the check
  failed, which says nothing about the job; it is retried, and after
  ``--max-failures`` failures in a row the watch exits ``LOST_CONTACT_EXIT``.
- ``--progress`` runs while the job is running; its new lines go to the log,
  so the last one is the card's progress line.
- ``--result`` runs once after ``--done``; its output goes to the log and its
  exit code becomes the watch's exit code (``exit $(cat run.exit)``).

Stopping the watch (Stop in the UI, the session ending) ends only the watch.
"""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from typing import List, Optional, Tuple

LOST_CONTACT_EXIT = 75
STALL_ALERT_EXIT = 76
# The job already finished, but ``--result`` did not return an exit code.
# Distinct from ``LOST_CONTACT_EXIT``: that one means the job's state is unknown.
RESULT_UNKNOWN_EXIT = 124
AGENTICA_BG_RECORD_ENV = "AGENTICA_BG_RECORD_PATH"
AGENTICA_BG_WATCH_SPEC_ENV = "AGENTICA_BG_WATCH_SPEC_PATH"
DEFAULT_MAX_FAILURES = 10
DEFAULT_PROBE_TIMEOUT = 120.0

# The probe in flight, so a stop can take it down too: it runs in its own
# process group, out of reach of the signal the registry sends this one.
_current_probe: Optional[subprocess.Popen] = None
_SPEC_KEYS = ("done", "progress", "result", "interval", "max_failures", "probe_timeout", "stall_seconds", "structured")
_VALID_WATCH_OUTCOMES = ("finished", "lost", "stalled", "unknown")


def _run(command: str, timeout: float) -> Tuple[Optional[int], str]:
    """Run one probe; ``None`` exit code means it timed out.

    Own process group, killed whole on timeout: a hung ``ssh`` is a grandchild
    of the shell and would otherwise outlive the kill and pin the pipe.
    """
    global _current_probe
    shell_exec = None
    child_env = None
    if os.name != "nt":
        from agentica.tools.os_sandbox import resolve_shell_executable

        shell_exec = resolve_shell_executable()
        child_env = {k: v for k, v in os.environ.items() if k != "BASH_ENV"}
    proc = subprocess.Popen(
        command,
        shell=True,
        executable=shell_exec,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=os.name != "nt",
    )
    _current_probe = proc
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_probe(proc)
        out, _ = proc.communicate()
        return None, out.decode("utf-8", errors="replace")
    finally:
        _current_probe = None
    return proc.returncode, out.decode("utf-8", errors="replace")


def _kill_probe(proc: subprocess.Popen) -> None:
    try:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass


def new_lines(previous: List[str], current: List[str]) -> List[str]:
    """Lines of ``current`` not already printed as the tail of ``previous``.

    A progress probe is usually ``tail -n K log``: consecutive outputs overlap.
    Printing only what follows the longest overlap keeps the log a readable
    stream instead of K copies of every line.
    """
    for k in range(min(len(previous), len(current)), 0, -1):
        if previous[-k:] == current[:k]:
            return current[k:]
    return current


def _emit(text: str) -> None:
    sys.stdout.write(text if text.endswith("\n") else text + "\n")
    sys.stdout.flush()


def _stopped(signum, _frame) -> None:
    if _current_probe is not None:
        _kill_probe(_current_probe)
    _emit("[watch stopped; the job itself was not touched]")
    # Die by the signal so the registry records a stop, not a job failure.
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def _sample(text: str) -> dict:
    sample = json.loads(text)
    if not isinstance(sample, dict) or 'completed' not in sample:
        raise ValueError('expected JSON with completed')
    for key in ('completed', 'total', 'eta_seconds'):
        if key in sample:
            value = sample[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'invalid {key}')
    if 'event' in sample:
        if sample['event'] not in ('milestone', 'resource_available', 'metric_anomaly', 'blocked'):
            raise ValueError('invalid event')
        if not isinstance(sample.get('event_id'), str) or not 0 < len(sample['event_id']) <= 128:
            raise ValueError('expected stable event_id')
    metrics = sample.get('metrics', {})
    if not isinstance(metrics, dict) or len(metrics) > 16 or any(
        len(k) > 64 or type(v) not in (float, int) or not math.isfinite(v) for k, v in metrics.items()
    ):
        raise ValueError('expected up to 16 numeric metrics')
    return {k: sample[k] for k in ('completed', 'total', 'eta_seconds', 'event', 'event_id', 'metrics') if k in sample}


def _structured_loop(spec: dict, interval: float, timeout: float, stall: float, limit: int) -> None:
    """Keep observing across incidents. The parent imports this bounded event journal on each sweep."""
    path = os.environ.get(AGENTICA_BG_WATCH_SPEC_ENV)
    data = {'events': [], 'last_advance': time.time(), 'health': 'running'}
    failures = 0

    def emit(kind, key=None):
        events = data['events']
        if key and any(e['id'] == key for e in events):
            return
        events.append({'kind': kind, 'id': key or str(time.time_ns()), 'at': now})
        del events[:-64]
        _emit(f'[watch: {kind}]')

    while True:
        rc, _ = _run(spec['done'], timeout)
        if rc == 0:
            return
        sample = None
        if rc == 1:
            code, text = _run(spec['progress'], timeout)
            if code == 0:
                try:
                    sample = _sample(text)
                except (ValueError, OverflowError) as exc:
                    _emit(f'[invalid progress: {exc}]')
        now = time.time()
        data['heartbeat'] = now
        delay = interval
        if sample is None:
            failures += 1
            if failures >= limit and data['health'] != 'unreachable':
                emit('contact_lost')
                data['health'] = 'unreachable'
            delay *= min(4, 2 ** min(2, max(0, failures - limit)))
        else:
            failures = 0
            if data['health'] == 'unreachable':
                emit('contact_restored')
                data['health'] = 'running'
            count = sample['completed']
            prev = data.get('completed')
            if prev is None or count > prev:
                if data['health'] == 'stalled':
                    emit('recovered')
                elapsed = now - data['last_advance']
                if prev is not None and elapsed > 0:
                    data['rate'] = (count - prev) / elapsed
                data.update(completed=count, health='running', last_advance=now)
                _emit(json.dumps(sample, ensure_ascii=False))
            elif stall and now - data['last_advance'] >= stall and data['health'] != 'stalled':
                emit('stalled')
                data['health'] = 'stalled'
            if 'event' in sample:
                emit(sample['event'], 'probe:' + sample['event_id'])
            data['metrics'] = sample.get('metrics', {})
            if 'total' in sample:
                data['total'] = sample['total']
            if 'eta_seconds' in sample:
                data['eta_seconds'] = sample['eta_seconds']
            elif data.get('rate') and 'total' in data:
                data['eta_seconds'] = max(0, data['total'] - count) / data['rate']
            if data.get('eta_seconds', float('inf')) < interval * 3 or data['health'] == 'stalled':
                delay = max(interval / 3, min(interval, 5))
        if path:
            _write_json_atomic(path, {**spec, 'telemetry': data})
        time.sleep(delay)


def _watch_with_outcome(spec: dict) -> Tuple[int, str]:
    done = spec["done"]
    progress = spec.get("progress") or ""
    result = spec.get("result") or ""
    interval = float(spec.get("interval", 30))
    if interval <= 0:
        interval = 30
    max_failures = int(spec.get("max_failures", DEFAULT_MAX_FAILURES))
    probe_timeout = float(spec.get("probe_timeout", DEFAULT_PROBE_TIMEOUT))
    stall_seconds = float(spec.get("stall_seconds", 0) or 0)

    failures = 0
    shown: List[str] = []
    last_progress_at = time.monotonic()
    if spec.get('structured'):
        _structured_loop(spec, interval, probe_timeout, stall_seconds, max_failures)
    while not spec.get('structured'):
        rc, out = _run(done, probe_timeout)
        if rc == 0:
            break
        if rc == 1:
            failures = 0
            if progress:
                prc, pout = _run(progress, probe_timeout)
                progress_state = "probe_failed"
                if prc == 0:
                    lines = [line for line in pout.splitlines() if line.strip()]
                    fresh = new_lines(shown, lines)
                    if fresh:
                        _emit("\n".join(fresh))
                        last_progress_at = time.monotonic()
                        progress_state = "fresh"
                    else:
                        progress_state = "unchanged"
                    shown = lines
                if progress_state != "fresh" and stall_seconds > 0 and (time.monotonic() - last_progress_at) >= stall_seconds:
                    if progress_state == "probe_failed":
                        why = "timed out" if prc is None else f"exit {prc}"
                        _emit(
                            f"[stall alert: progress probe failed ({why}) and no new progress for "
                            f"{int(stall_seconds)}s; the job itself was not stopped]"
                        )
                    else:
                        _emit(
                            f"[stall alert: no new progress for {int(stall_seconds)}s; "
                            "the job itself was not stopped]"
                        )
                    return STALL_ALERT_EXIT, "stalled"
        else:
            failures += 1
            why = "timed out" if rc is None else f"exit {rc}"
            tail = " | ".join(out.strip().splitlines()[-2:])
            _emit(
                f"[{time.strftime('%H:%M:%S')}] probe failed ({why}), job state unknown, "
                f"retrying ({failures}/{max_failures})" + (f": {tail}" if tail else "")
            )
            if failures >= max_failures:
                _emit(
                    f"[lost contact: the done probe failed {failures} times in a row. "
                    "The job may still be running; fix the connection and watch it again.]"
                )
                return LOST_CONTACT_EXIT, "lost"
        time.sleep(interval)

    if not result:
        _emit("[job finished]")
        return 0, "finished"
    rc, out = _run(result, probe_timeout)
    if out.strip():
        _emit("[result]")
        _emit(out.rstrip("\n"))
    if rc is None:
        _emit("[job finished, but the result probe timed out; its exit code is unknown]")
        return RESULT_UNKNOWN_EXIT, "unknown"
    # sys.exit(-N) would turn SIGTERM into 241, not the shell's 143.
    if rc < 0:
        rc = 128 - rc
    _emit(f"[job finished: exit {rc}]")
    return rc, "finished"


def watch(spec: dict) -> int:
    rc, _ = _watch_with_outcome(spec)
    return rc


def _write_json_atomic(path: str, payload: dict) -> None:
    tmp = f"{path}.{os.getpid()}.watch.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    os.replace(tmp, path)


def _register_watch_record(spec: dict) -> None:
    """Persist ``watch_spec`` to the child handoff file (or fallback record if standalone)."""
    clean_spec = {
        key: spec[key]
        for key in _SPEC_KEYS
        if key in spec
    }
    spec_path = os.environ.get(AGENTICA_BG_WATCH_SPEC_ENV, "").strip()
    if spec_path:
        try:
            _write_json_atomic(spec_path, clean_spec)
        except (OSError, TypeError, ValueError) as exc:
            sys.stderr.write(f"[watch] warning: failed to register watch metadata: {exc}\n")
        return
    record_path = os.environ.get(AGENTICA_BG_RECORD_ENV, "").strip()
    if record_path:
        try:
            with open(record_path, "r", encoding="utf-8") as fh:
                rec = json.load(fh)
            if isinstance(rec, dict):
                rec["kind"] = "watch"
                rec["watch_spec"] = clean_spec
                _write_json_atomic(record_path, rec)
        except (OSError, ValueError, TypeError) as exc:
            sys.stderr.write(f"[watch] warning: failed to register watch metadata: {exc}\n")


def _record_watch_outcome(outcome: str, returncode: int) -> None:
    """Persist structured outcome + exit code to the child handoff file."""
    if outcome not in _VALID_WATCH_OUTCOMES:
        return
    finished_at = time.time()
    spec_path = os.environ.get(AGENTICA_BG_WATCH_SPEC_ENV, "").strip()
    if spec_path:
        try:
            try:
                with open(spec_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if not isinstance(data, dict):
                    data = {}
            except (OSError, ValueError):
                data = {}
            data["watch_outcome"] = outcome
            data["returncode"] = int(returncode)
            data["finished_at"] = finished_at
            _write_json_atomic(spec_path, data)
        except (OSError, TypeError, ValueError):
            pass
        return
    record_path = os.environ.get(AGENTICA_BG_RECORD_ENV, "").strip()
    if record_path:
        try:
            with open(record_path, "r", encoding="utf-8") as fh:
                rec = json.load(fh)
            if isinstance(rec, dict):
                rec["watch_outcome"] = outcome
                rec["returncode"] = int(returncode)
                rec["finished_at"] = finished_at
                _write_json_atomic(record_path, rec)
        except (OSError, ValueError, TypeError):
            pass


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agentica watch",
        description="Track a job agentica did not start, by exit-code checks. "
        "Run it with execute(background=True).",
    )
    parser.add_argument("--done", required=True,
                        help="shell check: exit 0 = finished, 1 = running, other = check failed (retried)")
    parser.add_argument("--progress", default="", help="shell command printing recent output")
    parser.add_argument("--structured", action="store_true", help="progress JSON: completed, optional total, "
                        "eta_seconds, metrics, event and event_id. Keep watching on stall/contact loss.")
    parser.add_argument("--result", default="",
                        help="shell command run once at the end; its exit code is the job's")
    parser.add_argument("--interval", type=float, default=30, help="seconds between checks (default 30)")
    parser.add_argument("--max-failures", type=int, default=DEFAULT_MAX_FAILURES,
                        help=f"failed checks in a row before exiting {LOST_CONTACT_EXIT} (default {DEFAULT_MAX_FAILURES})")
    parser.add_argument("--probe-timeout", type=float, default=DEFAULT_PROBE_TIMEOUT,
                        help=f"seconds one check may take (default {DEFAULT_PROBE_TIMEOUT:g})")
    parser.add_argument("--stall-seconds", type=float, default=0,
                        help="alert and exit "
                        f"{STALL_ALERT_EXIT} when --progress emits no new lines for N seconds (0 disables)")
    args = parser.parse_args(argv)
    if args.structured and not args.progress:
        parser.error('--structured requires --progress')
    if args.structured and not (math.isfinite(args.stall_seconds) and args.stall_seconds >= 0):
        parser.error('expected non-negative stall timeout')
    spec = vars(args)
    _register_watch_record(spec)
    signal.signal(signal.SIGTERM, _stopped)
    signal.signal(signal.SIGINT, _stopped)
    rc, outcome = _watch_with_outcome(spec)
    _record_watch_outcome(outcome, rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
