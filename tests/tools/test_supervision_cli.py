# -*- coding: utf-8 -*-
import json
import os
import subprocess
import sys

from agentica.supervision.store import create_task, record_event, update_task
from agentica.tools.supervise_cli import main as supervise_main


def test_supervise_status_json_and_exit_when_contract(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('AGENTICA_HOME', str(tmp_path / 'home'))
    task = create_task(name='exp', goal='finish', session_id='s1', user_id='default')

    assert supervise_main(['status', task.id, '--json']) == 1
    out = json.loads(capsys.readouterr().out)
    assert out['task']['id'] == task.id
    assert out['task']['status'] == 'running'
    assert supervise_main(['status', task.id, '--exit-when', 'completed,failed']) == 1
    assert 'running' in capsys.readouterr().out

    update_task(task.id, status='completed', user_id='default')
    assert supervise_main(['status', task.id, '--json', '--exit-when', 'completed,failed']) == 0
    assert json.loads(capsys.readouterr().out)['task']['status'] == 'completed'


def test_supervise_status_scopes_owner_and_rejects_unknown_status(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('AGENTICA_HOME', str(tmp_path / 'home'))
    task = create_task(name='exp', goal='finish', session_id='s1', user_id='alice')
    assert supervise_main(['status', task.id, '--user', 'default', '--json']) == 2
    assert json.loads(capsys.readouterr().out)['error'] == 'not found'
    assert supervise_main(['status', task.id, '--user', 'alice', '--exit-when', 'done']) == 2
    assert 'invalid status' in capsys.readouterr().err


def test_supervise_done_is_watch_friendly_quiet_check(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('AGENTICA_HOME', str(tmp_path / 'home'))
    task = create_task(name='exp', goal='finish', session_id='s1', user_id='default')
    assert supervise_main(['done', task.id]) == 1
    assert capsys.readouterr().out == ''
    record_event(task.id, kind='failed', user_id='default')
    assert supervise_main(['done', task.id]) == 0
    assert capsys.readouterr().out == ''


def test_supervise_main_help_mentions_watch_usage(capsys):
    assert supervise_main(['status', '--help']) == 0
    help_text = capsys.readouterr().out
    assert '--exit-when' in help_text
    assert 'agentica watch --done' in help_text


def test_stopped_and_killed_are_done_but_not_success(tmp_path, monkeypatch):
    monkeypatch.setenv('AGENTICA_HOME', str(tmp_path))
    for status in ('stopped', 'killed'):
        task = create_task(name='exp', goal='finish', session_id='s1', user_id='default')
        task = record_event(task.id, kind=status, user_id='default')
        assert task.status == status
        assert supervise_main(['done', task.id]) == 0
        assert supervise_main(['status', task.id, '--exit-when', 'completed,failed']) == 1


def test_agentica_supervise_done_subcommand_uses_public_cli(tmp_path, monkeypatch):
    home = str(tmp_path / 'home')
    monkeypatch.setenv('AGENTICA_HOME', home)
    task = create_task(name='exp', goal='finish', session_id='s1', user_id='default')
    env = {**os.environ, 'AGENTICA_HOME': home}
    cmd = [sys.executable, '-m', 'agentica.cli.main', 'supervise', 'done', task.id]
    running = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=10)
    assert running.returncode == 1
    assert running.stdout == ''
    update_task(task.id, status='completed', user_id='default')
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=10)
    assert done.returncode == 0
    assert done.stdout == ''


def test_supervise_done_and_status_find_non_default_user_without_user_flag(tmp_path, monkeypatch, capsys):
    """Issue 5: agentica supervise done/status sv_... without --user must locate non-default user tasks."""
    home = str(tmp_path / 'home')
    monkeypatch.setenv('AGENTICA_HOME', home)
    task = create_task(name='exp', goal='finish', session_id='s1', user_id='alice')
    assert supervise_main(['done', task.id]) == 1
    assert capsys.readouterr().out == ''
    assert supervise_main(['status', task.id, '--json']) == 1
    out = json.loads(capsys.readouterr().out)
    assert out['task']['id'] == task.id and out['task']['status'] == 'running'
    # Explicit --user default remains strictly scoped.
    assert supervise_main(['done', task.id, '--user', 'default']) == 2
    update_task(task.id, status='completed', user_id='alice')
    assert supervise_main(['done', task.id]) == 0
