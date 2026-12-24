# -*- coding: utf-8 -*-
"""A CLI session mid-turn is working, not unread.

The gateway cannot see a turn another process is running, so without the peer's
presence record its row reads as "unread" and the dot re-lights on every row
that turn writes.
"""
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("OPENAI_API_KEY", "fake_openai_key")

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")


def test_live_state_reports_busy_cli_peers(monkeypatch, tmp_path):
    import agentica.live as live_mod
    from agentica_gateway.services.agent_service import AgentService

    peers = [
        SimpleNamespace(session_id="s_busy", busy=True),
        SimpleNamespace(session_id="s_idle", busy=False),
        SimpleNamespace(session_id=None, busy=True),
    ]
    monkeypatch.setattr(live_mod, "list_live_peers", lambda: peers)

    svc = AgentService(workspace_path=str(tmp_path / "ws"))
    state = svc.live_state("default")

    assert set(state.busy_peers) == {"s_busy"}
    # Not ``running``: a surface polls that for a run it can reattach to, and a
    # turn owned by the CLI is not one.
    assert "s_busy" not in set(state.running)
