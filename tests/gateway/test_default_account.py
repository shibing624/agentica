# -*- coding: utf-8 -*-
"""The gateway's personal-assistant owner partition is fixed to ``default``."""
import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")


def test_default_account_is_fixed_and_ignores_env_override(monkeypatch):
    monkeypatch.setenv("DEFAULT_USER_ID", "xuming")
    from agentica_gateway.accounts import DEFAULT_ACCOUNT_ID, default_account_id
    from agentica_gateway.config import Settings

    assert DEFAULT_ACCOUNT_ID == "default"
    assert default_account_id() == "default"

    loaded = Settings.from_env()
    assert not hasattr(loaded, "default_user_id")
