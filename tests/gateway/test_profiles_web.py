# -*- coding: utf-8 -*-
"""Profile CRUD through Gateway HTTP — the Web Settings → Profiles surface."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    from agentica_gateway.main import app
    from agentica_gateway import deps

    svc = MagicMock()
    svc._ensure_initialized = AsyncMock()
    svc.reload_profile = AsyncMock()
    svc.get_context_window = MagicMock(return_value=128000)
    svc.model_provider = "openai"
    svc.model_name = "gpt-4o"
    svc.max_tokens = 0
    svc.temperature = 0.0
    svc.top_p = 0.0
    svc.model_wire_api = ""
    svc.model_reasoning = ""
    svc.model_reasoning_effort = ""

    with TestClient(app, raise_server_exceptions=False) as c:
        original = deps.agent_service
        deps.agent_service = svc
        yield c, svc
        deps.agent_service = original


def test_list_profiles_shape(client):
    c, _ = client
    profiles = {
        "default": {"model_provider": "openai", "model_name": "gpt-4o", "api_key": "sk-testkey-xxxx"},
        "cheap": {
            "model_provider": "deepseek",
            "model_name": "deepseek-v4-flash",
            "base_url": "https://api.deepseek.com",
            "reasoning_effort": "high",
            "context_window": 1000000,
            "compact_token_limit": 300000,
        },
        "responses": {"model_provider": "openai", "model_name": "gpt-5", "wire_api": "responses", "reasoning": "low"},
    }
    with patch("agentica_gateway.routes.settings.get_profiles", return_value=profiles), \
         patch("agentica_gateway.routes.settings.get_active_profile_name", return_value="default"):
        resp = c.get("/api/profiles")
    assert resp.status_code == 200
    data = resp.json()
    assert data["active"] == "default"
    names = [p["name"] for p in data["profiles"]]
    assert names == ["default", "cheap", "responses"]
    cheap = next(p for p in data["profiles"] if p["name"] == "cheap")
    assert cheap["model_provider"] == "deepseek"
    assert cheap["base_url"] == "https://api.deepseek.com"
    assert {p["name"]: p["reasoning_effort"] for p in data["profiles"]} == {
        "default": "", "cheap": "high", "responses": "low",
    }
    assert "compact_token_limit=300000" in cheap["tuning"]
    assert "context_window=1000000" in cheap["tuning"]


def test_profile_effort_options_can_be_saved_and_cleared(client, monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    c, _ = client
    body = {"name": "reasoner", "model_provider": "openai", "model_name": "gpt-5", "reasoning_effort": "high"}
    assert c.post("/api/profile", json={**body, "reasoning_effort_options": ["low", "high"]}).status_code == 200
    url = "/api/profile/reasoner"
    assert c.get(url).json()["reasoning_effort_options"] == ["low", "high"]
    assert c.put(url, json={**body, "reasoning_effort_options": []}).status_code == 200
    detail = c.get(url).json()
    assert detail["reasoning_effort_options"] == []
    assert detail["reasoning_effort"] == "high"


def test_profile_supports_images_can_be_overridden_and_cleared(client, monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path))
    c, _ = client
    body = {"name": "ds-vision", "model_provider": "deepseek", "model_name": "deepseek-v4-pro"}
    assert c.post("/api/profile", json={**body, "supports_images": False}).status_code == 200
    url = "/api/profile/ds-vision"
    assert c.get(url).json()["supports_images"] is False
    listed = c.get("/api/profiles").json()["profiles"]
    ds_entry = next(p for p in listed if p["name"] == "ds-vision")
    assert ds_entry["supports_images"] is False

    # Explicit null clears the override back to model-inferred auto detection.
    assert c.put(url, json={**body, "supports_images": None}).status_code == 200
    assert c.get(url).json().get("supports_images") is None
    listed_after = c.get("/api/profiles").json()["profiles"]
    ds_after = next(p for p in listed_after if p["name"] == "ds-vision")
    assert ds_after["supports_images"] is True

    # resolve_supports_images honors explicit False even on multimodal / Gemini model names.
    from agentica_gateway.services.model_factory import resolve_supports_images
    assert resolve_supports_images(False, "gpt-4o") is False
    assert resolve_supports_images(False, "gemini-2.5-flash") is False
    assert resolve_supports_images(True, "text-only-custom") is True
    assert resolve_supports_images(None, "deepseek-v4-pro") is True

    # aux.reasoning_effort can be set and explicitly cleared back to unset via PUT.
    aux_body = {
        **body,
        "auxiliary_model": {
            "model_provider": "openai",
            "model_name": "gpt-4o-mini",
            "reasoning_effort": "low",
        },
    }
    assert c.put(url, json=aux_body).status_code == 200
    assert c.get(url).json()["auxiliary_model"]["reasoning_effort"] == "low"
    aux_clear = {
        **body,
        "auxiliary_model": {
            "model_provider": "openai",
            "model_name": "gpt-4o-mini",
            "reasoning_effort": "",
        },
    }
    assert c.put(url, json=aux_clear).status_code == 200
    assert c.get(url).json()["auxiliary_model"]["reasoning_effort"] == ""


def test_create_switch_delete_profile(client):
    c, svc = client
    with patch("agentica_gateway.routes.settings.upsert_profile") as upsert:
        created = c.post("/api/profile", json={
            "name": "web-v2-smoke",
            "model_provider": "openai",
            "model_name": "gpt-4o-mini",
            "api_key": "sk-test-not-real",
            "reasoning_effort": "low",
        })
    assert created.status_code == 200, created.text
    assert created.json()["name"] == "web-v2-smoke"
    assert upsert.call_args.args[0] == "web-v2-smoke"
    assert upsert.call_args.kwargs["make_active"] is False

    with patch("agentica_gateway.routes.settings.get_profiles", return_value={"web-v2-smoke": {}}), \
         patch("agentica_gateway.routes.settings.get_active_profile_name", return_value="default"):
        switched = c.post("/api/profile/switch", json={"name": "web-v2-smoke"})
    assert switched.status_code == 200, switched.text
    assert switched.json()["active_profile"] == "web-v2-smoke"
    svc.reload_profile.assert_awaited_with("web-v2-smoke")

    with patch("agentica_gateway.routes.settings.get_profile", return_value={"model_name": "gpt-4o-mini"}), \
         patch("agentica_gateway.routes.settings.delete_profile", return_value=True) as delete:
        removed = c.delete("/api/profile/web-v2-smoke")
    assert removed.status_code == 200
    delete.assert_called_once_with("web-v2-smoke")
