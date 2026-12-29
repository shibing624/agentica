# -*- coding: utf-8 -*-
"""Each Web/Desktop chat runs on its own model.

Picking a model in one chat used to switch config.yaml's active profile, so
every other chat in the gateway changed model with it. A pick is now stored on
the chat (``<id>.meta.json`` ``profile_name``), a chat without one follows its
project's default, and the gateway default stays where it was.
"""
import asyncio
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")

import yaml

from agentica import Agent
from agentica.config.profiles import get_active_profile_name, set_project_profile
from agentica_gateway.services import agent_service as svc_mod
from agentica_gateway.services import live_turn
from agentica_gateway.services.agent_service import AgentService, LRUAgentCache

PROFILES = {
    "active_profile": "base",
    "profiles": {
        "base": {"model_provider": "openai", "model_name": "gpt-4o", "api_key": "k-base"},
        "fast": {
            "model_provider": "deepseek", "model_name": "deepseek-chat", "api_key": "k-fast",
            "reasoning_effort": "high",
            "reasoning_effort_options": ["high", "max"],
            "auxiliary_model": {"model_name": "deepseek-lite"},
            "auto_review_model": {
                "model_provider": "zhipuai", "model_name": "glm-4.7-flash", "api_key": "k-review",
            },
        },
        "proj": {"model_provider": "openai", "model_name": "gpt-4o-mini"},
        "responses": {
            "model_provider": "openai", "model_name": "gpt-5", "api_key": "k-responses",
            "wire_api": "responses", "reasoning": "medium", "reasoning_effort_options": ["low", "medium", "unsupported"],
        },
        "claude": {
            "model_provider": "anthropic", "model_name": "claude-opus-5", "api_key": "k-claude",
            "reasoning_effort": "high", "reasoning_effort_options": ["off", "high"],
        },
        "cached_proxy": {
            "model_provider": "openai",
            "model_name": "claude-opus-5-5",
            "base_url": "http://proxy.example/v1",
            "api_key": "k-proxy",
            "enable_cache_control": True,
            "cache_control_messages": 2,
            "cache_control_session_header": "X-Session-Id",
            "extra_body": {"thinking_enabled": True},
            "extra_headers": {"X-Route": "sticky"},
        },
    },
}


@pytest.fixture
def svc(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(yaml.safe_dump(PROFILES), encoding="utf-8")
    monkeypatch.setenv("AGENTICA_HOME", str(home))
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))
    service = AgentService(workspace_path=str(tmp_path / "ws"))
    for sid, d in (("a", "proj_a"), ("b", "proj_a"), ("c", "proj_c")):
        work = tmp_path / d
        work.mkdir(exist_ok=True)
        service.set_session_work_dir(sid, str(work))
    return service


def _built(service, monkeypatch):
    """Record which (provider, model) each built agent got."""
    calls = []

    def fake_create(provider, name, **kw):
        calls.append((provider, name, kw))
        return SimpleNamespace(provider=provider, id=name)

    monkeypatch.setattr(svc_mod, "create_model", fake_create)
    return calls


def test_a_chat_without_a_pick_runs_on_the_gateway_default(svc):
    cfg = svc.session_model_config("a")
    assert svc.session_profile_source("a") == "default"
    assert (cfg["model_provider"], cfg["model_name"]) == (svc.model_provider, svc.model_name)


def test_picking_a_model_changes_only_that_chat(svc):
    asyncio.run(svc.set_session_profile("a", "fast"))

    a = svc.session_model_config("a")
    assert (a["profile"], a["model_provider"], a["model_name"]) == ("fast", "deepseek", "deepseek-chat")
    assert a["api_key"] == "k-fast" and a["reasoning_effort"] == "high"
    # Same provider: the auxiliary model reuses the main endpoint and key.
    assert (a["auxiliary_model_name"], a["auxiliary_api_key"]) == ("deepseek-lite", "k-fast")
    # The auto-tier reviewer model is a cross-provider override: its own key,
    # never the main model's.
    assert (a["auto_review_model_provider"], a["auto_review_model_name"]) == ("zhipuai", "glm-4.7-flash")
    assert a["auto_review_api_key"] == "k-review"
    assert svc.session_profile_source("a") == "session"
    # The other chat in the same project, and the gateway default, did not move.
    assert svc.session_profile_source("b") == "default"
    assert svc.session_model_config("b")["model_name"] == svc.model_name
    assert get_active_profile_name() == "base"


def test_the_pick_survives_a_restart(svc, tmp_path):
    asyncio.run(svc.set_session_profile("a", "fast"))
    fresh = AgentService(workspace_path=str(tmp_path / "ws"))
    fresh.set_session_work_dir("a", svc.get_session_work_dir("a"))
    assert fresh.session_model_config("a")["model_name"] == "deepseek-chat"


def test_a_chat_without_a_pick_follows_its_project_default(svc):
    set_project_profile(svc.get_session_work_dir("c"), "proj")
    assert svc.session_profile_source("c") == "project"
    assert svc.session_model_config("c")["model_name"] == "gpt-4o-mini"
    # A pick still wins over the project's default.
    asyncio.run(svc.set_session_profile("c", "fast"))
    assert svc.session_model_config("c")["model_name"] == "deepseek-chat"


def test_a_deleted_profile_falls_back_instead_of_breaking_the_chat(svc):
    svc.session_log_for("a").set_profile("gone", "session")
    assert svc.session_profile_source("a") == "default"
    assert svc.session_model_config("a")["model_name"] == svc.model_name


def test_a_pick_rebuilds_only_that_chats_agent(svc, monkeypatch):
    built = []
    def build(sid, owner=None, under_own_lock=False):
        built.append(sid)
        agent = SimpleNamespace(
            user_id=svc._owner(owner),
            subscribe=lambda *a, **k: (lambda: None),
        )
        agent.set_permission_mode = lambda mode: None
        return agent

    monkeypatch.setattr(svc, "_build_agent", build)

    async def scenario():
        a, b = await svc._get_agent("a"), await svc._get_agent("b")
        await svc.set_session_profile("a", "fast")
        assert await svc._get_agent("a") is not a
        assert await svc._get_agent("b") is b

    asyncio.run(scenario())
    assert built == ["a", "b", "a"]


def test_concurrent_lookups_share_one_agent_so_steer_reaches_the_run(svc, monkeypatch):
    """A usage poll racing a chat start must not replace the running Agent."""
    built = []
    release = threading.Event()

    def build(sid, owner=None, under_own_lock=False):
        release.wait(5)
        agent = Agent(user_id=svc._owner(owner))
        built.append(agent)
        return agent

    monkeypatch.setattr(svc, "_build_agent", build)

    async def scenario():
        chat = asyncio.create_task(svc._get_agent("a"))
        usage = asyncio.create_task(svc._get_agent("a"))
        await asyncio.sleep(0.05)
        release.set()
        running, polled = await chat, await usage
        assert running is polled
        running._begin_steer_window()
        assert svc.steer_session("a", "change direction") is True
        assert [item.text for item in running._drain_steer()] == ["change direction"]
        running._end_steer_window()

    asyncio.run(scenario())
    assert len(built) == 1


def test_running_agent_is_not_evicted_from_the_cache(svc):
    async def scenario():
        live_turn.reset()
        live_turn.start("a", owner=svc._owner(None))
        cache = LRUAgentCache(max_size=1)
        running = SimpleNamespace()
        cache.put(svc._sk("a"), running)
        cache.put(svc._sk("b"), SimpleNamespace())
        assert cache.get(svc._sk("a")) is running
        live_turn.reset()

    asyncio.run(scenario())


def test_gateway_forwards_profile_cache_control_and_headers_to_model(svc):
    from agentica_gateway.services.model_factory import create_model

    asyncio.run(svc.set_session_profile("a", "cached_proxy"))
    cfg = svc.session_model_config("a")
    assert cfg["enable_cache_control"] is True
    assert cfg["cache_control_messages"] == 2
    assert cfg["cache_control_session_header"] == "X-Session-Id"
    assert cfg["extra_body"] == {"thinking_enabled": True}
    assert cfg["extra_headers"] == {"X-Route": "sticky"}

    model = create_model(
        cfg["model_provider"],
        cfg["model_name"],
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        thinking="enabled",
        enable_cache_control=cfg["enable_cache_control"],
        cache_control_messages=cfg["cache_control_messages"],
        cache_control_session_header=cfg["cache_control_session_header"],
        extra_body=cfg["extra_body"],
        extra_headers=cfg["extra_headers"],
    )
    assert model.enable_cache_control is True
    assert model.cache_control_messages == 2
    assert model.cache_control_session_header == "X-Session-Id"
    assert model.extra_headers == {"X-Route": "sticky"}
    assert model.extra_body["thinking_enabled"] is True


def test_build_agent_creates_the_main_model_from_the_session_profile(svc, monkeypatch):
    calls = _built(svc, monkeypatch)
    built = {}
    asyncio.run(svc.set_session_profile("a", "fast"))

    def fake_deep_agent(**kw):
        built.update(kw)
        return SimpleNamespace(**{**kw, "tools": [], "_session_log": None})

    monkeypatch.setattr(svc_mod, "deep_agent", fake_deep_agent)
    svc._workspace = None
    svc._build_agent("a")
    provider, name, kw = calls[0]
    assert (provider, name) == ("deepseek", "deepseek-chat")
    assert kw["api_key"] == "k-fast" and kw["reasoning_effort"] == "high"
    assert calls[1][:2] == ("deepseek", "deepseek-lite")  # auxiliary from the same profile
    # The profile's auto_review_model block is built and handed over as the
    # auto-tier reviewer's model.
    assert calls[2][:2] == ("zhipuai", "glm-4.7-flash")
    assert calls[2][2]["api_key"] == "k-review"
    assert built["auxiliary_task_models"]["auto_review"].id == "glm-4.7-flash"


def test_a_pick_mid_run_waits_for_the_run(svc, monkeypatch):
    built = []
    def build(sid, owner=None, under_own_lock=False):
        built.append(sid)
        agent = SimpleNamespace(
            user_id=svc._owner(owner),
            subscribe=lambda *a, **k: (lambda: None),
        )
        agent.set_permission_mode = lambda mode: None
        return agent

    monkeypatch.setattr(svc, "_build_agent", build)

    async def scenario():
        running = await svc._get_agent("a")
        lock = svc._get_session_lock("a")
        await lock.acquire()
        await svc.set_session_profile("a", "fast")
        assert svc._cached_agent_for_owner("a") is running  # cancel/steer still reach it
        lock.release()
        assert await svc._get_agent("a") is not running

    asyncio.run(scenario())


def test_session_model_routes(svc, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from agentica_gateway import deps
    from agentica_gateway.routes import chat as chat_routes

    app = FastAPI()

    @app.middleware("http")
    async def principal(request, call_next):
        request.state.principal = SimpleNamespace(user_id=svc._owner(None))
        return await call_next(request)

    app.include_router(chat_routes.router)
    app.dependency_overrides[deps.get_agent_service] = lambda: svc
    client = TestClient(app)

    got = client.get("/api/sessions/a/model").json()
    assert got["source"] == "default" and got["model_name"] == svc.model_name

    picked = client.post("/api/sessions/a/model", json={"profile": "fast"})
    assert picked.status_code == 200
    assert (picked.json()["profile"], picked.json()["source"]) == ("fast", "session")
    assert client.get("/api/sessions/b/model").json()["source"] == "default"

    assert client.post("/api/sessions/a/model", json={"profile": "nope"}).status_code == 404

    url = "/api/sessions/a/model"
    assert client.get(url).json()["reasoning_effort_options"] == ["high", "max"]
    assert client.post(url, json={"profile": "fast", "reasoning_effort_override": "unknown"}).status_code == 422
    assert client.post(url, json={"profile": "proj", "reasoning_effort_override": "max"}).status_code == 409
    changed = client.post(url, json={"profile": "fast", "reasoning_effort_override": "max"})
    assert changed.status_code == 200
    assert changed.json()["reasoning_effort_override"] == changed.json()["reasoning_effort"] == "max"
    assert svc.session_model_config("a")["reasoning_effort"] == "max"
    assert svc.session_log_for("a").get_reasoning_effort_override() == "max"
    assert client.post(url, json={"profile": "fast", "reasoning_effort_override": None}).json()["reasoning_effort"] == "high"
    client.post(url, json={"profile": "fast", "reasoning_effort_override": "max"})
    assert client.post(url, json={"profile": "proj"}).json()["reasoning_effort_override"] is None
    assert client.post(url, json={"profile": "fast"}).json()["reasoning_effort"] == "high"


def test_responses_effort_override_reaches_wire_format(svc):
    asyncio.run(svc.set_session_profile("a", "responses"))
    assert svc.session_model_config("a")["reasoning_effort_options"] == ["low", "medium"]
    asyncio.run(svc.set_session_reasoning_effort("a", "responses", "low"))
    agent = svc._build_agent("a")
    assert agent.model.request_kwargs["reasoning"]["effort"] == "low"
    assert "reasoning_effort" not in agent.model.request_kwargs


def test_effort_pins_an_inherited_profile_even_after_reset(svc):
    work_dir = svc.get_session_work_dir("a")
    set_project_profile(work_dir, "fast")
    assert svc.session_profile_source("a") == "project"
    asyncio.run(svc.set_session_reasoning_effort("a", "fast", "max"))
    set_project_profile(work_dir, "proj")
    assert svc.session_log_for("a").model_selection() == ("fast", "max")
    asyncio.run(svc.set_session_reasoning_effort("a", "fast", None))
    cfg = svc.session_model_config("a")
    assert (cfg["profile"], cfg["profile_source"], cfg["reasoning_effort"]) == ("fast", "session", "high")
    assert svc.session_log_for("a").model_selection() == ("fast", None)
    assert svc.session_model_config("b")["profile"] == "proj"


def test_effort_and_cached_agent_are_isolated_by_owner_for_the_same_session_id(svc, monkeypatch):
    sid = "shared-id"
    work_dir = svc.get_session_work_dir("a")
    for owner in ("alice", "bob"):
        svc.set_session_work_dir(sid, work_dir, owner=owner)

    monkeypatch.setattr(svc, "_build_agent", lambda sid, owner, under_own_lock=False: SimpleNamespace(
        user_id=svc._owner(owner),
        set_permission_mode=lambda mode: None,
        subscribe=lambda *a, **k: (lambda: None),
        effort=svc.session_model_config(sid, owner)["reasoning_effort"],
    ))

    async def scenario():
        await svc.set_session_profile(sid, "fast", owner="alice")
        await svc.set_session_profile(sid, "fast", owner="bob")
        alice = await svc._get_agent(sid, owner="alice")
        bob = await svc._get_agent(sid, owner="bob")
        await svc.set_session_reasoning_effort(sid, "fast", "max", owner="alice")

        next_alice = await svc._get_agent(sid, owner="alice", for_run=True)
        assert next_alice is not alice and next_alice.effort == "max"
        assert await svc._get_agent(sid, owner="bob", for_run=True) is bob
        assert bob.effort == "high"
        assert svc.session_log_for(sid, owner="alice").model_selection() == ("fast", "max")
        assert svc.session_log_for(sid, owner="bob").model_selection() == ("fast", None)

    asyncio.run(scenario())


def test_claude_off_uses_same_mode_as_the_cli(svc):
    from agentica.cli.runtime import get_model

    asyncio.run(svc.set_session_profile("a", "claude"))
    asyncio.run(svc.set_session_reasoning_effort("a", "claude", "off"))
    gateway_model = svc._build_agent("a").model
    cli_model = get_model("anthropic", "claude-opus-5", api_key="k-claude", reasoning_effort="off")
    assert gateway_model.request_kwargs.get("thinking") == cli_model.request_kwargs.get("thinking") is None
    assert "output_config" not in (gateway_model.request_kwargs.get("extra_body") or {})


def test_effort_written_by_cli_rebuilds_cached_agent(svc, monkeypatch):
    monkeypatch.setattr(svc, "_build_agent", lambda sid, owner, under_own_lock=False: SimpleNamespace(
        user_id=svc._owner(owner),
        set_permission_mode=lambda mode: None,
        subscribe=lambda *a, **k: (lambda: None),
        effort=svc.session_model_config(sid, owner)["reasoning_effort"],
    ))

    async def scenario():
        await svc.set_session_profile("a", "fast")
        running = await svc._get_agent("a")
        async with svc._get_session_lock("a"):
            svc.session_log_for("a").set_profile_effort("fast", "max")
            assert await svc._get_agent("a") is running
        async with svc._get_session_lock("a"):
            assert (await svc._get_agent("a", for_run=True)).effort == "max"

    asyncio.run(scenario())


def test_new_run_waits_for_latest_effort_if_old_agent_is_building(svc, monkeypatch):
    started = threading.Event()
    finish = threading.Event()

    def build(sid, owner, under_own_lock=False):
        effort = svc.session_model_config(sid, owner)["reasoning_effort"]
        started.set()
        assert finish.wait(5)
        return SimpleNamespace(
            user_id=svc._owner(owner),
            set_permission_mode=lambda mode: None,
            subscribe=lambda *a, **k: (lambda: None),
            effort=effort,
        )

    monkeypatch.setattr(svc, "_build_agent", build)

    async def scenario():
        await svc.set_session_profile("a", "fast")
        poll = asyncio.create_task(svc._get_agent("a"))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            await svc.set_session_reasoning_effort("a", "fast", "max")
        finally:
            finish.set()
        assert (await svc._get_agent("a", for_run=True)).effort == "max"
        assert (await poll).effort == "high"

    asyncio.run(scenario())


def test_new_run_stops_rebuilding_when_effort_keeps_changing(svc, monkeypatch):
    built = []

    def build(sid, owner, under_own_lock=False):
        effort = svc.session_model_config(sid, owner)["reasoning_effort"]
        built.append(effort)
        # Make the first two builds stale, then stop changing the sidecar.
        # The old unbounded loop returns a third agent instead of asking to retry.
        if len(built) <= 2:
            svc.session_log_for(sid, owner).set_profile_effort("fast", "max" if effort == "high" else "high")
        return SimpleNamespace(
            user_id=svc._owner(owner),
            set_permission_mode=lambda mode: None,
            subscribe=lambda *a, **k: (lambda: None),
            effort=effort,
        )

    monkeypatch.setattr(svc, "_build_agent", build)

    async def scenario():
        await svc.set_session_profile("a", "fast")
        lock = svc._get_session_lock("a")
        async with lock:
            with pytest.raises(RuntimeError) as exc:
                await asyncio.wait_for(svc._get_agent("a", for_run=True), timeout=5)
            assert str(exc.value) == "Session model changed repeatedly while it was being prepared. Please retry."
            assert built == ["high", "max"]
        async with lock:
            assert (await svc._get_agent("a", for_run=True)).effort == "high"
        assert built == ["high", "max", "high"]

    asyncio.run(scenario())


def test_sdk_gateway_and_self_manage_inherit_cli_cache_and_resilience_fields(svc, tmp_path, monkeypatch):
    from agentica.cli import self_manage as sm
    from agentica.config.profiles import get_profile, upsert_profile
    from agentica.model.defaults import create_profile_model_bundle

    upsert_profile(
        "full_cached",
        {
            "model_provider": "openai",
            "model_name": "claude-opus-5-5",
            "base_url": "https://proxy.example.com/v1",
            "api_key": "k-cached",
            "enable_cache_control": True,
            "cache_control_messages": 3,
            "cache_control_session_header": "X-Session-Id",
            "max_api_retry": 3,
            "compact_token_limit": 400000,
            "auxiliary_model": {
                "model_provider": "openai",
                "model_name": "fast-aux",
                "base_url": "https://proxy.example.com/v1",
                "api_key": "k-aux",
                "extra_body": {"thinking_enabled": False},
            },
            "fallback_models": [
                {
                    "model_provider": "openai",
                    "model_name": "gpt-fallback",
                    "base_url": "https://proxy.example.com/v1",
                    "api_key": "k-fb",
                    "wire_api": "responses",
                    "reasoning": "high",
                    "extra_headers": {"X-Fallback": "1"},
                }
            ],
        },
        make_active=False,
    )

    # 1) self_manage supports tuning prompt-cache fields on stored profiles
    sm.set_profile_field("cache_control_messages", "2", profile_name="full_cached", allow_active=False)
    assert get_profile("full_cached")["cache_control_messages"] == 2

    # 2) SDK profile bundle inherits full prompt-caching, auxiliary extra_body, and fallback chain
    bundle = create_profile_model_bundle("full_cached")
    assert bundle is not None
    assert bundle["model"].enable_cache_control is True
    assert bundle["model"].cache_control_messages == 2
    assert bundle["model"].cache_control_session_header == "X-Session-Id"
    assert bundle["auxiliary_model"].extra_body == {"thinking_enabled": False}
    assert len(bundle["fallback_models"]) == 1
    assert bundle["fallback_models"][0].id == "gpt-fallback"
    assert bundle["max_api_retry"] == 3
    assert bundle["compact_token_limit"] == 400000

    # 3) Gateway _build_agent wires auxiliary extra_body, fallback_models, max_api_retry, and ExperienceConfig
    asyncio.run(svc.set_session_profile("a", "full_cached"))
    captured = {}
    monkeypatch.setattr(
        svc_mod,
        "deep_agent",
        lambda **kw: captured.update(kw) or SimpleNamespace(**{**kw, "tools": [], "_session_log": None}),
    )
    svc._workspace = None
    svc._build_agent("a")
    assert captured["model"].enable_cache_control is True
    assert captured["model"].cache_control_session_header == "X-Session-Id"
    assert captured["auxiliary_model"].extra_body == {"thinking_enabled": False}
    assert len(captured["fallback_models"]) == 1
    assert captured["fallback_models"][0].id == "gpt-fallback"
    assert captured["max_api_retry"] == 3
    assert captured["session_profile"] == "full_cached"
    assert captured["experience_config"].capture_success_patterns is False
    assert captured["experience_config"].judge_every_n_turns == 10


def test_a_rebuilt_agent_keeps_the_chats_background_commands(svc, monkeypatch):
    """A model switch rebuilds the agent; its running commands must stay
    listable and stoppable, so the registry belongs to the chat, not the agent."""
    _built(svc, monkeypatch)
    monkeypatch.setattr(
        svc_mod, "deep_agent",
        lambda **kw: SimpleNamespace(**{**kw, "tools": [], "_session_log": None}),
    )
    svc._workspace = None
    first = svc._build_agent("a").background_process_registry
    asyncio.run(svc.set_session_profile("a", "fast"))
    second = svc._build_agent("a").background_process_registry

    assert first is not None and second is first
    assert svc._build_agent("b").background_process_registry is not first


def test_session_model_and_profiles_report_per_model_supports_images(svc, monkeypatch):
    """Switching a session to a vision model (e.g. gemini-4-hydrogen) reports
    supports_images=True on its own payload even when the default profile does not."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from agentica_gateway import deps
    from agentica_gateway.routes import chat as chat_routes
    from agentica_gateway.routes import settings as settings_routes

    profiles = {
        "text-only": {"model_provider": "openai", "model_name": "gpt-4"},
        "vision-gem": {"model_provider": "openai", "model_name": "gemini-4-hydrogen"},
    }
    monkeypatch.setattr("agentica_gateway.routes.chat.get_profiles", lambda: profiles)
    monkeypatch.setattr("agentica_gateway.services.agent_service.get_profiles", lambda: profiles)
    monkeypatch.setattr("agentica_gateway.services.agent_service.get_profile", lambda name: profiles.get(name) or {})
    monkeypatch.setattr("agentica_gateway.routes.settings.get_profiles", lambda: profiles)
    monkeypatch.setattr("agentica_gateway.routes.settings.get_active_profile_name", lambda: "text-only")

    app = FastAPI()

    @app.middleware("http")
    async def principal(request, call_next):
        request.state.principal = SimpleNamespace(user_id=svc._owner(None))
        return await call_next(request)

    app.include_router(chat_routes.router)
    app.include_router(settings_routes.router)
    app.dependency_overrides[deps.get_agent_service] = lambda: svc
    client = TestClient(app)

    res_profiles = client.get("/api/profiles").json()["profiles"]
    by_name = {p["name"]: p for p in res_profiles}
    assert by_name["text-only"]["supports_images"] is False
    assert by_name["vision-gem"]["supports_images"] is True

    picked = client.post("/api/sessions/a/model", json={"profile": "vision-gem"})
    assert picked.status_code == 200
    assert picked.json()["supports_images"] is True
    assert client.get("/api/sessions/a/model").json()["supports_images"] is True


def test_mid_run_model_switch_defers_log_coalesces_and_supports_undo(svc, monkeypatch):
    """Switching models while a run holds the session lock queues the switch
    until the run completes, supports undo (restoring exact meta), and avoids
    logging mid-turn model_switch rows."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from agentica_gateway import deps
    from agentica_gateway.routes import chat as chat_routes

    profiles = {
        "model-a": {"model_provider": "openai", "model_name": "gpt-a"},
        "model-b": {"model_provider": "openai", "model_name": "gpt-b"},
        "model-c": {"model_provider": "openai", "model_name": "gpt-c"},
    }
    monkeypatch.setattr("agentica_gateway.routes.chat.get_profiles", lambda: profiles)
    monkeypatch.setattr("agentica_gateway.services.agent_service.get_profiles", lambda: profiles)
    monkeypatch.setattr("agentica_gateway.services.agent_service.get_profile", lambda name: profiles.get(name) or {})
    monkeypatch.setattr(svc, "_default_model_config", lambda: {
        "profile": "model-a",
        "model_provider": "openai",
        "model_name": "gpt-a",
        "wire_api": "chat",
        "reasoning": "",
        "reasoning_effort": "",
    })

    app = FastAPI()

    @app.middleware("http")
    async def principal(request, call_next):
        request.state.principal = SimpleNamespace(user_id=svc._owner(None))
        return await call_next(request)

    app.include_router(chat_routes.router)
    app.dependency_overrides[deps.get_agent_service] = lambda: svc
    client = TestClient(app)

    log = svc.session_log_for("s-live")
    log.append("user", "hello")

    def switch_events():
        return [e for e in log.iter_raw_entries() if e.get("type") == "event" and e.get("name") == "model_switch"]

    # Simulate an active run holding the session lock.
    lock = svc._get_session_lock("s-live")
    asyncio.run(lock.acquire())
    try:
        # First mid-run switch: A -> B (deferred, nothing written yet).
        r1 = client.post("/api/sessions/s-live/model", json={"profile": "model-b"})
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["profile"] == "model-b"
        assert b1["applies_on"] == "next_turn"
        assert b1["pending_switch"]["from"]["model"] == "gpt-a"
        assert b1["pending_switch"]["to"]["model"] == "gpt-b"
        assert switch_events() == []
        assert svc.is_session_stale("s-live") is True

        # GET reflects the same pending state (survives page reload).
        g1 = client.get("/api/sessions/s-live/model").json()
        assert g1["applies_on"] == "next_turn"
        assert g1["pending_switch"] == b1["pending_switch"]

        # Second switch mid-run: B -> C coalesces against original A.
        r2 = client.post("/api/sessions/s-live/model", json={"profile": "model-c"})
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["pending_switch"]["from"]["model"] == "gpt-a"
        assert b2["pending_switch"]["to"]["model"] == "gpt-c"
        assert switch_events() == []

        # Undo restores exact original inherited meta (source=default) and clears stale.
        u1 = client.delete("/api/sessions/s-live/model/pending")
        assert u1.status_code == 200
        ub = u1.json()
        assert ub["profile"] == "model-a"
        assert ub["source"] == "default"
        assert ub["applies_on"] == "immediate"
        assert ub["pending_switch"] is None
        assert svc.is_session_stale("s-live") is False
        assert switch_events() == []

        # Repeating undo returns 409.
        assert client.delete("/api/sessions/s-live/model/pending").status_code == 409

        # Switching A -> B -> A auto-clears pending and stale without writing JSONL.
        assert client.post("/api/sessions/s-live/model", json={"profile": "model-b"}).json()["applies_on"] == "next_turn"
        back = client.post("/api/sessions/s-live/model", json={"profile": "model-a"}).json()
        assert back["applies_on"] == "immediate"
        assert back["pending_switch"] is None
        assert svc.is_session_stale("s-live") is False
        assert switch_events() == []

        # Switching A -> B and flushing when the turn finishes logs one model_switch.
        assert client.post("/api/sessions/s-live/model", json={"profile": "model-b"}).json()["applies_on"] == "next_turn"
        log.append("assistant", "reply from A", model="gpt-a")
        flushed = svc.flush_pending_model_switch("s-live")
        assert flushed == {
            "from": {"profile": "model-a", "provider": "openai", "model": "gpt-a"},
            "to": {"profile": "model-b", "provider": "openai", "model": "gpt-b"},
        }
        assert svc.flush_pending_model_switch("s-live") is None
        events = switch_events()
        assert len(events) == 1
        assert events[0]["from"]["model"] == "gpt-a"
        assert events[0]["to"]["model"] == "gpt-b"
    finally:
        lock.release()

    # While idle, switching logs immediately.
    idle = client.post("/api/sessions/s-live/model", json={"profile": "model-c"})
    assert idle.status_code == 200
    ib = idle.json()
    assert ib["applies_on"] == "immediate"
    assert ib["pending_switch"] is None
    assert len(switch_events()) == 2


def test_cold_start_mid_run_switch_keeps_current_turn_on_original_model_and_delete_clears_pending(svc, monkeypatch):
    """Switching models while a session's cold-start agent is still building under the run lock
    must not rebuild the in-flight turn onto the new model."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from agentica_gateway.routes import chat as chat_routes
    from agentica_gateway import deps

    profiles = {
        "model-a": {"model_provider": "openai", "model_name": "gpt-a"},
        "model-b": {"model_provider": "openai", "model_name": "gpt-b"},
    }
    monkeypatch.setattr("agentica_gateway.routes.chat.get_profiles", lambda: profiles)
    monkeypatch.setattr("agentica_gateway.services.agent_service.get_profiles", lambda: profiles)
    monkeypatch.setattr("agentica_gateway.services.agent_service.get_profile", lambda name: profiles.get(name) or {})
    monkeypatch.setattr(svc, "_default_model_config", lambda: {
        "profile": "model-a",
        "model_provider": "openai",
        "model_name": "gpt-a",
        "wire_api": "chat",
        "reasoning": "",
        "reasoning_effort": "",
    })

    started = threading.Event()
    finish = threading.Event()
    built_models = []

    def build(sid, owner, under_own_lock=False):
        snap = svc._building_model_cfg.get(svc._sk(sid, owner))
        cfg = snap if snap is not None else svc.session_model_config(sid, owner)
        built_models.append(cfg["model_name"])
        started.set()
        assert finish.wait(5)
        return SimpleNamespace(
            user_id=svc._owner(owner),
            set_permission_mode=lambda mode: None,
            subscribe=lambda *a, **k: (lambda: None),
            model_name=cfg["model_name"],
        )

    monkeypatch.setattr(svc, "_build_agent", build)

    app = FastAPI()

    @app.middleware("http")
    async def principal(request, call_next):
        request.state.principal = SimpleNamespace(user_id=svc._owner(None))
        return await call_next(request)

    app.include_router(chat_routes.router)
    app.dependency_overrides[deps.get_agent_service] = lambda: svc
    client = TestClient(app)

    async def scenario():
        lock = svc._get_session_lock("s-cold")
        async with lock:
            agent_task = asyncio.create_task(svc._get_agent("s-cold", for_run=True))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                resp = await asyncio.to_thread(
                    client.post, "/api/sessions/s-cold/model", json={"profile": "model-b"}
                )
                assert resp.status_code == 200
                assert resp.json()["applies_on"] == "next_turn"
            finally:
                finish.set()
            agent = await agent_task
            assert agent.model_name == "gpt-a"
            assert built_models == ["gpt-a"]
            assert svc._sk("s-cold") in svc._pending_model_switches

        svc.delete_session("s-cold")
        assert svc._sk("s-cold") not in svc._pending_model_switches

    asyncio.run(scenario())
