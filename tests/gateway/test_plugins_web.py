# -*- coding: utf-8 -*-
"""Plugins panel over HTTP: skills CRUD must see its own writes, MCP CRUD."""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # Never touch the real ~/.agentica: skills are files and MCP is a JSON file.
    home = tmp_path / "home"
    skills = home / "skills"
    skills.mkdir(parents=True)
    monkeypatch.setenv("AGENTICA_HOME", str(home))
    monkeypatch.setenv("AGENTICA_SKILL_DIR", str(skills))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")

    from agentica_gateway import deps
    from agentica_gateway.main import app
    from agentica_gateway.routes import plugins

    monkeypatch.setattr(plugins, "AGENTICA_HOME", str(home))
    monkeypatch.setattr(plugins, "AGENTICA_SKILL_DIR", str(skills))
    # Only this project's dir is searched, so the developer's own
    # ~/.claude/skills tree cannot leak into the assertions.
    monkeypatch.setattr(
        plugins.SkillLoader, "get_search_paths",
        lambda self, include_system=False: [(skills, "user")],
    )

    svc = MagicMock()
    svc._ensure_initialized = AsyncMock()
    svc._invalidate_cache = AsyncMock()
    with TestClient(app, raise_server_exceptions=False) as c:
        original = deps.agent_service
        deps.agent_service = svc
        yield c, svc, home
        deps.agent_service = original


def _names(resp):
    return [s["name"] for s in resp.json()["skills"]]


def test_listing_keeps_bundled_skills_in_the_global_registry(client, monkeypatch):
    """The routes reload the registry the gateway expands /skill turns from;
    dropping bundled skills there made /worktree stop expanding in the web."""
    c, _, _ = client
    from agentica_gateway.routes import plugins

    seen = []
    monkeypatch.setattr(
        plugins.SkillLoader, "get_search_paths",
        lambda self, include_system=False: seen.append(include_system) or [],
    )
    assert c.get("/api/skills").status_code == 200
    assert seen == [True]


class TestSkillsCrud:
    """The registry is process-global and keeps the first entry per name, so a
    route that only calls load_all() serves a stale listing forever: an edit
    returned 200 with the old body still shown, and a delete kept listing the
    skill. Every one of these assertions fails on load_all()."""

    def test_created_skill_appears_in_the_listing(self, client):
        c, svc, _ = client
        assert _names(c.get("/api/skills")) == []
        created = c.post("/api/skills", json={
            "name": "web-skill", "description": "made by the panel",
            "trigger": "/web", "content": "# Web\nBODY-ONE",
        })
        assert created.status_code == 200, created.text
        listed = c.get("/api/skills")
        assert _names(listed) == ["web-skill"]
        row = listed.json()["skills"][0]
        assert row["editable"] is True and row["trigger"] == "/web"
        assert row["slash"] == "/web"
        # An agent already built for this session has the old catalogue frozen.
        svc._invalidate_cache.assert_awaited()

    def test_update_is_visible_to_the_next_read(self, client):
        c, _, _ = client
        c.post("/api/skills", json={
            "name": "web-skill", "description": "first", "content": "# Web\nBODY-ONE",
        })
        updated = c.put("/api/skills/web-skill", json={
            "description": "second", "content": "# Web\nBODY-TWO",
        })
        assert updated.status_code == 200, updated.text
        detail = c.get("/api/skills/web-skill").json()
        assert "BODY-TWO" in detail["content"]
        assert detail["description"] == "second"

    def test_omitted_fields_keep_their_previous_value(self, client):
        c, _, _ = client
        c.post("/api/skills", json={
            "name": "web-skill", "description": "first",
            "trigger": "/web", "content": "# Web\nBODY-ONE",
        })
        c.put("/api/skills/web-skill", json={"description": "second"})
        detail = c.get("/api/skills/web-skill").json()
        assert detail["trigger"] == "/web"
        assert "BODY-ONE" in detail["content"]

    def test_deleted_skill_leaves_the_listing(self, client):
        c, _, _ = client
        c.post("/api/skills", json={"name": "web-skill", "description": "d", "content": "x"})
        removed = c.delete("/api/skills/web-skill")
        assert removed.status_code == 200
        assert _names(c.get("/api/skills")) == []
        assert c.get("/api/skills/web-skill").status_code == 404

    def test_duplicate_name_is_refused(self, client):
        c, _, _ = client
        c.post("/api/skills", json={"name": "web-skill", "description": "d", "content": "x"})
        again = c.post("/api/skills", json={"name": "web-skill", "description": "d", "content": "x"})
        assert again.status_code == 400


class TestMcpCrud:
    def test_add_list_delete(self, client):
        c, svc, home = client
        added = c.post("/api/mcp/servers", json={
            "name": "ctx7", "command": "npx", "args": ["-y", "ctx7"], "env": {"TOKEN": "x"},
        })
        assert added.status_code == 200, added.text
        row = c.get("/api/mcp/servers").json()["servers"][0]
        assert row["type"] == "stdio" and row["args"] == ["-y", "ctx7"]
        # env values are secrets; only the key names are published.
        assert row["env_keys"] == ["TOKEN"]
        saved = json.loads((home / "mcp.json").read_text(encoding="utf-8"))
        assert saved["mcpServers"]["ctx7"]["env"] == {"TOKEN": "x"}
        svc._invalidate_cache.assert_awaited()

        assert c.delete("/api/mcp/servers/ctx7").status_code == 200
        assert c.get("/api/mcp/servers").json()["servers"] == []
        assert c.delete("/api/mcp/servers/ctx7").status_code == 404

    def test_legacy_mcp_config_json_is_still_listed(self, client):
        c, _, home = client
        (home / "mcp_config.json").write_text(
            json.dumps({"mcpServers": {"legacy": {"command": "echo", "args": ["ok"]}}}),
            encoding="utf-8",
        )
        rows = c.get("/api/mcp/servers").json()["servers"]
        assert [r["name"] for r in rows] == ["legacy"]

    def test_url_server_is_sse(self, client):
        c, _, _ = client
        c.post("/api/mcp/servers", json={"name": "remote", "url": "https://example.com/sse"})
        row = c.get("/api/mcp/servers").json()["servers"][0]
        assert row["type"] == "sse" and row["url"] == "https://example.com/sse"

    def test_neither_command_nor_url_is_refused(self, client):
        c, _, _ = client
        resp = c.post("/api/mcp/servers", json={"name": "empty"})
        assert resp.status_code == 400

    def test_defer_loading_toggle_and_import_routes(self, client, tmp_path, monkeypatch):
        c, svc, home = client
        fake_home = tmp_path / "ext_home"
        fake_home.mkdir()
        (fake_home / ".claude.json").write_text(json.dumps({
            "mcpServers": {"cc-srv": {"command": "npx", "args": ["-y", "demo"], "env": {"SECRET": "val"}}}
        }), encoding="utf-8")
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
        monkeypatch.delenv("CODEX_HOME", raising=False)

        prev = c.get("/api/mcp/import/preview")
        assert prev.status_code == 200
        srvs = prev.json()["servers"]
        assert len(srvs) == 1
        assert srvs[0]["name"] == "cc-srv"
        assert "config" not in srvs[0]
        assert srvs[0]["env_keys"] == ["SECRET"]

        imp = c.post("/api/mcp/import", json={"names": ["cc-srv"], "defer_loading": True})
        assert imp.status_code == 200
        assert imp.json()["imported"] == [{"name": "cc-srv", "source": "claude-code"}]
        row = c.get("/api/mcp/servers").json()["servers"][0]
        assert row["defer_loading"] is True

        toggled = c.put("/api/mcp/servers/cc-srv", json={"defer_loading": False})
        assert toggled.status_code == 200
        assert toggled.json()["defer_loading"] is False
        row2 = c.get("/api/mcp/servers").json()["servers"][0]
        assert row2["defer_loading"] is False
        stored = json.loads((home / "mcp.json").read_text(encoding="utf-8"))
        assert stored["mcpServers"]["cc-srv"]["defer_loading"] is False
