# -*- coding: utf-8 -*-
"""Plugins panel over HTTP: skills CRUD must see its own writes, MCP CRUD."""
import io
import json
import os
import zipfile
from pathlib import Path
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


class TestProjectSkillsAreEditable:
    """A project skill outranks $AGENTICA_SKILL_DIR, so a copy written there
    would stay shadowed by the original: it is edited and deleted in its own
    directory. Only package-bundled skills are read-only."""

    @staticmethod
    def _with_project_skills(client, monkeypatch, tmp_path, *, body="BODY-ONE"):
        c, _svc, home = client
        from agentica_gateway.routes import plugins

        project = tmp_path / "proj" / ".agentica" / "skills"
        (project / "proj-skill").mkdir(parents=True)
        (project / "proj-skill" / "SKILL.md").write_text(
            f"---\nname: proj-skill\ndescription: from the repo\n---\n\n# Proj\n{body}\n",
            encoding="utf-8",
        )
        skills = home / "skills"
        monkeypatch.setattr(
            plugins.SkillLoader, "get_search_paths",
            lambda self, include_system=False: [(project, "project"), (skills, "user")],
        )
        return c, plugins, project, skills

    def test_project_skill_is_listed_as_editable_and_written_in_place(self, client, monkeypatch, tmp_path):
        c, _plugins, project, skills = self._with_project_skills(client, monkeypatch, tmp_path)
        row = c.get("/api/skills").json()["skills"][0]
        assert row["group"] == "project"
        assert row["editable"] is True
        assert row["write_mode"] == "in_place"

        updated = c.put("/api/skills/proj-skill", json={"description": "second", "content": "# Proj\nBODY-TWO"})
        assert updated.status_code == 200, updated.text
        assert updated.json()["write_mode"] == "in_place"
        assert updated.json()["copied"] is False
        assert "BODY-TWO" in (project / "proj-skill" / "SKILL.md").read_text(encoding="utf-8")
        assert not (skills / "proj-skill").exists(), "no shadowed copy in $AGENTICA_SKILL_DIR"
        assert "BODY-TWO" in c.get("/api/skills/proj-skill").json()["content"]

    def test_project_skill_can_be_deleted(self, client, monkeypatch, tmp_path):
        c, _plugins, project, _skills = self._with_project_skills(client, monkeypatch, tmp_path)
        assert c.delete("/api/skills/proj-skill").status_code == 200
        assert not (project / "proj-skill").exists()
        assert _names(c.get("/api/skills")) == []

    def test_symlinked_project_skill_is_copied_into_its_own_slot(self, client, monkeypatch, tmp_path):
        c, _plugins, project, _skills = self._with_project_skills(client, monkeypatch, tmp_path)
        external = tmp_path / "external" / "proj-skill"
        external.mkdir(parents=True)
        (external / "SKILL.md").write_text(
            "---\nname: proj-skill\ndescription: synced\n---\n\n# Proj\nEXTERNAL\n", encoding="utf-8",
        )
        (project / "proj-skill" / "SKILL.md").unlink()
        (project / "proj-skill").rmdir()
        (project / "proj-skill").symlink_to(external, target_is_directory=True)

        row = c.get("/api/skills").json()["skills"][0]
        assert row["write_mode"] == "copy_in_place"

        updated = c.put("/api/skills/proj-skill", json={"content": "# Proj\nBODY-TWO"})
        assert updated.status_code == 200, updated.text
        assert updated.json()["copied"] is True
        assert updated.json()["copied_to_home"] is False
        slot = project / "proj-skill"
        assert slot.is_dir() and not slot.is_symlink()
        assert "BODY-TWO" in (slot / "SKILL.md").read_text(encoding="utf-8")
        assert "EXTERNAL" in (external / "SKILL.md").read_text(encoding="utf-8"), "the original must not be touched"

    def test_copy_in_place_failure_keeps_the_original_link(self, client, monkeypatch, tmp_path):
        c, plugins, project, _skills = self._with_project_skills(client, monkeypatch, tmp_path)
        external = tmp_path / "external" / "proj-skill"
        external.mkdir(parents=True)
        (external / "SKILL.md").write_text(
            "---\nname: proj-skill\ndescription: synced\n---\n\n# Proj\nEXTERNAL\n", encoding="utf-8",
        )
        (project / "proj-skill" / "SKILL.md").unlink()
        (project / "proj-skill").rmdir()
        slot = project / "proj-skill"
        slot.symlink_to(external, target_is_directory=True)

        real_rename = os.rename

        def flaky(src, dst):
            # The copy is in place but swapping it for the link fails.
            if Path(dst) == slot and not Path(src).is_symlink():
                raise OSError("boom")
            return real_rename(src, dst)

        monkeypatch.setattr(plugins.os, "rename", flaky)
        resp = c.put("/api/skills/proj-skill", json={"content": "# Proj\nBODY-TWO"})
        assert resp.status_code == 500
        assert slot.is_symlink() and slot.resolve() == external.resolve()
        assert "EXTERNAL" in (external / "SKILL.md").read_text(encoding="utf-8")
        assert not [p for p in project.iterdir() if p.name.startswith(".skill-cow-")]

    def test_root_level_skill_is_never_deleted_with_its_siblings(self, client, monkeypatch, tmp_path):
        """A SKILL.md at the root of a skills dir makes that whole dir one
        "skill": deleting it would take every sibling skill with it."""
        c, plugins, project, skills = self._with_project_skills(client, monkeypatch, tmp_path)
        for name in ("alpha", "beta"):
            (project / name).mkdir()
            (project / name / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: sibling\n---\n\nBODY\n", encoding="utf-8",
            )
        (project / "SKILL.md").write_text(
            "---\nname: root-skill\ndescription: at the root\n---\n\nROOT-ONE\n", encoding="utf-8",
        )
        rows = c.get("/api/skills").json()["skills"]
        assert [r["name"] for r in rows] == ["root-skill"], "discovery stops at the root SKILL.md"

        assert c.put("/api/skills/root-skill", json={"content": "ROOT-TWO"}).status_code == 200
        assert "ROOT-TWO" in (project / "SKILL.md").read_text(encoding="utf-8")
        removed = c.delete("/api/skills/root-skill")
        assert removed.status_code == 409, removed.text
        for name in ("alpha", "beta"):
            assert (project / name / "SKILL.md").is_file(), "siblings must survive"

    def test_deleting_a_symlinked_project_skill_keeps_the_external_target(self, client, monkeypatch, tmp_path):
        c, _plugins, project, _skills = self._with_project_skills(client, monkeypatch, tmp_path)
        external = tmp_path / "external" / "proj-skill"
        external.mkdir(parents=True)
        (external / "SKILL.md").write_text(
            "---\nname: proj-skill\ndescription: synced\n---\n\nEXTERNAL\n", encoding="utf-8",
        )
        (project / "proj-skill" / "SKILL.md").unlink()
        (project / "proj-skill").rmdir()
        (project / "proj-skill").symlink_to(external, target_is_directory=True)

        assert c.delete("/api/skills/proj-skill").status_code == 200
        assert not (project / "proj-skill").exists() and not (project / "proj-skill").is_symlink()
        assert (external / "SKILL.md").is_file()

    def test_bundled_skills_stay_read_only(self, client, monkeypatch):
        c, _svc, home = client
        from agentica_gateway.routes import plugins

        bundled_dir = plugins.SkillLoader.BUNDLED_SKILL_DIR
        skills = home / "skills"
        monkeypatch.setattr(
            plugins.SkillLoader, "get_search_paths",
            lambda self, include_system=False: [(bundled_dir, "bundled"), (skills, "user")],
        )
        rows = c.get("/api/skills").json()["skills"]
        bundled = [r for r in rows if r["group"] == "bundled"]
        assert bundled, "expected package-bundled skills"
        assert all(r["editable"] is False for r in bundled)
        assert all(r["write_mode"] == "read_only" for r in bundled)

        target = bundled[0]
        assert c.put(f"/api/skills/{target['name']}", json={"description": "x"}).status_code == 404
        assert c.delete(f"/api/skills/{target['name']}").status_code == 404
        assert target["name"] in _names(c.get("/api/skills"))
        assert (Path(target["path"]) / "SKILL.md").is_file(), "the package directory must be untouched"


class TestUserSkillWriteTargets:
    """Non-project skills keep copying into $AGENTICA_SKILL_DIR, without ever
    destroying a directory that already belongs to another skill."""

    @staticmethod
    def _with_extra_paths(client, monkeypatch, tmp_path, extra):
        c, _svc, home = client
        from agentica_gateway.routes import plugins

        skills = home / "skills"
        monkeypatch.setattr(
            plugins.SkillLoader, "get_search_paths",
            lambda self, include_system=False: [(extra, "managed"), (skills, "user")],
        )
        return c, plugins, skills

    @staticmethod
    def _skill(root, dirname, name, body="BODY-ONE"):
        (root / dirname).mkdir(parents=True)
        (root / dirname / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\n---\n\n{body}\n", encoding="utf-8",
        )
        return root / dirname

    def test_slug_collision_never_destroys_the_other_skill(self, client, monkeypatch, tmp_path):
        extra = tmp_path / "extra"
        c, _plugins, skills = self._with_extra_paths(client, monkeypatch, tmp_path, extra)
        self._skill(extra, "foo-bar-src", "Foo Bar")
        theirs = self._skill(skills, "foo-bar", "foo-bar", body="THEIRS")
        (theirs / "references").mkdir()
        (theirs / "references" / "keep.md").write_text("keep", encoding="utf-8")

        updated = c.put("/api/skills/Foo Bar", json={"content": "EDITED"})
        assert updated.status_code == 200, updated.text
        assert updated.json()["write_mode"] == "copy_to_home"
        assert updated.json()["path"].endswith("foo-bar-2")
        assert "THEIRS" in (theirs / "SKILL.md").read_text(encoding="utf-8")
        assert (theirs / "references" / "keep.md").is_file()
        assert "EDITED" in (skills / "foo-bar-2" / "SKILL.md").read_text(encoding="utf-8")

    def test_symlink_inside_the_skill_dir_is_copy_in_place(self, client, monkeypatch, tmp_path):
        c, _plugins, skills = self._with_extra_paths(client, monkeypatch, tmp_path, tmp_path / "extra")
        external = tmp_path / "external" / "s"
        self._skill(tmp_path / "external", "s", "s", body="EXTERNAL")
        (skills / "s").symlink_to(external, target_is_directory=True)

        row = c.get("/api/skills").json()["skills"][0]
        assert row["write_mode"] == "copy_in_place", row

        updated = c.put("/api/skills/s", json={"content": "EDITED"})
        assert updated.status_code == 200, updated.text
        assert updated.json()["write_mode"] == "copy_in_place"
        assert updated.json()["copied_to_home"] is False
        assert (skills / "s").is_dir() and not (skills / "s").is_symlink()
        assert "EXTERNAL" in (external / "SKILL.md").read_text(encoding="utf-8")

    def test_external_skill_is_copied_home_and_wins(self, client, monkeypatch, tmp_path):
        extra = tmp_path / "extra"
        c, _plugins, skills = self._with_extra_paths(client, monkeypatch, tmp_path, extra)
        self._skill(extra, "ext-skill", "ext-skill")

        updated = c.put("/api/skills/ext-skill", json={"description": "second", "content": "EDITED"})
        assert updated.status_code == 200, updated.text
        assert updated.json()["copied_to_home"] is True
        assert "EDITED" in (skills / "ext-skill" / "SKILL.md").read_text(encoding="utf-8")
        row = next(r for r in c.get("/api/skills").json()["skills"] if r["name"] == "ext-skill")
        assert row["description"] == "second"
        assert row["path"].startswith(str(skills))

    def test_registry_sees_the_new_description_and_trigger_after_put(self, client):
        """description / trigger are parse-time fields and the process-global
        registry keeps the first entry per name, so a write must reload it."""
        from agentica.skills.skill_registry import get_skill_registry

        c, _svc, _home = client
        c.post("/api/skills", json={"name": "web-skill", "description": "first", "trigger": "/old", "content": "x"})
        assert c.put("/api/skills/web-skill", json={"description": "second", "trigger": "/new"}).status_code == 200
        skill = get_skill_registry().get("web-skill")
        assert skill.description == "second"
        assert skill.trigger == "/new"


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
            json.dumps({
                "meta": {"keep": True},
                "mcpServers": {"legacy": {"command": "echo", "args": ["ok"]}},
            }),
            encoding="utf-8",
        )
        rows = c.get("/api/mcp/servers").json()["servers"]
        assert [r["name"] for r in rows] == ["legacy"]
        # Mutating while only legacy mcp_config.json exists writes back in place
        # (never shadowing it with a new mcp.json) and preserves extra top-level keys.
        added = c.post("/api/mcp/servers", json={"name": "extra", "command": "echo", "args": ["hi"]})
        assert added.status_code == 200
        assert not (home / "mcp.json").exists()
        saved = json.loads((home / "mcp_config.json").read_text(encoding="utf-8"))
        assert saved["meta"] == {"keep": True}
        assert set(saved["mcpServers"]) == {"legacy", "extra"}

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


def _skill_zip(entries: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


class TestSkillsGroupsAndUpload:
    def test_listing_marks_user_skills_as_user_group(self, client):
        c, _, _ = client
        c.post("/api/skills", json={"name": "mine", "description": "d", "content": "x"})
        row = c.get("/api/skills").json()["skills"][0]
        assert row["group"] == "user"

    def test_upload_zip_installs_all_files(self, client):
        c, svc, home = client
        package = _skill_zip({
            "my-skill/SKILL.md": "---\nname: zip-skill\ndescription: from zip\n---\n\n# Body",
            "my-skill/scripts/run.sh": "#!/bin/sh\necho hi\n",
            "my-skill/references/notes.md": "ref",
        })
        resp = c.post(
            "/api/skills/upload",
            files={"file": ("my-skill.zip", package, "application/zip")},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["slug"] == "zip-skill"
        target = home / "skills" / "zip-skill"
        assert (target / "SKILL.md").is_file()
        assert (target / "scripts" / "run.sh").read_text(encoding="utf-8").startswith("#!/bin/sh")
        assert (target / "references" / "notes.md").is_file()
        listed = c.get("/api/skills").json()["skills"]
        assert [s["name"] for s in listed] == ["zip-skill"]
        svc._invalidate_cache.assert_awaited()

    def test_upload_zip_without_skill_md_is_refused(self, client):
        c, _, _ = client
        package = _skill_zip({"README.md": "no skill here"})
        resp = c.post(
            "/api/skills/upload",
            files={"file": ("bad.zip", package, "application/zip")},
        )
        assert resp.status_code == 400
        assert "SKILL.md" in resp.json()["detail"]

    def test_upload_zip_rejects_path_traversal(self, client):
        c, _, _ = client
        package = _skill_zip({"../evil/SKILL.md": "---\nname: x\ndescription: y\n---\n"})
        resp = c.post(
            "/api/skills/upload",
            files={"file": ("evil.zip", package, "application/zip")},
        )
        assert resp.status_code == 400

    def test_upload_zip_requires_frontmatter(self, client):
        c, _, _ = client
        package = _skill_zip({"s/SKILL.md": "# no frontmatter"})
        resp = c.post(
            "/api/skills/upload",
            files={"file": ("s.zip", package, "application/zip")},
        )
        assert resp.status_code == 400


class TestSkillHubRoutes:
    def test_search_and_install_route_through_hub(self, client, monkeypatch):
        c, svc, _ = client
        from agentica.skills import hub

        class Meta:
            name = "pdf"
            description = "Work with PDFs"
            source = "skills-sh"
            identifier = "skills-sh/pdf"
            trust_level = "community"
            repo = "owner/repo"
            path = "skills/pdf"
            tags = ["pdf"]

        monkeypatch.setattr(hub, "unified_search", lambda q, sources=None, source_filter="all", limit=10, deduplicate=True: [Meta()])
        monkeypatch.setattr(hub, "hub_install", lambda identifier, category="", force=False, sources=None: (True, "ok"))
        found = c.get("/api/skills/hub/search?q=pdf")
        assert found.status_code == 200
        assert found.json()["results"][0]["identifier"] == "skills-sh/pdf"
        installed = c.post("/api/skills/hub/install", json={"identifier": "skills-sh/pdf"})
        assert installed.status_code == 200
        svc._invalidate_cache.assert_awaited()

    def test_install_failure_returns_detail(self, client, monkeypatch):
        c, _, _ = client
        from agentica.skills import hub

        monkeypatch.setattr(hub, "hub_install", lambda *a, **k: (False, "blocked by scan"))
        resp = c.post("/api/skills/hub/install", json={"identifier": "x/y"})
        assert resp.status_code == 400
        assert "blocked by scan" in resp.json()["detail"]


class TestCliToolsCrud:
    def test_add_list_delete(self, client):
        c, svc, home = client
        added = c.post("/api/cli-tools", json={
            "name": "gh", "description": "GitHub CLI", "command": "gh",
            "args": ["api"], "env": {"TOKEN": "x"}, "timeout": 30,
        })
        assert added.status_code == 200, added.text
        rows = c.get("/api/cli-tools").json()["tools"]
        assert rows == [{
            "name": "gh", "description": "GitHub CLI", "command": "gh",
            "args": ["api"], "env_keys": ["TOKEN"], "timeout": 30.0,
        }]
        stored = json.loads((home / "cli_tools.json").read_text(encoding="utf-8"))
        assert stored["cliTools"]["gh"]["env"] == {"TOKEN": "x"}
        svc._invalidate_cache.assert_awaited()
        assert c.delete("/api/cli-tools/gh").status_code == 200
        assert c.get("/api/cli-tools").json()["tools"] == []
        assert c.delete("/api/cli-tools/gh").status_code == 404

    def test_invalid_name_and_duplicate_are_refused(self, client):
        c, _, _ = client
        assert c.post("/api/cli-tools", json={"name": "bad name!", "command": "x"}).status_code == 400
        assert c.post("/api/cli-tools", json={"name": "execute", "command": "x"}).status_code == 400
        assert c.post("/api/cli-tools", json={"name": "gh", "command": "gh"}).status_code == 200
        assert c.post("/api/cli-tools", json={"name": "gh", "command": "gh"}).status_code == 400


class TestCliToolRuntime:
    def test_cli_tool_runs_command_and_reports_output(self, tmp_path):
        import asyncio

        from agentica.tools.cli_tool import CliTool

        tool = CliTool(configs={"echoer": {"command": "echo", "description": "echo args"}})
        assert list(tool.functions) == ["echoer"]
        out = asyncio.run(tool.functions["echoer"].entrypoint(args="hello world"))
        assert "exit_code: 0" in out
        assert "hello world" in out
        cat = CliTool(configs={"catter": {"command": "cat"}})
        out2 = asyncio.run(cat.functions["catter"].entrypoint(args="", input="from-stdin"))
        assert "from-stdin" in out2

    def test_cli_tool_is_classified_like_execute_in_read_only_mode(self):
        from agentica.agent.approvals import SessionGrants, classify
        from agentica.model.base import Function, FunctionCall
        from agentica.tools.cli_tool import CliTool

        tool = CliTool(configs={"gh": {"command": "gh", "description": "GitHub CLI"}})
        names = list(tool.functions)
        assert names == ["gh"]
        grants = SessionGrants()
        read_fc = FunctionCall(function=Function(name=names[0]), arguments={"args": "issue list"}, call_id="c1")
        write_fc = FunctionCall(function=Function(name=names[0]), arguments={"args": "issue create --title x"}, call_id="c2")
        try:
            # Unknown CLIs are not on the read-only allow-list, so Read Only parks them.
            assert classify("read-only", read_fc, grants, work_dir=None) == "ask"
            assert classify("read-only", write_fc, grants, work_dir=None) == "ask"
            assert classify("auto", write_fc, grants, work_dir=None) == "allow"
        finally:
            from agentica.tools.cli_tool import _ACTIVE_CLI_TOOLS

            _ACTIVE_CLI_TOOLS.pop(names[0], None)

    def test_cli_tool_loads_from_config_file(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        home.mkdir()
        (home / "cli_tools.json").write_text(json.dumps({
            "cliTools": {"echoer": {"command": "echo", "description": "d"}},
        }), encoding="utf-8")
        monkeypatch.setenv("AGENTICA_HOME", str(home))
        from agentica.tools.cli_tool import CliTool, load_cli_tool_configs

        assert list(load_cli_tool_configs()) == ["echoer"]
        assert list(CliTool().functions) == ["echoer"]


class TestSkillCopyOnWriteAndSymlink:
    def test_editing_external_skill_copies_to_agentica_home_without_mutating_source(
        self, client, tmp_path, monkeypatch,
    ):
        c, svc, home = client
        from agentica_gateway.routes import plugins

        ext_root = tmp_path / "claude_skills"
        ext_skill = ext_root / "ext-skill"
        (ext_skill / "references").mkdir(parents=True)
        orig_md = "---\nname: ext-skill\ndescription: original\nlicense: MIT\n---\n\nORIG-BODY"
        (ext_skill / "SKILL.md").write_text(orig_md, encoding="utf-8")
        (ext_skill / "references" / "guide.md").write_text("keep-me", encoding="utf-8")

        agentica_skills = home / "skills"
        monkeypatch.setattr(
            plugins.SkillLoader, "get_search_paths",
            lambda self, include_system=False: [
                (agentica_skills, "user"),
                (ext_root, "managed"),
            ],
        )

        listed = c.get("/api/skills").json()["skills"]
        assert len(listed) == 1
        assert listed[0]["group"] == "user"
        assert listed[0]["editable"] is True
        assert listed[0]["in_agentica_home"] is False

        upd = c.put("/api/skills/ext-skill", json={"description": "edited", "content": "NEW-BODY"})
        assert upd.status_code == 200, upd.text
        assert upd.json()["copied_to_home"] is True

        # Original external skill is completely untouched.
        assert (ext_skill / "SKILL.md").read_text(encoding="utf-8") == orig_md
        # Local copy lives under ~/.agentica/skills and keeps companion files + metadata.
        local_dir = agentica_skills / "ext-skill"
        assert local_dir.is_dir() and not local_dir.is_symlink()
        assert (local_dir / "references" / "guide.md").read_text(encoding="utf-8") == "keep-me"
        detail = c.get("/api/skills/ext-skill").json()
        assert detail["description"] == "edited"
        assert "NEW-BODY" in detail["content"]
        assert detail["license"] == "MIT"
        assert detail["in_agentica_home"] is True
        svc._invalidate_cache.assert_awaited()

    def test_editing_and_deleting_symlinked_skill_preserves_target(self, client, tmp_path):
        c, _, home = client
        target = tmp_path / "shared_cc_skill"
        target.mkdir()
        orig = "---\nname: linked\ndescription: shared\n---\n\nSHARED"
        (target / "SKILL.md").write_text(orig, encoding="utf-8")

        link_path = home / "skills" / "linked"
        link_path.symlink_to(target)

        listed = c.get("/api/skills").json()["skills"]
        assert listed[0]["is_symlink"] is True
        assert listed[0]["in_agentica_home"] is False
        assert listed[0]["editable"] is True

        # Editing replaces the symlink with a real copy in its own slot (the
        # slot is already inside $AGENTICA_SKILL_DIR, so nothing is copied
        # elsewhere), leaving the target untouched.
        upd = c.put("/api/skills/linked", json={"description": "local-edit", "content": "LOCAL"})
        assert upd.status_code == 200, upd.text
        assert upd.json()["write_mode"] == "copy_in_place"
        assert upd.json()["copied_to_home"] is False
        assert not link_path.is_symlink() and link_path.is_dir()
        assert (target / "SKILL.md").read_text(encoding="utf-8") == orig

        # Re-create a symlink and verify DELETE only unlinks it.
        import shutil
        shutil.rmtree(link_path)
        link_path.symlink_to(target)
        assert c.delete("/api/skills/linked").status_code == 200
        assert not link_path.exists() and not link_path.is_symlink()
        assert (target / "SKILL.md").read_text(encoding="utf-8") == orig


class TestMcpAndCliToolEditing:
    def test_mcp_full_edit_preserves_untouched_env_and_unsets_removed_keys(self, client):
        c, _, home = client
        c.post("/api/mcp/servers", json={
            "name": "srv", "command": "npx", "args": ["-y", "v1"],
            "env": {"KEEP": "secret1", "DROP": "secret2"}, "timeout": 15,
        })
        upd = c.put("/api/mcp/servers/srv", json={
            "command": "uvx", "args": ["v2"],
            "env": {"NEW": "secret3"}, "unset_env": ["DROP"],
            "timeout": 45, "defer_loading": True,
        })
        assert upd.status_code == 200, upd.text
        stored = json.loads((home / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]["srv"]
        assert stored["command"] == "uvx" and stored["args"] == ["v2"]
        assert stored["env"] == {"KEEP": "secret1", "NEW": "secret3"}
        assert stored["timeout"] == 45.0 and stored["defer_loading"] is True

        # Switching to sse clears stdio fields.
        upd2 = c.put("/api/mcp/servers/srv", json={"url": "https://example.com/sse"})
        assert upd2.status_code == 200, upd2.text
        stored2 = json.loads((home / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]["srv"]
        assert stored2["url"] == "https://example.com/sse"
        assert "command" not in stored2 and "args" not in stored2

    def test_cli_tool_full_edit_updates_fields_and_merges_env(self, client):
        c, svc, home = client
        c.post("/api/cli-tools", json={
            "name": "gh", "description": "old", "command": "gh",
            "args": ["api"], "env": {"KEEP": "k1", "OLD": "o1"}, "timeout": 30,
        })
        upd = c.put("/api/cli-tools/gh", json={
            "description": "new desc", "command": "/usr/local/bin/gh",
            "args": ["pr", "list"], "env": {"ADDED": "a1"}, "unset_env": ["OLD"],
            "timeout": 90,
        })
        assert upd.status_code == 200, upd.text
        stored = json.loads((home / "cli_tools.json").read_text(encoding="utf-8"))["cliTools"]["gh"]
        assert stored["description"] == "new desc"
        assert stored["command"] == "/usr/local/bin/gh"
        assert stored["args"] == ["pr", "list"]
        assert stored["env"] == {"KEEP": "k1", "ADDED": "a1"}
        assert stored["timeout"] == 90.0
        svc._invalidate_cache.assert_awaited()
