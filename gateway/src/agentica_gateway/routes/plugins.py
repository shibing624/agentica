import os
import tempfile
# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description:
Plugins routes: /api/tools (read-only introspection of built-in code tools),
/api/mcp/servers (CRUD over MCP tool servers), and /api/skills (full CRUD
over markdown SKILL.md files).

Built-in tools are Python-code tools wired up in agentica.tools.builtin —
they cannot be created or edited from the web UI, only listed for visibility.
MCP servers are stored in ~/.agentica/mcp.json (or legacy mcp_config.json, the same file/schema
DeepAgent auto-loads on construction — see agentica.mcp.config.MCPConfig), so
adding/removing one here just rewrites that file and invalidates the agent
cache; the next request rebuilds the agent and it picks up the new tools.
Skills are plain SKILL.md files under AGENTICA_SKILL_DIR and are fully
user-editable, so the web UI supports create/update/delete for them.
"""
import asyncio
import json
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from agentica.config import AGENTICA_HOME, AGENTICA_SKILL_DIR
from agentica.mcp.config import (
    AUTO_DEFER_MCP_SCHEMA_CHARS_THRESHOLD,
    AUTO_DEFER_MCP_TOOL_THRESHOLD,
)
from agentica.mcp.importer import SUPPORTED_SOURCES, discover_external_mcp_servers, import_mcp_servers
from agentica.skills.skill_loader import SkillLoader
from agentica.tools.builtin import get_builtin_tools

from .. import deps
from ..models import (
    McpImportRequest,
    McpServerRequest,
    McpServerUpdateRequest,
    SkillCreateRequest,
    SkillUpdateRequest,
)
from ..services.agent_service import AgentService

router = APIRouter(prefix="/api")


# ============== Tools (read-only) ==============

@router.get("/tools")
async def list_builtin_tools():
    """Flatten the built-in Tool groups into individual callable functions."""
    tools = get_builtin_tools(include_skills=False, include_ask_user_question=False)
    out = []
    for t in tools:
        for fname, func in t.functions.items():
            desc = (func.description or "").strip().split("\n")[0][:200]
            out.append({
                "name": fname,
                "tool_group": t.name,
                "description": desc,
                "is_read_only": func.is_read_only,
            })
    out.sort(key=lambda x: x["name"])
    return {"tools": out, "total": len(out)}


# ============== MCP servers (user-editable CRUD) ==============

def _mcp_config_path() -> Path:
    return Path(AGENTICA_HOME).expanduser() / "mcp.json"


def _legacy_mcp_config_path() -> Path:
    return Path(AGENTICA_HOME).expanduser() / "mcp_config.json"


def _load_mcp_servers() -> dict:
    p = _mcp_config_path()
    if not p.exists():
        p = _legacy_mcp_config_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8") or "{}")
    except Exception:
        return {}
    return data.get("mcpServers") or {}


def _save_mcp_servers(servers: dict) -> None:
    p = _mcp_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps({"mcpServers": servers}, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=".mcp-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@router.get("/mcp/servers")
async def list_mcp_servers():
    servers = _load_mcp_servers()
    out = []
    for name, cfg in servers.items():
        out.append({
            "name": name,
            "type": "sse" if cfg.get("url") else "stdio",
            "command": cfg.get("command", ""),
            "args": cfg.get("args") or [],
            "url": cfg.get("url", ""),
            "env_keys": list((cfg.get("env") or {}).keys()),
            "defer_loading": cfg.get("defer_loading") is True,
            "defer_loading_explicit": "defer_loading" in cfg,
        })
    out.sort(key=lambda x: x["name"])
    return {
        "servers": out,
        "total": len(out),
        "auto_defer_threshold": AUTO_DEFER_MCP_TOOL_THRESHOLD,
        "auto_defer_schema_chars_threshold": AUTO_DEFER_MCP_SCHEMA_CHARS_THRESHOLD,
    }


@router.post("/mcp/servers")
async def create_mcp_server(
    body: McpServerRequest,
    svc: AgentService = Depends(deps.get_agent_service),
):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Server name must not be empty")
    if not body.command and not body.url:
        raise HTTPException(status_code=400, detail="Either command or url is required")
    servers = _load_mcp_servers()
    if name in servers:
        raise HTTPException(status_code=400, detail=f"MCP server '{name}' already exists")
    entry: dict = {}
    if body.command:
        entry["command"] = body.command
        entry["args"] = body.args or []
    if body.url:
        entry["url"] = body.url
    if body.env:
        entry["env"] = body.env
    if body.headers:
        entry["headers"] = body.headers
    if body.timeout:
        entry["timeout"] = body.timeout
    if body.defer_loading is not None:
        entry["defer_loading"] = bool(body.defer_loading)
    servers[name] = entry
    _save_mcp_servers(servers)
    # New tool must be visible to the agent(s) already backing this web session,
    # so force every cached DeepAgent to rebuild (re-running auto MCP load) on
    # its next turn instead of only affecting brand-new sessions.
    await svc._invalidate_cache()
    return {"status": "created", "name": name}


@router.put("/mcp/servers/{name}")
async def update_mcp_server(
    name: str,
    body: McpServerUpdateRequest,
    svc: AgentService = Depends(deps.get_agent_service),
):
    servers = _load_mcp_servers()
    if name not in servers:
        raise HTTPException(status_code=404, detail=f"MCP server '{name}' not found")
    entry = dict(servers[name])
    entry["defer_loading"] = bool(body.defer_loading)
    servers[name] = entry
    _save_mcp_servers(servers)
    await svc._invalidate_cache()
    return {"status": "updated", "name": name, "defer_loading": entry["defer_loading"]}


@router.get("/mcp/import/preview")
async def preview_mcp_import():
    preview = await asyncio.to_thread(discover_external_mcp_servers, SUPPORTED_SOURCES)
    sanitized_servers = [
        {k: v for k, v in item.items() if k != "config"}
        for item in preview["servers"]
    ]
    return {
        "target_path": preview["target_path"],
        "sources": preview["sources"],
        "servers": sanitized_servers,
        "errors": preview["errors"],
    }


@router.post("/mcp/import")
async def run_mcp_import(
    body: McpImportRequest,
    svc: AgentService = Depends(deps.get_agent_service),
):
    sources = tuple(body.sources) if body.sources else SUPPORTED_SOURCES
    result = await asyncio.to_thread(
        import_mcp_servers,
        sources,
        names=body.names,
        overwrite=body.overwrite,
        defer_loading=body.defer_loading,
    )
    if result["imported"]:
        await svc._invalidate_cache()
    return result


@router.delete("/mcp/servers/{name}")
async def delete_mcp_server(
    name: str,
    svc: AgentService = Depends(deps.get_agent_service),
):
    servers = _load_mcp_servers()
    if name not in servers:
        raise HTTPException(status_code=404, detail=f"MCP server '{name}' not found")
    del servers[name]
    _save_mcp_servers(servers)
    await svc._invalidate_cache()
    return {"status": "deleted", "name": name}


# ============== Skills (user-editable CRUD) ==============

def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return slug or "skill"


def _skill_dir() -> Path:
    d = Path(AGENTICA_SKILL_DIR).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_registry():
    """Re-read the skill files from disk.

    ``load_all()`` fills the *global* registry and its ``register()`` keeps the
    first entry per name, so after this process has loaded skills once it is a
    no-op: an edit made through this router returned 200 while the listing kept
    serving the old body, and a deleted skill kept appearing. ``reload()``
    clears first, which is the only way a CRUD route sees its own write.

    The registry is the global one the gateway expands ``/skill`` turns from,
    so it must keep the bundled skills: reloading without them made bundled
    triggers vanish from the slash menu and stop expanding.
    """
    return SkillLoader().reload(include_system=True)


def _write_skill_md(path: Path, name: str, description: str, content: str, trigger: str = "") -> None:
    frontmatter = [f"name: {name}", f"description: {description}"]
    if trigger:
        frontmatter.append(f"trigger: {trigger}")
    md = "---\n" + "\n".join(frontmatter) + "\n---\n\n" + content
    (path / "SKILL.md").write_text(md, encoding="utf-8")


@router.get("/skills")
async def list_skills():
    registry = _load_registry()
    skills = []
    slash_by_name = {sk.name: slug for slug, sk in registry.auto_commands().items()}
    for s in registry.list_all():
        d = s.to_dict(include_content=False)
        d["editable"] = s.location == "user"
        d["slash"] = slash_by_name.get(s.name) or ""
        skills.append(d)
    skills.sort(key=lambda x: x["name"])
    return {"skills": skills, "total": len(skills)}


@router.get("/skills/{name}")
async def get_skill(name: str):
    registry = _load_registry()
    skill = registry.get(name)
    if not skill:
        raise HTTPException(status_code=404, detail=f"Skill '{name}' not found")
    d = skill.to_dict(include_content=True)
    d["editable"] = skill.location == "user"
    return d


@router.post("/skills")
async def create_skill(
    body: SkillCreateRequest,
    svc: AgentService = Depends(deps.get_agent_service),
):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Skill name must not be empty")
    slug = _slugify(name)
    skill_path = _skill_dir() / slug
    if skill_path.exists():
        raise HTTPException(status_code=400, detail=f"Skill '{slug}' already exists")
    skill_path.mkdir(parents=True)
    _write_skill_md(skill_path, name, body.description, body.content, body.trigger or "")
    # The catalogue is frozen per agent, so an already-cached agent would never
    # see this skill — same reason the MCP routes invalidate.
    await svc._invalidate_cache()
    return {"status": "created", "name": name, "slug": slug}


@router.put("/skills/{name}")
async def update_skill(
    name: str,
    body: SkillUpdateRequest,
    svc: AgentService = Depends(deps.get_agent_service),
):
    registry = _load_registry()
    skill = registry.get(name)
    if not skill or skill.location != "user":
        raise HTTPException(status_code=404, detail="Editable skill not found")
    description = body.description if body.description is not None else skill.description
    trigger = body.trigger if body.trigger is not None else (skill.trigger or "")
    content = body.content if body.content is not None else skill.content
    _write_skill_md(skill.path, skill.name, description, content, trigger)
    await svc._invalidate_cache()
    return {"status": "updated", "name": name}


@router.delete("/skills/{name}")
async def delete_skill(
    name: str,
    svc: AgentService = Depends(deps.get_agent_service),
):
    registry = _load_registry()
    skill = registry.get(name)
    if not skill or skill.location != "user":
        raise HTTPException(status_code=404, detail="Editable skill not found")
    shutil.rmtree(skill.path, ignore_errors=True)
    await svc._invalidate_cache()
    return {"status": "deleted", "name": name}
