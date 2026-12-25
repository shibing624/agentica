import os
# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description:
Plugins routes: /api/tools (read-only introspection of built-in code tools),
/api/mcp/servers (CRUD over MCP tool servers), and /api/skills (full CRUD
over markdown SKILL.md files).

Built-in tools are Python-code toolsets wired up in agentica.toolsets —
they cannot be created or edited from the web UI, only listed for visibility.
MCP servers are stored in ~/.agentica/mcp.json (or legacy mcp_config.json, the same file/schema
``deep_agent()`` auto-loads on construction — see agentica.mcp.config.MCPConfig), so
adding/removing one here just rewrites that file and invalidates the agent
cache; the next request rebuilds the agent and it picks up the new tools.
Skills are plain SKILL.md files: the ones the user owns (project
``.agentica/skills``, ``$AGENTICA_SKILL_DIR``, ``~/.claude/skills``, extra
managed paths) are fully editable — create/update/delete from the web UI —
while package-bundled skills are read-only.
"""
import asyncio
import io
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

import yaml

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from agentica.config import AGENTICA_HOME, AGENTICA_SKILL_DIR
from agentica.mcp.config import (
    AUTO_DEFER_MCP_SCHEMA_CHARS_THRESHOLD,
    AUTO_DEFER_MCP_TOOL_THRESHOLD,
)
from agentica.mcp.importer import (
    SUPPORTED_SOURCES,
    discover_external_mcp_servers,
    import_mcp_servers,
    write_mcp_servers,
)
from agentica.skills.skill import Skill
from agentica.skills.skill_loader import SkillLoader
from agentica.toolsets import (
    FileToolset,
    ShellToolset,
    SubagentToolset,
    TodoToolset,
    VisionToolset,
    WebToolset,
)

from .. import deps
from ..models import (
    CliToolRequest,
    CliToolUpdateRequest,
    McpImportRequest,
    McpServerRequest,
    McpServerUpdateRequest,
    SkillCreateRequest,
    SkillHubInstallRequest,
    SkillUpdateRequest,
)
from ..services.agent_service import AgentService

router = APIRouter(prefix="/api")


# ============== Tools (read-only) ==============

def _builtin_toolsets():
    """Return the canonical SDK v2 built-in toolsets exposed by Agentica."""
    return [
        FileToolset(),
        ShellToolset(),
        WebToolset(),
        TodoToolset(),
        SubagentToolset(),
        VisionToolset(),
    ]


@router.get("/tools")
async def list_builtin_tools():
    """Flatten the built-in Toolset groups into individual callable functions."""
    tools = _builtin_toolsets()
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


def _active_mcp_config_path() -> Path:
    """Write back to legacy mcp_config.json when it exists and mcp.json does not."""
    primary = _mcp_config_path()
    if primary.exists():
        return primary
    legacy = _legacy_mcp_config_path()
    if legacy.exists():
        return legacy
    return primary


def _load_mcp_servers() -> dict:
    p = _active_mcp_config_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8") or "{}")
    except Exception:
        return {}
    return data.get("mcpServers") or {}


def _save_mcp_servers(servers: dict) -> None:
    write_mcp_servers(_active_mcp_config_path(), servers)


def _merge_env(existing: Optional[dict], updates: Optional[dict], unset: Optional[list]) -> dict:
    """Merge env edits without leaking or wiping unchanged secret values.

    Existing keys stay intact unless listed in ``unset``; non-empty values in
    ``updates`` overwrite or add keys.
    """
    merged = {str(k): str(v) for k, v in (existing or {}).items()}
    for key in (unset or []):
        merged.pop(str(key), None)
    for k, v in (updates or {}).items():
        k_str = str(k).strip()
        if not k_str:
            continue
        v_str = str(v) if v is not None else ""
        if v_str != "" or k_str not in merged:
            merged[k_str] = v_str
    return merged


@router.get("/mcp/servers")
async def list_mcp_servers():
    servers = _load_mcp_servers()
    cached_tools: dict[str, list[str]] = {}
    try:
        from agentica.tools.mcp_tool import McpTool, load_cached_tool_specs

        cfg_path = _active_mcp_config_path()
        for name in servers:
            try:
                tool = McpTool.from_config(server_names=[name], config_path=str(cfg_path))
                specs = load_cached_tool_specs(tool) or []
                cached_tools[name] = [str(sp["name"]) for sp in specs if sp.get("name")]
            except Exception:
                cached_tools[name] = []
    except Exception:
        cached_tools = {}
    out = []
    for name, cfg in servers.items():
        out.append({
            "name": name,
            "type": "sse" if cfg.get("url") else "stdio",
            "command": cfg.get("command", ""),
            "args": cfg.get("args") or [],
            "url": cfg.get("url", ""),
            "env_keys": list((cfg.get("env") or {}).keys()),
            "timeout": cfg.get("timeout"),
            "defer_loading": cfg.get("defer_loading") is True,
            "defer_loading_explicit": "defer_loading" in cfg,
            "tools": cached_tools.get(name, []),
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
    # so force every cached Agent to rebuild (re-running auto MCP load) on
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
    if body.command is not None:
        cmd = body.command.strip()
        if not cmd:
            raise HTTPException(status_code=400, detail="command must not be empty")
        entry["command"] = cmd
        entry["args"] = [str(a) for a in (body.args or [])] if body.args is not None else entry.get("args", [])
        entry.pop("url", None)
    elif body.args is not None:
        entry["args"] = [str(a) for a in body.args]
    if body.url is not None:
        url = body.url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="url must not be empty")
        entry["url"] = url
        entry.pop("command", None)
        entry.pop("args", None)
    if body.env is not None or body.unset_env is not None:
        merged_env = _merge_env(entry.get("env"), body.env, body.unset_env)
        if merged_env:
            entry["env"] = merged_env
        else:
            entry.pop("env", None)
    if body.headers is not None:
        if body.headers:
            entry["headers"] = body.headers
        else:
            entry.pop("headers", None)
    if body.timeout is not None:
        if body.timeout > 0:
            entry["timeout"] = float(body.timeout)
        else:
            entry.pop("timeout", None)
    if body.defer_loading is not None:
        entry["defer_loading"] = bool(body.defer_loading)
    servers[name] = entry
    _save_mcp_servers(servers)
    await svc._invalidate_cache()
    return {"status": "updated", "name": name, "defer_loading": entry.get("defer_loading") is True}


@router.get("/mcp/import/preview")
async def preview_mcp_import():
    preview = await asyncio.to_thread(
        discover_external_mcp_servers, SUPPORTED_SOURCES, target_path=_active_mcp_config_path(),
    )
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
        target_path=_active_mcp_config_path(),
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


def _write_skill_md(
    path: Path,
    name: str,
    description: str,
    content: str,
    trigger: str = "",
    *,
    preserve_from: Optional[Path] = None,
) -> None:
    """Write SKILL.md, preserving extra frontmatter keys when editing an existing skill."""
    meta: dict = {}
    src = preserve_from or (path / "SKILL.md")
    if src.is_file():
        try:
            existing_fm, _ = Skill._parse_frontmatter(src.read_text(encoding="utf-8").strip())
            if isinstance(existing_fm, dict):
                meta.update(existing_fm)
        except Exception:
            pass
    meta["name"] = name
    meta["description"] = description
    if trigger:
        meta["trigger"] = trigger
    else:
        meta.pop("trigger", None)
    fm_text = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False).strip()
    md = f"---\n{fm_text}\n---\n\n{content}"
    (path / "SKILL.md").write_text(md, encoding="utf-8")


_SKILL_GROUPS = {"bundled": "bundled", "project": "project", "user": "user", "managed": "user"}


def _skill_group(location: str) -> str:
    """Which section of the web UI a skill belongs to.

    Only package-bundled skills are "bundled"; project skills (from the
    workspace's ``.agentica/skills``) and user skills (``$AGENTICA_SKILL_DIR``
    and ``~/.agentica/skills``) stay separate so the panel never calls a
    user-installed skill "built-in".
    """
    return _SKILL_GROUPS.get(location or "", "user")


def _is_real_dir_in_agentica_skills(path: Path) -> bool:
    """True when ``path`` is a real (non-symlink) directory inside AGENTICA_SKILL_DIR."""
    base = _skill_dir().resolve()
    try:
        cur = path
        # Walk up to base checking no symlink sits along the way.
        while True:
            if cur.is_symlink():
                return False
            if cur.resolve() == base:
                return cur != path
            if cur.parent == cur:
                return False
            cur = cur.parent
    except OSError:
        return False


def _skill_write_target(skill: Skill) -> tuple[str, Path]:
    """``(mode, directory)`` an edit of ``skill`` is written to.

    ``in_place``      its own directory is a real directory; nothing is copied.
    ``copy_in_place`` the slot holds a symlink; the link is replaced by a real
                      copy of what it pointed at, so the external target is
                      never mutated and the slot keeps its precedence.
    ``copy_to_home``  the skill lives outside ``$AGENTICA_SKILL_DIR`` (e.g.
                      ``~/.claude/skills`` or an extra managed path) and is
                      copied into ``$AGENTICA_SKILL_DIR``, which outranks both.

    A project path outranks ``$AGENTICA_SKILL_DIR`` — the loader keeps the
    first entry per name — so a project skill is never copied to home: that
    copy would stay shadowed by the original. It is written where it lives; a
    project skills directory that is itself a symlink is the user's own layout,
    and writing through it is what editing that skill means.
    """
    path = skill.path
    src = path.resolve()
    if _skill_group(skill.location) == "project":
        return ("copy_in_place" if path.is_symlink() else "in_place"), path
    base = _skill_dir()
    if _is_real_dir_in_agentica_skills(path):
        return "in_place", path
    if path.is_symlink() and path.parent.resolve() == base.resolve():
        return "copy_in_place", path
    dest = base / _slugify(skill.name)
    if not dest.is_symlink() and dest.exists() and dest.resolve() == src:
        # $AGENTICA_SKILL_DIR is itself a symlink: the slot is this very skill.
        return "in_place", dest
    if dest.exists() or dest.is_symlink():
        # Another skill already owns this slug — never delete it, take a free name.
        n = 2
        while (base / f"{dest.name}-{n}").exists() or (base / f"{dest.name}-{n}").is_symlink():
            n += 1
        dest = base / f"{dest.name}-{n}"
    return "copy_to_home", dest


def _replace_symlink_with_copy(link: Path, src: Path) -> Path:
    """Swap a symlinked skill directory for a real copy of its target.

    The link is moved aside and only dropped once the copy is in place, so a
    failure leaves the original link — and the external target — intact.
    """
    tmp_dir = Path(tempfile.mkdtemp(dir=str(link.parent), prefix=".skill-cow-"))
    staged = tmp_dir / "copy"
    backup = link.with_name(f".{link.name}.{tmp_dir.name}.old")
    try:
        shutil.copytree(src, staged, symlinks=False)
        os.rename(link, backup)
        try:
            os.rename(staged, link)
        except OSError:
            os.rename(backup, link)  # put the original link back
            raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    try:
        backup.unlink()
    except OSError:
        pass  # a dot-prefixed leftover is invisible to skill discovery
    return link


def _materialize_writable_dir(skill: Skill) -> tuple[Path, bool]:
    """``(directory to write, whether it is a fresh copy)`` for ``skill``."""
    mode, dest = _skill_write_target(skill)
    if mode == "in_place":
        return dest, False
    src = skill.path.resolve()
    if mode == "copy_in_place":
        return _replace_symlink_with_copy(dest, src), True
    tmp_dir = Path(tempfile.mkdtemp(dir=str(dest.parent), prefix=".skill-cow-"))
    staged = tmp_dir / "copy"
    try:
        shutil.copytree(src, staged, symlinks=False)
        os.rename(staged, dest)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return dest, True


def _skill_editable(skill: Skill) -> bool:
    """Everything that is not package-bundled is the user's own skill.

    The path is checked as well: an extra skill path that resolves into the
    package directory must not become deletable.
    """
    if _skill_group(skill.location) == "bundled":
        return False
    try:
        return SkillLoader.BUNDLED_SKILL_DIR.resolve() not in skill.path.resolve().parents
    except OSError:
        return False


def _skill_write_mode(skill: Skill) -> str:
    """The write mode reported to the panel (``read_only`` for bundled skills)."""
    return _skill_write_target(skill)[0] if _skill_editable(skill) else "read_only"


def _is_search_root(path: Path) -> bool:
    """True when ``path`` is a skills search directory itself, not a skill in it.

    ``discover_skills`` returns ``<root>/SKILL.md`` alone when the root has one,
    and ``skill.path`` is then the whole root: deleting that "skill" would take
    every sibling skill with it.
    """
    try:
        target = path.resolve()
    except OSError:
        return False
    for root, _location in SkillLoader().get_search_paths(include_system=True):
        try:
            if root.expanduser().resolve() == target:
                return True
        except OSError:
            continue
    return False


@router.get("/skills")
async def list_skills():
    registry = _load_registry()
    skills = []
    slash_by_name = {sk.name: slug for slug, sk in registry.auto_commands().items()}
    for s in registry.list_all():
        d = s.to_dict(include_content=False)
        group = _skill_group(s.location)
        d["group"] = group
        d["editable"] = _skill_editable(s)
        d["write_mode"] = _skill_write_mode(s)
        d["is_symlink"] = s.path.is_symlink()
        d["in_agentica_home"] = _is_real_dir_in_agentica_skills(s.path)
        d["slash"] = slash_by_name.get(s.name) or ""
        skills.append(d)
    skills.sort(key=lambda x: x["name"])
    return {"skills": skills, "total": len(skills)}


@router.get("/skills/hub/search")
async def search_skill_hub(q: str = "", source: str = "all", limit: int = 20):
    """Search the open Skill Hub (skills.sh / GitHub taps / LobeHub)."""
    from agentica.skills import hub

    limit = max(1, min(int(limit or 20), 50))
    try:
        metas = await asyncio.to_thread(hub.unified_search, q.strip(), None, source, limit)
    except Exception as e:  # network / upstream schema changes
        raise HTTPException(status_code=502, detail=f"Skill Hub search failed: {e}")
    return {
        "results": [
            {
                "name": m.name,
                "description": m.description,
                "source": m.source,
                "identifier": m.identifier,
                "trust_level": m.trust_level,
                "repo": m.repo,
                "path": m.path,
                "tags": list(m.tags or []),
            }
            for m in metas
        ],
        "total": len(metas),
    }


@router.post("/skills/hub/install")
async def install_hub_skill(
    body: SkillHubInstallRequest,
    svc: AgentService = Depends(deps.get_agent_service),
):
    from agentica.skills import hub

    identifier = body.identifier.strip()
    if not identifier:
        raise HTTPException(status_code=400, detail="identifier is required")
    ok, message = await asyncio.to_thread(hub.hub_install, identifier, "", body.force)
    if not ok:
        raise HTTPException(status_code=400, detail=message)
    await svc._invalidate_cache()
    return {"status": "installed", "identifier": identifier, "message": message}


MAX_SKILL_ZIP_BYTES = 20 * 1024 * 1024


def _normalize_zip_member(raw_name: str) -> str:
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/"):
        raise HTTPException(status_code=400, detail=f"Unsafe path in ZIP: {raw_name}")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts) or (len(parts[0]) == 2 and parts[0][1] == ":"):
        raise HTTPException(status_code=400, detail=f"Unsafe path in ZIP: {raw_name}")
    return "/".join(parts)


def _read_skill_zip(data: bytes) -> tuple[dict[str, bytes], Skill]:
    """Validate an uploaded skill package: safe member paths, one SKILL.md,
    and a SKILL.md whose frontmatter has name + description."""
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload")
    if len(data) > MAX_SKILL_ZIP_BYTES:
        raise HTTPException(status_code=400, detail="ZIP is too large (max 20MB)")
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Not a valid ZIP archive")
    files: dict[str, bytes] = {}
    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise HTTPException(status_code=400, detail="ZIP must not contain symlinks")
            rel = _normalize_zip_member(info.filename)
            parts = rel.split("/")
            if "__MACOSX" in parts or parts[-1] == ".DS_Store" or parts[-1] == "Thumbs.db":
                continue
            files[rel] = zf.read(info)
    candidates = [p for p in files if p.rsplit("/", 1)[-1] == "SKILL.md"]
    if not candidates:
        raise HTTPException(status_code=400, detail="ZIP must contain a SKILL.md")
    skill_md = min(candidates, key=lambda p: (p.count("/"), len(p)))
    root = skill_md.rsplit("/", 1)[0] + "/" if "/" in skill_md else ""
    if root:
        files = {p[len(root):]: c for p, c in files.items() if p.startswith(root)}
    with tempfile.TemporaryDirectory(prefix="skill-zip-") as td:
        tmp_md = Path(td) / "SKILL.md"
        tmp_md.write_bytes(files["SKILL.md"])
        skill = Skill.from_skill_md(tmp_md, location="user")
    if skill is None:
        raise HTTPException(
            status_code=400,
            detail="SKILL.md must start with --- frontmatter containing name and description",
        )
    return files, skill


@router.post("/skills/upload")
async def upload_skill_zip(
    file: UploadFile = File(...),
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Install a skill from a ZIP package (SKILL.md + references/scripts/assets)."""
    data = await file.read(MAX_SKILL_ZIP_BYTES + 1)
    files, skill = await asyncio.to_thread(_read_skill_zip, data)
    slug = _slugify(skill.name)
    dest = _skill_dir() / slug
    if dest.exists():
        raise HTTPException(status_code=400, detail=f"Skill '{slug}' already exists")
    dest.mkdir(parents=True)
    for rel, content in files.items():
        target = dest.joinpath(*rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    await svc._invalidate_cache()
    return {"status": "created", "name": skill.name, "slug": slug, "files": sorted(files)}


@router.get("/skills/{name}")
async def get_skill(name: str):
    registry = _load_registry()
    skill = registry.get(name)
    if not skill:
        raise HTTPException(status_code=404, detail=f"Skill '{name}' not found")
    d = skill.to_dict(include_content=True)
    group = _skill_group(skill.location)
    d["group"] = group
    d["editable"] = _skill_editable(skill)
    d["write_mode"] = _skill_write_mode(skill)
    d["is_symlink"] = skill.path.is_symlink()
    d["in_agentica_home"] = _is_real_dir_in_agentica_skills(skill.path)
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
    _load_registry()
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
    if not skill or not _skill_editable(skill):
        raise HTTPException(status_code=404, detail="Editable skill not found")
    write_mode, _dest = _skill_write_target(skill)
    description = body.description if body.description is not None else skill.description
    trigger = body.trigger if body.trigger is not None else (skill.trigger or "")
    content = body.content if body.content is not None else skill.content
    target_dir, copied = _materialize_writable_dir(skill)
    _write_skill_md(
        target_dir,
        skill.name,
        description,
        content,
        trigger,
        preserve_from=target_dir / "SKILL.md",
    )
    # description / trigger are parse-time fields, and the process-global
    # registry keeps the first entry per name: without a reload the next agent
    # would still expand the old trigger and show the old description.
    _load_registry()
    await svc._invalidate_cache()
    return {
        "status": "updated",
        "name": name,
        "path": str(target_dir),
        "write_mode": write_mode,
        "copied": copied,
        "copied_to_home": copied and write_mode == "copy_to_home",
    }


@router.delete("/skills/{name}")
async def delete_skill(
    name: str,
    svc: AgentService = Depends(deps.get_agent_service),
):
    registry = _load_registry()
    skill = registry.get(name)
    if not skill or not _skill_editable(skill):
        raise HTTPException(status_code=404, detail="Editable skill not found")
    if _is_search_root(skill.path):
        raise HTTPException(
            status_code=409,
            detail="This entry is the skills directory itself; deleting it would remove every skill in it.",
        )
    # Unlink symlinks without touching the external target directory.
    if skill.path.is_symlink():
        skill.path.unlink()
    else:
        shutil.rmtree(skill.path, ignore_errors=True)
    _load_registry()
    await svc._invalidate_cache()
    return {"status": "deleted", "name": name}


# ============== CLI tools (user-registered command-line tools) ==============

_CLI_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _cli_tools_path() -> Path:
    return Path(AGENTICA_HOME).expanduser() / "cli_tools.json"


def _load_cli_tools() -> dict:
    p = _cli_tools_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8") or "{}")
    except Exception:
        return {}
    tools = data.get("cliTools") if isinstance(data, dict) else None
    return tools if isinstance(tools, dict) else {}


def _save_cli_tools(tools: dict) -> None:
    p = _cli_tools_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps({"cliTools": tools}, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=".cli-tools-", suffix=".tmp")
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


@router.get("/cli-tools")
async def list_cli_tools():
    out = []
    for name, cfg in _load_cli_tools().items():
        out.append({
            "name": name,
            "description": cfg.get("description", ""),
            "command": cfg.get("command", ""),
            "args": cfg.get("args") or [],
            "env_keys": list((cfg.get("env") or {}).keys()),
            "timeout": cfg.get("timeout"),
        })
    out.sort(key=lambda x: x["name"])
    return {"tools": out, "total": len(out)}


@router.post("/cli-tools")
async def create_cli_tool(
    body: CliToolRequest,
    svc: AgentService = Depends(deps.get_agent_service),
):
    name = body.name.strip()
    if not _CLI_TOOL_NAME_RE.match(name):
        raise HTTPException(status_code=400, detail="Name must match [A-Za-z0-9_-]{1,64}")
    reserved = {fn for t in _builtin_toolsets() for fn in t.functions}
    if name in reserved:
        raise HTTPException(status_code=400, detail=f"'{name}' is already a built-in tool name")
    command = body.command.strip()
    if not command:
        raise HTTPException(status_code=400, detail="command is required")
    tools = _load_cli_tools()
    if name in tools:
        raise HTTPException(status_code=400, detail=f"CLI tool '{name}' already exists")
    entry: dict = {"command": command, "description": body.description.strip()}
    if body.args:
        entry["args"] = [str(a) for a in body.args]
    if body.env:
        entry["env"] = {str(k): str(v) for k, v in body.env.items()}
    if body.timeout:
        entry["timeout"] = float(body.timeout)
    tools[name] = entry
    _save_cli_tools(tools)
    await svc._invalidate_cache()
    return {"status": "created", "name": name}


@router.put("/cli-tools/{name}")
async def update_cli_tool(
    name: str,
    body: CliToolUpdateRequest,
    svc: AgentService = Depends(deps.get_agent_service),
):
    tools = _load_cli_tools()
    if name not in tools:
        raise HTTPException(status_code=404, detail=f"CLI tool '{name}' not found")
    entry = dict(tools[name])
    if body.command is not None:
        cmd = body.command.strip()
        if not cmd:
            raise HTTPException(status_code=400, detail="command must not be empty")
        entry["command"] = cmd
    if body.description is not None:
        entry["description"] = body.description.strip()
    if body.args is not None:
        if body.args:
            entry["args"] = [str(a) for a in body.args]
        else:
            entry.pop("args", None)
    if body.env is not None or body.unset_env is not None:
        merged_env = _merge_env(entry.get("env"), body.env, body.unset_env)
        if merged_env:
            entry["env"] = merged_env
        else:
            entry.pop("env", None)
    if body.timeout is not None:
        if body.timeout > 0:
            entry["timeout"] = float(body.timeout)
        else:
            entry.pop("timeout", None)
    tools[name] = entry
    _save_cli_tools(tools)
    await svc._invalidate_cache()
    return {"status": "updated", "name": name}


@router.delete("/cli-tools/{name}")
async def delete_cli_tool(
    name: str,
    svc: AgentService = Depends(deps.get_agent_service),
):
    tools = _load_cli_tools()
    if name not in tools:
        raise HTTPException(status_code=404, detail=f"CLI tool '{name}' not found")
    del tools[name]
    _save_cli_tools(tools)
    await svc._invalidate_cache()
    return {"status": "deleted", "name": name}
