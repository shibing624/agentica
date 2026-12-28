# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Config routes: /api/config/*, /api/models, /api/model, /api/open, /api/status.
"""
import asyncio
import hashlib
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, fields
from pathlib import Path
from io import StringIO
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from .. import deps
from ..config import settings
from ..services import live_turn
from agentica.version import __version__
from agentica.llm import list_llm_providers
from agentica.model.providers import list_providers
from agentica.config.profiles import (
    get_profiles,
    get_active_profile_name,
    get_profile,
    get_setting,
    reasoning_effort_field,
    upsert_profile,
    delete_profile,
    load_global_config,
)
from agentica.agent.permissions import migrate_permission_mode
from agentica.cli import self_manage
from agentica.config import AGENTICA_HOME
from agentica.utils.log import logger
from agentica.model.cost import refresh_model_catalog_if_stale_in_background
from agentica.compression.manager import (
    UNLIMITED_COMPACT_LIMIT,
    parse_compact_token_limit_setting,
)
from ..models import (
    ModelSwitchRequest,
    ProfileSwitchRequest,
    ProfileUpsertRequest,
    BaseDirRequest,
    OpenRequest,
)
from ..services.agent_service import AgentService
from ..services.media_understanding import media_model_label
from ..services.model_factory import resolve_supports_images

router = APIRouter()

_DIR_HISTORY_MAX = 20
_UPDATE_CACHE_TTL_S = 600.0
_update_cache: dict[str, Any] = {"checked_at": 0.0, "latest": None}
_update_lock = asyncio.Lock()


@dataclass
class ProfileFields:
    """Single definition of the config.yaml profile schema (see the profile
    shape documented in agentica/config/profiles.py). Profiles themselves stay
    plain dicts end-to-end (loaded/saved via ruamel.yaml), but the field list
    is declared once here and reused by _profile_summary/get_profile_detail/
    _profile_body_to_dict instead of being hand-written 3 times."""
    model_provider: str = ""
    model_name: str = ""
    base_url: str = ""
    api_key: str = ""
    wire_api: str = ""
    reasoning: str = ""
    reasoning_effort: str = ""
    reasoning_effort_options: Optional[list[str]] = None
    max_tokens: int = 0
    context_window: int = 0
    compact_token_limit: int = 0
    supports_images: Optional[bool] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    enable_cache_control: Optional[bool] = None
    cache_control_messages: Optional[int] = None
    cache_control_session_header: str = ""
    max_api_retry: Optional[int] = None
    extra_body: Optional[dict] = None
    extra_headers: Optional[dict] = None
    default_headers: Optional[dict] = None
    fallback_models: Optional[list] = None
    auxiliary_model: Optional[dict] = None
    env: Optional[dict] = None


PROFILE_FIELD_NAMES = tuple(f.name for f in fields(ProfileFields))
TUNING_FIELD_NAMES = (
    "wire_api", "reasoning", "reasoning_effort", "max_tokens",
    "temperature", "top_p", "context_window", "compact_token_limit",
    "supports_images",
    "enable_cache_control", "cache_control_messages",
    "cache_control_session_header", "max_api_retry",
)


# ============== Root + Status ==============

@router.get("/")
async def root():
    return {"name": "Agentica Gateway", "version": __version__, "status": "running"}


@router.get("/health")
@router.get("/api/health")
async def health():
    from agentica.cron.jobs import list_jobs
    active_jobs = len(list_jobs(include_disabled=False))
    active_turns = live_turn.active_count()
    active_bg = deps.agent_service.active_background_job_count() if deps.agent_service else 0
    scheduler_enabled = bool(deps.scheduler and deps.scheduler.enabled)
    return {
        "status": "ok",
        "version": __version__,
        "channels": deps.channel_manager.get_status() if deps.channel_manager else {},
        "active_tasks": active_turns + active_bg,
        "scheduler": {"enabled": scheduler_enabled, "active_jobs": active_jobs},
    }


@router.get("/api/update/check")
async def check_update(force: bool = False):
    """Return installed version and latest PyPI version (cached briefly unless forced)."""
    current = self_manage.get_current_version()
    now = time.monotonic()
    if (
        force
        or _update_cache["latest"] is None
        or (now - float(_update_cache["checked_at"])) > _UPDATE_CACHE_TTL_S
    ):
        latest = await asyncio.to_thread(self_manage.get_latest_version)
        if latest:
            _update_cache["latest"] = latest
            _update_cache["checked_at"] = now
    else:
        latest = _update_cache["latest"]
    return {
        "current_version": current,
        "latest_version": latest,
        "update_available": self_manage.is_upgrade_available(current, latest),
    }


@router.post("/api/update/apply")
async def apply_update():
    """Upgrade agentica + agentica-gateway via pip/uv and restart the gateway."""
    if _update_lock.locked():
        raise HTTPException(status_code=409, detail="Update already in progress")
    async with _update_lock:
        current = self_manage.get_current_version()
        code, output, installed, latest = await asyncio.to_thread(
            self_manage.upgrade_with_verification, ("agentica", "agentica-gateway")
        )
        if code != 0:
            tail = "\n".join((output or "").strip().splitlines()[-12:])
            raise HTTPException(
                status_code=500,
                detail=tail or f"pip exited with code {code}",
            )
        inst_sdk = installed.get("agentica") or current
        inst_gw = installed.get("agentica-gateway") or inst_sdk
        if latest and (
            self_manage.is_upgrade_available(inst_sdk, latest)
            or self_manage.is_upgrade_available(inst_gw, latest)
        ):
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Packages on disk remained at agentica {inst_sdk} / "
                    f"agentica-gateway {inst_gw} (PyPI latest is {latest}; "
                    "configured pip index may be out of sync)."
                ),
            )
        actual_version = inst_gw or inst_sdk or current
        _update_cache["latest"] = latest or actual_version
        _update_cache["checked_at"] = time.monotonic()
        from .. import main as gw_main
        restarting = gw_main._server is not None
        if restarting:
            asyncio.get_running_loop().call_later(0.35, gw_main.request_restart)
        return {
            "status": "ok",
            "previous_version": current,
            "version": actual_version,
            "restarting": restarting,
            "output": (output or "").strip(),
        }


def _files_base(request: Request) -> Path:
    return settings.base_dir


@router.get("/api/status")
async def status(request: Request):
    refresh_model_catalog_if_stale_in_background()
    from agentica.cron.jobs import list_jobs
    active_jobs = len(list_jobs(include_disabled=False))
    scheduler_status = {"active_jobs": active_jobs}

    svc = deps.agent_service
    context_window = svc.get_context_window() if svc else 128000

    active_profile = get_active_profile_name()
    config_path = self_manage.config_file_path()
    model_name = svc.model_name if svc else settings.model_name
    profile = get_profile(active_profile) or {}
    compact_token_limit = parse_compact_token_limit_setting(profile.get("compact_token_limit"))
    if compact_token_limit is None:
        compact_token_limit = parse_compact_token_limit_setting(get_setting("compact_token_limit", None))
    return {
        "workspace": str(settings.workspace_path),
        "base_dir": str(_files_base(request)),
        "home_dir": str(Path.home()),
        "platform": sys.platform,
        "model": f"{svc.model_provider}/{svc.model_name}" if svc else f"{settings.model_provider}/{settings.model_name}",
        "model_provider": svc.model_provider if svc else settings.model_provider,
        "model_name": model_name,
        "supports_images": resolve_supports_images(profile.get("supports_images"), model_name),
        "media_model": media_model_label(),
        "model_thinking": settings.model_thinking or "",
        "context_window": context_window,
        "compact_token_limit": (
            "off" if compact_token_limit == UNLIMITED_COMPACT_LIMIT else (compact_token_limit or 0)
        ),
        "version": __version__,
        "channels": deps.channel_manager.get_status() if deps.channel_manager else {},
        "scheduler": scheduler_status,
        "active_profile": active_profile,
        "config_path": str(config_path),
        "tuning": {
            "wire_api": svc.model_wire_api if svc else settings.model_wire_api,
            "reasoning": svc.model_reasoning if svc else settings.model_reasoning,
            "max_tokens": svc.max_tokens if svc else settings.max_tokens,
            "temperature": svc.temperature if svc else settings.temperature,
            "top_p": svc.top_p if svc else settings.top_p,
            "reasoning_effort": svc.model_reasoning_effort if svc else settings.model_reasoning_effort,
        },
    }


_PREFS_THEME = {"auto", "light", "dark"}
_PREFS_LANG = {"en", "zh"}
_PREFS_APPROVAL = {"read-only", "auto", "allow-all"}
_FONT_PREF_BOUNDS = {
    "font_size": (10, 22),
    "code_font_size": (10, 18),
    "terminal_font_size": (10, 20),
}


def _valid_font_size(key: str, val: Any) -> bool:
    bounds = _FONT_PREF_BOUNDS.get(key)
    if bounds is None:
        return False
    lo, hi = bounds
    return isinstance(val, int) and not isinstance(val, bool) and lo <= val <= hi


def _prefs_path(user_id: str) -> Path:
    return Path(AGENTICA_HOME).expanduser() / "gateway" / "prefs" / f"{user_id}.json"


def _read_prefs(user_id: str) -> dict:
    """Prefs for one account; an unreadable file reads as "nothing chosen yet".

    This is on the IM turn path (``approval_mode_pref``), so a half-written or
    hand-edited file must not fail every message. The write is not atomic, and
    the reader is not allowed to turn that into an outage.
    """
    path = _prefs_path(user_id)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8") or "{}")
    except (OSError, ValueError) as exc:
        logger.warning(f"gateway prefs unreadable, using defaults: {path}: {exc}")
        return {}
    return data if isinstance(data, dict) else {}


def _write_prefs(user_id: str, data: dict) -> None:
    path = _prefs_path(user_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass


def _clean_prefs(raw: dict) -> dict:
    out: dict = {}
    theme = raw.get("theme")
    if theme in _PREFS_THEME:
        out["theme"] = theme
    lang = raw.get("lang")
    if lang in _PREFS_LANG:
        out["lang"] = lang
    # A pre-rename ``ask`` stays Read Only instead of falling back to the
    # default (Workspace Write), which lets in-workspace writes run unasked.
    mode = migrate_permission_mode(raw.get("approval_mode"))
    if mode in _PREFS_APPROVAL:
        out["approval_mode"] = mode
    last = raw.get("last_session_id")
    if isinstance(last, str) and last.strip():
        out["last_session_id"] = last.strip()
    if isinstance(raw.get("auto_extract_memory"), bool):
        out["auto_extract_memory"] = raw["auto_extract_memory"]
    if isinstance(raw.get("show_cli_sessions"), bool):
        out["show_cli_sessions"] = raw["show_cli_sessions"]
    if isinstance(raw.get("show_cost"), bool):
        out["show_cost"] = raw["show_cost"]
    for key in _FONT_PREF_BOUNDS:
        val = raw.get(key)
        if _valid_font_size(key, val):
            out[key] = val
    if "workspaces" in raw:
        out["workspaces"] = _clean_workspaces(raw["workspaces"])
    return out


_MAX_WORKSPACES = 200
_MAX_WORKSPACE_NAME = 80


def _clean_workspaces(raw: Any) -> list:
    """Sidebar workspaces the user added, renamed, or pinned: ``[{"dir", "name"?, "pinned"?}]``.

    A workspace is a directory; sessions group under it by their work dir. An
    entry exists here only when it carries something the session list cannot
    derive — a folder added before its first chat, a display name, or a pin
    state. Names are labels, never a rename of the folder on disk.
    """
    if not isinstance(raw, list):
        return []
    seen: set = set()
    out: list = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        d = item.get("dir")
        if not isinstance(d, str) or not d.strip():
            continue
        d = d.strip().rstrip("/\\") or d.strip()
        if d in seen:
            continue
        seen.add(d)
        entry: dict[str, Any] = {"dir": d}
        name = item.get("name")
        if isinstance(name, str) and name.strip():
            entry["name"] = name.strip()[:_MAX_WORKSPACE_NAME]
        if item.get("pinned") is True:
            entry["pinned"] = True
        out.append(entry)
        if len(out) >= _MAX_WORKSPACES:
            break
    return out


def show_cli_sessions_pref(user_id: str) -> bool:
    """Whether this account's web session list includes CLI sessions (default: yes)."""
    return bool(_clean_prefs(_read_prefs(user_id)).get("show_cli_sessions", True))


def approval_mode_pref(user_id: str) -> Optional[str]:
    """The approval tier this account last picked in the web selector, if any."""
    return _clean_prefs(_read_prefs(user_id)).get("approval_mode")


@router.get("/api/prefs")
async def get_prefs(request: Request):
    """Per-account UI prefs. localStorage is a first-paint cache of this file."""
    return _clean_prefs(_read_prefs(request.state.principal.user_id))


@router.put("/api/prefs")
async def put_prefs(request: Request):
    uid = request.state.principal.user_id
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Expected a JSON object")
    previous = _read_prefs(uid)
    if "workspaces" in body:
        known = {w["dir"] for w in _clean_workspaces(previous.get("workspaces"))}
        for w in _clean_workspaces(body["workspaces"]):
            if w["dir"] in known:
                continue
            # Same rule as the working directory: we never create a folder on
            # the user's behalf, so a new workspace must already exist.
            p = Path(w["dir"]).expanduser()
            if not p.exists():
                raise HTTPException(
                    status_code=400,
                    detail=f"Directory does not exist: {p}. Create it first, then try again.",
                )
            if not p.is_dir():
                raise HTTPException(status_code=400, detail=f"Path is not a directory: {p}")
    sanitized = {
        k: v for k, v in body.items()
        if k not in _FONT_PREF_BOUNDS or _valid_font_size(k, v)
    }
    merged = _clean_prefs({**previous, **sanitized})
    _write_prefs(uid, merged)
    # ``approval_mode`` here is only the tier a new chat starts on: each chat
    # keeps its own (POST /api/sessions/{id}/approval_mode), so picking one in
    # this chat must not reach into the others that are running.
    from agentica.agent.runtime_spec import resolve_builtin_memory

    old_extract = previous.get("auto_extract_memory", True)
    new_extract = merged.get("auto_extract_memory", True)
    if bool(old_extract) != bool(new_extract) and resolve_builtin_memory() and deps.agent_service is not None:
        await deps.agent_service._invalidate_cache()
    return merged


# ============== Models ==============

@router.get("/api/models")
async def list_models():
    """Return current model only. The model catalog is no longer hardcoded —
    users type `provider/model_name` in the UI's custom input."""
    svc = deps.agent_service
    current_provider = svc.model_provider if svc else settings.model_provider
    current_name = svc.model_name if svc else settings.model_name
    return {
        "current_provider": current_provider,
        "current_name": current_name,
        "current": f"{current_provider}/{current_name}",
    }


def _supported_providers() -> list[str]:
    """Return sorted provider slugs from ``agentica.llm`` plus custom plugins."""
    return sorted(set(list_llm_providers()) | set(list_providers()))


@router.post("/api/model")
async def switch_model(
    request: ModelSwitchRequest,
    svc: AgentService = Depends(deps.get_agent_service),
):
    # Validate provider against the SDK registry so an unknown slug (e.g.
    # "doubao" instead of "ark") fails here with a helpful list, not lazily
    # on the next agent build. For full profile-based switches use
    # POST /api/profile/switch.
    normalized = (request.model_provider or "").strip().lower()
    supported = _supported_providers()
    if normalized not in supported:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown model_provider '{request.model_provider}'. "
                f"Supported: {supported}"
            ),
        )
    # AgentService.model_provider/model_name proxy directly to settings, so a
    # single write here is enough — no separate svc.xxx write needed.
    settings.model_provider = request.model_provider
    settings.model_name = request.model_name
    await svc._invalidate_cache()
    return {"status": "ok", "model": f"{request.model_provider}/{request.model_name}"}


# ============== Providers + Profiles ==============

@router.get("/api/providers")
async def list_providers_api():
    """Return all SDK-supported provider slugs (single source of truth)."""
    return {"providers": _supported_providers()}


def _mask_key(key: str) -> str:
    """Mask an API key for display: show first 4 + last 4 chars."""
    if not key:
        return ""
    if len(key) <= 8:
        return "****"
    return key[:4] + "****" + key[-4:]


def _profile_summary(name: str, profile: dict) -> dict:
    """Build a UI-friendly profile summary (api_key masked)."""
    aux = profile.get("auxiliary_model") or {}
    if not isinstance(aux, dict):
        aux = {}
    tuning = []
    for field_name in TUNING_FIELD_NAMES:
        value = profile.get(field_name)
        if value or (value is not None and field_name in ("temperature", "top_p")):
            label = "effort" if field_name == "reasoning_effort" else field_name
            tuning.append(f"{label}={value}")
    if isinstance(profile.get("default_headers"), dict) and profile["default_headers"]:
        tuning.append("default_headers")
    if isinstance(profile.get("extra_headers"), dict) and profile["extra_headers"]:
        tuning.append("extra_headers")
    if isinstance(profile.get("fallback_models"), list) and profile["fallback_models"]:
        tuning.append(f"fallbacks={len(profile['fallback_models'])}")
    model_name = str(profile.get("model_name") or "")
    supports_images = resolve_supports_images(profile.get("supports_images"), model_name)
    return {
        "name": name,
        "model_provider": profile.get("model_provider", ""),
        "model_name": model_name,
        "base_url": profile.get("base_url", ""),
        "reasoning_effort": profile.get(reasoning_effort_field(profile)) or "",
        "supports_images": supports_images,
        "api_key_masked": _mask_key(profile.get("api_key", "")),
        "has_api_key": bool(profile.get("api_key")),
        "tuning": tuning,
        "auxiliary": (
            {
                "model_provider": aux.get("model_provider", ""),
                "model_name": aux.get("model_name", ""),
                "base_url": aux.get("base_url", ""),
                "wire_api": aux.get("wire_api", ""),
                "reasoning": aux.get("reasoning", ""),
                "reasoning_effort": aux.get("reasoning_effort", ""),
                "has_api_key": bool(aux.get("api_key")),
                "api_key_masked": _mask_key(aux.get("api_key", "")),
            }
            if aux
            else None
        ),
    }


@router.get("/api/profiles")
async def list_profiles():
    """List all config.yaml profiles with the active one marked."""
    refresh_model_catalog_if_stale_in_background()
    profiles = get_profiles()
    active = get_active_profile_name()
    return {
        "active": active,
        "profiles": [_profile_summary(name, p) for name, p in profiles.items()],
    }


@router.post("/api/profile/switch")
async def switch_profile(
    request: ProfileSwitchRequest,
    svc: AgentService = Depends(deps.get_agent_service),
):
    name = request.name.strip()
    profiles = get_profiles()
    if name not in profiles:
        raise HTTPException(
            status_code=404,
            detail=f"Profile '{name}' not found. Available: {list(profiles.keys())}",
        )
    # reload_profile() writes the full tuning set (model_provider/model_name/
    # reasoning_effort/max_tokens/temperature/top_p/context_window/...)
    # directly to `settings`, so no manual patch-up is needed here. A session
    # that is mid-run finishes on its current model and rebuilds afterwards.
    await svc.reload_profile(name)
    return {
        "status": "ok",
        "active_profile": name,
        "model": f"{svc.model_provider}/{svc.model_name}",
    }


# ============== Profile CRUD ==============

@router.get("/api/profile/{name}")
async def get_profile_detail(name: str):
    p = get_profile(name)
    if not p:
        raise HTTPException(status_code=404, detail=f"Profile '{name}' not found")
    aux = p.get("auxiliary_model") or {}
    if not isinstance(aux, dict):
        aux = {}
    return {
        "name": name,
        "model_provider": p.get("model_provider", ""),
        "model_name": p.get("model_name", ""),
        "base_url": p.get("base_url", ""),
        "api_key_masked": _mask_key(p.get("api_key", "")),
        "has_api_key": bool(p.get("api_key")),
        **{field_name: p.get(field_name) for field_name in TUNING_FIELD_NAMES},
        "reasoning_effort_options": p.get("reasoning_effort_options"),
        "extra_body": p.get("extra_body"),
        "extra_headers": p.get("extra_headers"),
        "default_headers": p.get("default_headers"),
        "fallback_models": _mask_config_tree(p.get("fallback_models")) if p.get("fallback_models") else None,
        "auxiliary_model": (
            {
                "model_provider": aux.get("model_provider", ""),
                "model_name": aux.get("model_name", ""),
                "base_url": aux.get("base_url", ""),
                "wire_api": aux.get("wire_api", ""),
                "reasoning": aux.get("reasoning", ""),
                "reasoning_effort": aux.get("reasoning_effort", ""),
                "extra_body": aux.get("extra_body"),
                "extra_headers": aux.get("extra_headers"),
                "has_api_key": bool(aux.get("api_key")),
                "api_key_masked": _mask_key(aux.get("api_key", "")),
            }
            if aux
            else None
        ),
        "env": p.get("env") or {},
    }


def _profile_body_to_dict(body: ProfileUpsertRequest) -> dict:
    """Convert a ProfileUpsertRequest to a profile dict, dropping empty/None
    fields. api_key is only included when non-empty (empty means "keep existing"
    on update)."""
    d: dict = {}
    for k in PROFILE_FIELD_NAMES:
        if k == "api_key":
            continue
        v = getattr(body, k)
        if v is not None and v != "":
            d[k] = v
    if body.api_key:
        d["api_key"] = body.api_key
    return d


@router.post("/api/profile")
async def create_profile(
    body: ProfileUpsertRequest,
):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Profile name must not be empty")
    upsert_profile(name, _profile_body_to_dict(body), make_active=False)
    return {"status": "ok", "name": name}


@router.put("/api/profile/{name}")
async def update_profile(
    name: str,
    body: ProfileUpsertRequest,
):
    existing = get_profile(name)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Profile '{name}' not found")
    # Merge: keep existing fields the user left empty (esp. api_key).
    merged = dict(existing)
    for k, v in _profile_body_to_dict(body).items():
        if k == "auxiliary_model" and isinstance(v, dict) and isinstance(existing.get("auxiliary_model"), dict):
            merged_aux = dict(existing["auxiliary_model"])
            for ak, av in v.items():
                if ak == "reasoning_effort" and av == "":
                    merged_aux.pop("reasoning_effort", None)
                elif av is not None and av != "":
                    merged_aux[ak] = av
            merged[k] = merged_aux
            continue
        merged[k] = v
    if body.enable_cache_control is False:
        merged.pop("enable_cache_control", None)
    if body.cache_control_session_header == "":
        merged.pop("cache_control_session_header", None)
    if "supports_images" in body.model_fields_set and body.supports_images is None:
        merged.pop("supports_images", None)
    upsert_profile(name, merged, make_active=False)
    return {"status": "ok", "name": name}


@router.delete("/api/profile/{name}")
async def remove_profile(
    name: str,
):
    if not get_profile(name):
        raise HTTPException(status_code=404, detail=f"Profile '{name}' not found")
    if not delete_profile(name):
        raise HTTPException(status_code=400, detail="Delete failed")
    return {"status": "deleted", "name": name}


# ============== Working directory ==============

@router.post("/api/config/base_dir")
async def set_base_dir(request: BaseDirRequest):
    """Set the working directory for the current/new session.

    The directory must already exist — we never create it on the user's
    behalf. Setting a directory that isn't the current project's dir is also
    how a new project gets created (see ensureProjectForSession on the
    frontend): each distinct dir maps 1:1 to a project.
    """
    raw = request.base_dir.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Path must not be empty")
    p = Path(raw).expanduser().resolve()
    if not p.exists():
        raise HTTPException(
            status_code=400,
            detail=f"Directory does not exist: {p}. Create it first, then try again.",
        )
    if not p.is_dir():
        raise HTTPException(status_code=400, detail=f"Path is not a directory: {p}")

    settings.base_dir = p
    svc = deps.agent_service
    if svc:
        svc.update_work_dir(str(p))
    await _add_dir_history(str(p))
    return {"status": "ok", "base_dir": str(p)}


@router.get("/api/config/dir_history")
async def get_dir_history():
    """Recent working dirs. Missing / inaccessible paths are dropped so
    leftover pytest tmpdirs do not stay in the settings chips forever."""
    history = await _pruned_dir_history()
    return {"history": history}


@router.delete("/api/config/dir_history")
async def delete_dir_history(path: Optional[str] = None):
    """Remove one history entry (``?path=``) or clear the list."""
    history = await _pruned_dir_history()
    if path:
        history = [p for p in history if p != path]
    else:
        history = []
    await _save_dir_history(history)
    return {"status": "ok", "history": history}


@router.get("/api/config/file")
async def get_config_file():
    """``config.yaml`` text for the settings preview. Secrets are masked."""
    from ruamel.yaml import YAML

    path = self_manage.config_file_path()
    masked = _mask_config_tree(load_global_config())
    buf = StringIO()
    yaml = YAML()
    yaml.default_flow_style = False
    yaml.allow_unicode = True
    yaml.dump(masked or {}, buf)
    return {"path": path, "content": buf.getvalue()}


def _mask_config_tree(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _mask_config_tree(v) if isinstance(v, (dict, list)) else self_manage.mask_secret(k, v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_mask_config_tree(v) for v in obj]
    return obj


def _dir_history_file() -> Path:
    from agentica.config import AGENTICA_CACHE_DIR
    return Path(AGENTICA_CACHE_DIR).expanduser() / "dir_history.json"


def _existing_dirs(paths: list) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        if not isinstance(raw, str) or not raw.strip():
            continue
        p = Path(raw).expanduser()
        try:
            if not p.is_dir():
                continue
        except OSError:
            continue
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


async def _load_dir_history() -> list[str]:
    f = _dir_history_file()
    if f.exists():
        try:
            text = await asyncio.to_thread(f.read_text)
            data = json.loads(text)
            return data if isinstance(data, list) else []
        except Exception:
            pass
    return []


async def _save_dir_history(history: list[str]) -> None:
    f = _dir_history_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(history, ensure_ascii=False)
    await asyncio.to_thread(f.write_text, data)


async def _pruned_dir_history() -> list[str]:
    history = _existing_dirs(await _load_dir_history())
    await _save_dir_history(history)
    return history


async def _add_dir_history(path: str) -> None:
    history = await _pruned_dir_history()
    if path in history:
        history.remove(path)
    history.insert(0, path)
    await _save_dir_history(history[:_DIR_HISTORY_MAX])


# ============== Filesystem browsing (folder picker) ==============

@router.get("/api/fs/browse")
async def browse_fs(request: Request, path: Optional[str] = None):
    """List subdirectories of a path for the web UI's folder picker
    (read-only). Falls back to settings.base_dir when path is omitted."""
    allowed = _files_base(request)
    base = Path(path).expanduser().resolve() if path else allowed
    if not base.exists() or not base.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a directory: {base}")
    try:
        entries = sorted(base.iterdir(), key=lambda p: p.name.lower())
    except PermissionError:
        entries = []
    dirs = [
        {"name": entry.name, "path": str(entry)}
        for entry in entries
        if entry.is_dir() and not entry.name.startswith(".")
    ]
    parent = str(base.parent) if base.parent != base else None
    return {"path": str(base), "parent": parent, "dirs": dirs}


# macOS native folder panel, run by the system JXA host (`osascript -l
# JavaScript`). A native NSOpenPanel resolves ⌘C/⌘V/⌘A/⌘X as main-menu key
# equivalents rather than focused-field behavior, so the script installs an
# Edit menu before opening the panel; AppleScript's `choose folder` helper has
# no menu, leaving every field (Go to Folder, Search, Tags) un-pastable. The
# prompt arrives as argv, never as executable source, and a cancel prints an
# empty line instead of failing. The panel is activated on the main queue so it
# comes to the front of the Electron/desktop window. (Adapted from dsh.)
_MAC_FOLDER_PANEL_JS = r"""
ObjC.import('AppKit');
function run(argv) {
  var app = $.NSApplication.sharedApplication;
  app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
  var mainMenu = $.NSMenu.alloc.init;
  mainMenu.addItem($.NSMenuItem.alloc.init);
  var editMenu = $.NSMenu.alloc.initWithTitle('Edit');
  var editItem = $.NSMenuItem.alloc.init;
  editItem.submenu = editMenu;
  mainMenu.addItem(editItem);
  editMenu.addItemWithTitleActionKeyEquivalent('Undo', 'undo:', 'z');
  editMenu.addItemWithTitleActionKeyEquivalent('Redo', 'redo:', 'Z');
  editMenu.addItemWithTitleActionKeyEquivalent('Cut', 'cut:', 'x');
  editMenu.addItemWithTitleActionKeyEquivalent('Copy', 'copy:', 'c');
  editMenu.addItemWithTitleActionKeyEquivalent('Paste', 'paste:', 'v');
  editMenu.addItemWithTitleActionKeyEquivalent('Select All', 'selectAll:', 'a');
  app.mainMenu = mainMenu;
  var panel = $.NSOpenPanel.openPanel;
  panel.canChooseFiles = false;
  panel.canChooseDirectories = true;
  panel.canCreateDirectories = true;
  panel.allowsMultipleSelection = false;
  panel.message = argv[0];
  $.NSOperationQueue.mainQueue.addOperationWithBlock(function() {
    app.activateIgnoringOtherApps(true);
  });
  if (panel.runModal !== $.NSModalResponseOK) return '';
  var urls = panel.URLs;
  if (urls.count < 1) return '';
  return ObjC.unwrap(urls.objectAtIndex(0).path);
}
"""

_PICK_PROMPT = "Choose a workspace folder"
_LOCAL_HOSTS = ("127.0.0.1", "::1")


def _pick_command(platform: Optional[str] = None) -> Optional[list]:
    """The argv of this OS's own folder chooser, or None when it has none.

    Each prints the chosen absolute path on stdout and nothing when cancelled.
    Pure, so tests check it without spawning anything.
    """
    platform = platform or sys.platform
    if platform == "darwin":
        return ["osascript", "-l", "JavaScript", "-e", _MAC_FOLDER_PANEL_JS, _PICK_PROMPT]
    if platform.startswith("linux"):
        if shutil.which("zenity"):
            return ["zenity", "--file-selection", "--directory", f"--title={_PICK_PROMPT}"]
        if shutil.which("kdialog"):
            return ["kdialog", "--getexistingdirectory", str(Path.home())]
        return None
    if platform == "win32":
        script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "if ($d.ShowDialog() -eq 'OK') { $d.SelectedPath }"
        )
        return ["powershell", "-NoProfile", "-Command", script]
    return None


def _pick_directory_os(cmd: list) -> Optional[str]:
    """Show the chooser and wait. The only place the gateway blocks on a window,
    which is why tests replace exactly this function."""
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    chosen = done.stdout.strip() if done.returncode == 0 else ""
    return str(Path(chosen)) if chosen else None


_pick_pending: list = []  # at most one chooser on screen; a second click joins it


@router.post("/api/fs/pick")
async def pick_fs_directory(request: Request):
    """Open the OS folder chooser and return the folder picked (``path`` is null
    when cancelled), so adding a workspace is one native "Open folder" step.

    Only meaningful when the person clicking is at the gateway's own screen: a
    chooser popped for a remote client would appear where nobody is looking and
    hold the request. So this answers 409 unless the request is a direct
    loopback one, and 501 when the OS has no chooser; the page then falls back
    to the HTTP folder walk of ``/api/fs/browse``, which works from anywhere.
    """
    forwarded = "x-forwarded-for" in request.headers or "forwarded" in request.headers
    if request.client is None or request.client.host not in _LOCAL_HOSTS or forwarded:
        raise HTTPException(status_code=409, detail="The folder dialog only opens for a client on the gateway's own machine")
    cmd = _pick_command()
    if cmd is None:
        raise HTTPException(status_code=501, detail="No native folder dialog on this system")
    if not _pick_pending:
        pending = asyncio.get_running_loop().run_in_executor(None, _pick_directory_os, cmd)
        _pick_pending.append(pending)
        pending.add_done_callback(lambda _done: _pick_pending.clear())
    path = await asyncio.shield(_pick_pending[0])
    return {"path": path}


@router.post("/api/fs/temp")
async def make_temp_workspace(request: Request):
    """Create a throwaway working directory for a new web chat.

    Same idea as leaving the CLI cwd blank: the directory must exist, so the
    server makes one under ``$AGENTICA_HOME/tmp/web-chats``.
    """
    root = Path(AGENTICA_HOME) / "tmp" / "web-chats"
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="chat-", dir=str(root)))
    return {"path": str(path)}


# ============== Open in Finder / Terminal / an app ==============

# dsh's open-in-app catalog, macOS part: (id, kind, bundle names). An app is
# offered only when one of its bundles is installed; `kind` groups the menu
# (file manager, editors, terminals). Finder and Terminal ship with macOS.
_MAC_APPS = (
    ("finder", "files", ("/System/Library/CoreServices/Finder.app",)),
    ("cursor", "editor", ("Cursor.app",)),
    ("vscode", "editor", ("Visual Studio Code.app",)),
    ("vscodeinsiders", "editor", ("Visual Studio Code - Insiders.app",)),
    ("windsurf", "editor", ("Windsurf.app",)),
    ("zed", "editor", ("Zed.app", "Zed Preview.app")),
    ("sublimetext", "editor", ("Sublime Text.app",)),
    ("pycharm", "editor", ("PyCharm.app", "PyCharm CE.app", "PyCharm Professional Edition.app")),
    ("idea", "editor", ("IntelliJ IDEA.app", "IntelliJ IDEA CE.app", "IntelliJ IDEA Ultimate.app")),
    ("xcode", "editor", ("Xcode.app",)),
    ("terminal", "terminal", ("/System/Applications/Utilities/Terminal.app",)),
    ("iterm", "terminal", ("iTerm.app",)),
    ("warp", "terminal", ("Warp.app",)),
    ("ghostty", "terminal", ("Ghostty.app",)),
    ("cmux", "terminal", ("cmux.app",)),
    ("kitty", "terminal", ("kitty.app",)),
)
_APP_NAMES = {
    "finder": "Finder", "cursor": "Cursor", "vscode": "VS Code", "vscodeinsiders": "VS Code Insiders",
    "windsurf": "Windsurf", "zed": "Zed", "sublimetext": "Sublime Text", "pycharm": "PyCharm",
    "idea": "IntelliJ IDEA", "xcode": "Xcode", "terminal": "Terminal", "iterm": "iTerm2",
    "warp": "Warp", "ghostty": "Ghostty", "cmux": "cmux", "kitty": "kitty",
}


def _mac_bundle(names, home: Optional[str] = None) -> Optional[str]:
    """The first installed bundle: an absolute path as is, a bare name under
    /Applications or ~/Applications."""
    home = home or os.path.expanduser("~")
    for name in names:
        candidates = [name] if name.startswith("/") else [f"/Applications/{name}", f"{home}/Applications/{name}"]
        for path in candidates:
            if os.path.isdir(path):
                return path
    return None


def installed_apps(platform: Optional[str] = None) -> list:
    """Apps a folder can be opened in on this machine, in menu order."""
    platform = platform or sys.platform
    if platform != "darwin":
        # Elsewhere the gateway knows the file manager and a terminal only.
        return [{"id": "finder", "name": "Files", "kind": "files"},
                {"id": "terminal", "name": "Terminal", "kind": "terminal"}]
    out = []
    for app_id, kind, names in _MAC_APPS:
        if _mac_bundle(names):
            out.append({"id": app_id, "name": _APP_NAMES[app_id], "kind": kind})
    return out


@router.get("/api/open/apps")
async def open_apps():
    return {"apps": installed_apps()}


def _bundle_icon_png(bundle: str, out: Path) -> bool:
    """The bundle's icon as a 64px PNG at ``out`` (``plutil`` + ``sips``, as dsh)."""
    resources = Path(bundle) / "Contents" / "Resources"
    icon = None
    try:
        info = subprocess.run(
            ["plutil", "-extract", "CFBundleIconFile", "raw", "-o", "-", str(Path(bundle) / "Contents" / "Info.plist")],
            capture_output=True, text=True, timeout=5,
        )
        name = info.stdout.strip()
        if info.returncode == 0 and name:
            icon = resources / (name if name.endswith(".icns") else f"{name}.icns")
    except (OSError, subprocess.TimeoutExpired):
        pass
    if icon is None or not icon.is_file():
        found = sorted(resources.glob("*.icns")) if resources.is_dir() else []
        icon = found[0] if found else None
    if icon is None:
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        done = subprocess.run(
            ["sips", "-s", "format", "png", "-Z", "64", str(icon), "--out", str(out)],
            capture_output=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0 and out.is_file()


@router.get("/api/open/apps/{app_id}/icon")
async def open_app_icon(app_id: str):
    """The app's own icon, so the menu shows Finder / Cursor / iTerm2 as they look.
    404 off macOS or when the bundle has none; the page then draws a glyph."""
    if sys.platform != "darwin":
        raise HTTPException(status_code=404, detail="No icon")
    names = next((n for i, _k, n in _MAC_APPS if i == app_id), None)
    bundle = _mac_bundle(names) if names else None
    if bundle is None:
        raise HTTPException(status_code=404, detail="No icon")
    out = Path(AGENTICA_HOME) / "cache" / "app-icons" / f"{app_id}.png"
    if not out.is_file() and not await asyncio.to_thread(_bundle_icon_png, bundle, out):
        raise HTTPException(status_code=404, detail="No icon")
    return FileResponse(out, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


def _sanitize_app_lookup_name(raw_name: str) -> Optional[str]:
    """Reject empty or path-traversal strings before resolving a macOS app bundle."""
    cleaned = (raw_name or "").strip()
    if not cleaned or len(cleaned) > 200:
        return None
    if any(tok in cleaned for tok in ("/", "\\", "\x00", "..")):
        return None
    return cleaned


def _mac_app_search_dirs(home: Optional[str] = None) -> list[Path]:
    user_home = Path(home or os.path.expanduser("~"))
    return [
        Path("/Applications"),
        Path("/Applications/Utilities"),
        Path("/System/Applications"),
        Path("/System/Applications/Utilities"),
        Path("/System/Library/CoreServices"),
        user_home / "Applications",
    ]


def _resolve_mac_app_bundle(name: str, home: Optional[str] = None) -> Optional[str]:
    """Find an installed macOS ``.app`` bundle by app name or bundle identifier."""
    cleaned = _sanitize_app_lookup_name(name)
    if cleaned is None:
        return None
    target = cleaned[:-4] if cleaned.lower().endswith(".app") else cleaned
    target_cf = target.casefold()

    for app_id, _kind, bundle_names in _MAC_APPS:
        display_cf = _APP_NAMES.get(app_id, "").casefold()
        if target_cf == app_id.casefold() or target_cf == display_cf:
            found = _mac_bundle(bundle_names, home=home)
            if found:
                return found

    dirs = _mac_app_search_dirs(home=home)
    # Fast exact-stem match first.
    for base in dirs:
        candidate = base / f"{target}.app"
        if candidate.is_dir():
            return str(candidate)

    # Case-insensitive directory stem or Info.plist metadata match.
    bundle_paths: list[Path] = []
    for base in dirs:
        if not base.is_dir():
            continue
        try:
            for entry in sorted(base.iterdir()):
                if entry.suffix.lower() == ".app" and entry.is_dir():
                    if entry.stem.casefold() == target_cf:
                        return str(entry)
                    bundle_paths.append(entry)
        except OSError:
            continue

    for bundle in bundle_paths:
        plist_path = bundle / "Contents" / "Info.plist"
        if not plist_path.is_file():
            continue
        try:
            with open(plist_path, "rb") as fh:
                info = plistlib.load(fh)
        except Exception:
            continue
        if not isinstance(info, dict):
            continue
        for key in ("CFBundleIdentifier", "CFBundleDisplayName", "CFBundleName"):
            val = info.get(key)
            if isinstance(val, str) and val.strip().casefold() == target_cf:
                return str(bundle)
    return None


@router.get("/api/app-icon")
async def app_icon_by_name(name: str = Query(..., min_length=1, max_length=200)):
    """Resolve a macOS app bundle icon by app name or bundle id; 404 off macOS or missing."""
    if sys.platform != "darwin":
        raise HTTPException(status_code=404, detail="No icon")
    cleaned = _sanitize_app_lookup_name(name)
    if cleaned is None:
        raise HTTPException(status_code=404, detail="No icon")
    bundle = await asyncio.to_thread(_resolve_mac_app_bundle, cleaned)
    if bundle is None:
        return JSONResponse({"detail": "No icon"}, status_code=404, headers={"Cache-Control": "max-age=300"})
    digest = hashlib.sha256(bundle.encode("utf-8")).hexdigest()[:16]
    out = Path(AGENTICA_HOME) / "cache" / "app-icons" / f"name_{digest}.png"
    if not out.is_file() and not await asyncio.to_thread(_bundle_icon_png, bundle, out):
        raise HTTPException(status_code=404, detail="No icon")
    return FileResponse(out, media_type="image/png", headers={"Cache-Control": "max-age=86400"})

@router.post("/api/open")
async def open_path(request: OpenRequest):
    """Open a local path or an http(s) URL with the OS default handler, or a
    folder in one of the apps ``/api/open/apps`` lists."""
    # Reject unknown values instead of silently opening with the wrong handler.
    if request.app not in ("finder", "editor", "reveal", "terminal") and request.app not in _APP_NAMES:
        raise HTTPException(status_code=422, detail=f"Unknown app: {request.app}")
    url = (request.url or "").strip()
    if url:
        if not url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="Only http(s) URLs can be opened")
        try:
            _open_os(url, app="finder")
            return {"status": "ok"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    if not request.path:
        raise HTTPException(status_code=400, detail="path or url is required")
    p = Path(request.path).expanduser()
    if not p.exists():
        raise HTTPException(status_code=404, detail="Path not found")

    try:
        _open_os(str(p), app=request.app)
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _open_command(target: str, app: str, platform: Optional[str] = None) -> Optional[list]:
    """The argv that opens ``target`` the way ``app`` asks, on this OS.

    ``finder``: open with the default app (a folder opens in the file manager).
    ``editor``: open in the default text editor, whatever the file type.
    ``reveal``: show the item selected in its folder. ``terminal``: a shell there.
    None when nothing can do it (Linux with no known terminal). Pure, so tests
    check it directly and never have to spawn anything.
    """
    platform = platform or sys.platform
    if platform == "darwin":
        for app_id, _kind, names in _MAC_APPS:
            if app == app_id and app_id not in ("finder", "terminal"):
                bundle = _mac_bundle(names)
                return ["open", "-a", bundle, target] if bundle else None
        if app == "terminal":
            return ["open", "-a", "Terminal", target]
        if app == "reveal":
            return ["open", target] if os.path.isdir(target) else ["open", "-R", target]
        if app == "editor":
            return ["open", "-t", target]
        return ["open", target]
    if platform.startswith("linux"):
        if app == "reveal":
            # No portable "select this file" on Linux file managers. Resolve so
            # a relative path never turns into `xdg-open ""`.
            folder = target if os.path.isdir(target) else os.path.dirname(os.path.abspath(target))
            return ["xdg-open", folder]
        if app == "terminal":
            for term in ["gnome-terminal", "xterm", "konsole"]:
                if shutil.which(term):
                    return [term, f"--working-directory={target}"]
            return None
        return ["xdg-open", target]
    if app == "reveal":
        return ["explorer", target] if os.path.isdir(target) else ["explorer", f"/select,{target}"]
    if app == "editor":
        return ["notepad", target]
    return ["explorer", target]


def _open_os(target: str, app: str) -> None:
    """Hand ``target`` to the desktop. The only place the gateway pops a window,
    which is why tests/conftest.py replaces exactly this function."""
    cmd = _open_command(target, app)
    if cmd:
        subprocess.Popen(cmd)


_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024


def _sanitize_download_name(name: str) -> str:
    base = Path((name or "").replace("\\", "/")).name.strip()
    base = re.sub(r"[\x00-\x1f/\\:<>\"|?*]+", "_", base).strip(". ")
    return base or "image.png"


def _unique_download_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    for idx in range(1, 1000):
        alt = directory / f"{stem} ({idx}){suffix}"
        if not alt.exists():
            return alt
    return directory / f"{stem}_{int(time.time())}{suffix}"


@router.post("/api/downloads/save")
async def save_download(request: Request, filename: str = Query("image.png")):
    """Save a downloaded image/file into the local user's Downloads folder and return its path."""
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty file body")
    if len(body) > _MAX_DOWNLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large")
    safe_name = _sanitize_download_name(filename)
    downloads_dir = Path.home() / "Downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    dest = _unique_download_path(downloads_dir, safe_name)
    tmp = dest.with_name(f".{dest.name}.tmp")
    await asyncio.to_thread(tmp.write_bytes, body)
    await asyncio.to_thread(tmp.replace, dest)
    return {"path": str(dest), "filename": dest.name}
