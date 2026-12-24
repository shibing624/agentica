# -*- coding: utf-8 -*-
"""Read-only session log endpoints: paginated events, whole-file analysis, raw export."""
import asyncio
import os
from typing import Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from agentica.session.trace import with_row_views

from .. import deps
from ..services.agent_service import AgentService

router = APIRouter()

MAX_SHARE_HTML_BYTES = 10 * 1024 * 1024  # 10 MB


def _dotenv_path() -> str:
    return os.path.expanduser(os.environ.get("AGENTICA_DOTENV_PATH", "~/.agentica/.env"))


def _cos_values() -> Dict[str, str]:
    """COS_* entries currently in the env file."""
    try:
        from dotenv import dotenv_values

        values = dotenv_values(_dotenv_path())
    except Exception:
        return {}
    return {k: v for k, v in values.items() if k and k.startswith("COS_") and v is not None}


# What the env file provided when this module was imported (agentica.config has
# already loaded it into os.environ by then). A reload has to be able to see a
# key the user removed, which the process env alone cannot tell us.
_BOOT_DOTENV_COS = _cos_values()


def _reload_agentica_env():
    """Pick up COS_* edits to ~/.agentica/.env without a gateway restart.

    ``load_dotenv(override=False)`` cannot do this: agentica.config already
    loaded the same file into ``os.environ`` at import, so a changed value
    looks "already set" and a removed one stays in the process env (turning
    sharing off would need a restart). Only keys this file provided are
    touched; a COS_* that came from the launch environment is left alone.
    """
    values = _cos_values()
    for key in _BOOT_DOTENV_COS:
        if key not in values:
            os.environ.pop(key, None)
    for key, value in values.items():
        os.environ[key] = value



class SharePublishRequest(BaseModel):
    html: str = Field(..., min_length=1)
    title: str = Field("", max_length=200)


@router.get("/api/sessions/{session_id}/trace/events")
async def trace_events(
    session_id: str,
    request: Request,
    offset: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=1000),
    turns: Optional[int] = Query(None, ge=1, le=200),
    before: Optional[int] = Query(None, ge=0),
    after: Optional[int] = Query(None, ge=0),
    include_turn: Optional[int] = Query(None, ge=1),
    around_turn: Optional[int] = Query(None, ge=1),
    projected: bool = Query(False),
    svc: AgentService = Depends(deps.get_agent_service),
):
    """``around_turn``: jump to a bounded window of ``turns`` around that turn;
    ``before`` / ``after``: page backwards / forwards from a cursor;
    ``include_turn``: legacy backwards reach-back."""
    log = svc.session_log_for(session_id, owner=request.state.principal.user_id)
    if not log.path.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    if turns is not None:
        def page_response():
            page = log.chat_turn_page(
                turns, before, include_turn, after=after, around_turn=around_turn, projected=projected,
            )
            return JSONResponse({"session_id": session_id, **page})

        return await asyncio.to_thread(page_response)
    entries = list(log.iter_raw_entries())
    window = entries[offset:offset + limit]
    return {
        "session_id": session_id,
        "offset": offset,
        "limit": limit,
        "total": len(entries),
        "events": with_row_views(window),
    }


@router.get("/api/sessions/{session_id}/trace/outline")
async def trace_outline(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Global outline of all user turns (turn number + bounded query/answer previews)."""
    log = svc.session_log_for(session_id, owner=request.state.principal.user_id)
    if not log.path.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    turns = await asyncio.to_thread(log.chat_turn_outline)
    return {"session_id": session_id, "turns": turns}


@router.get("/api/sessions/{session_id}/trace/analysis")
async def trace_analysis(
    session_id: str,
    request: Request,
    lite: bool = Query(False),
    calls: bool = Query(True),
    recent_rounds: Optional[int] = Query(None, ge=1, le=5000),
    svc: AgentService = Depends(deps.get_agent_service),
):
    """``lite``: no bodies — the page loads each one with ``/trace/calls/{index}``.

    ``calls=false`` (with ``lite``) also leaves out every round's call list: the
    chat page only stamps each reply's footer from the round totals, and the
    list is most of the payload on a long session (10 MB of 13k calls).
    """
    log = svc.session_log_for(session_id, owner=request.state.principal.user_id)
    if not log.path.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    return await asyncio.to_thread(log.analyze, lite=lite, calls=calls, recent_rounds=recent_rounds)


@router.get("/api/sessions/{session_id}/trace/calls/{index}")
async def trace_call_body(
    session_id: str,
    index: int,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Arguments, result, thinking or reply of the call at log line ``index``."""
    log = svc.session_log_for(session_id, owner=request.state.principal.user_id)
    if not log.path.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    body = await asyncio.to_thread(log.trace_call_body, index)
    if body is None:
        raise HTTPException(status_code=404, detail="Call not found")
    return body


@router.get("/api/sessions/{session_id}/trace/search")
async def trace_search(
    session_id: str,
    request: Request,
    q: str = Query("", max_length=200),
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Calls whose summary or body contains ``q``, as log-line indices."""
    log = svc.session_log_for(session_id, owner=request.state.principal.user_id)
    if not log.path.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    return {"indices": await asyncio.to_thread(log.trace_search, q)}


@router.get("/api/sessions/{session_id}/export")
async def export_session(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Download the session log as-is: the same JSONL the CLI's ``/export``
    copies out, which ``agentica --resume`` and the Trace page both read."""
    log = svc.session_log_for(session_id, owner=request.state.principal.user_id)
    if not log.path.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    return FileResponse(
        log.path,
        media_type="application/x-ndjson",
        filename=f"{session_id}.jsonl",
    )


@router.get("/api/share/capabilities")
async def share_capabilities():
    """Whether optional self-hosted public-link publishing (COS) is configured."""
    from agentica.tools.cos_tool import cos_configured, cos_pages_open_in_browser

    _reload_agentica_env()
    return {
        "cos_enabled": cos_configured(),
        "pages_open_in_browser": cos_pages_open_in_browser(),
    }


@router.post("/api/share/publish")
async def publish_share(body: SharePublishRequest):
    """Publish a self-contained share HTML page to user-configured COS."""
    from agentica.tools.cos_tool import cos_configured, cos_pages_open_in_browser, upload

    _reload_agentica_env()
    if not cos_configured():
        raise HTTPException(
            status_code=503,
            detail="COS is not configured (COS_SECRET_ID/COS_SECRET_KEY/COS_REGION/COS_BUCKET).",
        )
    raw = body.html.encode("utf-8")
    if len(raw) > MAX_SHARE_HTML_BYTES:
        raise HTTPException(status_code=413, detail="Share HTML exceeds 10 MB limit")
    try:
        url = await upload(raw, ".html", "text/html; charset=utf-8")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"COS upload failed: {e}") from e
    return {
        "url": url,
        "title": body.title,
        "pages_open_in_browser": cos_pages_open_in_browser(),
    }
