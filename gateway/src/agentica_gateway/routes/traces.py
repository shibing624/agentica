# -*- coding: utf-8 -*-
"""Read-only session log endpoints: paginated events, whole-file analysis, raw export."""
import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from agentica.session.trace import with_row_views

from .. import deps
from ..services.agent_service import AgentService

router = APIRouter()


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
