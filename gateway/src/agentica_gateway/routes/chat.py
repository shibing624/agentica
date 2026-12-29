# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Chat routes: /api/chat, /api/chat/stream, /api/sessions, /api/upload, /api/user_agents_md, /api/memory."""
import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, UploadFile, File, Form
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from agentica.config.profiles import get_profiles
from agentica.session.rows import image_marker
from agentica.session.index import SessionIndex
from agentica.session.trace import last_completed_round, search_conversation
from agentica.tools.background_processes import read_activity_stamp_us

from .. import deps
from ..channels.base import InboundMedia
from ..config import settings
from ..models import (
    ChatImage, ChatRequest, ChatResponse, CompactRequest, MemoryRequest,
    RenameRequest, GoalRequest, SteerRequest, ApprovalDecisionRequest,
    SessionApprovalModeRequest,
)
from ..services.agent_service import AgentService
from ..services import chat_audio, chat_images, live_turn
from ..services.cua_activity import cua_store
from ..services.model_factory import resolve_supports_images
from ..services.uploads import save_upload
from ..workspace_files import WorkspacePathError, resolve_root
from .settings import _files_base, show_cli_sessions_pref

try:
    from agentica.run.response import AgentCancelledError
except ImportError:
    AgentCancelledError = None

router = APIRouter()


def _sse_stream_hooks(publish):
    """Same content/tool/thinking events for chat and /goal."""
    last_browser_url = None

    def on_content(delta: str):
        publish({"event": "content", "data": delta})

    def on_tool_call(name: str, args: dict, tool_call_id: str = ""):
        publish({
            "event": "tool_call",
            "data": {"name": name, "args": args, "tool_call_id": tool_call_id},
        })

    def on_tool_result(name: str, result: str, extra: dict | None = None):
        nonlocal last_browser_url
        data = {"name": name, "result": result}
        if extra:
            data.update(extra)
        browser_url = data.pop("browser_url", None)
        publish({"event": "tool_result", "data": data})
        if browser_url and browser_url != last_browser_url:
            last_browser_url = browser_url
            publish({"event": "browser_navigate", "data": {"url": browser_url}})

    def on_thinking(delta: str):
        publish({"event": "thinking", "data": delta})

    return on_content, on_tool_call, on_tool_result, on_thinking


def _cua_activity_hook(publish):
    def on_cua_activity(activity: dict):
        publish({"event": "cua_activity", "data": activity})

    return on_cua_activity


_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _conflict_if_live(session_id: str, owner: str) -> None:
    if live_turn.active(session_id, owner) is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Session '{session_id}' already has an active run. "
                "Wait for it to complete or cancel it first."
            ),
        )


_SSE_KEEPALIVE_S = 15.0


async def _sse_from_turn(turn: live_turn.LiveTurn, after: int = 0):
    """Yield SSE bytes. Client disconnect unsubscribes; the agent keeps running."""
    q = turn.subscribe(after=after)
    last_seq = after
    try:
        yield ": keepalive\n\n"
        for ev in turn.replay(after):
            last_seq = ev["seq"]
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        if not turn.done:
            turn.republish_pending_approvals()
        if turn.done:
            yield "data: [DONE]\n\n"
            return
        dropped = getattr(q, "_dropped", None)
        while True:
            get_task = asyncio.create_task(q.get())
            waiters = {get_task}
            drop_task = None
            if dropped is not None:
                drop_task = asyncio.create_task(dropped.wait())
                waiters.add(drop_task)
            done, pending = await asyncio.wait(
                waiters, timeout=_SSE_KEEPALIVE_S, return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            for task in pending:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            if not done:
                yield ": keepalive\n\n"
                continue
            if get_task in done:
                item = get_task.result()
            else:
                return
            if item is None:
                yield "data: [DONE]\n\n"
                break
            if item["seq"] <= last_seq:
                continue
            last_seq = item["seq"]
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
    except asyncio.CancelledError:
        return
    finally:
        turn.unsubscribe(q)


def _spawn_live(
    session_id: str,
    run_coro,
    owner: str,
    kind: str = "chat",
    user_message: str = "",
    automated_message: str = "",
):
    """Run ``run_coro(turn)`` in the background. Disconnect does not cancel it."""
    _conflict_if_live(session_id, owner)
    turn = live_turn.start(session_id, owner, kind, user_message=user_message)
    if automated_message:
        turn.automated_message = automated_message

    async def runner():
        try:
            await run_coro(turn)
            turn.finish("completed")
        except asyncio.CancelledError:
            turn.publish({"event": "aborted", "data": {}})
            turn.finish("cancelled")
        except Exception as e:
            if AgentCancelledError and isinstance(e, AgentCancelledError):
                turn.publish({"event": "aborted", "data": {}})
                turn.finish("cancelled")
            else:
                turn.publish({"event": "error", "data": str(e)})
                turn.finish("failed")

    turn.task = asyncio.create_task(runner())
    return turn

# Inline image payloads in JSON; keep well under typical provider inline caps.
_MAX_CHAT_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_CHAT_IMAGES = 8


def _account(request: Request) -> str:
    """The signed-in account, which is also the ``users/<id>/`` partition its
    sessions live in. Read from the credential, never from the payload."""
    return request.state.principal.user_id


def _images_to_media(images: list[ChatImage]) -> list[InboundMedia]:
    """Decode the web UI's base64 images into the same InboundMedia IM uses."""
    if len(images) > _MAX_CHAT_IMAGES:
        raise HTTPException(status_code=400, detail=f"At most {_MAX_CHAT_IMAGES} images per message")
    out: list[InboundMedia] = []
    for img in images:
        try:
            raw = base64.b64decode(img.data, validate=False)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid image data")
        if not raw:
            continue
        if len(raw) > _MAX_CHAT_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds {_MAX_CHAT_IMAGE_BYTES // (1024 * 1024)}MB",
            )
        out.append(InboundMedia(kind="image", data=raw, mime=img.mime or "image/png"))
    return out


def _message_and_media(body: "ChatRequest | SteerRequest") -> tuple[str, Optional[list[InboundMedia]]]:
    """The user text plus the decoded images.

    Each image is also kept on disk and named by a marker appended to the text,
    so the logged turn can show the picture again after a reload. A mid-run
    steer stores its pictures the same way, since its text is what gets folded
    into the transcript.
    """
    if not body.images:
        return body.message, None
    media = _images_to_media(body.images)
    names = [chat_images.save(m.data, m.mime) for m in media]
    return body.message + image_marker(names), media or None


@router.get("/api/chat-images/{name}")
async def chat_image(name: str):
    """A picture attached in the web chat (content-addressed, so cacheable forever)."""
    path = chat_images.resolve(name)
    if path is None:
        raise HTTPException(status_code=404, detail="image not found")
    return FileResponse(
        path,
        media_type=chat_images.MEDIA_TYPE_BY_EXT[path.suffix.lstrip(".")],
        headers={"Cache-Control": "private, max-age=31536000, immutable"},
    )


@router.get("/api/chat-audio/{name}")
async def chat_audio_file(name: str):
    """A voice recording attached to a chat turn (content-addressed, so cacheable forever)."""
    path = chat_audio.resolve(name)
    if path is None:
        raise HTTPException(status_code=404, detail="audio not found")
    return FileResponse(
        path,
        media_type=chat_audio.MEDIA_TYPE_BY_EXT[path.suffix.lstrip(".")],
        headers={"Cache-Control": "private, max-age=31536000, immutable"},
    )


# ============== Non-streaming chat ==============

@router.post("/api/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Send a message to the agent (non-streaming)."""
    account = _account(request)
    if body.work_dir:
        await _apply_session_work_dir(svc, body.session_id, body.work_dir, request)
    if body.approval_mode is not None:
        svc.set_session_approval_mode(body.session_id, body.approval_mode, owner=account)

    message, media = _message_and_media(body)
    result = await svc.chat(
        message=message,
        session_id=body.session_id,
        user_id=account,
        owner=account,
        media=media,
    )
    return ChatResponse(
        content=result.content,
        session_id=result.session_id,
        user_id=result.user_id,
        tool_calls=result.tool_calls,
    )


# ============== Mid-run interrupt (CLI steer) ==============

@router.post("/api/chat/steer")
async def steer_chat(
    body: SteerRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Inject guidance into the current run at the next tool-batch boundary.

    ``accepted: false`` is not an error — the run ended between the UI check
    and this call, and the client must queue a fresh turn instead of dropping
    the text (same TOCTOU contract as CLI ``agent.steer``).

    Attached images take the idle-turn path: decoded here, written to the
    content-addressed store (so a reload still shows them) and handed to the
    model as vision. The marker goes into the text the steer carries, which is
    also what the SSE ``steer`` event publishes back to the transcript.
    """
    message, media = _message_and_media(body)
    accepted = await svc.steer_session_media(
        body.session_id, message, media, owner=_account(request), steer_id=body.steer_id,
    )
    return {"accepted": accepted}


@router.post("/api/chat/steer/take")
async def take_steer(
    body: SteerRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Return only human steering. Automated reports are delivered server-side.

    ``message`` is ignored; the body reuses SteerRequest so the client always
    posts ``session_id``.
    """
    messages = svc.take_undelivered_steer(body.session_id, owner=_account(request))
    return {"messages": [item.text for item in messages]}


# ============== Standing goal ("/goal <objective>") ==============

@router.post("/api/goal")
async def run_goal(
    body: GoalRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Drive a standing-goal loop for the web UI's ``/goal``.

    Streams ``status`` events (token progress), the same ``content`` /
    ``thinking`` / ``tool_call`` / ``tool_result`` events as ``/api/chat/stream``,
    then a final ``done``. ``token_budget`` of ``-1`` (default) is unlimited.
    """
    session_id = body.session_id
    account = _account(request)
    if body.approval_mode:
        svc.set_session_approval_mode(session_id, body.approval_mode, owner=account)

    async def run_goal_turn(turn: live_turn.LiveTurn):
        on_content, on_tool_call, on_tool_result, on_thinking = _sse_stream_hooks(turn.publish)
        on_cua_activity = _cua_activity_hook(turn.publish)

        def on_event(data: dict):
            turn.publish({"event": "status", "data": data})

        result = await svc.run_goal(
            body.objective, session_id, user_id=account, owner=account,
            token_budget=body.token_budget,
            on_event=on_event,
            on_content=on_content,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
            on_thinking=on_thinking,
            on_cua_activity=on_cua_activity,
        )
        turn.publish({"event": "done", "data": result})

    _touch_session_log(svc, session_id, account)
    turn = _spawn_live(
        session_id, run_goal_turn, owner=account, kind="goal",
        user_message=f"/goal {body.objective}",
    )
    return StreamingResponse(
        _sse_from_turn(turn),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


# ============== SSE streaming chat ==============

async def _start_chat_run(body: ChatRequest, request: Request, svc: AgentService) -> live_turn.LiveTurn:
    account = _account(request)
    session_id = body.session_id
    if body.work_dir:
        await _apply_session_work_dir(svc, session_id, body.work_dir, request)
    if body.approval_mode is not None:
        svc.set_session_approval_mode(session_id, body.approval_mode, owner=account)
    _touch_session_log(svc, session_id, account)
    message, media = _message_and_media(body)
    return _spawn_live(
        session_id, _chat_turn(svc, session_id, account, message, media),
        owner=account, kind="chat", user_message=message,
    )


def start_background_report_run(
    svc: AgentService, session_id: str, owner: str, report: str, *, input_meta: Optional[dict] = None,
) -> live_turn.LiveTurn:
    """Run a finished command or subagent's report as an automated turn.

    Same live run as a typed message, so an open page attaches to it through
    the activity pulse; the report itself is logged as automated and shows as
    a notice, not as something the user said.
    """
    return _spawn_live(
        session_id, _chat_turn(svc, session_id, owner, report, None, automated=True, input_meta=input_meta),
        owner=owner, kind="chat", automated_message=report,
    )


async def run_scheduled_turn(
    svc: AgentService, session_id: str, owner: str, prompt: str, input_meta: dict,
):
    """Deliver a scheduled job's prompt into a conversation and wait for the answer.

    Same live run as a typed message, so a page that has the conversation open
    streams it and the sidebar shows it running; logged as automated, with the
    job named on the turn (``input_meta``). Waits for the conversation to be
    idle first: a scheduled run is a turn of its own, never a steer into what
    the user is doing. Returns the run's ``ChatResult``.
    """
    while live_turn.active(session_id, owner) is not None or svc.is_session_active(session_id, owner):
        await asyncio.sleep(1.0)
    _touch_session_log(svc, session_id, owner)
    box: dict = {}
    turn = _spawn_live(
        session_id,
        _chat_turn(svc, session_id, owner, prompt, None, automated=True, input_meta=input_meta, result_box=box),
        owner=owner, kind="chat",
    )
    turn.cron_job = input_meta.get("cron_job")
    turn.automated_message = prompt
    await turn.task
    if "result" not in box:
        raise RuntimeError(f"Scheduled run {turn.status}")
    return box["result"]


def _chat_turn(
    svc: AgentService, session_id: str, account: str, message: str, media,
    automated: bool = False, input_meta: Optional[dict] = None, result_box: Optional[dict] = None,
):
    async def run_chat_turn(turn: live_turn.LiveTurn):
        on_content, on_tool_call, on_tool_result, on_thinking = _sse_stream_hooks(turn.publish)
        on_cua_activity = _cua_activity_hook(turn.publish)
        t0 = time.time()
        result = await svc.chat_stream(
            message=message,
            session_id=session_id,
            user_id=account,
            owner=account,
            on_content=on_content,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
            on_thinking=on_thinking,
            media=media,
            automated=automated,
            input_meta=input_meta,
            on_user_logged=turn.user_logged.set,
            on_cua_activity=on_cua_activity,
        )
        if result_box is not None:
            result_box["result"] = result
        elapsed = round(time.time() - t0, 2)

        raw_metrics = result.metrics or {}

        def _sum(key):
            v = raw_metrics.get(key, 0)
            if isinstance(v, list):
                return sum(x for x in v if isinstance(x, (int, float)))
            return v if isinstance(v, (int, float)) else 0

        def _list(key):
            v = raw_metrics.get(key, [])
            if isinstance(v, list):
                return [x for x in v if isinstance(x, (int, float))]
            return [v] if isinstance(v, (int, float)) else []

        input_tokens = _sum("input_tokens")
        output_tokens = _sum("output_tokens")
        total_tokens = _sum("total_tokens")

        in_list = _list("input_tokens")
        out_list = _list("output_tokens")
        tot_list = _list("total_tokens")
        time_list = _list("time")
        n_requests = max(len(in_list), len(out_list), 1)
        request_entries = []
        for i in range(n_requests):
            entry = {
                "request_index": i + 1,
                "input_tokens": in_list[i] if i < len(in_list) else 0,
                "output_tokens": out_list[i] if i < len(out_list) else 0,
                "total_tokens": tot_list[i] if i < len(tot_list) else 0,
            }
            if i < len(time_list):
                entry["response_time"] = round(time_list[i], 3)
            request_entries.append(entry)

        ctx_window = 128000
        if deps.agent_service:
            ctx_window = deps.agent_service.get_context_window(session_id, owner=account)

        done = {
            "session_id": result.session_id,
            "tool_calls": result.tool_calls,
            "tools_used": result.tools_used,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "requests": n_requests,
            "response_time": elapsed,
            "request_entries": request_entries,
            "context_window": ctx_window,
        }
        if result.usage:
            done["usage"] = result.usage
            if result.usage.get("window"):
                done["context_window"] = result.usage["window"]
        if result.turn_usage:
            done["turn_usage"] = result.turn_usage
            done["cache_read_tokens"] = result.turn_usage["cache_read_tokens"]
            done["cache_hit_percent"] = result.turn_usage["cache_hit_percent"]
            if result.turn_usage.get("cost_usd") is not None:
                done["cost_usd"] = result.turn_usage["cost_usd"]
        log = svc.session_log_for(session_id, owner=account)
        if log.path.exists():
            rd = last_completed_round(log.iter_raw_entries())
            if rd is not None:
                done["duration_ms"] = rd["durationMs"]
                done["llm_ms"] = rd["llmMs"]
                done["tps"] = rd["tps"]
        if result.media_notes:
            done["media_notes"] = result.media_notes
        if result.break_reason:
            done["break_reason"] = result.break_reason
        if result.break_message:
            done["break_message"] = result.break_message
        if result.error:
            done["error"] = result.error
            if not result.content:
                turn.publish({"event": "error", "data": result.error})
        turn.publish({"event": "done", "data": done})

    return run_chat_turn


@router.post("/api/chat/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Create a background run and subscribe to it (one-shot convenience)."""
    turn = await _start_chat_run(body, request, svc)
    return StreamingResponse(
        _sse_from_turn(turn),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.post("/api/chat/runs")
async def create_chat_run(
    body: ChatRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Start a background run and return ``run_id`` immediately."""
    turn = await _start_chat_run(body, request, svc)
    return turn.public()


@router.get("/api/chat/runs/active")
async def active_chat_run(
    request: Request,
    session_id: str,
):
    """The in-flight run for this session, if any (refresh / other tab)."""
    turn = live_turn.active(session_id, owner=_account(request))
    if turn is None:
        return {"run": None}
    return {"run": turn.public()}


@router.get("/api/chat/runs/{run_id}/events")
async def chat_run_events(
    run_id: str,
    request: Request,
    after: int = 0,
    after_tool: str = "",
):
    """Subscribe or reconnect. Disconnect does not cancel the run."""
    turn = live_turn.get_run(run_id)
    if turn is None or not live_turn.owned(turn, _account(request)):
        raise HTTPException(status_code=404, detail="Run not found")
    if after_tool:
        after = max(after, turn.seq_after_tool(after_tool))
    return StreamingResponse(
        _sse_from_turn(turn, after=after),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.post("/api/chat/runs/{run_id}/cancel")
async def cancel_chat_run(
    run_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Stop this run and wait until the session lock is free. Idempotent."""
    try:
        return await live_turn.cancel_and_wait(svc, run_id=run_id, owner=_account(request))
    except PermissionError:
        raise HTTPException(status_code=404, detail="Run not found")


@router.get("/api/chat/stream/{session_id}")
async def attach_chat_stream(
    session_id: str,
    request: Request,
    after: int = 0,
):
    """Reattach by session id (replay ``seq > after``, then live)."""
    turn = live_turn.active(session_id, owner=_account(request))
    if turn is None:
        async def empty():
            yield ": keepalive\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(empty(), media_type="text/event-stream", headers=_SSE_HEADERS)
    return StreamingResponse(
        _sse_from_turn(turn, after=after),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.post("/api/chat/cancel")
async def cancel_chat(
    body: SteerRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Stop the session's in-flight run (alias of ``POST /api/chat/runs/{id}/cancel``)."""
    try:
        return await live_turn.cancel_and_wait(
            svc, session_id=body.session_id, owner=_account(request),
        )
    except PermissionError:
        raise HTTPException(status_code=404, detail="Run not found")


# ============== Sessions ==============

@router.get("/api/sessions/{session_id}/cua/activity")
async def get_cua_activity(session_id: str, request: Request):
    """Current CUA state, operated apps, and latest frame URL for this session."""
    return cua_store.get_activity(_account(request), session_id)


@router.get("/api/sessions/{session_id}/cua/frames/{frame_id}")
async def get_cua_frame(session_id: str, frame_id: str, request: Request):
    """Serve an in-memory CUA preview screenshot frame (side-channel only)."""
    frame = cua_store.get_frame(_account(request), session_id, frame_id)
    if frame is None:
        raise HTTPException(status_code=404, detail="CUA frame not found")
    return Response(
        content=frame.data,
        media_type=frame.mime,
        headers={"Cache-Control": "private, max-age=3600"},
    )

@router.get("/api/sessions/pulse")
async def sessions_pulse(request: Request):
    """A change counter: when ``ver`` moves, re-read the catalog. Nothing else.

    Which sessions are running is a catalog field (``running``), not a second
    copy here."""
    account = _account(request)
    ver = live_turn.pulse(account) + read_activity_stamp_us(account)
    return {"ver": ver % 4_000_000_000_000_000}


@router.get("/api/sessions")
async def list_sessions(
    request: Request,
    scope: str = Query("recent", pattern="^(recent|all)$"),
    recent_days: int = Query(30, ge=1, le=365),
    svc: AgentService = Depends(deps.get_agent_service),
):
    account = _account(request)
    catalog = await asyncio.to_thread(
        svc.session_catalog,
        account,
        scope=scope,
        recent_days=recent_days,
        include_cli=show_cli_sessions_pref(account),
        hide_temp_dirs=True,
    )
    return {
        "sessions": catalog.rows,
        "scope": scope,
        "recent_days": recent_days,
        "count": len(catalog.rows),
        "hidden": catalog.hidden,
    }


@router.get("/api/sessions/search")
async def search_sessions(
    request: Request,
    q: str = Query("", max_length=200),
    scope: str = Query("recent", pattern="^(recent|all)$"),
    recent_days: int = Query(30, ge=1, le=365),
    archived: str = Query("hide", pattern="^(hide|all|only)$"),
    session_id: Optional[str] = Query(None, max_length=200),
    per_session: int = Query(8, ge=1, le=200),
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Search user queries and assistant answers across sessions.

    ``session_id`` limits it to one session (the one being read, to step through
    every match without scanning the rest); ``per_session`` raises the cap on
    matches returned for each.
    """
    needle = q.strip()
    if not needle:
        return {"results": {}}
    account = _account(request)
    include_cli = show_cli_sessions_pref(account)

    def _scan() -> dict:
        if session_id:
            log = svc.session_log_for(session_id, owner=account)
            if not log.path.exists():
                return {}
            title = log.get_name() or ""
            hits = search_conversation(
                log.iter_raw_entries(), needle, max_hits=per_session, title=title or None,
            )
            return {session_id: hits} if hits else {}

        catalog = svc.session_catalog(
            account, scope=scope, recent_days=recent_days,
            include_cli=include_cli, hide_temp_dirs=True,
        )
        if archived == "only":
            rows = [r for r in catalog.rows if r["archived"]]
        elif archived == "all":
            rows = list(catalog.rows)
        else:
            rows = list(catalog.active)
        if not rows:
            return {}

        sids = [r["session_id"] for r in rows]
        index_entries = []
        for r in rows:
            sid = r["session_id"]
            log = svc.session_log_for(sid, owner=account)
            if log.path.exists():
                index_entries.append((
                    sid,
                    log.path,
                    str(r.get("work_dir") or ""),
                    str(r.get("title") or ""),
                ))
        idx = SessionIndex.for_user(account)
        idx.sync_fulltext(index_entries)
        return idx.search_fulltext(needle, session_ids=sids, per_session=per_session)

    return {"results": await asyncio.to_thread(_scan)}


class ForkRequest(BaseModel):
    at_uuid: Optional[str] = None


@router.post("/api/sessions/{session_id}/fork")
async def fork_session(
    session_id: str,
    body: ForkRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Branch a conversation at one of its entries into a new session."""
    try:
        # No session lock on purpose: a chat turn holds it for its whole run and
        # a send during a fork would be refused with "already has an active run".
        # SessionLog.fork copes with a concurrent append by itself.
        new_id = await asyncio.to_thread(
            svc.fork_session, session_id, body.at_uuid, owner=_account(request),
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"session_id": new_id}


class FeedbackRequest(BaseModel):
    uuid: str
    rating: Optional[str] = None
    comment: str = ""
    tags: list[str] = []


@router.get("/api/sessions/{session_id}/feedback")
async def get_session_feedback(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    feedback = await asyncio.to_thread(svc.session_feedback, session_id, owner=_account(request))
    return {"feedback": feedback}


@router.post("/api/sessions/{session_id}/feedback")
async def set_session_feedback(
    session_id: str,
    body: FeedbackRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Thumbs up/down, dislike tags, and an optional comment on one assistant reply."""
    try:
        feedback = await asyncio.to_thread(
            svc.set_session_feedback, session_id, body.uuid, body.rating, body.comment, body.tags,
            owner=_account(request),
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"feedback": feedback}


@router.delete("/api/sessions/{session_id}")
async def delete_session(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    try:
        success = svc.delete_session(session_id, owner=_account(request))
    except BlockingIOError as exc:
        raise HTTPException(status_code=409, detail="Stop active subagents before deleting this session.") from exc
    if not success:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted"}


@router.post("/api/sessions/{session_id}/rename")
async def rename_session(
    session_id: str,
    body: RenameRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="name must not be empty")
    svc.rename_session(session_id, name, owner=_account(request))
    return {"status": "renamed", "session_id": session_id, "name": name}


@router.post("/api/sessions/{session_id}/archive")
async def archive_session(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    svc.archive_session(session_id, archived=True, owner=_account(request))
    return {"status": "archived", "session_id": session_id}


@router.post("/api/sessions/{session_id}/unarchive")
async def unarchive_session(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    svc.archive_session(session_id, archived=False, owner=_account(request))
    return {"status": "unarchived", "session_id": session_id}


class PinRequest(BaseModel):
    pinned: bool = True


@router.post("/api/sessions/{session_id}/pin")
async def pin_session(
    session_id: str,
    body: PinRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Pin a session to the top of its project in the sidebar (or unpin it)."""
    svc.pin_session(session_id, pinned=body.pinned, owner=_account(request))
    return {"status": "pinned" if body.pinned else "unpinned", "session_id": session_id}


class OrganizeRequest(BaseModel):
    action: str
    snoozed_until: Optional[str] = None


@router.post("/api/sessions/{session_id}/organize")
async def organize_session(
    session_id: str,
    body: OrganizeRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Organize/triage a session: settle, unsettle, snooze, unsnooze, mark_unread, mark_read, pin, unpin, archive, unarchive."""
    try:
        return svc.organize_session(
            session_id,
            body.action,
            snoozed_until=body.snoozed_until,
            owner=_account(request),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class SessionModelRequest(BaseModel):
    profile: str
    reasoning_effort_override: Optional[str] = None


def _model_switch_endpoint(profile: str, provider: str, model: str, effort: Optional[str]) -> dict:
    ep = {
        "profile": str(profile or ""),
        "provider": str(provider or ""),
        "model": str(model or ""),
    }
    if effort:
        ep["effort"] = str(effort)
    return ep


def _session_model_payload(svc: AgentService, session_id: str, account: str) -> dict:
    cfg = svc.session_model_config(session_id, owner=account)
    model_name = str(cfg.get("model_name") or "")
    pending = svc.pending_model_switch(session_id, owner=account)
    return {
        "session_id": session_id,
        "profile": cfg["profile"],
        # "session": picked for this chat; "project" / "default": inherited.
        "source": cfg["profile_source"],
        "model_provider": cfg["model_provider"],
        "model_name": model_name,
        "supports_images": resolve_supports_images(cfg.get("supports_images"), model_name),
        "reasoning_effort": cfg["reasoning"] if cfg["wire_api"] == "responses" else cfg["reasoning_effort"],
        "reasoning_effort_options": cfg["reasoning_effort_options"],
        "reasoning_effort_override": cfg["reasoning_effort_override"],
        "applies_on": "next_turn" if pending else "immediate",
        "pending_switch": pending,
    }


@router.get("/api/sessions/{session_id}/model")
async def get_session_model(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
    work_dir: Optional[str] = Query(None),
):
    """The model this chat runs on: its own pick, else its project's default."""
    account = _account(request)
    if work_dir:
        await _apply_session_work_dir(svc, session_id, work_dir, request)
    return _session_model_payload(svc, session_id, account)


@router.post("/api/sessions/{session_id}/model")
async def set_session_model(
    session_id: str,
    body: SessionModelRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
    work_dir: Optional[str] = Query(None),
):
    """Pick a profile for this chat only; other chats keep theirs."""
    name = body.profile.strip()
    if name not in get_profiles():
        raise HTTPException(status_code=404, detail=f"Profile '{name}' not found")
    account = _account(request)
    if work_dir:
        await _apply_session_work_dir(svc, session_id, work_dir, request)
    log = svc.session_log_for(session_id, owner=account)
    prev_meta = log.profile_meta_snapshot()
    was_active = svc.is_session_active(session_id, account)
    was_stale = svc.is_session_stale(session_id, account)
    prev_cfg = svc.session_model_config(session_id, account)
    prev_effort = (
        prev_cfg["reasoning"] if prev_cfg.get("wire_api") == "responses" else prev_cfg.get("reasoning_effort")
    ) or ""
    if "reasoning_effort_override" in body.model_fields_set:
        try:
            await svc.set_session_reasoning_effort(session_id, name, body.reasoning_effort_override, owner=account)
        except LookupError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    else:
        await svc.set_session_profile(session_id, name, owner=account)
    next_cfg = svc.session_model_config(session_id, owner=account)
    next_effort = (
        next_cfg["reasoning"] if next_cfg.get("wire_api") == "responses" else next_cfg.get("reasoning_effort")
    ) or ""
    prev_ep = _model_switch_endpoint(
        str(prev_cfg.get("profile") or ""),
        str(prev_cfg.get("model_provider") or ""),
        str(prev_cfg.get("model_name") or ""),
        str(prev_effort or "") or None,
    )
    next_ep = _model_switch_endpoint(
        str(next_cfg.get("profile") or ""),
        str(next_cfg.get("model_provider") or ""),
        str(next_cfg.get("model_name") or ""),
        str(next_effort or "") or None,
    )
    if was_active:
        svc.record_pending_model_switch(
            session_id,
            owner=account,
            from_ep=prev_ep,
            to_ep=next_ep,
            prev_meta=prev_meta,
            was_stale=was_stale,
        )
        if not svc.is_session_active(session_id, account):
            svc.flush_pending_model_switch(session_id, owner=account)
    elif log.has_transcript() and prev_ep != next_ep:
        log.append_model_switch(
            from_profile=str(prev_ep["profile"]),
            from_provider=str(prev_ep["provider"]),
            from_model=str(prev_ep["model"]),
            from_effort=str(prev_effort or "") or None,
            to_profile=str(next_ep["profile"]),
            to_provider=str(next_ep["provider"]),
            to_model=str(next_ep["model"]),
            to_effort=str(next_effort or "") or None,
        )
    return _session_model_payload(svc, session_id, account)


@router.delete("/api/sessions/{session_id}/model/pending")
async def cancel_pending_session_model(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
    work_dir: Optional[str] = Query(None),
):
    """Undo a mid-run model switch before the next turn starts."""
    account = _account(request)
    if work_dir:
        await _apply_session_work_dir(svc, session_id, work_dir, request)
    try:
        svc.cancel_pending_model_switch(session_id, owner=account)
    except LookupError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _session_model_payload(svc, session_id, account)


@router.get("/api/sessions/{session_id}/background")
async def list_background_jobs(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Detached commands and child runs, including progress between parent turns."""
    owner = _account(request)
    return {
        "jobs": svc.list_background_jobs(session_id, owner=owner),
        "subagents": svc.list_subagent_runs(session_id, owner=owner),
    }


@router.get("/api/sessions/{session_id}/subagents")
async def list_subagent_threads(
    session_id: str, request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    owner = _account(request)
    live_rows = svc.list_subagent_runs(session_id, owner=owner)
    threads = await asyncio.to_thread(svc.list_subagent_threads, session_id, owner, live_rows)
    return {"subagents": threads}


@router.get("/api/sessions/{session_id}/subagents/{agent_id}")
async def subagent_thread(
    session_id: str, agent_id: str, request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    owner = _account(request)
    live_rows = svc.list_subagent_runs(session_id, owner=owner)
    result = await asyncio.to_thread(svc.subagent_thread, session_id, owner, agent_id, live_rows)
    if result is None:
        raise HTTPException(status_code=404, detail="Subagent thread not found")
    return result


class SubagentInputRequest(BaseModel):
    message: str


class SubagentStopRequest(BaseModel):
    run_id: Optional[str] = None


@router.post("/api/sessions/{session_id}/subagents/{agent_id}/input")
async def send_subagent_input(
    session_id: str,
    agent_id: str,
    body: SubagentInputRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    text = (body.message or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message must be non-empty.")
    owner = _account(request)
    result = await svc.send_subagent_input(session_id, owner, agent_id, text)
    if result.get("found") is False:
        raise HTTPException(status_code=404, detail=result.get("error") or "Subagent not found.")
    if result.get("status") == "busy":
        raise HTTPException(status_code=409, detail=result.get("error") or "Subagent is busy.")
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("error") or "Failed to send message to subagent.")
    return result


@router.post("/api/sessions/{session_id}/subagents/{agent_id}/fork")
async def fork_subagent_thread(
    session_id: str,
    agent_id: str,
    body: ForkRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Branch a subagent conversation at one of its entries into a new session."""
    try:
        new_id = await asyncio.to_thread(
            svc.fork_subagent_thread, session_id, _account(request), agent_id, body.at_uuid,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Subagent thread not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"session_id": new_id}


@router.post("/api/sessions/{session_id}/subagents/{agent_id}/feedback")
async def set_subagent_feedback(
    session_id: str,
    agent_id: str,
    body: FeedbackRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Thumbs up/down, dislike tags, and an optional comment on one subagent reply."""
    try:
        feedback = await asyncio.to_thread(
            svc.set_subagent_feedback, session_id, _account(request), agent_id,
            body.uuid, body.rating, body.comment, body.tags,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Subagent thread not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"feedback": feedback}


@router.post("/api/sessions/{session_id}/subagents/{agent_id}/stop")
async def stop_subagent(
    session_id: str,
    agent_id: str,
    request: Request,
    body: Optional[SubagentStopRequest] = None,
    svc: AgentService = Depends(deps.get_agent_service),
):
    owner = _account(request)
    run_id = body.run_id if body else None
    result = await svc.stop_subagent(session_id, owner, agent_id, run_id=run_id)
    if result.get("found") is False:
        raise HTTPException(status_code=404, detail="Subagent run not found.")
    return result


@router.get("/api/sessions/{session_id}/subagents/{agent_id}/runs/{run_id}")
async def subagent_history(
    session_id: str, agent_id: str, run_id: str, request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    result = await asyncio.to_thread(svc.subagent_history, session_id, _account(request), agent_id, run_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Subagent run not found")
    return result


@router.get("/api/sessions/{session_id}/subagents/{agent_id}/runs/{run_id}/trace")
async def subagent_trace(
    session_id: str, agent_id: str, run_id: str, request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    result = await asyncio.to_thread(svc.subagent_trace, session_id, _account(request), agent_id, run_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Subagent trace not found")
    return result


@router.get("/api/sessions/{session_id}/supervision")
async def list_supervision_tasks(
    session_id: str,
    request: Request,
):
    from agentica.supervision.store import list_tasks

    owner = _account(request)
    tasks = [t.to_dict() for t in list_tasks(user_id=owner, include_done=True, limit=1000, session_id=session_id)]
    return {"tasks": tasks}


@router.get("/api/sessions/{session_id}/background/{job_id}/output")
async def background_job_output(
    session_id: str,
    job_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    job = svc.background_job_output(session_id, job_id, owner=_account(request))
    if job is None:
        raise HTTPException(status_code=404, detail="Background job not found")
    return job


@router.post("/api/sessions/{session_id}/background/{job_id}/stop")
async def stop_background_job(
    session_id: str,
    job_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    job = await svc.stop_background_job(session_id, job_id, owner=_account(request))
    if job is None:
        raise HTTPException(status_code=404, detail="Background job not found")
    return job


@router.post("/api/sessions/{session_id}/read")
async def mark_session_read(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    last_read_at = svc.mark_session_read(session_id, owner=_account(request))
    return {"status": "read", "session_id": session_id, "last_read_at": last_read_at}


@router.get("/api/sessions/{session_id}/usage")
async def session_usage(
    session_id: str,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Session-level context occupancy and billing, same shape as CLI ``/usage``."""
    return await svc.session_usage(session_id, owner=_account(request))


@router.post("/api/sessions/{session_id}/approval_mode")
async def set_session_approval_mode(
    session_id: str,
    body: SessionApprovalModeRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Switch this session's approval tier immediately, including mid-run."""
    account = _account(request)
    svc.set_session_approval_mode(session_id, body.approval_mode, owner=account)
    return {
        "session_id": session_id,
        "approval_mode": svc.get_session_approval_mode(session_id, owner=account),
    }


@router.post("/api/sessions/{session_id}/approvals/{tool_call_id}")
async def decide_session_approval(
    session_id: str,
    tool_call_id: str,
    body: ApprovalDecisionRequest,
    request: Request,
):
    """Resolve a parked tool call. Unknown id or another account's turn → 404."""
    owner = _account(request)
    turn = live_turn.active(session_id, owner)
    if turn is None or not turn.resolve_approval(tool_call_id, body.decision, by="Web"):
        raise HTTPException(status_code=404, detail="Approval not found")
    return {"status": "ok", "tool_call_id": tool_call_id, "decision": body.decision}


class QuestionAnswerRequest(BaseModel):
    answer: live_turn.QuestionAnswer


@router.post("/api/sessions/{session_id}/questions/{question_id}/engage")
async def engage_session_question(session_id: str, question_id: str, request: Request):
    """Keep an active Web/Desktop question open once the user starts answering."""
    turn = live_turn.active(session_id, _account(request))
    if turn is None or not turn.engage_question(question_id):
        raise HTTPException(status_code=404, detail="Question not found")
    return {"status": "ok", "question_id": question_id}


@router.post("/api/sessions/{session_id}/questions/{question_id}")
async def answer_session_question(
    session_id: str,
    question_id: str,
    body: QuestionAnswerRequest,
    request: Request,
):
    """Answer an open ``ask_user_question``. Already answered, unknown, or another account's → 404."""
    turn = live_turn.active(session_id, _account(request))
    try:
        answered = turn is not None and turn.answer_question(question_id, body.answer, by="Web")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if not answered:
        raise HTTPException(status_code=404, detail="Question not found")
    return {"status": "ok", "question_id": question_id}


@router.post("/api/sessions/{session_id}/compact")
async def compact_session(
    session_id: str,
    request: Request,
    body: Optional[CompactRequest] = None,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Web ``/compact``: open a new empty window the same way the CLI does."""
    try:
        result = await svc.compact_session(
            session_id,
            owner=_account(request),
            instructions=(body.instructions if body else ""),
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error") or "Compaction failed")
    return result


# ============== User AGENTS.md / MEMORY.md ==============

@router.get("/api/user_agents_md")
async def get_user_agents_md(
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """This account's ``users/<id>/AGENTS.md`` — standing rules in the system prompt."""
    return await svc.read_user_agents_md(_account(request))


@router.put("/api/user_agents_md")
async def put_user_agents_md(
    body: MemoryRequest,
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    try:
        return await svc.write_user_agents_md(_account(request), body.content)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/api/memory")
async def get_memory(
    request: Request,
    svc: AgentService = Depends(deps.get_agent_service),
):
    """This account's MEMORY.md index (read-only). There is no PUT — do not
    write AGENTS.md through this path.
    """
    return await svc.read_memory_index(_account(request))


@router.get("/api/memory/entry")
async def get_memory_entry(
    request: Request,
    filename: str = Query(..., min_length=1),
    svc: AgentService = Depends(deps.get_agent_service),
):
    """Body of one MEMORY.md topic file, so the settings page can show what the
    agent actually saved instead of just the index's title and hook.
    """
    doc = await svc.read_memory_entry(_account(request), filename)
    if doc is None:
        raise HTTPException(status_code=404, detail="Memory entry not found")
    return doc


# ============== File upload ==============

@router.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    target_dir: str = Form(""),
):
    """Upload a file to the working directory.

    Any file type is accepted (it is the user's own machine); the size limit is enforced.
    """
    # Write to destination — enforce that files land inside workspace
    workspace = settings.workspace_path.resolve()
    if target_dir:
        base = Path(target_dir).resolve()
        if not base.is_relative_to(workspace):
            raise HTTPException(
                status_code=400,
                detail="target_dir must be within the workspace directory",
            )
    else:
        base = workspace
    base.mkdir(parents=True, exist_ok=True)
    dest = base / Path(file.filename or "upload").name

    size = await save_upload(file, dest, settings.upload_max_size_mb)
    return {"status": "ok", "path": str(dest), "filename": file.filename, "size": size}


# ============== Helpers ==============

_work_dir_lock = asyncio.Lock()


async def _apply_session_work_dir(
    svc: AgentService, session_id: str, work_dir: Optional[str], request: Request,
) -> None:
    """Set per-session work_dir.  Acquires lock to avoid concurrent races."""
    principal = request.state.principal
    owner = principal.user_id
    async with _work_dir_lock:
        # work_dir is a legacy creation hint, not a rebind command. In
        # particular a stale browser tab must not undo an explicit worktree bind.
        current = svc.session_workspace_dir(session_id, owner)
        if current is not None:
            return
        selected = current or work_dir or str(_files_base(request))
        try:
            path = resolve_root(selected)
        except WorkspacePathError as err:
            raise HTTPException(status_code=err.status, detail=err.detail) from err
        svc.set_session_work_dir(session_id, str(path), owner)


def _touch_session_log(svc: AgentService, session_id: str, owner: str) -> None:
    """Create an empty jsonl so the sidebar can list a run before the first append."""
    log = svc.session_log_for(session_id, owner=owner)
    # This turn comes in through the web: it is now the session's latest entry
    # point, even for a conversation started in an IM channel.
    log.set_source("gateway")
    path = log.path
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
