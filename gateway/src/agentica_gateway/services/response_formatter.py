# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 
Response formatting utilities for gateway API responses.

Extracted from AgentService — these are pure functions with no state,
making them easy to test and reuse across different response paths
(SSE streaming, WebSocket, non-streaming chat).
"""
import json
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

from agentica.utils.timer import format_turn_clock
from agentica.run.response import ToolCallInfo
from agentica.tools.helpers import files_unified_diff


def extract_metrics(agent: Optional[Any]) -> Optional[Dict[str, Any]]:
    """Extract metrics from the agent's last ``RunResult``.

    Args:
        agent: An ``Agent`` instance (or None).

    Returns:
        The metrics dict from the agent's last run, or None.
    """
    if not agent:
        return None
    if agent.run_response and agent.run_response.metrics:
        return agent.run_response.metrics
    return None


# Local file-read/search tools clip non-path arguments in the call header;
# their results still stream in full (clipped at _MAX_TOOL_RESULT_CHARS) so
# live tool rows render the same preview cards as hydrated session history.
_SHORT_ARGS_TOOLS = frozenset({"read_file", "glob", "grep"})
# Only runaway payloads are clipped; execute / wait / peers stay intact below this.
_MAX_TOOL_RESULT_CHARS = 100_000
# Arguments the Web turns back into a filesystem operation (the row's
# "open file" link, the files card, /api/workspace/content). They must arrive
# intact: the row renders them with CSS ellipsis, but the click target is the
# argument itself, so a clipped path is a dead link. A 145-char spill path was
# cut to 100 + "..." here, and the side panel then tried to open the ellipsis.
_PATH_ARG_KEYS = frozenset({"file_path", "path", "target_file", "file", "work_dir", "cwd"})


def _clip_value(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _MAX_TOOL_RESULT_CHARS:
        extra = len(value) - _MAX_TOOL_RESULT_CHARS
        return value[:_MAX_TOOL_RESULT_CHARS] + f"\n... ({extra} more chars)"
    if isinstance(value, dict):
        return {k: _clip_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clip_value(v) for v in value]
    return value


def format_tool_call_args(tool_name: str, tool_args: dict) -> dict:
    """Format tool call arguments for frontend display.

    ``read_file`` / ``glob`` / ``grep`` keep a short one-liner (100 chars),
    except for path-valued arguments: those stay intact because the Web row and
    the files card use them to open the file. Clipping them there produces a
    dead link (the panel would request the literal ``...`` suffix). Every other
    tool sends the full arguments so the web row can show input and result
    together.
    """
    raw = dict(tool_args or {})
    if tool_name in _SHORT_ARGS_TOOLS:
        display_args: dict = {}
        for k, v in raw.items():
            if isinstance(v, str) and len(v) > 100 and k not in _PATH_ARG_KEYS:
                display_args[k] = v[:100] + "..."
            else:
                display_args[k] = v
        return display_args
    return _clip_value(raw)


def _format_task_result(raw: str) -> str:
    """Turn the task tool's JSON payload into a full readable recap.

    The old web path kept only ``tool_count`` / ``tool_calls_summary`` and
    dropped ``result`` (the subagent's actual answer). Show every inner
    call plus the full answer.
    """
    data = json.loads(raw)
    if not isinstance(data, dict):
        return raw
    name = data.get("subagent_name") or data.get("subagent_type") or "task"
    kind = data.get("subagent_type") or ""
    success = data.get("success")
    status = data.get("status") or ("ok" if success else "failed")
    tools = data.get("tool_calls_summary") or []
    n = data.get("tool_count") or len(tools)
    elapsed = data.get("execution_time")
    if elapsed is None:
        elapsed = data.get("elapsed_seconds")
    head = f"{name} ({kind})" if kind and kind != name else str(name)
    bits = [head, str(status)]
    if n:
        bits.append(f"{n} tools")
    if elapsed is not None:
        bits.append(format_turn_clock(float(elapsed)))
    lines = [" · ".join(bits)]
    if data.get("error"):
        lines.append(f"error: {data['error']}")
    if tools:
        lines.append("")
        for tc in tools:
            if not isinstance(tc, dict):
                lines.append(str(tc))
                continue
            tname = tc.get("name") or "tool"
            info = tc.get("info") or tc.get("input") or ""
            mark = " [error]" if tc.get("is_error") else ""
            lines.append(f"{tname} {info}{mark}".rstrip())
    body = data.get("result") or data.get("content") or ""
    if body:
        lines.append("")
        lines.append(str(body).rstrip())
    if data.get("next_action"):
        lines.append("")
        lines.append(str(data["next_action"]).rstrip())
    return "\n".join(lines).rstrip() + "\n"


def _browser_preview_url(value: object) -> str | None:
    """The driver's actual web URL, never a relative address or credentials."""
    if not isinstance(value, str):
        return None
    try:
        url = urlsplit(value)
        if url.scheme in ("http", "https") and url.hostname and url.username is None and url.password is None:
            return value
    except ValueError:
        pass
    return None


def format_tool_result(tool_call: ToolCallInfo) -> tuple[str, str, dict]:
    """Format a tool result for frontend display.

    ``task`` is expanded into the inner tool list plus the subagent's full
    answer. ``write_file`` / ``apply_patch`` also send a unified ``diff`` in
    the extra dict when ``tool_display_meta.files`` is present. Everything else
    (including ``read_file`` / ``glob`` / ``grep``) is sent in full; only
    payloads past ``_MAX_TOOL_RESULT_CHARS`` are clipped.

    Returns:
        ``(tool_name, result_string, extra)``. ``extra`` may contain
        ``tool_call_id`` (so the web row can match a parallel batch) and
        ``diff`` (unified text for the web row).
    """
    t_name = tool_call.tool_name or "unknown"
    t_content = tool_call.content or ""
    is_error = tool_call.is_error
    extra: Dict[str, Any] = {}
    if is_error or t_name == "execute" or tool_call.exit_code is not None:
        extra["isError"] = is_error
    if t_name == "execute" or tool_call.exit_code is not None:
        extra["exitCode"] = tool_call.exit_code
    if tool_call.tool_call_id:
        extra["tool_call_id"] = tool_call.tool_call_id

    meta = tool_call.tool_display_meta or {}
    if not is_error and (browser_url := _browser_preview_url(meta.get("browser_url"))):
        extra["browser_url"] = browser_url
    cached_images = meta.get("cached_images") if isinstance(meta, dict) else None
    if isinstance(cached_images, dict) and cached_images:
        extra["cachedImages"] = {
            str(k): str(v) for k, v in cached_images.items() if k and v
        }
    files = meta.get("files") if isinstance(meta, dict) else None
    if files:
        diff = files_unified_diff(files)
        if diff:
            if len(diff) > _MAX_TOOL_RESULT_CHARS:
                extra["diff"] = (
                    diff[:_MAX_TOOL_RESULT_CHARS]
                    + f"\n... ({len(diff) - _MAX_TOOL_RESULT_CHARS} more chars)"
                )
            else:
                extra["diff"] = diff

    if t_name == "task" and t_content:
        # The Web draws a card from the payload itself (status, steps,
        # report); the recap text stays as `result` for anything else.
        try:
            payload = json.loads(str(t_content))
            if isinstance(payload, dict) and ("success" in payload or {"agent_id", "run_id", "status"} <= payload.keys()):
                extra["task"] = payload
        except (ValueError, TypeError):
            pass
        try:
            t_content = _format_task_result(str(t_content))
        except (ValueError, TypeError):
            pass

    if t_content:
        raw = str(t_content)
        if len(raw) > _MAX_TOOL_RESULT_CHARS:
            result_str = (
                raw[:_MAX_TOOL_RESULT_CHARS]
                + f"\n... ({len(raw) - _MAX_TOOL_RESULT_CHARS} more chars)"
            )
        else:
            result_str = raw
    else:
        result_str = "(no output)"
    if is_error:
        result_str = "Error: " + result_str

    return t_name, result_str, extra
