# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Model Context Protocol (MCP) client toolkit with persistent session reuse,
per-transport timeouts, stdio stderr capture, tool name sanitization/disambiguation,
and explicit lifecycle cleanup.
"""
import asyncio
import atexit
import builtins as _builtins
from collections import deque
import concurrent.futures
import copy
import hashlib
import inspect
import json
import math
import os
import re
from shlex import split as shlex_split
import sys as _sys
import threading
import time
import uuid
import weakref
from os import environ
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Set, Union

# The mcp SDK (and agentica.mcp.client/server, which wrap it) is imported where
# a connection is made, not here: it costs ~0.2 s, and an agent whose MCP tool
# list comes from the cache (prepare_mcp_servers) never connects at build time.
from agentica.mcp.config import MCPConfig
from agentica.tools.base import Function, Tool
from agentica.tools.origin import ToolOrigin
from agentica.utils.log import logger

if TYPE_CHECKING:
    from mcp import ClientSession, StdioServerParameters

if _sys.version_info >= (3, 11):
    _EXCEPTION_GROUP = _builtins.__dict__["BaseExceptionGroup"]
else:
    try:
        from exceptiongroup import BaseExceptionGroup as _EXCEPTION_GROUP
    except ImportError:
        _EXCEPTION_GROUP = None

DEFAULT_CONNECT_TIMEOUT_S = 15.0
DEFAULT_READ_TIMEOUT_S = 300.0
DEFAULT_CLOSE_TIMEOUT_S = 5.0
_MAX_TOOL_NAME_LEN = 64
_VALID_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_INVALID_TOOL_NAME_CHARS_RE = re.compile(r"[^a-zA-Z0-9_-]")


# ============== Dedicated background MCP event loop ==============
#
# Agentica callers span multiple event-loop topologies:
# - Gateway runs on one long-lived loop.
# - Sync Agent.run_sync() / CLI interactive turns run each turn in a short-lived
#   asyncio.run() loop that is closed when the turn ends.
# - Tests often create one loop per test function.
#
# AnyIO transports (stdio_client / sse_client / streamable_http_client) and
# mcp ClientSession bind task groups and cancel scopes to the loop and task
# that entered them. Running every persistent connection on one dedicated
# daemon event loop (lazily started on first real connection) lets sessions,
# stateful stdio subprocesses (e.g. CUA REPL state), and connection pools
# survive across sync turns and different caller loops without leaking or
# hitting "cancel scope exited in different task" / "Event loop is closed".

class _McpLoopRuntime:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._live_tools: weakref.WeakSet["McpTool"] = weakref.WeakSet()
        self._atexit_registered = False

    def ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and not self._loop.is_closed():
                return self._loop
            ready = threading.Event()
            holder: dict[str, asyncio.AbstractEventLoop] = {}

            def _runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                holder["loop"] = loop
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    loop.run_until_complete(loop.shutdown_asyncgens())
                    loop.close()

            t = threading.Thread(target=_runner, name="agentica-mcp-io", daemon=True)
            t.start()
            ready.wait()
            self._loop = holder["loop"]
            self._thread = t
            if not self._atexit_registered:
                atexit.register(self.shutdown_on_exit)
                self._atexit_registered = True
            return self._loop

    def has_live_loop(self) -> bool:
        with self._lock:
            return self._loop is not None and not self._loop.is_closed()

    def register_tool(self, tool: "McpTool") -> None:
        with self._lock:
            self._live_tools.add(tool)

    async def run(self, coro: Any) -> Any:
        loop = self.ensure_loop()
        try:
            caller_loop = asyncio.get_running_loop()
        except RuntimeError:
            caller_loop = None

        if caller_loop is loop:
            return await coro

        assert caller_loop is not None
        done_fut = caller_loop.create_future()
        task_holder: dict[str, asyncio.Task] = {}
        cancel_requested = [False]

        def _deliver(task: asyncio.Task) -> None:
            if caller_loop.is_closed() or done_fut.done():
                return

            def _resolve() -> None:
                if done_fut.done():
                    return
                if task.cancelled():
                    done_fut.cancel()
                    return
                exc = task.exception()
                if exc is not None:
                    done_fut.set_exception(exc)
                else:
                    done_fut.set_result(task.result())

            caller_loop.call_soon_threadsafe(_resolve)

        def _spawn() -> None:
            task = loop.create_task(coro)
            task_holder["task"] = task
            if cancel_requested[0] and not task.done():
                task.cancel()
            task.add_done_callback(_deliver)

        loop.call_soon_threadsafe(_spawn)
        try:
            return await done_fut
        except asyncio.CancelledError:
            def _cancel_inner() -> None:
                cancel_requested[0] = True
                task = task_holder.get("task")
                if task is not None and not task.done():
                    task.cancel()

            if not loop.is_closed():
                loop.call_soon_threadsafe(_cancel_inner)
                # Give ClientSession a brief window to transmit notifications/cancelled
                # before propagating CancelledError to the caller.
                try:
                    await asyncio.wait_for(asyncio.shield(done_fut), timeout=0.5)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    pass
            raise

    def run_sync(self, coro: Any, timeout: Optional[float] = None) -> Any:
        loop = self.ensure_loop()
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            raise RuntimeError("Cannot call run_sync from inside the MCP IO loop")
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        return fut.result(timeout=timeout)

    def shutdown_on_exit(self) -> None:
        with self._lock:
            loop = self._loop
            tools = list(self._live_tools)
        if loop is None or loop.is_closed():
            return
        for tool in tools:
            try:
                fut = asyncio.run_coroutine_threadsafe(tool.close(), loop)
                fut.result(timeout=DEFAULT_CLOSE_TIMEOUT_S)
            except Exception:
                pass
        try:
            loop.call_soon_threadsafe(loop.stop)
        except Exception:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


_MCP_RUNTIME = _McpLoopRuntime()


# ============== Stdio stderr ring buffer ==============

class _StderrCollector:
    """Captures a stdio MCP server's stderr via an OS pipe into a bounded ring."""

    def __init__(self, label: str, max_lines: int = 30, max_line_chars: int = 512) -> None:
        self.label = label
        self._lines: deque[str] = deque(maxlen=max_lines)
        self._max_line_chars = max_line_chars
        self._lock = threading.Lock()
        self._r_file = None
        self._w_file = None
        self._thread: Optional[threading.Thread] = None
        self._closed = False

        r_fd, w_fd = os.pipe()
        try:
            self._r_file = os.fdopen(r_fd, "r", encoding="utf-8", errors="replace")
            self._w_file = os.fdopen(w_fd, "w", encoding="utf-8", errors="replace", buffering=1)
        except Exception:
            for fd in (r_fd, w_fd):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise

        self._thread = threading.Thread(
            target=self._drain,
            name=f"mcp-stderr-{label[:24]}",
            daemon=True,
        )
        self._thread.start()

    @property
    def write_stream(self):
        return self._w_file

    def _drain(self) -> None:
        assert self._r_file is not None
        try:
            for raw_line in self._r_file:
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                if len(line) > self._max_line_chars:
                    line = line[: self._max_line_chars] + "..."
                with self._lock:
                    self._lines.append(line)
                logger.debug(f"[mcp:{self.label} stderr] {line}")
        except (OSError, ValueError):
            pass
        finally:
            try:
                self._r_file.close()
            except OSError:
                pass

    def tail(self, max_lines: int = 8, max_chars: int = 1200) -> str:
        with self._lock:
            lines = list(self._lines)[-max_lines:]
        if not lines:
            return ""
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = "..." + text[-max_chars:]
        return text

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._w_file is not None:
            try:
                self._w_file.close()
            except OSError:
                pass
            self._w_file = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)


# ============== Read stream EOF observer ==============

class _ObservedReadStream:
    """Wraps an AnyIO receive stream to notify ``on_eof`` as soon as it closes."""

    def __init__(self, inner: Any, on_eof: Callable[[], None]) -> None:
        self._inner = inner
        self._on_eof = on_eof
        self._notified = False

    def _notify(self) -> None:
        if not self._notified:
            self._notified = True
            self._on_eof()

    async def __aenter__(self):
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        try:
            return await self._inner.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            self._notify()

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return await self._inner.__anext__()
        except StopAsyncIteration:
            self._notify()
            raise
        except BaseException:
            self._notify()
            raise

    async def receive(self):
        try:
            return await self._inner.receive()
        except BaseException:
            self._notify()
            raise

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            self._notify()

    def close(self) -> None:
        try:
            self._inner.close()
        finally:
            self._notify()


class _PersistentConnection:
    """Holds one live transport + ClientSession owned by a single task on ``_MCP_RUNTIME``."""

    def __init__(
        self,
        session: Any,
        owner_task: asyncio.Task,
        stop_event: asyncio.Event,
        closed_event: asyncio.Event,
        session_expired_event: asyncio.Event,
        stderr: Optional[_StderrCollector] = None,
    ) -> None:
        self.session = session
        self.owner_task = owner_task
        self.stop_event = stop_event
        self.closed_event = closed_event
        self.session_expired_event = session_expired_event
        self.expired_call_ids: Set[str] = set()
        self.stderr = stderr

    def mark_session_expired(self, call_id: Optional[str] = None) -> None:
        self.session_expired_event.set()
        if call_id is not None:
            self.expired_call_ids.add(call_id)

    def is_alive(self) -> bool:
        return (
            not self.owner_task.done()
            and not self.closed_event.is_set()
            and not self.session_expired_event.is_set()
        )

    def stderr_tail(self) -> str:
        if self.stderr is None:
            return ""
        return self.stderr.tail()

    async def close(self, timeout: float = DEFAULT_CLOSE_TIMEOUT_S) -> None:
        self.stop_event.set()
        if self.owner_task.done():
            return
        try:
            await asyncio.wait_for(asyncio.shield(self.owner_task), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(f"Timed out closing MCP connection after {timeout}s; cancelling owner task")
            self.owner_task.cancel()
            try:
                await asyncio.wait_for(self.owner_task, timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        except Exception:
            pass


def _unwrap_exc(exc: BaseException) -> BaseException:
    """Extract the root leaf exception from nested AnyIO TaskGroup ExceptionGroups."""
    while _EXCEPTION_GROUP is not None and isinstance(exc, _EXCEPTION_GROUP) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


async def _await_owner_exit(owner_task: asyncio.Task, stop_event: asyncio.Event, timeout: float = DEFAULT_CLOSE_TIMEOUT_S) -> None:
    stop_event.set()
    if owner_task.done():
        return
    try:
        await asyncio.wait_for(asyncio.shield(owner_task), timeout=timeout)
    except asyncio.TimeoutError:
        owner_task.cancel()
        try:
            await asyncio.wait_for(owner_task, timeout=2.0)
        except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
            pass
    except Exception:
        pass


# ============== Tool name sanitization & disambiguation ==============

def _sanitize_tool_name(
    raw_name: str,
    used_names: Set[str],
    server_name: Optional[str] = None,
) -> str:
    """Return a Function-valid name ``^[a-zA-Z0-9_-]{1,64}$`` unique within ``used_names``.

    Valid, collision-free names are returned verbatim so existing prompts and
    tool references (e.g. ``cua_run_code``, ``add``) do not change.
    """
    if _VALID_TOOL_NAME_RE.match(raw_name) and raw_name not in used_names:
        return raw_name

    sanitized_base = _INVALID_TOOL_NAME_CHARS_RE.sub("_", raw_name).strip("_") or "tool"
    digest = hashlib.sha256(raw_name.encode("utf-8")).hexdigest()[:8]

    if raw_name in used_names and server_name:
        prefix = _INVALID_TOOL_NAME_CHARS_RE.sub("_", server_name).strip("_") or "mcp"
        candidate = f"{prefix}__{sanitized_base}"
        if len(candidate) <= _MAX_TOOL_NAME_LEN and candidate not in used_names:
            return candidate
        max_prefix = _MAX_TOOL_NAME_LEN - len(digest) - 1
        truncated = candidate[:max(1, max_prefix)]
        hashed = f"{truncated}_{digest}"
        if hashed not in used_names:
            return hashed

    if not _VALID_TOOL_NAME_RE.match(raw_name):
        max_prefix = _MAX_TOOL_NAME_LEN - len(digest) - 1
        truncated = sanitized_base[:max(1, max_prefix)]
        candidate = f"{truncated}_{digest}"
        if candidate not in used_names:
            return candidate

    counter = 2
    while True:
        suffix = f"_{counter}"
        max_prefix = _MAX_TOOL_NAME_LEN - len(suffix)
        candidate = f"{sanitized_base[:max(1, max_prefix)]}{suffix}"
        if candidate not in used_names:
            return candidate
        counter += 1


def _call_tool_accepts_read_timeout(call_fn: Any) -> bool:
    try:
        params = inspect.signature(call_fn).parameters
    except (ValueError, TypeError):
        return False
    return "read_timeout_seconds" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


class McpTool(Tool):
    """
    A toolkit for integrating Model Context Protocol (MCP) servers with Agentica agents.

    Maintains one persistent session per server across tool calls (reused across
    turns and caller event loops) with automatic reconnect on idle drop / HTTP 404
    session expiration, configurable connect/read timeouts, stdio stderr capture,
    and clean shutdown via ``close()`` or ``async with``.
    """

    def __init__(
            self,
            command: Optional[str] = None,
            url: Optional[str] = None,
            *,
            args: Optional[list[str]] = None,
            cwd: Optional[str] = None,
            env: Optional[dict[str, str]] = None,
            server_params: Optional["StdioServerParameters"] = None,
            session: Optional["ClientSession"] = None,
            include_tools: Optional[list[str]] = None,
            exclude_tools: Optional[list[str]] = None,
            sse_headers: Optional[Dict[str, str]] = None,
            timeout: Optional[float] = None,
            read_timeout: Optional[float] = None,
            sse_timeout: float = DEFAULT_CONNECT_TIMEOUT_S,
            sse_read_timeout: float = DEFAULT_READ_TIMEOUT_S,
            terminate_on_close: bool = True,
            defer_loading: bool = False,
            server_name: Optional[str] = None,
            elicitation_callback: Optional[Callable[..., Any]] = None,
    ):
        super().__init__(name="McpTool")

        if session is None and server_params is None and command is None and url is None and env is None:
            raise ValueError("Either session, server_params, command, or url must be provided")

        self.session: Optional["ClientSession"] = session
        self._external_session: bool = session is not None
        self.server_params: Optional["StdioServerParameters"] = server_params
        # stdio spec: (command, args, env, cwd); StdioServerParameters is built lazily on first connect.
        self._stdio_spec: Optional[tuple[str, list[str], dict, Optional[str]]] = None

        if env is not None:
            merged_env = {**environ, **env}
        else:
            merged_env = {**environ}

        self._raw_env = copy.deepcopy(env) if env is not None else None
        self._raw_command = command
        self._raw_args = list(args) if args is not None else None
        self._cwd = cwd

        self._transport_type = "stdio"
        self._url = url or merged_env.get("MCP_SERVER_URL")
        self._headers: Any = {}
        self._terminate_on_close = terminate_on_close

        # Resolve connect/init timeout vs tool call / stream read timeout for ALL transports.
        resolved_timeout = float(timeout) if timeout is not None else float(sse_timeout)
        resolved_read_timeout = float(read_timeout) if read_timeout is not None else float(sse_read_timeout)

        if timeout is None and "MCP_SERVER_TIMEOUT" in merged_env:
            try:
                resolved_timeout = float(merged_env["MCP_SERVER_TIMEOUT"])
            except ValueError:
                resolved_timeout = DEFAULT_CONNECT_TIMEOUT_S

        if read_timeout is None and "MCP_SERVER_READ_TIMEOUT" in merged_env:
            try:
                resolved_read_timeout = float(merged_env["MCP_SERVER_READ_TIMEOUT"])
            except ValueError:
                resolved_read_timeout = DEFAULT_READ_TIMEOUT_S

        if resolved_timeout <= 0 or resolved_read_timeout <= 0:
            raise ValueError(
                f"MCP timeouts must be positive (timeout={resolved_timeout}, read_timeout={resolved_read_timeout})"
            )

        self._timeout = resolved_timeout
        self._read_timeout = resolved_read_timeout

        if self._url:
            if "/sse" in self._url:
                self._transport_type = "sse"
            else:
                self._transport_type = "streamable-http"

            if sse_headers is not None:
                self._headers = sse_headers
            else:
                env_headers = merged_env.get("MCP_SERVER_HEADERS", {})
                if isinstance(env_headers, str):
                    try:
                        self._headers = json.loads(env_headers)
                    except Exception:
                        self._headers = {}
                else:
                    self._headers = env_headers
        elif command is not None:
            if args is not None:
                if not command:
                    raise ValueError("Empty command string")
                cmd = command
                arguments = list(args)
            else:
                parts = shlex_split(command)
                if not parts:
                    raise ValueError("Empty command string")
                cmd = parts[0]
                arguments = parts[1:] if len(parts) > 1 else []
            self._stdio_spec = (cmd, arguments, merged_env, cwd)
            self._stdio_command = command
            self._cmd_parts = [cmd, *arguments]

        self._conn: Optional[_PersistentConnection] = None
        self._connect_lock: Optional[asyncio.Lock] = None
        self._gen_lock = threading.Lock()
        self._generation: int = 0
        self._inflight_owners: list[tuple[asyncio.Task, asyncio.Event]] = []
        self._last_stderr: str = ""
        self._last_cleanup_error: Optional[BaseException] = None
        self._initialized = False
        self._elicitation_callback: Optional[Callable[..., Any]] = elicitation_callback
        self._ask_callback_provider: Optional[Callable[[], Optional[Callable[..., Any]]]] = None
        self._server_instructions: Optional[str] = None

        self.include_tools = include_tools
        self.exclude_tools = exclude_tools or []
        self.defer_loading: bool = bool(defer_loading)
        self._defer_loading_explicit: bool = False
        self._tool_specs: Optional[list[dict]] = None
        self._cache_identity: Optional[dict] = None
        self._config_server_name: Optional[str] = server_name
        self._config_path: Optional[str] = None

        cmd_out, args_out = self._stdio_command_and_args()
        self._server_config = {
            "transport_type": self._transport_type,
            "command": cmd_out if self._transport_type == "stdio" else None,
            "args": args_out if self._transport_type == "stdio" else [],
            "cwd": cwd if self._transport_type == "stdio" else None,
            "env": merged_env,
            "url": self._url if self._transport_type in ("sse", "streamable-http") else None,
            "headers": self._headers if self._transport_type in ("sse", "streamable-http") else None,
            "timeout": self._timeout,
            "read_timeout": self._read_timeout,
            "terminate_on_close": self._terminate_on_close if self._transport_type == "streamable-http" else None,
        }

    def _server_label(self) -> str:
        return self._config_server_name or self.name

    def estimated_schema_chars(self) -> int:
        """Deterministic size estimate (in chars) of this server's eager tool schemas + instructions."""
        total = len(self._server_instructions or "")
        for fn in self.functions.values():
            total += len(json.dumps(fn.to_dict(), ensure_ascii=False, sort_keys=True))
        return total

    def set_ask_callback_provider(
        self, provider: Optional[Callable[[], Optional[Callable[..., Any]]]]
    ) -> None:
        """Bind (or clear) a lazy resolver for an interactive question callback."""
        self._ask_callback_provider = provider

    def get_system_prompt(self) -> Optional[str]:
        """Return server-supplied MCP instructions when provided during initialize."""
        if self.defer_loading or not self._server_instructions:
            return None
        return f"## MCP Server `{self._server_label()}`\n{self._server_instructions}"

    @staticmethod
    def _match_elicitation_option(answer: str, options: list[str]) -> Optional[str]:
        if answer in options:
            return answer
        stripped = answer.strip()
        if not stripped:
            return None
        if stripped in options:
            return stripped
        if stripped.isdigit():
            idx = int(stripped)
            if 1 <= idx <= len(options):
                return options[idx - 1]
        lowered = stripped.lower()
        matches = [opt for opt in options if opt.lower() == lowered]
        if len(matches) == 1:
            return matches[0]
        return None

    def _resolve_elicitation_handler(self) -> Optional[Callable[..., Any]]:
        """Build an MCP elicitation handler when an explicit or interactive callback exists."""
        if self._elicitation_callback is not None:
            explicit_cb = self._elicitation_callback

            async def _explicit_handler(context: Any, params: Any) -> Any:
                res = explicit_cb(context, params)
                if inspect.isawaitable(res):
                    return await res
                return res

            return _explicit_handler

        provider = self._ask_callback_provider
        ask_cb = provider() if provider is not None else None
        if ask_cb is None:
            return None

        async def _ask_handler(_context: Any, params: Any) -> Any:
            from mcp.types import ElicitResult
            from agentica.tools.ask_user_question_tool import AskUserQuestionTimeout

            mode = getattr(params, "mode", "form") or "form"
            if mode != "form":
                return ElicitResult(action="decline")
            schema = getattr(params, "requested_schema", None)
            props = schema.get("properties") if isinstance(schema, dict) else None
            if not isinstance(props, dict) or len(props) != 1:
                return ElicitResult(action="decline")

            field_name, field_schema = next(iter(props.items()))
            if not isinstance(field_schema, dict):
                return ElicitResult(action="decline")

            message = getattr(params, "message", None) or "MCP server requests your input:"
            enum_vals = field_schema.get("enum")
            field_type = field_schema.get("type")

            options: Optional[list[str]] = None
            if isinstance(enum_vals, list) and enum_vals:
                options = [str(v) for v in enum_vals]
            elif field_type == "boolean":
                options = ["Yes", "No"]
            elif field_type not in ("string", "integer", "number", None):
                return ElicitResult(action="decline")

            current_cb = (provider() if provider is not None else None) or ask_cb
            try:
                if inspect.iscoroutinefunction(current_cb):
                    raw = await current_cb(message, options)
                else:
                    raw = await asyncio.to_thread(current_cb, message, options)
            except AskUserQuestionTimeout:
                return ElicitResult(action="cancel")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if exc.__class__.__name__ == "AgentCancelledError":
                    return ElicitResult(action="cancel")
                logger.warning(f"MCP elicitation callback failed for '{self._server_label()}': {exc}")
                return ElicitResult(action="cancel")

            if not isinstance(raw, str) or not raw.strip():
                return ElicitResult(action="cancel")

            if isinstance(enum_vals, list) and enum_vals and options is not None:
                matched = self._match_elicitation_option(raw, options)
                if matched is None:
                    return ElicitResult(action="decline")
                return ElicitResult(action="accept", content={field_name: matched})

            if field_type == "boolean":
                matched = self._match_elicitation_option(raw, ["Yes", "No"])
                if matched is None:
                    return ElicitResult(action="decline")
                return ElicitResult(action="accept", content={field_name: matched == "Yes"})

            val: Any = raw.strip()
            if field_type == "integer":
                try:
                    val = int(val)
                except ValueError:
                    return ElicitResult(action="decline")
            elif field_type == "number":
                try:
                    val = float(val)
                except ValueError:
                    return ElicitResult(action="decline")
            return ElicitResult(action="accept", content={field_name: val})

        return _ask_handler

    def _stdio_command_and_args(self) -> tuple[Optional[str], list]:
        if self.server_params is not None:
            return self.server_params.command, list(self.server_params.args)
        if self._stdio_spec is not None:
            return self._stdio_spec[0], list(self._stdio_spec[1])
        return None, []

    def _ensure_server_params(self) -> Optional["StdioServerParameters"]:
        """``server_params`` for a stdio connection, built lazily on first connect."""
        if self.server_params is None and self._stdio_spec is not None:
            from mcp import StdioServerParameters

            cmd, arguments, env, cwd = self._stdio_spec
            self.server_params = StdioServerParameters(
                command=cmd,
                args=arguments,
                env=env,
                cwd=cwd,
            )
        return self.server_params

    def _current_generation(self) -> int:
        with self._gen_lock:
            return self._generation

    def _bump_generation(self) -> int:
        with self._gen_lock:
            self._generation += 1
            return self._generation

    def _build_transport(
        self,
        stderr_collector: Optional[_StderrCollector],
        on_session_expired: Optional[Callable[[Optional[str]], None]] = None,
    ):
        from mcp.client.sse import sse_client
        from mcp.client.stdio import stdio_client
        from agentica.mcp.server import streamable_http_transport

        if self._transport_type == "sse":
            if not self._url:
                raise ValueError("url or MCP_SERVER_URL must be provided for SSE transport")
            return sse_client(
                url=self._url,
                headers=self._headers,
                timeout=self._timeout,
                sse_read_timeout=self._read_timeout,
            )
        if self._transport_type == "streamable-http":
            if not self._url:
                raise ValueError("url or MCP_SERVER_URL must be provided for StreamableHttp transport")
            return streamable_http_transport(
                {
                    "url": self._url,
                    "headers": self._headers,
                    "timeout": self._timeout,
                    "sse_read_timeout": self._read_timeout,
                    "terminate_on_close": self._terminate_on_close,
                },
                on_session_expired=on_session_expired,
            )
        params = self._ensure_server_params()
        if params is None:
            raise ValueError("server_params or command must be provided when using stdio transport")
        if stderr_collector is not None and stderr_collector.write_stream is not None:
            return stdio_client(params, errlog=stderr_collector.write_stream)
        return stdio_client(params)

    def _get_connect_lock(self) -> asyncio.Lock:
        # Created inside _MCP_RUNTIME's loop so it is always bound to that loop.
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
        return self._connect_lock

    async def _run_connection_owner(
        self,
        ready_fut: asyncio.Future,
        stop_event: asyncio.Event,
        closed_event: asyncio.Event,
        session_expired_event: asyncio.Event,
        on_session_expired: Callable[[Optional[str]], None],
        stderr_collector: Optional[_StderrCollector],
    ) -> None:
        from mcp import ClientSession
        label = self._server_label()

        try:
            if self._transport_type == "streamable-http":
                transport_ctx = self._build_transport(stderr_collector, on_session_expired=on_session_expired)
            else:
                transport_ctx = self._build_transport(stderr_collector)

            # Strictly nested async with blocks in this single owner task so
            # AnyIO's internal task groups and cancel scopes exit in exact LIFO
            # order in the task that entered them.
            async with transport_ctx as (read, write):
                observed_read = _ObservedReadStream(read, closed_event.set)
                session_kwargs: Dict[str, Any] = {
                    # Session-level default governs initialize() and list_tools();
                    # call_tool() passes read_timeout_seconds=self._read_timeout per call.
                    "read_timeout_seconds": self._timeout,
                }
                elicit_handler = self._resolve_elicitation_handler()
                if elicit_handler is not None:
                    session_kwargs["elicitation_callback"] = elicit_handler
                async with ClientSession(
                    observed_read,
                    write,
                    **session_kwargs,
                ) as session:
                    if self._transport_type == "stdio":
                        setattr(session, "_server_params", self.server_params)
                    elif self._transport_type in ("sse", "streamable-http"):
                        setattr(session, "_url", self._url)

                    init_task = asyncio.create_task(session.initialize())
                    stop_wait = asyncio.create_task(stop_event.wait())
                    eof_wait = asyncio.create_task(closed_event.wait())
                    try:
                        done, pending = await asyncio.wait(
                            {init_task, stop_wait, eof_wait},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for p in pending:
                            p.cancel()
                            try:
                                await p
                            except asyncio.CancelledError:
                                pass
                        if init_task not in done:
                            raise asyncio.CancelledError("MCP connection closed during handshake")
                        init_result = await init_task
                        raw_instructions = getattr(init_result, "instructions", None)
                        if isinstance(raw_instructions, str) and raw_instructions.strip():
                            self._server_instructions = raw_instructions.strip()
                        else:
                            self._server_instructions = None
                    except BaseException:
                        if not init_task.done():
                            init_task.cancel()
                            try:
                                await init_task
                            except (asyncio.CancelledError, Exception):
                                pass
                        raise

                    if not ready_fut.done():
                        ready_fut.set_result(session)

                    stop_wait2 = asyncio.create_task(stop_event.wait())
                    eof_wait2 = asyncio.create_task(closed_event.wait())
                    try:
                        await asyncio.wait(
                            {stop_wait2, eof_wait2},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        for p in (stop_wait2, eof_wait2):
                            if not p.done():
                                p.cancel()
                                try:
                                    await p
                                except asyncio.CancelledError:
                                    pass
        except BaseException as exc:
            root_exc = _unwrap_exc(exc)
            if stderr_collector is not None:
                tail = stderr_collector.tail()
                if tail:
                    self._last_stderr = tail
            if not ready_fut.done():
                ready_fut.set_exception(root_exc)
            elif not isinstance(root_exc, asyncio.CancelledError):
                self._last_cleanup_error = root_exc
                logger.warning(f"MCP connection cleanup error for '{label}': {root_exc!r}")
        finally:
            closed_event.set()
            if stderr_collector is not None:
                tail = stderr_collector.tail()
                if tail:
                    self._last_stderr = tail
                stderr_collector.close()

    async def _ensure_connected_on_loop(self) -> _PersistentConnection:
        entry_gen = self._current_generation()
        lock = self._get_connect_lock()
        async with lock:
            if self._current_generation() != entry_gen:
                raise RuntimeError("MCP tool closed while waiting to connect")
            if self._conn is not None and self._conn.is_alive():
                return self._conn

            if self._conn is not None:
                await self._conn.close()
                self._conn = None
                self.session = None

            loop = asyncio.get_running_loop()
            label = self._server_label()
            stderr_collector: Optional[_StderrCollector] = None
            if self._transport_type == "stdio":
                try:
                    stderr_collector = _StderrCollector(label=label)
                except OSError as e:
                    logger.debug(f"Could not create stderr pipe for '{label}': {e}")

            ready_fut = loop.create_future()
            stop_event = asyncio.Event()
            closed_event = asyncio.Event()
            session_expired_event = asyncio.Event()
            expired_call_ids: Set[str] = set()

            def _on_session_expired(call_id: Optional[str] = None) -> None:
                session_expired_event.set()
                if call_id is not None:
                    expired_call_ids.add(call_id)

            owner_task = loop.create_task(
                self._run_connection_owner(
                    ready_fut,
                    stop_event,
                    closed_event,
                    session_expired_event,
                    _on_session_expired,
                    stderr_collector,
                )
            )
            inflight_entry = (owner_task, stop_event)
            self._inflight_owners.append(inflight_entry)
            try:
                session = await asyncio.wait_for(
                    asyncio.shield(ready_fut),
                    timeout=self._timeout + 5.0,
                )
            except BaseException:
                await _await_owner_exit(owner_task, stop_event)
                raise
            finally:
                if inflight_entry in self._inflight_owners:
                    self._inflight_owners.remove(inflight_entry)

            if self._current_generation() != entry_gen:
                await _await_owner_exit(owner_task, stop_event)
                raise RuntimeError("MCP tool closed during connection handshake")

            conn = _PersistentConnection(
                session=session,
                owner_task=owner_task,
                stop_event=stop_event,
                closed_event=closed_event,
                session_expired_event=session_expired_event,
                stderr=stderr_collector,
            )
            conn.expired_call_ids = expired_call_ids
            self._conn = conn
            self.session = session
            _MCP_RUNTIME.register_tool(self)
            return conn

    async def _drop_connection_on_loop(self, failed_conn: _PersistentConnection) -> None:
        lock = self._get_connect_lock()
        async with lock:
            tail = failed_conn.stderr_tail()
            if tail:
                self._last_stderr = tail
            await failed_conn.close()
            if self._conn is failed_conn:
                self._conn = None
                self.session = None

    async def _close_on_loop(self) -> None:
        if self._external_session:
            return
        # Signal active and in-flight handshakes BEFORE taking _connect_lock so
        # close() aborts an in-progress handshake instead of blocking behind it.
        self._bump_generation()
        self._initialized = False
        conn = self._conn
        self._conn = None
        self.session = None

        inflight = self._inflight_owners[:]
        for _, stop_ev in inflight:
            stop_ev.set()
        if conn is not None:
            conn.stop_event.set()

        for task, stop_ev in inflight:
            await _await_owner_exit(task, stop_ev)
        if conn is not None:
            tail = conn.stderr_tail()
            if tail:
                self._last_stderr = tail
            await conn.close()

        # Synchronize with any caller that released ready_fut right at the boundary.
        lock = self._get_connect_lock()
        async with lock:
            leftover = self._conn
            self._conn = None
            self.session = None
        if leftover is not None:
            await leftover.close()

    async def close(self) -> None:
        """Close the persistent MCP connection and terminate any stdio child process."""
        if self._external_session:
            self._initialized = False
            return
        self._bump_generation()
        if not _MCP_RUNTIME.has_live_loop():
            self._initialized = False
            return
        await _MCP_RUNTIME.run(self._close_on_loop())

    def close_sync(self, timeout: float = DEFAULT_CLOSE_TIMEOUT_S) -> None:
        """Synchronous helper to close the persistent MCP connection."""
        if self._external_session:
            self._initialized = False
            return
        self._bump_generation()
        if not _MCP_RUNTIME.has_live_loop():
            self._initialized = False
            return
        _MCP_RUNTIME.run_sync(self._close_on_loop(), timeout=timeout + 2.0)

    def _format_stderr_suffix(self, conn: Optional[_PersistentConnection] = None) -> str:
        tail = conn.stderr_tail() if conn is not None else ""
        if not tail:
            tail = self._last_stderr
        if not tail:
            return ""
        return f"\nServer stderr:\n{tail}"

    async def _call_tool_on_loop(self, tool_name: str, arguments: Dict[str, Any]):
        import anyio
        from mcp.shared.exceptions import MCPError
        from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT
        from agentica.mcp.client import to_agent_tool_result

        label = self._server_label()
        for attempt in range(2):
            conn = await self._ensure_connected_on_loop()
            call_id: Optional[str] = None
            call_kwargs: Dict[str, Any] = {"read_timeout_seconds": self._read_timeout}
            if self._transport_type == "streamable-http":
                call_id = uuid.uuid4().hex
                call_kwargs["meta"] = {"agentica_call_id": call_id}
            try:
                result = await conn.session.call_tool(
                    tool_name,
                    arguments,
                    **call_kwargs,
                )
                return to_agent_tool_result(result)
            except asyncio.CancelledError:
                raise
            except MCPError as exc:
                this_call_got_404 = (
                    self._transport_type == "streamable-http"
                    and call_id is not None
                    and call_id in conn.expired_call_ids
                )
                if this_call_got_404:
                    await self._drop_connection_on_loop(conn)
                    if attempt == 0:
                        logger.info(
                            f"MCP HTTP session expired (HTTP 404) for '{label}', reconnecting and retrying '{tool_name}'"
                        )
                        continue
                    return (
                        f"Error: MCP tool '{tool_name}' on server '{label}' failed after "
                        f"reconnecting from expired HTTP session: {exc}"
                    )
                if self._transport_type == "streamable-http" and conn.session_expired_event.is_set():
                    # Another concurrent call hit HTTP 404; drop the shared dead
                    # session for future calls without replaying THIS in-flight call.
                    await self._drop_connection_on_loop(conn)
                if exc.code == REQUEST_TIMEOUT:
                    stderr_note = self._format_stderr_suffix(conn)
                    return (
                        f"Error: MCP tool '{tool_name}' on server '{label}' timed out "
                        f"after {self._read_timeout:g}s (configure 'read_timeout' in mcp.json to increase)."
                        f"{stderr_note}"
                    )
                if exc.code == CONNECTION_CLOSED:
                    await self._drop_connection_on_loop(conn)
                    stderr_note = self._format_stderr_suffix(conn)
                    return (
                        f"Error: MCP tool '{tool_name}' on server '{label}' failed: "
                        f"connection closed ({exc.message}).{stderr_note}"
                    )
                return f"Error: MCP tool '{tool_name}' on server '{label}' failed: {exc}"
            except (
                anyio.ClosedResourceError,
                anyio.BrokenResourceError,
                anyio.EndOfStream,
                OSError,
            ) as exc:
                await self._drop_connection_on_loop(conn)
                if (
                    self._transport_type == "streamable-http"
                    and call_id is not None
                    and call_id in conn.expired_call_ids
                    and attempt == 0
                ):
                    logger.info(
                        f"MCP HTTP session expired (HTTP 404) for '{label}', reconnecting and retrying '{tool_name}'"
                    )
                    continue
                stderr_note = self._format_stderr_suffix(conn)
                return f"Error: MCP tool '{tool_name}' on server '{label}' transport error: {exc}.{stderr_note}"
            except TimeoutError:
                stderr_note = self._format_stderr_suffix(conn)
                return (
                    f"Error: MCP tool '{tool_name}' on server '{label}' timed out "
                    f"after {self._read_timeout:g}s (configure 'read_timeout' in mcp.json to increase)."
                    f"{stderr_note}"
                )
            except Exception as exc:
                stderr_note = self._format_stderr_suffix(conn)
                return f"Error: MCP tool '{tool_name}' on server '{label}' failed: {exc}{stderr_note}"

    async def __aenter__(self) -> "McpTool":
        """Enter the async context manager, keeping a persistent session until exit."""
        if self._external_session:
            if not self._initialized:
                await self.initialize()
            return self

        async def _enter_and_init() -> list[dict]:
            from agentica.mcp.client import list_all_tools

            conn = await self._ensure_connected_on_loop()
            if self._initialized and self._tool_specs is not None:
                return list(self._tool_specs)
            tools = await asyncio.wait_for(list_all_tools(conn.session), timeout=self._timeout)
            return [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in tools
            ]

        try:
            specs = await _MCP_RUNTIME.run(_enter_and_init())
        except BaseException:
            try:
                await self.close()
            except Exception:
                pass
            raise
        if not self._initialized:
            self._register_tool_specs(specs)
            self._initialized = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit the async context manager and release the persistent connection."""
        await self.close()

    async def initialize(self) -> None:
        """Initialize the MCP toolkit by getting available tools from an external session or live connection."""
        if self._initialized:
            return

        if not self._external_session:
            await self.__aenter__()
            return

        if self.session is None:
            raise ValueError("Session is not available. Use as context manager or provide a session.")

        from agentica.mcp.client import list_all_tools

        try:
            init_result = await asyncio.wait_for(self.session.initialize(), timeout=self._timeout)
            raw_instructions = getattr(init_result, "instructions", None)
            if isinstance(raw_instructions, str) and raw_instructions.strip():
                self._server_instructions = raw_instructions.strip()
            else:
                self._server_instructions = None
        except Exception as e:
            logger.error(f"Error initializing MCP session: {e}")
            raise ValueError(f"Error initializing MCP session: {e}")

        try:
            available_tools = await asyncio.wait_for(list_all_tools(self.session), timeout=self._timeout)
            logger.debug(f"Available MCP tools: {[t.name for t in available_tools]}")
        except Exception as e:
            logger.error(f"Error listing MCP tools: {e}")
            raise ValueError(f"Error listing MCP tools: {e}")

        specs = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in available_tools
        ]
        self._register_tool_specs(specs)
        self._initialized = True

    def _register_tool_specs(self, specs: list[dict]) -> None:
        """Register one Function per MCP tool spec ``{name, description, input_schema}``.

        Specs come from a live ``list_tools`` or from the on-disk tool cache;
        either way the entrypoint acquires (and reuses) the server's persistent
        connection lazily on first tool call.
        """
        self._tool_specs = list(specs)
        self.functions = {}
        filtered_tools = [
            spec for spec in specs
            if spec["name"] not in self.exclude_tools
            and (self.include_tools is None or spec["name"] in self.include_tools)
        ]
        used_names: Set[str] = set()
        provider_name = self._server_label()
        fn_timeout = max(1, int(math.ceil(self._read_timeout)))

        for tool in filtered_tools:
            raw_name = tool["name"]
            try:
                safe_name = _sanitize_tool_name(raw_name, used_names, server_name=self._config_server_name)
                used_names.add(safe_name)
                if safe_name != raw_name:
                    logger.warning(
                        f"Sanitized MCP tool name '{raw_name}' -> '{safe_name}' on server '{provider_name}'"
                    )

                def create_tool_function(wire_name: str, fn_label: str):
                    async def _call_mcp_tool_async(**kwargs):
                        call_args = dict(kwargs) if kwargs else {}
                        if self._external_session:
                            from agentica.mcp.client import to_agent_tool_result

                            assert self.session is not None
                            call_fn = self.session.call_tool
                            try:
                                if _call_tool_accepts_read_timeout(call_fn):
                                    result = await asyncio.wait_for(
                                        call_fn(wire_name, call_args, read_timeout_seconds=self._read_timeout),
                                        timeout=self._read_timeout + 1.0,
                                    )
                                else:
                                    result = await asyncio.wait_for(
                                        call_fn(wire_name, call_args),
                                        timeout=self._read_timeout,
                                    )
                            except asyncio.CancelledError:
                                raise
                            except TimeoutError:
                                return (
                                    f"Error: MCP tool '{wire_name}' on server '{provider_name}' "
                                    f"timed out after {self._read_timeout:g}s."
                                )
                            except Exception as exc:
                                return f"Error: MCP tool '{wire_name}' failed: {exc}"
                            if isinstance(result, str):
                                return result
                            return to_agent_tool_result(result)

                        return await _MCP_RUNTIME.run(
                            self._call_tool_on_loop(wire_name, call_args)
                        )

                    _call_mcp_tool_async.__name__ = f"mcp_tool_{fn_label}"
                    _call_mcp_tool_async.__doc__ = f"Call the MCP tool '{wire_name}'"
                    return _call_mcp_tool_async

                entrypoint = create_tool_function(raw_name, safe_name)

                tool_params = {"type": "object", "properties": {}}
                input_schema = tool.get("input_schema")
                if input_schema:
                    if "properties" in input_schema:
                        tool_params = input_schema
                    else:
                        tool_params = {
                            "type": "object",
                            "properties": input_schema,
                        }

                f = Function(
                    name=safe_name,
                    description=tool.get("description"),
                    parameters=tool_params,
                    entrypoint=entrypoint,
                    skip_entrypoint_processing=True,
                    deferred=self.defer_loading,
                    timeout=fn_timeout,
                    manages_own_timeout=True,
                    origin=ToolOrigin(
                        type="mcp",
                        provider_name=provider_name,
                        source_tool_name=raw_name,
                    ),
                )
                self.functions[f.name] = f
                logger.debug(f"Function: {f.name} registered with {provider_name}, Function parameters: {tool_params}")
            except Exception as e:
                logger.error(f"Failed to register tool {raw_name}: {e}")

        logger.debug(
            f"{provider_name} initialized with {len(self.functions)} tools using {self._transport_type} transport"
        )

    def mark_deferred(self) -> None:
        """Mark every registered tool on this server as ``deferred=True``."""
        self.defer_loading = True
        for fn in self.functions.values():
            fn.deferred = True

    def clone(self) -> "McpTool":
        """Return an isolated McpTool copy sharing config/specs without sharing live connections."""
        if self._external_session:
            return self
        cloned = McpTool(
            command=self._raw_command,
            url=self._url,
            args=self._raw_args,
            cwd=self._cwd,
            env=self._raw_env,
            server_params=self.server_params if self._raw_command is None else None,
            include_tools=list(self.include_tools) if self.include_tools is not None else None,
            exclude_tools=list(self.exclude_tools),
            sse_headers=copy.deepcopy(self._headers) if self._url else None,
            timeout=self._timeout,
            read_timeout=self._read_timeout,
            terminate_on_close=self._terminate_on_close,
            defer_loading=self.defer_loading,
            server_name=self._config_server_name,
            elicitation_callback=self._elicitation_callback,
        )
        cloned._defer_loading_explicit = self._defer_loading_explicit
        cloned._cache_identity = self._cache_identity
        cloned._config_server_name = self._config_server_name
        cloned._config_path = self._config_path
        cloned._server_instructions = self._server_instructions
        cloned._ask_callback_provider = self._ask_callback_provider
        if self._tool_specs is not None:
            cloned._register_tool_specs(self._tool_specs)
            if set(cloned.functions) != set(self.functions):
                cloned.functions = {
                    name: cloned.functions[name]
                    for name in self.functions
                    if name in cloned.functions
                }
        return cloned

    def clone_for_background(self) -> Optional["McpTool"]:
        """Return an isolated McpTool copy for a background subagent, or None.

        External injected sessions cannot be safely shared across loops or closed
        by a child ``Agent.close()``, so they return ``None`` (never ``self``).
        Non-external servers intentionally open a fresh lazy connection on first
        call instead of sharing the parent's live connection (ownership isolation).
        """
        if self._external_session:
            return None
        cloned = self.clone()
        cloned._ask_callback_provider = None
        cloned._elicitation_callback = None
        return cloned

    @classmethod
    def from_config(cls, server_names: Optional[Union[str, list[str]]] = None,
                    config_path: Optional[str] = None):
        """Create McpTool instance from configuration file."""
        config = MCPConfig(config_path)
        all_servers = config.servers

        if not all_servers:
            raise ValueError(f"No MCP servers found in configuration: `{config.config_path}`")

        if isinstance(server_names, str):
            server_names = [server_names]

        if server_names is None:
            server_names = list(all_servers.keys())

        invalid_servers = set(server_names) - set(all_servers.keys())
        if invalid_servers:
            raise ValueError(
                f"Servers not found in MCP configuration: {invalid_servers}. "
                f"Available servers: {list(all_servers.keys())}"
            )

        config_dir = os.path.dirname(os.path.abspath(config.config_path)) if config.config_path else ""
        tools = []
        for name in server_names:
            server = all_servers[name]
            if server.url:
                is_streamable_http = "/sse" not in server.url
                transport_type = "streamable-http" if is_streamable_http else "sse"

                tool = cls(
                    url=server.url,
                    sse_headers=server.headers,
                    timeout=server.timeout,
                    read_timeout=server.read_timeout,
                    terminate_on_close=True if is_streamable_http else False,
                    include_tools=server.include_tools,
                    exclude_tools=server.exclude_tools,
                    defer_loading=server.defer_loading,
                    server_name=name,
                )
                tool._defer_loading_explicit = server.defer_loading_explicit
                logger.debug(f"Created {transport_type} tool for server '{name}' with URL: {server.url}")
                resolved_cwd = None
            else:
                resolved_args = []
                for arg in (server.args or []):
                    if config_dir and not os.path.isabs(arg):
                        potential_path = os.path.join(config_dir, arg)
                        if os.path.exists(potential_path):
                            resolved_args.append(os.path.abspath(potential_path))
                        else:
                            resolved_args.append(arg)
                    else:
                        resolved_args.append(arg)

                resolved_cwd = server.cwd
                if resolved_cwd and config_dir and not os.path.isabs(resolved_cwd):
                    potential_cwd = os.path.join(config_dir, resolved_cwd)
                    if os.path.isdir(potential_cwd):
                        resolved_cwd = os.path.abspath(potential_cwd)

                tool = cls(
                    command=server.command,
                    args=resolved_args,
                    cwd=resolved_cwd,
                    env=server.env,
                    timeout=server.timeout,
                    read_timeout=server.read_timeout,
                    include_tools=server.include_tools,
                    exclude_tools=server.exclude_tools,
                    defer_loading=server.defer_loading,
                    server_name=name,
                )
                tool._defer_loading_explicit = server.defer_loading_explicit
                logger.debug(
                    f"Created stdio tool for server '{name}' with command={server.command!r}, args={resolved_args!r}"
                )

            tool._cache_identity = {
                "version": MCP_TOOLS_CACHE_VERSION,
                "name": name,
                "url": server.url,
                "headers": server.headers,
                "command": server.command,
                "args": server.args,
                "cwd": server.cwd,
                "env": server.env,
                "include_tools": server.include_tools,
                "exclude_tools": server.exclude_tools,
            }
            tool._config_server_name = name
            tool._config_path = config.config_path
            tools.append(tool)

        msg = f"Created {len(tools)} MCP tools({server_names}) from configuration: {config.config_path}"
        if _bg_refresh_local.active:
            logger.debug(msg)
        else:
            logger.info(msg)

        if len(tools) == 1:
            return tools[0]
        return CompositeMultiMcpTool(tools)


class CompositeMultiMcpTool(Tool):
    """Combines multiple McpTool instances into one.

    Uses composition (not inheritance from McpTool) since it manages
    multiple MCP connections rather than a single one.
    """

    def __init__(self, tools: list[McpTool]):
        super().__init__(name="composite_mcp", description="Multi-MCP tool aggregator")
        self.tools = tools
        self.functions = {}
        self._initialized = False

    def set_ask_callback_provider(
        self, provider: Optional[Callable[[], Optional[Callable[..., Any]]]]
    ) -> None:
        for tool in self.tools:
            tool.set_ask_callback_provider(provider)

    def get_system_prompt(self) -> Optional[str]:
        sections = [p for tool in self.tools if (p := tool.get_system_prompt())]
        return "\n\n".join(sections) if sections else None

    async def _enter_tool(self, tool: McpTool) -> tuple[Optional[McpTool], Optional[Exception]]:
        """Helper method to enter a single tool context."""
        try:
            entered_tool = await tool.__aenter__()
            await entered_tool.initialize()
            return entered_tool, None
        except Exception as e:
            logger.error(f"Error entering tool context '{tool._server_label()}': {e}")
            try:
                await tool.close()
            except Exception:
                pass
            return None, e

    def _merge_functions(self) -> None:
        self.functions = {}
        used_names: Set[str] = set()
        for tool in self.tools:
            server_label = tool._server_label()
            for fn_name, fn in list(tool.functions.items()):
                if fn_name not in used_names:
                    used_names.add(fn_name)
                    self.functions[fn_name] = fn
                    continue
                raw_name = fn.origin.source_tool_name if fn.origin and fn.origin.source_tool_name else fn_name
                new_name = _sanitize_tool_name(raw_name, used_names, server_name=server_label)
                used_names.add(new_name)
                logger.warning(
                    f"MCP tool name collision for '{fn_name}' on server '{server_label}'; "
                    f"disambiguating as '{new_name}'"
                )
                disambiguated = fn.model_copy(update={"name": new_name})
                self.functions[new_name] = disambiguated

    async def __aenter__(self):
        """Enter context for all tools concurrently."""
        results = await asyncio.gather(*(self._enter_tool(tool) for tool in self.tools))
        entered_tools = [t for t, _ in results if t is not None]
        errors = [err for _, err in results if err is not None]

        self.tools = entered_tools
        self._merge_functions()
        self._initialized = True

        if not self.tools:
            if errors:
                error_msgs = "\n".join(f"- {e}" for e in errors)
                raise ValueError(f"Failed to initialize any tools. Errors:\n{error_msgs}")
            raise ValueError("No tools were successfully initialized")

        return self

    async def close(self) -> None:
        """Close all underlying MCP server connections."""
        if not self.tools:
            return
        results = await asyncio.gather(
            *(tool.close() for tool in reversed(self.tools)),
            return_exceptions=True,
        )
        for res in results:
            if isinstance(res, BaseException):
                logger.error(f"Error closing MCP tool in composite: {res}")
        self._initialized = False

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit context for all tools concurrently."""
        await self.close()

    async def initialize(self):
        """Initialize is handled during __aenter__."""
        if self._initialized:
            return

    def _adopt(self, tools: list[McpTool]) -> None:
        """Take ``tools`` (already registered, see ``prepare_mcp_servers``) as the members."""
        self.tools = list(tools)
        self._merge_functions()
        self._initialized = True

    def clone(self) -> "CompositeMultiMcpTool":
        cloned_tools = [t.clone() for t in self.tools]
        composite = CompositeMultiMcpTool(cloned_tools)
        composite._merge_functions()
        if self.functions and set(composite.functions) != set(self.functions):
            composite.functions = {
                name: composite.functions[name]
                for name in self.functions
                if name in composite.functions
            }
        return composite

    def clone_for_background(self) -> Optional["CompositeMultiMcpTool"]:
        """Clone for background execution only if every member is background-safe."""
        cloned_tools: list[McpTool] = []
        for member in self.tools:
            cloned_member = member.clone_for_background()
            if cloned_member is None:
                return None
            cloned_tools.append(cloned_member)
        composite = CompositeMultiMcpTool(cloned_tools)
        composite._merge_functions()
        if self.functions and set(composite.functions) != set(self.functions):
            composite.functions = {
                name: composite.functions[name]
                for name in self.functions
                if name in composite.functions
            }
        return composite


# ============== Startup tool discovery (cached) ==============

MCP_TOOLS_CACHE_VERSION = 1
MCP_DISCOVERY_TIMEOUT_S = 30.0
MCP_REFRESH_DELAY_S = 5.0
_refresh_started: set[str] = set()
_refresh_lock = threading.Lock()
_refresh_shutdown = threading.Event()
atexit.register(_refresh_shutdown.set)


class _RefreshLocal(threading.local):
    active = False


_bg_refresh_local = _RefreshLocal()


def _tools_cache_enabled() -> bool:
    return os.getenv("AGENTICA_MCP_TOOLS_CACHE", "1").strip().lower() not in ("0", "false", "no", "off")


def _tools_cache_path(tool: McpTool) -> Optional[str]:
    if tool._cache_identity is None or not _tools_cache_enabled():
        return None
    blob = json.dumps(tool._cache_identity, sort_keys=True, default=str).encode("utf-8")
    key = hashlib.sha256(blob).hexdigest()[:24]
    home = os.path.expanduser(os.getenv("AGENTICA_HOME", "~/.agentica"))
    return os.path.join(home, "cache", "mcp_tools", f"{key}.json")


def load_cached_tool_specs(tool: McpTool) -> Optional[list[dict]]:
    """Tool specs cached for this server's config, or None (no entry / unreadable)."""
    entry = load_cached_tool_entry(tool)
    return entry[0] if entry is not None else None


def load_cached_tool_entry(tool: McpTool) -> Optional[tuple[list[dict], Optional[str]]]:
    """Return cached ``(specs, instructions)`` for this server's config, or None."""
    path = _tools_cache_path(tool)
    if path is None or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            specs = data["tools"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.debug(f"MCP tool cache unreadable ({path}): {e}")
        return None
    if not isinstance(specs, list) or not all(isinstance(t, dict) and t.get("name") for t in specs):
        return None
    raw_instructions = data.get("instructions")
    instructions = raw_instructions.strip() if isinstance(raw_instructions, str) and raw_instructions.strip() else None
    return specs, instructions


def write_tool_specs_cache(tool: McpTool, specs: list[dict]) -> None:
    """Persist ``specs`` for this server's config (atomic replace). No-op without a config identity."""
    path = _tools_cache_path(tool)
    if path is None:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            payload: Dict[str, Any] = {
                "server": tool._config_server_name,
                "written_at": time.time(),
                "tools": specs,
            }
            if tool._server_instructions:
                payload["instructions"] = tool._server_instructions
            json.dump(payload, f, ensure_ascii=False, default=str)
        os.replace(tmp, path)
    except OSError as e:
        logger.debug(f"MCP tool cache not written ({path}): {e}")


async def _discover(tool: McpTool, timeout: float) -> Optional[McpTool]:
    """Connect, list and register tools, disconnect, all within ``timeout``."""
    label = tool._config_server_name or tool.name
    try:
        await asyncio.wait_for(tool.__aenter__(), timeout=timeout)
    except Exception as e:
        logger.warning(f"MCP server '{label}' unavailable, its tools are not loaded: {e!r}")
        return None
    try:
        specs = list(tool._tool_specs or [])
    finally:
        await tool.__aexit__(None, None, None)
    write_tool_specs_cache(tool, specs)
    return tool


def _run_blocking(coro, timeout: float):
    """Run ``coro`` to completion from sync code, inside or outside a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result(timeout=timeout + 5)


def _refresh_in_background(tools: list[McpTool]) -> None:
    """Re-list cached servers off the startup path; the result applies to the next build."""
    if _refresh_shutdown.is_set():
        return
    todo = []
    with _refresh_lock:
        for tool in tools:
            path = _tools_cache_path(tool)
            if path is None or path in _refresh_started or tool._config_server_name is None:
                continue
            _refresh_started.add(path)
            todo.append(tool)
    if not todo:
        return

    def _work():
        if _refresh_shutdown.wait(MCP_REFRESH_DELAY_S):
            return
        pairs = []
        _bg_refresh_local.active = True
        try:
            for tool in todo:
                if _refresh_shutdown.is_set():
                    return
                try:
                    pairs.append((tool, McpTool.from_config(server_names=tool._config_server_name,
                                                            config_path=tool._config_path)))
                except Exception as e:
                    logger.debug(f"MCP refresh skipped for '{tool._config_server_name}': {e}")
        finally:
            _bg_refresh_local.active = False
        if _refresh_shutdown.is_set() or not pairs:
            return

        async def _all():
            return await asyncio.gather(
                *(_discover(fresh, max(MCP_DISCOVERY_TIMEOUT_S, fresh._timeout)) for _, fresh in pairs)
            )

        try:
            results = asyncio.run(_all())
        except Exception as e:
            logger.debug(f"MCP background refresh failed: {e!r}")
            return
        if _refresh_shutdown.is_set():
            return
        for (old, _), new in zip(pairs, results):
            if new is not None and (
                new._tool_specs != old._tool_specs
                or new._server_instructions != old._server_instructions
            ):
                logger.info(f"MCP server '{old._config_server_name}' tool list changed; "
                            "the new list applies from the next session")

    threading.Thread(target=_work, name="agentica-mcp-refresh", daemon=True).start()


def prepare_mcp_servers(servers: list[McpTool], timeout: float = MCP_DISCOVERY_TIMEOUT_S) -> list[McpTool]:
    """Register tools on each server; return the usable ones, in config order."""
    cached, missing = [], []
    for tool in servers:
        entry = load_cached_tool_entry(tool)
        if entry is not None:
            specs, instructions = entry
            tool._server_instructions = instructions
            tool._register_tool_specs(specs)
            cached.append(tool)
        else:
            missing.append(tool)

    discovered: list[McpTool] = []
    if missing:
        discover_timeout = max(timeout, max((t._timeout for t in missing), default=0.0))

        async def _all():
            return await asyncio.gather(*(_discover(t, max(timeout, t._timeout)) for t in missing))

        discovered = [t for t in _run_blocking(_all(), discover_timeout) if t is not None]

    _refresh_in_background(cached)
    ready = {id(t) for t in cached + discovered}
    return [t for t in servers if id(t) in ready]
