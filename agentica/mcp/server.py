# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Model Context Protocol (MCP) client implementations supporting both stdio and SSE transports
"""

import abc
import asyncio
import json
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, TextIO, TypedDict, Union

import httpx2
from mcp import ClientSession, StdioServerParameters, Tool as MCPTool, stdio_client
from mcp.client import Transport
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, InitializeResult
from typing_extensions import NotRequired, TypedDict

from agentica.utils.log import logger

# Same values the mcp SDK's own client factory uses (MCP_DEFAULT_TIMEOUT /
# MCP_DEFAULT_SSE_READ_TIMEOUT): a server may hold a response stream open, so
# reads get a much longer budget than connect/write/pool.
DEFAULT_TIMEOUT = 30.0
DEFAULT_READ_TIMEOUT = 300.0


def streamable_http_transport(
    params: "MCPServerStreamableHttpParams",
    *,
    on_session_expired: Optional[Any] = None,
) -> Transport:
    """Build the StreamableHTTP transport for `params`.

    mcp 2.x hands timeouts and headers to an `httpx2.AsyncClient` instead of
    taking them as transport arguments, and it closes only a client it created
    itself — so when we pass one, entering its context is what keeps the
    connection pool from leaking.
    """
    event_hooks = None
    if on_session_expired is not None:
        async def _on_response(response: httpx2.Response) -> None:
            # MCP spec: HTTP 404 in response to a session-bound request means
            # the server rejected the Mcp-Session-Id as invalid/expired.
            if (
                response.status_code == 404
                and response.request.method == "POST"
                and any(k.lower() == "mcp-session-id" for k in response.request.headers.keys())
            ):
                call_id: Optional[str] = None
                try:
                    payload = json.loads(response.request.content.decode("utf-8"))
                    if isinstance(payload, dict):
                        req_params = payload.get("params")
                        if isinstance(req_params, dict):
                            meta_obj = req_params.get("_meta")
                            if isinstance(meta_obj, dict):
                                raw_cid = meta_obj.get("agentica_call_id")
                                if isinstance(raw_cid, str):
                                    call_id = raw_cid
                except (UnicodeDecodeError, ValueError):
                    pass
                on_session_expired(call_id)

        event_hooks = {"response": [_on_response]}

    http_client = httpx2.AsyncClient(
        headers=params.get("headers", None),
        timeout=httpx2.Timeout(
            params.get("timeout", DEFAULT_TIMEOUT),
            read=params.get("sse_read_timeout", DEFAULT_READ_TIMEOUT),
        ),
        event_hooks=event_hooks,
    )

    @asynccontextmanager
    async def _streams():
        async with http_client:
            async with streamable_http_client(
                url=params["url"],
                http_client=http_client,
                terminate_on_close=params.get("terminate_on_close", True),
            ) as streams:
                yield streams

    return _streams()


class MCPServer(abc.ABC):
    """Base class for Model Context Protocol servers."""

    @abc.abstractmethod
    async def connect(self):
        """Connect to the server. For example, this might mean spawning a subprocess or
        opening a network connection. The server is expected to remain connected until
        `cleanup()` is called.
        """
        pass

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """A readable name for the server."""
        pass

    @abc.abstractmethod
    async def cleanup(self):
        """Cleanup the server. For example, this might mean closing a subprocess or
        closing a network connection.
        """
        pass

    @abc.abstractmethod
    async def list_tools(self) -> List[MCPTool]:
        """List the tools available on the server."""
        pass

    @abc.abstractmethod
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any] | None) -> CallToolResult:
        """Invoke a tool on the server."""
        pass


class _MCPServerWithClientSession(MCPServer, abc.ABC):
    """Base class for MCP servers that use a `ClientSession` to communicate with the server."""

    def __init__(self, cache_tools_list: bool = True, client_session_timeout_seconds: float = None):
        """
        Args:
            cache_tools_list: Whether to cache the tools list. If `True`, the tools list will be
                cached and only fetched from the server once. If `False`, the tools list will be
                fetched from the server on each call to `list_tools()`. The cache can be invalidated
                by calling `invalidate_tools_cache()`. You should set this to `True` if you know the
                server will not change its tools list, because it can drastically improve latency
                (by avoiding a round-trip to the server every time).

            client_session_timeout_seconds: the read timeout passed to the MCP ClientSession.
        """
        self.session: Optional[ClientSession] = None
        self.exit_stack: AsyncExitStack = AsyncExitStack()
        self._cleanup_lock: asyncio.Lock = asyncio.Lock()
        self.cache_tools_list = cache_tools_list
        self.server_initialize_result: InitializeResult | None = None
        self.client_session_timeout_seconds = client_session_timeout_seconds

        # The cache is always dirty at startup, so that we fetch tools at least once
        self._cache_dirty = True
        self._tools_list: Optional[List[MCPTool]] = None

    @abc.abstractmethod
    def create_streams(
            self,
    ) -> Transport:
        """Create the streams for the server."""
        pass

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.cleanup()

    def invalidate_tools_cache(self):
        """Invalidate the tools cache."""
        self._cache_dirty = True

    async def connect(self):
        """Connect to the server."""
        try:
            transport = await self.exit_stack.enter_async_context(self.create_streams())
            # Every mcp 2.x transport yields exactly (read, write). Unpacking
            # without a catch-all keeps a further SDK change a loud failure
            # instead of a silently mis-bound stream.
            read, write = transport

            session = await self.exit_stack.enter_async_context(
                ClientSession(read, write,
                              read_timeout_seconds=self.client_session_timeout_seconds,
                              )
            )
            server_result = await session.initialize()
            self.server_initialize_result = server_result
            self.session = session
        except Exception as e:
            logger.error(f"Error initializing MCP server: {e}")
            await self.cleanup()
            raise

    async def list_tools(self) -> List[MCPTool]:
        """List the tools available on the server."""
        if not self.session:
            raise ValueError("Server not initialized. Make sure you call `connect()` first.")

        # Return from cache if caching is enabled, we have tools, and the cache is not dirty
        if self.cache_tools_list and not self._cache_dirty and self._tools_list:
            return self._tools_list

        # Reset the cache dirty to False
        self._cache_dirty = False

        # Fetch all tools from the server (with cursor pagination)
        from agentica.mcp.client import list_all_tools

        self._tools_list = await list_all_tools(self.session)
        return self._tools_list

    async def call_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any] | None,
        read_timeout_seconds: Optional[float] = None,
    ) -> CallToolResult:
        """Invoke a tool on the server."""
        if not self.session:
            raise ValueError("Server not initialized. Make sure you call `connect()` first.")

        return await self.session.call_tool(
            tool_name,
            arguments,
            read_timeout_seconds=read_timeout_seconds,
        )

    async def cleanup(self):
        """Cleanup the server."""
        async with self._cleanup_lock:
            try:
                await self.exit_stack.aclose()
            except Exception as e:
                logger.error(f"Error cleaning up server: {e}")
            finally:
                self.session = None


class MCPServerStdioParams(TypedDict):
    """Parameters for the MCPServerStdio class."""
    command: str
    """The executable to run to start the server. For example, `python` or `node`."""

    args: Optional[List[str]]
    """Command line args to pass to the `command` executable. For example, `['foo.py']` or
    `['server.js', '--port', '8080']`."""

    env: Optional[Dict[str, str]]
    """The environment variables to set for the server."""

    cwd: Optional[Union[str, Path]]
    """The working directory to use when spawning the process."""

    encoding: Optional[str]
    """The text encoding used when sending/receiving messages to the server. Defaults to `utf-8`."""

    encoding_error_handler: Optional[Literal["strict", "ignore", "replace"]]
    """The text encoding error handler. Defaults to `strict`.
    See https://docs.python.org/3/library/codecs.html#codec-base-classes for
    explanations of possible values.
    """


class MCPServerStdio(_MCPServerWithClientSession):
    """MCP server implementation that uses the stdio transport.

    See the specification for details: https://spec.modelcontextprotocol.io/specification/2024-11-05/basic/transports/#stdio
    """

    def __init__(
            self,
            params: MCPServerStdioParams,
            cache_tools_list: bool = True,
            name: Optional[str] = None,
            client_session_timeout_seconds: Optional[float] = DEFAULT_READ_TIMEOUT,
            errlog: TextIO = sys.stderr,
    ):
        """Create a new MCP server based on the stdio transport.

        Args:
            params: The params that configure the server. This includes the command to run to
                start the server, the args to pass to the command, the environment variables to
                set for the server, the working directory to use when spawning the process, and
                the text encoding used when sending/receiving messages to the server.
            cache_tools_list: Whether to cache the tools list. If `True`, the tools list will be
                cached and only fetched from the server once. If `False`, the tools list will be
                fetched from the server on each call to `list_tools()`. The cache can be
                invalidated by calling `invalidate_tools_cache()`. You should set this to `True`
                if you know the server will not change its tools list, because it can drastically
                improve latency (by avoiding a round-trip to the server every time).
            name: A readable name for the server. If not provided, we'll create one from the
                command.
        """
        super().__init__(cache_tools_list, client_session_timeout_seconds)
        self.params = StdioServerParameters(
            command=params["command"],
            args=params.get("args", []),
            env=params.get("env"),
            cwd=params.get("cwd"),
            encoding=params.get("encoding", "utf-8"),
            encoding_error_handler=params.get("encoding_error_handler", "strict"),
        )
        self._name = name or f"stdio: {self.params.command}"
        self._errlog = errlog

    def create_streams(
            self,
    ) -> Transport:
        """Create the streams for the server."""
        return stdio_client(self.params, errlog=self._errlog)

    @property
    def name(self) -> str:
        """A readable name for the server."""
        return self._name


class MCPServerSseParams(TypedDict):
    """Parameters for the MCPServerSse class."""
    url: str
    """The URL of the server."""

    headers: Optional[Dict[str, str]]
    """The headers to send to the server."""

    timeout: Optional[float]
    """The timeout for the HTTP request. Defaults to 5 seconds."""

    sse_read_timeout: Optional[float]
    """The timeout for the SSE connection, in seconds. Defaults to 5 minutes."""


class MCPServerSse(_MCPServerWithClientSession):
    """MCP server implementation that uses the HTTP with SSE transport.

    See the specification for details: https://spec.modelcontextprotocol.io/specification/2024-11-05/basic/transports/#http-with-sse
    """

    def __init__(
            self,
            params: MCPServerSseParams,
            cache_tools_list: bool = True,
            name: Optional[str] = None,
            client_session_timeout_seconds: Optional[float] = DEFAULT_READ_TIMEOUT,
    ):
        """Create a new MCP server based on the HTTP with SSE transport.

        Args:
            params: The params that configure the server. This includes the URL of the server,
                the headers to send to the server, the timeout for the HTTP request, and the
                timeout for the SSE connection.
            cache_tools_list: Whether to cache the tools list. If `True`, the tools list will be
                cached and only fetched from the server once. If `False`, the tools list will be
                fetched from the server on each call to `list_tools()`. The cache can be
                invalidated by calling `invalidate_tools_cache()`. You should set this to `True`
                if you know the server will not change its tools list, because it can drastically
                improve latency (by avoiding a round-trip to the server every time).
            name: A readable name for the server. If not provided, we'll create one from the
                URL.
            client_session_timeout_seconds: the read timeout passed to the MCP ClientSession.
        """
        super().__init__(cache_tools_list, client_session_timeout_seconds)
        self.params = params
        self._name = name or f"sse: {self.params['url']}"

    def create_streams(
            self,
    ) -> Transport:
        """Create the streams for the server."""
        return sse_client(
            url=self.params["url"],
            headers=self.params.get("headers"),
            timeout=self.params.get("timeout", 5),
            sse_read_timeout=self.params.get("sse_read_timeout", 60 * 5),
        )

    @property
    def name(self) -> str:
        """A readable name for the server."""
        return self._name


class MCPServerStreamableHttpParams(TypedDict):
    """Params for MCPServerStreamableHttp. Timeouts are in seconds."""

    url: str
    """The URL of the server."""

    headers: NotRequired[dict[str, str]]
    """The headers to send to the server."""

    timeout: NotRequired[float]
    """Connect / write / pool timeout for the HTTP client, in seconds. Defaults to 30."""

    sse_read_timeout: NotRequired[float]
    """Read timeout for the response stream, in seconds. Defaults to 5 minutes."""

    terminate_on_close: NotRequired[bool]
    """Terminate on close"""


class MCPServerStreamableHttp(_MCPServerWithClientSession):
    """MCP server implementation that uses the Streamable HTTP transport. See the [spec]
    (https://modelcontextprotocol.io/specification/2025-03-26/basic/transports#streamable-http)
    for details.
    """

    def __init__(
        self,
        params: MCPServerStreamableHttpParams,
        cache_tools_list: bool = False,
        name: str | None = None,
        client_session_timeout_seconds: float | None = DEFAULT_READ_TIMEOUT,
    ):
        """Create a new MCP server based on the Streamable HTTP transport.

        Args:
            params: The params that configure the server. This includes the URL of the server,
                the headers to send to the server, the timeout for the HTTP request, and the
                timeout for the Streamable HTTP connection and whether we need to
                terminate on close.

            cache_tools_list: Whether to cache the tools list. If `True`, the tools list will be
                cached and only fetched from the server once. If `False`, the tools list will be
                fetched from the server on each call to `list_tools()`. The cache can be
                invalidated by calling `invalidate_tools_cache()`. You should set this to `True`
                if you know the server will not change its tools list, because it can drastically
                improve latency (by avoiding a round-trip to the server every time).

            name: A readable name for the server. If not provided, we'll create one from the
                URL.

            client_session_timeout_seconds: the read timeout passed to the MCP ClientSession.
        """
        super().__init__(cache_tools_list, client_session_timeout_seconds)

        self.params = params
        self._name = name or f"streamable_http: {self.params['url']}"

    def create_streams(
        self,
    ) -> Transport:
        """Create the streams for the server."""
        return streamable_http_transport(self.params)

    @property
    def name(self) -> str:
        """A readable name for the server."""
        return self._name