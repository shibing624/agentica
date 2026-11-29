# -*- coding: utf-8 -*-
"""Comprehensive resilience and regression tests for McpTool.

Covers:
1. Persistent connection reuse across calls AND across separate asyncio.run() loops.
2. Clean shutdown via close() terminating the real stdio child process.
3. Separate connect timeout vs read_timeout for stdio (fixing the hardcoded 8s/60s bug).
4. Command/args/cwd with spaces passed without shlex re-splitting corruption.
5. Idle crash / disconnect auto-recovery + mid-call stderr capture in error output.
6. Concurrent tool calls sharing a single connection without duplicate spawns.
7. list_tools cursor pagination and cycle detection.
8. Tool name sanitization and CompositeMultiMcpTool collision disambiguation.
9. EmbeddedResource / AudioContent / ResourceLink / is_error parsing.
10. McpTool.clone() isolation, Agent.close(), and Gateway cache eviction cleanup.
"""
import asyncio
import json
import logging
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="MCP tests require the mcp extra")


_STATEFUL_SERVER_CODE = '''
import os
import sys
import time
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("stateful-test")
_STATE = {"count": 0}


@mcp.tool()
def bump(step: int = 1) -> str:
    """Increment an in-memory counter and return pid, count, cwd, and argv."""
    _STATE["count"] += step
    return f"pid={os.getpid()}|count={_STATE['count']}|cwd={os.getcwd()}|argv={'|'.join(sys.argv[1:])}"


@mcp.tool()
def slow_echo(delay: float, value: str = "ok") -> str:
    """Sleep for delay seconds then return value and pid."""
    time.sleep(delay)
    return f"pid={os.getpid()}|value={value}"


@mcp.tool()
def crash_with_stderr() -> str:
    """Emit a distinctive stderr diagnostic and terminate abruptly."""
    sys.stderr.write("FATAL_STDERR_MARKER_XYZ\\n")
    sys.stderr.flush()
    os._exit(1)


if __name__ == "__main__":
    mcp.run(transport="stdio")
'''


def _write_server(directory: Path, filename: str = "srv.py") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(_STATEFUL_SERVER_CODE, encoding="utf-8")
    return path


def _parse_kv(text: str) -> dict[str, str]:
    out = {}
    for part in text.split("|"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_persistent_stdio_session_reused_across_loops_and_closed_cleanly(tmp_path):
    from agentica.tools.mcp_tool import McpTool

    srv = _write_server(tmp_path)
    tool = McpTool(
        command=sys.executable,
        args=[str(srv)],
        timeout=15.0,
        read_timeout=30.0,
        server_name="stateful",
    )

    # First async context/loop: discover tools and call once
    async def run_first():
        async with tool:
            return await tool.functions["bump"].entrypoint(step=2)

    # Wait: async with exits and closes; test persistent reuse via prepare/cached style too.
    res_ctx = asyncio.run(run_first())
    kv_ctx = _parse_kv(res_ctx)
    pid_ctx = int(kv_ctx["pid"])
    assert kv_ctx["count"] == "2"
    # Give OS brief moment to reap after async with exit
    for _ in range(30):
        if not _pid_alive(pid_ctx):
            break
        time.sleep(0.05)
    assert not _pid_alive(pid_ctx)

    # Now register specs like prepare_mcp_servers (lazy persistent session across separate asyncio.run calls)
    tool2 = McpTool(
        command=sys.executable,
        args=[str(srv)],
        timeout=15.0,
        read_timeout=30.0,
        server_name="stateful-lazy",
    )
    tool2._register_tool_specs([
        {"name": "bump", "description": "bump", "input_schema": {"type": "object", "properties": {"step": {"type": "integer"}}}},
    ])

    try:
        r1 = asyncio.run(tool2.functions["bump"].entrypoint(step=1))
        r2 = asyncio.run(tool2.functions["bump"].entrypoint(step=3))
        r3 = asyncio.run(tool2.functions["bump"].entrypoint(step=5))

        kv1, kv2, kv3 = _parse_kv(r1), _parse_kv(r2), _parse_kv(r3)
        assert kv1["pid"] == kv2["pid"] == kv3["pid"]
        assert kv1["count"] == "1"
        assert kv2["count"] == "4"
        assert kv3["count"] == "9"
        live_pid = int(kv1["pid"])
        assert _pid_alive(live_pid)
    finally:
        asyncio.run(tool2.close())

    for _ in range(30):
        if not _pid_alive(live_pid):
            break
        time.sleep(0.05)
    assert not _pid_alive(live_pid)


def test_stdio_timeouts_not_capped_at_8s_or_60s_and_honors_read_timeout(tmp_path):
    from agentica.tools.mcp_tool import McpTool

    srv = _write_server(tmp_path)
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(json.dumps({
        "mcpServers": {
            "cua_like": {
                "command": sys.executable,
                "args": [str(srv)],
                "timeout": 120,
                "read_timeout": 600,
            }
        }
    }), encoding="utf-8")

    loaded = McpTool.from_config(config_path=str(cfg_path))
    assert loaded._server_config["timeout"] == 120.0
    assert loaded._server_config["read_timeout"] == 600.0
    loaded._register_tool_specs([{"name": "slow_echo", "description": "s", "input_schema": {"type": "object", "properties": {}}}])
    fn = loaded.functions["slow_echo"]
    assert fn.timeout == 600
    assert fn.manages_own_timeout is True

    # Real stdio call exceeding connect timeout (0.8s? no, connect takes ~0.5s, make read_timeout=3.0 > timeout=1.5?
    # Wait: use a tool with short connect_timeout vs longer slow_echo to prove read_timeout governs call_tool,
    # and short read_timeout=0.4 triggers a clear timeout error).
    fast_timeout_tool = McpTool(
        command=sys.executable,
        args=[str(srv)],
        timeout=15.0,
        read_timeout=0.5,
        server_name="short_read",
    )
    fast_timeout_tool._register_tool_specs([{"name": "slow_echo", "description": "s", "input_schema": {"type": "object", "properties": {}}}])
    try:
        err = asyncio.run(fast_timeout_tool.functions["slow_echo"].entrypoint(delay=2.0, value="late"))
        assert isinstance(err, str)
        assert err.startswith("Error:")
        assert "timed out" in err
        assert "0.5s" in err
        assert "read_timeout" in err
    finally:
        asyncio.run(fast_timeout_tool.close())

    # Conversely, connect timeout=1.0 (enough to start), read_timeout=4.0 allows a 1.6s call (> connect timeout).
    long_call_tool = McpTool(
        command=sys.executable,
        args=[str(srv)],
        timeout=4.0,
        read_timeout=10.0,
        server_name="long_read",
    )
    long_call_tool._register_tool_specs([{"name": "slow_echo", "description": "s", "input_schema": {"type": "object", "properties": {}}}])
    try:
        ok = asyncio.run(long_call_tool.functions["slow_echo"].entrypoint(delay=4.5, value="survived"))
        assert "value=survived" in ok
    finally:
        asyncio.run(long_call_tool.close())


def test_stdio_paths_and_args_with_spaces_and_cwd_from_config(tmp_path):
    from agentica.tools.mcp_tool import McpTool

    spaced_dir = tmp_path / "dir with spaces"
    srv = _write_server(spaced_dir, "my server.py")
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(json.dumps({
        "mcpServers": {
            "spaced": {
                "command": sys.executable,
                "args": [str(srv), "--tag", "hello world"],
                "cwd": "dir with spaces",
            }
        }
    }), encoding="utf-8")

    tool = McpTool.from_config(config_path=str(cfg_path))
    assert tool._server_config["cwd"] == str(spaced_dir.resolve())

    async def run():
        async with tool:
            return await tool.functions["bump"].entrypoint(step=1)

    res = asyncio.run(run())
    kv = _parse_kv(res)
    assert kv["cwd"] == str(spaced_dir.resolve())
    assert "--tag|hello world" in res


def test_stdio_crash_captures_stderr_and_recovers_on_next_call(tmp_path):
    from agentica.tools.mcp_tool import McpTool

    srv = _write_server(tmp_path)
    tool = McpTool(
        command=sys.executable,
        args=[str(srv)],
        timeout=15.0,
        read_timeout=10.0,
        server_name="crashy",
    )
    tool._register_tool_specs([
        {"name": "bump", "description": "b", "input_schema": {"type": "object", "properties": {}}},
        {"name": "crash_with_stderr", "description": "c", "input_schema": {"type": "object", "properties": {}}},
    ])

    try:
        first = _parse_kv(asyncio.run(tool.functions["bump"].entrypoint(step=1)))
        first_pid = int(first["pid"])

        # Mid-call crash: must report Error + captured stderr tail, not replay side effects
        crash_out = asyncio.run(tool.functions["crash_with_stderr"].entrypoint())
        assert crash_out.startswith("Error:")
        assert "FATAL_STDERR_MARKER_XYZ" in crash_out

        # Next call automatically reconnects a fresh process
        recovered = _parse_kv(asyncio.run(tool.functions["bump"].entrypoint(step=1)))
        second_pid = int(recovered["pid"])
        assert second_pid != first_pid
        assert recovered["count"] == "1"
    finally:
        asyncio.run(tool.close())


@pytest.mark.asyncio
async def test_concurrent_calls_share_single_connection_without_duplicate_spawns(tmp_path):
    from agentica.tools.mcp_tool import McpTool

    srv = _write_server(tmp_path)
    tool = McpTool(
        command=sys.executable,
        args=[str(srv)],
        timeout=15.0,
        read_timeout=15.0,
        server_name="concurrent",
    )
    tool._register_tool_specs([
        {"name": "slow_echo", "description": "s", "input_schema": {"type": "object", "properties": {}}},
    ])
    try:
        results = await asyncio.gather(
            tool.functions["slow_echo"].entrypoint(delay=0.1, value="a"),
            tool.functions["slow_echo"].entrypoint(delay=0.05, value="b"),
            tool.functions["slow_echo"].entrypoint(delay=0.08, value="c"),
            tool.functions["slow_echo"].entrypoint(delay=0.02, value="d"),
        )
        kvs = [_parse_kv(r) for r in results]
        pids = {kv["pid"] for kv in kvs}
        assert len(pids) == 1
        assert [kv["value"] for kv in kvs] == ["a", "b", "c", "d"]
    finally:
        await tool.close()


@pytest.mark.asyncio
async def test_list_all_tools_pagination_and_cycle_guard():
    from mcp.types import ListToolsResult, Tool as SDKTool
    from agentica.mcp.client import list_all_tools

    class PaginatedSession:
        def __init__(self):
            self.calls = []

        async def list_tools(self, *, params=None):
            cursor = params.cursor if params is not None else None
            self.calls.append(cursor)
            if cursor is None:
                return ListToolsResult(
                    tools=[SDKTool(name="t1", input_schema={"type": "object"})],
                    next_cursor="p2",
                )
            if cursor == "p2":
                return ListToolsResult(
                    tools=[SDKTool(name="t2", input_schema={"type": "object"})],
                    next_cursor="p3",
                )
            if cursor == "p3":
                # Deliberate cycle back to "p2"
                return ListToolsResult(
                    tools=[SDKTool(name="t3", input_schema={"type": "object"})],
                    next_cursor="p2",
                )
            raise AssertionError(f"unexpected cursor {cursor}")

    sess = PaginatedSession()
    tools = await list_all_tools(sess)
    assert [t.name for t in tools] == ["t1", "t2", "t3"]
    assert sess.calls == [None, "p2", "p3"]


def test_tool_name_sanitization_and_composite_collision_disambiguation():
    from agentica.tools.mcp_tool import CompositeMultiMcpTool, McpTool

    s1 = McpTool(command="echo", server_name="alpha")
    s1._register_tool_specs([
        {"name": "ping", "description": "alpha ping", "input_schema": {"type": "object"}},
        {"name": "fs.read/file", "description": "dotted", "input_schema": {"type": "object"}},
        {"name": "x" * 80, "description": "long", "input_schema": {"type": "object"}},
    ])
    assert "ping" in s1.functions
    dotted_fn = next(fn for fn in s1.functions.values() if fn.origin and fn.origin.source_tool_name == "fs.read/file")
    long_fn = next(fn for fn in s1.functions.values() if fn.origin and fn.origin.source_tool_name == "x" * 80)
    assert dotted_fn.name != "fs.read/file"
    assert len(long_fn.name) <= 64
    assert dotted_fn.origin.provider_name == "alpha"

    s2 = McpTool(command="echo", server_name="beta")
    s2._register_tool_specs([
        {"name": "ping", "description": "beta ping", "input_schema": {"type": "object"}},
    ])
    comp = CompositeMultiMcpTool([s1, s2])
    comp._adopt([s1, s2])
    # Both ping tools preserved; neither silently overwritten
    ping_fns = [fn for fn in comp.functions.values() if fn.origin and fn.origin.source_tool_name == "ping"]
    assert len(ping_fns) == 2
    assert {fn.name for fn in ping_fns} == {"ping", "beta__ping"}
    assert {fn.origin.provider_name for fn in ping_fns} == {"alpha", "beta"}


def test_to_agent_tool_result_handles_embedded_resource_audio_link_and_errors():
    from mcp.types import (
        AudioContent,
        BlobResourceContents,
        CallToolResult,
        EmbeddedResource,
        ResourceLink,
        TextContent,
        TextResourceContents,
    )
    from agentica.mcp.client import to_agent_tool_result

    res = CallToolResult(content=[
        TextContent(type="text", text="hello"),
        EmbeddedResource(
            type="resource",
            resource=TextResourceContents(uri="file:///a.txt", text="inside file"),
        ),
        EmbeddedResource(
            type="resource",
            resource=BlobResourceContents(uri="file:///b.bin", mime_type="application/octet-stream", blob="AQID"),
        ),
        AudioContent(type="audio", mime_type="audio/wav", data="UklGRg=="),
        ResourceLink(type="resource_link", name="doc", uri="https://example.com/doc", description="spec"),
    ])
    out = to_agent_tool_result(res)
    assert "hello" in out
    assert "[Embedded resource: file:///a.txt]\ninside file" in out
    assert "[Binary resource: file:///b.bin" in out
    assert "[Audio content: audio/wav]" in out
    assert "[Resource link: doc (https://example.com/doc) - spec]" in out

    err_res = CallToolResult(
        is_error=True,
        content=[TextContent(type="text", text="bad input")],
    )
    assert to_agent_tool_result(err_res) == "Error: bad input"


@pytest.mark.asyncio
async def test_clone_isolation_agent_close_and_gateway_disposal(tmp_path):
    from agentica.agent import Agent
    from agentica.model.openai import OpenAIChat
    from agentica.tools.mcp_tool import McpTool

    srv = _write_server(tmp_path)
    original = McpTool(command=sys.executable, args=[str(srv)], server_name="orig")
    original._register_tool_specs([{"name": "bump", "description": "b", "input_schema": {"type": "object", "properties": {}}}])
    agent = Agent(model=OpenAIChat(id="gpt-4o-mini", api_key="fake"), tools=[original])
    agent_mcp = next(t for t in agent.tools if isinstance(t, McpTool))
    assert agent_mcp is not original
    assert agent_mcp._conn is None

    try:
        r_orig = _parse_kv(await original.functions["bump"].entrypoint(step=1))
        r_clone = _parse_kv(await agent_mcp.functions["bump"].entrypoint(step=1))
        orig_pid = int(r_orig["pid"])
        clone_pid = int(r_clone["pid"])
        assert orig_pid != clone_pid

        # Closing clone via Agent.close() must NOT kill original
        await agent.close(include_browser=False)
        for _ in range(30):
            if not _pid_alive(clone_pid):
                break
            await asyncio.sleep(0.05)
        assert not _pid_alive(clone_pid)
        assert _pid_alive(orig_pid)
    finally:
        await original.close()
        await agent_mcp.close()


@pytest.mark.asyncio
async def test_gateway_lru_eviction_and_overwrite_close_disposed_agent_mcp(tmp_path):
    from agentica import Agent
    from agentica.model.openai import OpenAIChat
    from agentica.tools.mcp_tool import McpTool
    from agentica_gateway.services.agent_service.core import AgentService

    srv = _write_server(tmp_path)
    svc = AgentService(workspace_path=str(tmp_path))

    t1 = McpTool(command=sys.executable, args=[str(srv)], server_name="gw1")
    t1._register_tool_specs([{"name": "bump", "description": "b", "input_schema": {"type": "object", "properties": {}}}])

    a1 = Agent(model=OpenAIChat(id="gpt-4o-mini", api_key="fake"), tools=[t1])
    a1_mcp = next(t for t in a1.tools if isinstance(t, McpTool))
    res1 = _parse_kv(await a1_mcp.functions["bump"].entrypoint(step=1))
    pid1 = int(res1["pid"])
    assert _pid_alive(pid1)

    a2 = Agent(model=OpenAIChat(id="gpt-4o-mini", api_key="fake"))
    svc._cache.put("u:s1", a1)
    # Overwrite with rebuilt agent a2
    svc._cache.put("u:s1", a2)
    await svc._drain_released_agents()

    assert a1_mcp._conn is None
    for _ in range(30):
        if not _pid_alive(pid1):
            break
        await asyncio.sleep(0.05)
    assert not _pid_alive(pid1)

    # Shutdown closes cached agents' MCP tools too
    t2 = McpTool(command=sys.executable, args=[str(srv)], server_name="gw2")
    t2._register_tool_specs([{"name": "bump", "description": "b", "input_schema": {"type": "object", "properties": {}}}])
    a3 = Agent(model=OpenAIChat(id="gpt-4o-mini", api_key="fake"), tools=[t2])
    a3_mcp = next(t for t in a3.tools if isinstance(t, McpTool))
    pid2 = int(_parse_kv(await a3_mcp.functions["bump"].entrypoint(step=1))["pid"])
    assert _pid_alive(pid2)
    svc._cache.put("u:s2", a3)

    await svc.close_browser_sessions()
    assert a3_mcp._conn is None
    for _ in range(30):
        if not _pid_alive(pid2):
            break
        await asyncio.sleep(0.05)
    assert not _pid_alive(pid2)


def test_agent_close_sync_shuts_down_stdio_process(tmp_path):
    from agentica.agent import Agent
    from agentica.model.openai import OpenAIChat
    from agentica.tools.mcp_tool import McpTool

    srv = _write_server(tmp_path)
    tool = McpTool(command=sys.executable, args=[str(srv)], server_name="sync-close")
    tool._register_tool_specs([{"name": "bump", "description": "b", "input_schema": {"type": "object", "properties": {}}}])
    agent = Agent(model=OpenAIChat(id="gpt-4o-mini", api_key="fake"), tools=[tool])
    agent_mcp = next(t for t in agent.tools if isinstance(t, McpTool))

    res = _parse_kv(asyncio.run(agent_mcp.functions["bump"].entrypoint(step=1)))
    pid = int(res["pid"])
    assert _pid_alive(pid)

    agent.close_sync(timeout=3.0)
    for _ in range(30):
        if not _pid_alive(pid):
            break
        time.sleep(0.05)
    assert not _pid_alive(pid)


@pytest.mark.asyncio
async def test_real_streamable_http_404_session_expiry_reconnects_without_string_matching():
    """Real MCPServer StreamableHTTP returns 404 + 'Session not found' when expired;
    client must detect HTTP 404 + Mcp-Session-Id (no error text matching) and reconnect.
    """
    import httpx2
    import uvicorn
    from mcp.server.mcpserver import MCPServer
    from agentica.tools.mcp_tool import McpTool

    srv = MCPServer("http-404-test")
    observed_session_ids = []

    @srv.tool()
    def ping(ctx=None) -> str:
        return "pong"

    app = srv.streamable_http_app()

    async def tracking_app(scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope.get("headers") or [])
            sid = headers.get(b"mcp-session-id")
            if sid and scope.get("method") == "POST":
                observed_session_ids.append(sid.decode())
        await app(scope, receive, send)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    server = uvicorn.Server(uvicorn.Config(tracking_app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        await asyncio.sleep(0.05)
    assert server.started

    url = f"http://127.0.0.1:{port}/mcp"
    tool = McpTool(url=url, timeout=5.0, read_timeout=10.0, server_name="real-http")
    try:
        async with tool:
            first = await tool.functions["ping"].entrypoint()
            assert first == "pong"
            assert observed_session_ids
            first_sid = observed_session_ids[-1]

            # Force-expire the session on the server via HTTP DELETE
            async with httpx2.AsyncClient() as killer:
                resp = await killer.delete(url, headers={"mcp-session-id": first_sid})
                assert resp.status_code in (200, 204)

            # Next two calls must detect HTTP 404, re-handshake a new session ID, and succeed
            second = await tool.functions["ping"].entrypoint()
            third = await tool.functions["ping"].entrypoint()
            assert second == "pong"
            assert third == "pong"
            latest_sid = observed_session_ids[-1]
            assert latest_sid != first_sid
    finally:
        await tool.close()
        server.should_exit = True
        thread.join(timeout=3.0)


@pytest.mark.asyncio
async def test_no_cancel_scope_warnings_on_stdio_and_http_close(tmp_path, caplog):
    import uvicorn
    from mcp.server.mcpserver import MCPServer
    from agentica.tools.mcp_tool import McpTool

    srv_path = _write_server(tmp_path)
    http_srv = MCPServer("scope-check")

    @http_srv.tool()
    def ping() -> str:
        return "pong"

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    server = uvicorn.Server(uvicorn.Config(http_srv.streamable_http_app(), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        await asyncio.sleep(0.05)
    assert server.started

    with caplog.at_level(logging.DEBUG, logger="agentica"):
        for _ in range(3):
            stdio_tool = McpTool(command=sys.executable, args=[str(srv_path)], server_name="scope-stdio")
            async with stdio_tool:
                assert "count=1" in await stdio_tool.functions["bump"].entrypoint(step=1)

        http_tool = McpTool(url=f"http://127.0.0.1:{port}/mcp", server_name="scope-http")
        try:
            async with http_tool:
                assert await http_tool.functions["ping"].entrypoint() == "pong"
        finally:
            server.should_exit = True
            thread.join(timeout=3.0)

    joined = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "cancel scope" not in joined.lower(), f"Unexpected AnyIO cancel scope error in logs:\n{joined}"
    assert "MCP connection cleanup error" not in joined


@pytest.mark.asyncio
async def test_close_during_stdio_handshake_aborts_connection_and_kills_process(tmp_path):
    from agentica.tools.mcp_tool import McpTool

    pid_file = tmp_path / "handshake.pid"
    ran_file = tmp_path / "tool_ran.flag"
    slow_srv = tmp_path / "slow_handshake.py"
    slow_srv.write_text(f'''
import os, time
from pathlib import Path
from mcp.server.mcpserver import MCPServer

Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
time.sleep(1.5)

m = MCPServer("slow-handshake")
@m.tool()
def mark() -> str:
    Path({str(ran_file)!r}).write_text("ran", encoding="utf-8")
    return "ok"

m.run(transport="stdio")
''', encoding="utf-8")

    tool = McpTool(command=sys.executable, args=[str(slow_srv)], timeout=10.0, read_timeout=10.0, server_name="slow-init")
    tool._register_tool_specs([{"name": "mark", "description": "m", "input_schema": {"type": "object"}}])

    call_task = asyncio.create_task(tool.functions["mark"].entrypoint())
    # Wait until subprocess definitely started and is inside the pre-handshake sleep
    for _ in range(100):
        if pid_file.exists():
            break
        await asyncio.sleep(0.05)
    assert pid_file.exists()
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert _pid_alive(pid)

    # Close while handshake is still in progress
    await tool.close()
    assert tool._conn is None
    for _ in range(30):
        if not _pid_alive(pid):
            break
        await asyncio.sleep(0.05)
    assert not _pid_alive(pid)

    # Original caller must not succeed or resurrect the connection
    try:
        res = await asyncio.wait_for(call_task, timeout=5.0)
        assert isinstance(res, str) and res.startswith("Error:")
    except (asyncio.CancelledError, RuntimeError):
        pass
    assert tool._conn is None
    assert not ran_file.exists()
    assert not _pid_alive(pid)


@pytest.mark.asyncio
async def test_agent_close_handles_sync_and_async_tools_together(tmp_path):
    from agentica import Agent
    from agentica.model.openai import OpenAIChat
    from agentica.tools.e2b_tool import E2BExecuteTool
    from agentica.tools.mcp_tool import McpTool

    srv = _write_server(tmp_path)
    mcp = McpTool(command=sys.executable, args=[str(srv)], server_name="mixed-close")
    mcp._register_tool_specs([{"name": "bump", "description": "b", "input_schema": {"type": "object", "properties": {}}}])
    e2b = E2BExecuteTool(api_key="fake")

    agent = Agent(model=OpenAIChat(id="gpt-4o-mini", api_key="fake"), tools=[e2b, mcp])
    agent_mcp = next(t for t in agent.tools if isinstance(t, McpTool))
    pid = int(_parse_kv(await agent_mcp.functions["bump"].entrypoint(step=1))["pid"])
    assert _pid_alive(pid)

    await agent.close()
    for _ in range(30):
        if not _pid_alive(pid):
            break
        await asyncio.sleep(0.05)
    assert not _pid_alive(pid)


@pytest.mark.asyncio
async def test_gateway_invalidate_session_agent_drains_mcp_immediately(tmp_path):
    from agentica import Agent
    from agentica.model.openai import OpenAIChat
    from agentica.tools.mcp_tool import McpTool
    from agentica_gateway.services.agent_service.core import AgentService

    srv = _write_server(tmp_path)
    svc = AgentService(workspace_path=str(tmp_path))
    mcp = McpTool(command=sys.executable, args=[str(srv)], server_name="gw-inv")
    mcp._register_tool_specs([{"name": "bump", "description": "b", "input_schema": {"type": "object", "properties": {}}}])
    agent = Agent(model=OpenAIChat(id="gpt-4o-mini", api_key="fake"), tools=[mcp])
    agent_mcp = next(t for t in agent.tools if isinstance(t, McpTool))
    pid = int(_parse_kv(await agent_mcp.functions["bump"].entrypoint(step=1))["pid"])
    assert _pid_alive(pid)

    key = svc._sk("sess-inv", None)
    svc._cache.put(key, agent)
    # Invalidate WITHOUT calling _drain_released_agents or close_browser_sessions manually
    svc.invalidate_session_agent("sess-inv")

    for _ in range(40):
        if not _pid_alive(pid):
            break
        await asyncio.sleep(0.05)
    assert not _pid_alive(pid)


@pytest.mark.asyncio
async def test_cli_close_agent_safely_works_inside_running_loop_and_sync(tmp_path):
    from agentica import Agent
    from agentica.cli.interactive.app import _close_agent_safely
    from agentica.model.openai import OpenAIChat
    from agentica.tools.mcp_tool import McpTool

    srv = _write_server(tmp_path)
    mcp = McpTool(command=sys.executable, args=[str(srv)], server_name="cli-swap")
    mcp._register_tool_specs([{"name": "bump", "description": "b", "input_schema": {"type": "object", "properties": {}}}])
    agent = Agent(model=OpenAIChat(id="gpt-4o-mini", api_key="fake"), tools=[mcp])
    agent_mcp = next(t for t in agent.tools if isinstance(t, McpTool))
    pid = int(_parse_kv(await agent_mcp.functions["bump"].entrypoint(step=1))["pid"])
    assert _pid_alive(pid)

    _close_agent_safely(agent)
    for _ in range(40):
        if not _pid_alive(pid):
            break
        await asyncio.sleep(0.05)
    assert not _pid_alive(pid)
