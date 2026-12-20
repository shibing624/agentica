"""Remote keyless Streamable HTTP MCP demo using https://api.battle.training/mcp.

Demonstrates connecting Agentica's native ``MCPServerStreamableHttp``,
``MCPClient``, and ``McpTool`` to a public remote Streamable HTTP MCP server
without running a local server or configuring API keys for read-only inspection.

Security model:
    - Validates that the remote MCP URL uses HTTPS (or localhost in tests).
    - Enforces a strict ``READ_ONLY_TOOLS`` allowlist (both in the low-level
      helper and via ``McpTool(include_tools=...)``) so write tools such as
      ``create_bot`` or ``upload_version`` are never exposed or invoked.

Usage:
    python examples/mcp/05_remote_streamable_http_battle_training.py --probe
    python examples/mcp/05_remote_streamable_http_battle_training.py
    python examples/mcp/05_remote_streamable_http_battle_training.py --agent
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any
from urllib.parse import urlparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, OpenAIChat
from agentica.agent.config import PromptConfig
from agentica.mcp.client import MCPClient
from agentica.mcp.server import MCPServerStreamableHttp
from agentica.tools.mcp_tool import McpTool

DEFAULT_MCP_URL = "https://api.battle.training/mcp"
READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "get_rules",
        "get_ladder",
        "list_matches",
        "get_match",
        "get_bot",
        "list_bots",
        "list_ladders",
    }
)


def validate_mcp_url(url: str) -> str:
    """Ensure the remote MCP endpoint uses HTTPS (or localhost for testing)."""
    parsed = urlparse(url)
    if parsed.scheme == "https" and parsed.netloc:
        return url
    if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}:
        return url
    raise ValueError(f"Unsupported MCP URL scheme or host: {url!r}")


def ensure_read_only_tool(tool_name: str) -> str:
    """Reject any tool not in the explicit read-only allowlist."""
    if tool_name not in READ_ONLY_TOOLS:
        raise PermissionError(
            f"Tool {tool_name!r} is not in READ_ONLY_TOOLS: {sorted(READ_ONLY_TOOLS)}"
        )
    return tool_name


def create_readonly_mcp_tool(
    url: str = DEFAULT_MCP_URL,
    sse_timeout: float = 15.0,
    sse_read_timeout: float = 60.0,
) -> McpTool:
    """Build an Agentica McpTool scoped strictly to read-only remote tools."""
    safe_url = validate_mcp_url(url)
    return McpTool(
        url=safe_url,
        include_tools=sorted(READ_ONLY_TOOLS),
        sse_timeout=sse_timeout,
        sse_read_timeout=sse_read_timeout,
    )


async def call_read_only_tool(
    client: MCPClient,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> str:
    """Invoke an allowlisted read-only tool via MCPClient and return text."""
    ensure_read_only_tool(tool_name)
    result = await client.call_tool(tool_name, arguments or {})
    return client.extract_result_text(result)


async def probe_remote_mcp(url: str = DEFAULT_MCP_URL) -> dict[str, Any]:
    """Connect to the remote Streamable HTTP MCP server and inspect read-only tools."""
    safe_url = validate_mcp_url(url)
    async with MCPServerStreamableHttp(
        name="BattleTraining-HTTP",
        params={
            "url": safe_url,
            "timeout": 15.0,
            "sse_read_timeout": 60.0,
            "terminate_on_close": True,
        },
    ) as server:
        async with MCPClient(server=server) as client:
            tools = await client.list_tools()
            tool_names = [t.name for t in tools]
            allowed_present = sorted(READ_ONLY_TOOLS.intersection(tool_names))
            rules_preview = ""
            if "get_rules" in allowed_present:
                rules_text = await call_read_only_tool(client, "get_rules", {})
                rules_preview = rules_text[:200]
            return {
                "url": safe_url,
                "tool_count": len(tool_names),
                "read_only_tools_present": allowed_present,
                "rules_preview": rules_preview,
            }


async def low_level_remote_demo(url: str = DEFAULT_MCP_URL) -> None:
    """Demo 1: Direct keyless MCPClient connection to a public Streamable HTTP server."""
    print("\n=== Demo 1: Keyless MCPClient with Remote Streamable HTTP Server ===")
    summary = await probe_remote_mcp(url)
    print(f"Endpoint: {summary['url']}")
    print(f"Total tools exposed: {summary['tool_count']}")
    print(f"Allowlisted read-only tools: {summary['read_only_tools_present']}")
    if summary["rules_preview"]:
        print(f"get_rules preview: {summary['rules_preview']}...")


async def agent_with_remote_mcp_demo(url: str = DEFAULT_MCP_URL) -> None:
    """Demo 2: Agent with read-only remote MCP tools via McpTool(include_tools=...)."""
    print("\n=== Demo 2: Agent with Read-Only Remote Streamable HTTP MCP Tools ===")
    mcp_tool = create_readonly_mcp_tool(url=url)
    async with mcp_tool:
        agent = Agent(
            model=OpenAIChat(id="gpt-4o-mini"),
            tools=[mcp_tool],
            prompt_config=PromptConfig(add_datetime_to_instructions=True),
        )
        print("Agent available read-only MCP tools:")
        for tool in agent.get_tools():
            print(f"  - {tool.name}: {list(tool.functions.keys())}")
        await agent.print_response(
            "Summarize the arena rules and current top ladder standings using the available tools."
        )


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remote keyless Streamable HTTP MCP demo for Agentica."
    )
    parser.add_argument("--url", default=DEFAULT_MCP_URL, help="Streamable HTTP MCP endpoint URL")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Run a keyless live probe and print JSON summary",
    )
    parser.add_argument(
        "--agent",
        action="store_true",
        help="Also run Demo 2 with OpenAIChat (requires OPENAI_API_KEY)",
    )
    args = parser.parse_args()

    if args.probe:
        summary = await probe_remote_mcp(args.url)
        print(json.dumps(summary, indent=2))
        return

    await low_level_remote_demo(args.url)
    if args.agent:
        await agent_with_remote_mcp_demo(args.url)


if __name__ == "__main__":
    asyncio.run(main())
