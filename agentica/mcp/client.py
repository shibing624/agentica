# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 
"""

import json
from typing import Any, Dict, List, Optional, Set
from mcp import Tool as MCPTool
from mcp.types import (
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    PaginatedResult,
    PaginatedRequestParams,
    ResourceLink,
    TextContent,
    TextResourceContents,
)
from agentica.mcp.server import MCPServer
from agentica.model.media import multimodal_text_summary, multimodal_tool_result
from agentica.utils.log import logger

__all__ = ["MCPClient", "list_all_tools", "to_agent_tool_result"]

MAX_TOOL_LIST_PAGES = 100


async def list_all_tools(session: Any, *, max_pages: int = MAX_TOOL_LIST_PAGES) -> List[MCPTool]:
    """Fetch all tools from an initialized ClientSession, following pagination cursors.

    Detects repeated cursors and caps total pages (matching codex pagination guards)
    so a buggy server cannot trap list_tools in an infinite loop.
    """
    tools: List[MCPTool] = []
    seen_cursors: Set[str] = set()
    cursor: Optional[str] = None

    for page in range(max_pages):
        if cursor is None:
            result = await session.list_tools()
        else:
            result = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
        tools.extend(result.tools)
        next_cursor = result.next_cursor if isinstance(result, PaginatedResult) else None
        if not next_cursor:
            break
        if next_cursor in seen_cursors:
            logger.warning(
                "MCP tools/list returned repeated cursor %r on page %d; stopping pagination",
                next_cursor,
                page + 1,
            )
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    else:
        logger.warning("MCP tools/list exceeded %d pages; truncating remaining pages", max_pages)

    return tools


def to_agent_tool_result(result: CallToolResult) -> str | dict:
    text_parts = []
    images = []
    for item in result.content:
        if isinstance(item, TextContent):
            text_parts.append(item.text)
        elif isinstance(item, ImageContent):
            images.append({"url": f"data:{item.mime_type};base64,{item.data}"})
        elif isinstance(item, AudioContent):
            text_parts.append(f"[Audio content: {item.mime_type}]")
        elif isinstance(item, ResourceLink):
            label = item.name or item.title or str(item.uri)
            desc = f" - {item.description}" if item.description else ""
            text_parts.append(f"[Resource link: {label} ({item.uri}){desc}]")
        elif isinstance(item, EmbeddedResource):
            res = item.resource
            if isinstance(res, TextResourceContents):
                text_parts.append(f"[Embedded resource: {res.uri}]\n{res.text}")
            elif isinstance(res, BlobResourceContents):
                mime = res.mime_type or "application/octet-stream"
                text_parts.append(f"[Binary resource: {res.uri} ({mime}, {len(res.blob)} base64 chars)]")
            else:
                text_parts.append(f"[Embedded resource: {res.uri}]")
        else:
            text_parts.append(f"[Unsupported content type: {item.type}]")
    if not text_parts and result.structured_content is not None:
        text_parts.append(json.dumps(result.structured_content, ensure_ascii=False))
    text = "\n".join(text_parts)
    if result.is_error:
        return f"Error: {text or 'MCP tool reported failure'}"
    if images:
        summary = text or "[Image(s) attached for direct viewing]"
        return multimodal_tool_result(summary, images, text_summary=summary)
    return text


class MCPClient:
    """A client for interacting with MCP servers.

    This client can be used as an async context manager to automatically manage connections
    and resource cleanup.

    Example:
    ```python
    # For stdio-based server
    params = MCPServerStdioParams(command="python", args=["server.py"])
    async with MCPClient(server=MCPServerStdio(params)) as client:
        result = await client.call_tool("add", {"a": 1, "b": 2})
        print(result)

    # For SSE-based server
    params = MCPServerSseParams(url="http://localhost:8000/sse")
    async with MCPClient(server=MCPServerSse(params)) as client:
        result = await client.call_tool("get_weather", {"city": "Tokyo"})
        print(result)
    ```
    """

    def __init__(
            self,
            server: MCPServer,
            include_tools: Optional[List[str]] = None,
            exclude_tools: Optional[List[str]] = None
    ):
        """Initialize the MCP client.

        Args:
            server: The MCP server to connect to
            include_tools: Optional list of tool names to include (if None, includes all)
            exclude_tools: Optional list of tool names to exclude (if None, excludes none)
        """
        self.server = server
        self.tools_list: List[MCPTool] = []
        self.tools_by_name: Dict[str, MCPTool] = {}
        self.include_tools = include_tools
        self.exclude_tools = exclude_tools or []

    async def __aenter__(self) -> 'MCPClient':
        """Enter the async context manager."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        """Exit the async context manager."""
        await self.cleanup()

    async def connect(self) -> None:
        """Connect to the MCP server and retrieve the list of available tools."""
        logger.debug(f"Connecting to MCP server: {self.server.name}")

        try:
            await self.server.connect()

            # Get the list of tools from the MCP server
            all_tools = await self.server.list_tools()

            # Filter tools based on include/exclude lists
            self.tools_list = []
            for tool in all_tools:
                if tool.name in self.exclude_tools:
                    continue
                if self.include_tools is None or tool.name in self.include_tools:
                    self.tools_list.append(tool)

            # Create a mapping of tool names to tools
            self.tools_by_name = {tool.name: tool for tool in self.tools_list}

            logger.debug(f"Connected to {self.server.name} with {len(self.tools_list)} tools available")
            for tool in self.tools_list:
                logger.debug(f"  - {tool.name}: {tool.description or 'No description'}")

        except Exception as e:
            logger.error(f"Error connecting to MCP server: {e}")
            await self.cleanup()
            raise

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any] = None) -> Any:
        """Call a tool on the MCP server.

        Args:
            tool_name: The name of the tool to call
            arguments: The arguments to pass to the tool

        Returns:
            The result of the tool call

        Raises:
            ValueError: If the tool is not available
        """
        if tool_name not in self.tools_by_name:
            available_tools = ", ".join(self.tools_by_name.keys())
            raise ValueError(f"Tool '{tool_name}' not available. Available tools: {available_tools}")
        logger.debug(f"Calling tool '{tool_name}' with arguments: {arguments}")
        try:
            result = await self.server.call_tool(tool_name, arguments)
            return result
        except Exception as e:
            msg = f"Error calling tool '{tool_name}': {e}"
            logger.error(msg)
            return msg

    def extract_result_text(self, result: CallToolResult) -> str:
        """Extract text content from a tool call result.

        Args:
            result: The result from a tool call

        Returns:
            The extracted text content
        """
        return multimodal_text_summary(to_agent_tool_result(result))

    async def list_tools(self) -> List[MCPTool]:
        """List the available tools.

        Returns:
            List of available tools
        """
        return self.tools_list

    async def cleanup(self) -> None:
        """Clean up resources and close the connection."""
        try:
            await self.server.cleanup()
            logger.debug(f"Disconnected from MCP server: {self.server.name}")
        except Exception as e:
            logger.error(f"Error cleaning up MCP client: {e}")
