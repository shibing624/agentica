# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Global tool registry for managing named tools.

Usage:
    from agentica.tools.registry import register_tool, get_tool, list_tools

    register_tool("calculator", calculate_func)
    tool = get_tool("calculator")
    all_tools = list_tools()
"""
from typing import TYPE_CHECKING, Callable, Dict, List, Union

if TYPE_CHECKING:
    from agentica.tools.base import Tool


_TOOL_REGISTRY: Dict[str, Union[Callable, "Tool"]] = {}

# Tool registry - maps tool names to (module_name, class_name, category, description)
# Module path: agentica.tools.{module_name}_tool.{ClassName}
TOOL_REGISTRY = {
    # Search Tools
    "baidu_search": ("baidu_search", "BaiduSearchTool", "Search", "Web search via Baidu"),
    "duckduckgo": ("duckduckgo", "DuckDuckGoTool", "Search", "Web search via DuckDuckGo"),
    "search_bocha": ("search_bocha", "SearchBochaTool", "Search", "Web search via Bocha"),
    "search_exa": ("search_exa", "SearchExaTool", "Search", "Web search via Exa"),
    "search_serper": ("search_serper", "SearchSerperTool", "Search", "Web search via Serper (Google)"),
    "zhipu_web_search": ("zhipu_web_search", "ZhipuWebSearchTool", "Search", "Web search via ZhipuAI"),
    # Web/Network Tools
    "url_crawler": ("url_crawler", "UrlCrawlerTool", "Web", "Recursive URL crawling"),
    # Integration Tools
    "mcp": ("mcp", "MCPTool", "Integration", "Model Context Protocol integration"),
    "skill": ("skill", "SkillTool", "Integration", "Skill document management"),
}


def register_tool(name: str, tool_or_func: Union[Callable, "Tool"]) -> None:
    """Register a tool to the global registry.

    Args:
        name: Unique name for the tool.
        tool_or_func: A callable function or Tool instance.
    """
    _TOOL_REGISTRY[name] = tool_or_func


def get_tool(name: str) -> Union[Callable, "Tool"]:
    """Get a registered tool by name.

    Args:
        name: The tool name.

    Returns:
        The registered tool or function.

    Raises:
        KeyError: If the tool is not found.
    """
    if name not in _TOOL_REGISTRY:
        raise KeyError(
            f"Tool '{name}' not found. Available: {sorted(_TOOL_REGISTRY.keys())}"
        )
    return _TOOL_REGISTRY[name]


def list_tools() -> List[str]:
    """List all registered tool names.

    Returns:
        Sorted list of tool names.
    """
    return sorted(_TOOL_REGISTRY.keys())


def unregister_tool(name: str) -> None:
    """Remove a tool from the registry.

    Args:
        name: The tool name to remove.

    Raises:
        KeyError: If the tool is not found.
    """
    if name not in _TOOL_REGISTRY:
        raise KeyError(f"Tool '{name}' not found.")
    del _TOOL_REGISTRY[name]


def clear_registry() -> None:
    """Remove all tools from the registry."""
    _TOOL_REGISTRY.clear()


# ── Re-exports from helpers for convenience ──
from agentica.tools.helpers import tool_error, tool_result  # noqa: F401, E402
