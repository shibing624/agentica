"""Tools module exports.

Available tools:
- Base: Tool base class
- Builtin tools: BuiltinFileTool, BuiltinExecuteTool, WebSearch, FetchUrl, Todo, Task
- CodeTool: Code analysis, formatting, and linting
- LspTool: LSP-based code navigation (goto definition, find references)
- @tool decorator: Attach metadata to tool functions
- Tool Registry: Global tool name -> callable registry
"""
import importlib
from typing import TYPE_CHECKING

_LAZY_ATTRS = {
    # Base classes
    "Tool": "agentica.tools.base",
    "Function": "agentica.tools.base",
    "FunctionCall": "agentica.tools.base",
    # Decorator
    "tool": "agentica.tools.decorators",
    # Registry
    "register_tool": "agentica.tools.registry",
    "get_tool": "agentica.tools.registry",
    "list_tools": "agentica.tools.registry",
    "unregister_tool": "agentica.tools.registry",
    "clear_registry": "agentica.tools.registry",
    # Helpers
    "tool_error": "agentica.tools.helpers",
    "tool_result": "agentica.tools.helpers",
    # Safety
    "check_command_safety": "agentica.tools.safety",
    "redact_sensitive_text": "agentica.tools.safety",
    # Interrupt
    "set_interrupt": "agentica.tools.interrupt",
    "is_interrupted": "agentica.tools.interrupt",
    # Builtin tools
    "BuiltinFileTool": "agentica.tools.builtin.file_tool",
    "BuiltinExecuteTool": "agentica.tools.builtin.execute_tool",
    "BuiltinWebSearchTool": "agentica.tools.builtin.web_tools",
    "BuiltinFetchUrlTool": "agentica.tools.builtin.web_tools",
    "BuiltinTodoTool": "agentica.tools.builtin.task_state_tools",
    "BuiltinTaskTool": "agentica.tools.builtin_task_tool",
    # Extended tools
    "CodeTool": "agentica.tools.code_tool",
    "BrowserTool": "agentica.tools.browser_tool",
    "AgentBrowserDriver": "agentica.tools.browser_tool",
    "E2BExecuteTool": "agentica.tools.e2b_tool",
    "LspTool": "agentica.tools.lsp_tool",
    "CronTool": "agentica.tools.cron_tool",
    "PersistentPythonTool": "agentica.tools.persistent_python_tool",
    "UseCapabilityTool": "agentica.tools.use_capability_tool",
}

if TYPE_CHECKING:
    from agentica.tools.base import Tool, Function, FunctionCall  # noqa: F401
    from agentica.tools.builtin.task_state_tools import BuiltinTodoTool  # noqa: F401
    from agentica.tools.builtin.web_tools import BuiltinFetchUrlTool, BuiltinWebSearchTool  # noqa: F401
    from agentica.tools.builtin_task_tool import BuiltinTaskTool  # noqa: F401
    from agentica.tools.decorators import tool  # noqa: F401
    from agentica.tools.registry import register_tool, get_tool, list_tools, unregister_tool, clear_registry  # noqa: F401
    from agentica.tools.builtin import BuiltinFileTool, BuiltinExecuteTool  # noqa: F401
    from agentica.tools.code_tool import CodeTool  # noqa: F401
    from agentica.tools.browser_tool import BrowserTool, AgentBrowserDriver  # noqa: F401
    from agentica.tools.e2b_tool import E2BExecuteTool  # noqa: F401
    from agentica.tools.lsp_tool import LspTool  # noqa: F401
    from agentica.tools.cron_tool import CronTool  # noqa: F401
    from agentica.tools.persistent_python_tool import PersistentPythonTool  # noqa: F401
    from agentica.tools.use_capability_tool import UseCapabilityTool  # noqa: F401
    from agentica.tools.helpers import tool_error, tool_result  # noqa: F401
    from agentica.tools.safety import check_command_safety, redact_sensitive_text  # noqa: F401
    from agentica.tools.interrupt import set_interrupt, is_interrupted  # noqa: F401


def __getattr__(name: str):
    mod_path = _LAZY_ATTRS.get(name)
    if mod_path is not None:
        mod = importlib.import_module(mod_path)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__))

__all__ = [
    # Base classes
    "Tool",
    "Function",
    "FunctionCall",
    # Decorator
    "tool",
    # Registry
    "register_tool",
    "get_tool",
    "list_tools",
    "unregister_tool",
    "clear_registry",
    # Helpers
    "tool_error",
    "tool_result",
    # Safety
    "check_command_safety",
    "redact_sensitive_text",
    # Interrupt
    "set_interrupt",
    "is_interrupted",
    # Builtin tools
    "BuiltinFileTool",       # read_file / write_file / apply_patch / glob / grep
    "BuiltinExecuteTool",    # Shell command execution
    "BuiltinWebSearchTool",  # Web search
    "BuiltinFetchUrlTool",   # URL content fetching
    "BuiltinTodoTool",       # Task list management
    "BuiltinTaskTool",       # Sub-agent task delegation
    # Extended tools
    "CodeTool",        # Code analysis, formatting, linting
    "BrowserTool",     # Strong-typed managed browser tools (agent-browser driver)
    "AgentBrowserDriver",  # Default CLI driver behind BrowserTool
    "E2BExecuteTool",  # Remote sandboxed Python / shell execution (E2B cloud)
    "LspTool",         # LSP-based code navigation
    "CronTool",        # Cron job management
    "PersistentPythonTool",  # Opt-in persistent Python REPL workbench
    "UseCapabilityTool",  # Stable proxy for discovering/calling deferred (optional) tools
]
