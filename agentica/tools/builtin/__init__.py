# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Canonical built-in tools package — factory + tool classes
"""

import importlib
from typing import List, Optional, TYPE_CHECKING

from agentica.tools.builtin.file_tool import BuiltinFileTool
from agentica.tools.builtin.task_state_tools import BuiltinTodoTool

if TYPE_CHECKING:
    from agentica.model.base import Model
    from agentica.tools.base import Tool  # noqa: F401
    from agentica.tools.background_processes import BackgroundProcessRegistry  # noqa: F401
    from agentica.tools.builtin.execute_tool import BuiltinExecuteTool  # noqa: F401
    from agentica.tools.builtin.context_tool import BuiltinContextTool  # noqa: F401
    from agentica.tools.builtin.task_state_tools import BuiltinMemoryTool  # noqa: F401
    from agentica.tools.builtin.vision_tool import BuiltinVisionTool  # noqa: F401
    from agentica.tools.builtin.web_tools import (  # noqa: F401
        BuiltinFetchUrlTool,
        BuiltinWebSearchTool,
        list_web_search_providers,
        register_web_search_backend,
    )
    from agentica.tools.builtin_task_tool import BuiltinTaskTool  # noqa: F401

_LAZY_BUILTIN = {
    "BuiltinExecuteTool": "agentica.tools.builtin.execute_tool",
    "BuiltinContextTool": "agentica.tools.builtin.context_tool",
    "BuiltinMemoryTool": "agentica.tools.builtin.task_state_tools",
    "BuiltinVisionTool": "agentica.tools.builtin.vision_tool",
    "BuiltinFetchUrlTool": "agentica.tools.builtin.web_tools",
    "BuiltinWebSearchTool": "agentica.tools.builtin.web_tools",
    "list_web_search_providers": "agentica.tools.builtin.web_tools",
    "register_web_search_backend": "agentica.tools.builtin.web_tools",
    "BuiltinTaskTool": "agentica.tools.builtin_task_tool",
    "BackgroundProcessRegistry": "agentica.tools.background_processes",
}


def __getattr__(name: str):
    mod_path = _LAZY_BUILTIN.get(name)
    if mod_path is not None:
        mod = importlib.import_module(mod_path)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "BuiltinFileTool",
    "BuiltinExecuteTool",
    "BuiltinFetchUrlTool",
    "BuiltinWebSearchTool",
    "BuiltinTodoTool",
    "BuiltinMemoryTool",
    "BuiltinContextTool",
    "BuiltinTaskTool",
    "BuiltinVisionTool",
    "get_builtin_tools",
    "register_web_search_backend",
    "list_web_search_providers",
]


def get_builtin_tools(
        work_dir: Optional[str] = None,
        include_file_tools: bool = True,
        include_execute: bool = True,
        include_web_search: bool = True,
        include_fetch_url: bool = True,
        include_todos: bool = True,
        include_task: bool = True,
        include_vision: bool = True,
        include_skills: bool = False,
        include_ask_user_question: bool = False,
        task_model: Optional["Model"] = None,
        vision_model: Optional["Model"] = None,
        custom_skill_dirs: Optional[List[str]] = None,
        ask_user_question_callback=None,
        ask_user_question_batch_callback=None,
        sandbox_config=None,
        background_process_registry: Optional["BackgroundProcessRegistry"] = None,
        enable_diagnostics: bool = False,
        diagnostics_servers: Optional[List[str]] = None,
        diagnostics_errors_only: bool = True,
        web_search_provider: Optional[str] = None,
) -> List["Tool"]:
    """
    Get the list of built-in tools for Agent.

    Args:
        work_dir: Work directory for file operations
        include_file_tools: Whether to include file tools (read_file, write_file,
            apply_patch, glob, grep). ``grep`` takes ``pattern``, ``path``,
            ``limit`` only. ``apply_patch`` matches context exactly.
        include_execute: Whether to include code execution tool
        include_web_search: Whether to include web search tool
        include_fetch_url: Whether to include URL fetching tool
        include_todos: Whether to include task management tools
        include_task: Whether to include subagent task tool
        include_vision: Whether to include the ``analyze_image`` tool, which
            answers questions about a local or remote image. With a
            vision-capable agent model the pixels go to that model directly;
            otherwise it falls back to ``vision_model``, then to local OCR.
        include_skills: Whether to include skill tool for executing skills (default: False)
        include_ask_user_question: Whether to include ask_user_question tool for human-in-the-loop (default: False)
        task_model: Optional model for the cheap (``auxiliary``) tier of subagents
            spawned by the ``task`` tool. When ``None`` the parent agent's
            ``resolve_auxiliary_model("task")`` decides. Definitions that opt
            into ``model_tier: main`` run on the parent's own model.
        vision_model: Optional model used by ``analyze_image`` to describe an
            image when the agent's own model cannot see one. Only consulted in
            that case — a vision-capable agent reads the image itself.
        custom_skill_dirs: Custom skill directories to load (optional)
        ask_user_question_callback: Custom callback for ask_user_question tool (optional)
        ask_user_question_batch_callback: Callback for surfaces that display a whole batch (optional)
        sandbox_config: SandboxConfig instance for security isolation (optional)
        background_process_registry: Shared registry for execute(background=True) (optional)
        enable_diagnostics: When True, attach an LSP diagnostics checker to the
            file tool so write/edit results report newly-introduced type/import/
            syntax errors. Language servers start lazily on the first edit
            (not during Agent construction). Requires a language server
            (e.g. ``pip install 'pyright[nodejs]'``); degrades to a no-op if
            initialize fails. Default False.
        diagnostics_servers: LSP server names to use (default ["pyright"]).
        diagnostics_errors_only: When True (default), only severity "error"
            diagnostics are surfaced to the model.
        web_search_provider: Engine behind the ``web_search`` tool, e.g.
            "exa", "baidu", "bocha", "serper", "duckduckgo", "zhipu", "mcp".
            Defaults to the ``AGENTICA_WEB_SEARCH`` env var, then to
            ``DEFAULT_WEB_SEARCH_PROVIDER`` (``exa``). The tool name stays
            ``web_search`` whichever engine is used.

    Returns:
        List of tools
    """
    tools = []

    if include_file_tools:
        diagnostics_checker = None
        if enable_diagnostics:
            from agentica.tools.lsp_diagnostics import LspDiagnosticsChecker
            # Attach eagerly; LSP servers start lazily on first file edit.
            diagnostics_checker = LspDiagnosticsChecker(
                work_dir=work_dir,
                servers=diagnostics_servers,
                errors_only=diagnostics_errors_only,
            )
        tools.append(BuiltinFileTool(
            work_dir=work_dir,
            sandbox_config=sandbox_config,
            diagnostics_checker=diagnostics_checker,
        ))

    if include_execute:
        from agentica.tools.builtin.execute_tool import BuiltinExecuteTool

        tools.append(BuiltinExecuteTool(
            work_dir=work_dir,
            sandbox_config=sandbox_config,
            background_process_registry=background_process_registry,
        ))

    if include_web_search:
        from agentica.tools.builtin.web_tools import BuiltinWebSearchTool

        tools.append(BuiltinWebSearchTool(provider=web_search_provider))

    if include_fetch_url:
        from agentica.tools.builtin.web_tools import BuiltinFetchUrlTool

        tools.append(BuiltinFetchUrlTool())

    if include_todos:
        tools.append(BuiltinTodoTool())

    if include_task:
        from agentica.tools.builtin_task_tool import BuiltinTaskTool

        tools.append(BuiltinTaskTool(auxiliary_model=task_model))

    if include_vision:
        from agentica.tools.builtin.vision_tool import BuiltinVisionTool

        tools.append(BuiltinVisionTool(vision_model=vision_model, work_dir=work_dir))

    if include_skills:
        from agentica.tools.skill_tool import SkillTool
        tools.append(SkillTool(custom_skill_dirs=custom_skill_dirs, auto_load=True))

    if include_ask_user_question:
        from agentica.tools.ask_user_question_tool import AskUserQuestionTool
        tools.append(AskUserQuestionTool(
            input_callback=ask_user_question_callback,
            batch_input_callback=ask_user_question_batch_callback,
        ))

    return tools
