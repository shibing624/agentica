# -*- coding: utf-8 -*-
"""Regression tests for the centralized top-level API registry."""

from agentica.api_registry import (
    LAZY_IMPORTS,
    PROVIDER_ALIAS_EXPORTS,
    PUBLIC_API_ALL,
)


def test_api_registry_contains_core_lazy_exports():
    assert "SqliteDb" not in LAZY_IMPORTS
    assert LAZY_IMPORTS["AskUserQuestionTool"] == "agentica.tools.ask_user_question_tool"
    assert LAZY_IMPORTS["AskUserQuestionRequired"] == "agentica.tools.ask_user_question_tool"
    assert "UserInputTool" not in LAZY_IMPORTS
    assert "UserInputRequired" not in LAZY_IMPORTS
    # OpenAI models are public top-level exports, but lazy so `import agentica`
    # does not pay the provider SDK cost until a model is actually requested.
    assert LAZY_IMPORTS["OpenAIChat"] == "agentica.model.openai.chat"
    assert LAZY_IMPORTS["OpenAIResponses"] == "agentica.model.openai.responses"
    assert LAZY_IMPORTS["refresh_model_catalog"] == "agentica.model.cost"
    assert LAZY_IMPORTS["refresh_model_catalog_in_background"] == "agentica.model.cost"
    assert "BuiltinTodoTool" not in LAZY_IMPORTS
    assert "BuiltinFileTool" not in LAZY_IMPORTS


def test_eager_top_level_imports_are_directly_accessible():
    """OpenAI models and 7 builtin tools must be importable via `from agentica import X`."""
    from agentica import (
        BuiltinExecuteTool,
        BuiltinFetchUrlTool,
        BuiltinFileTool,
        BuiltinMemoryTool,
        BuiltinTaskTool,
        BuiltinTodoTool,
        BuiltinWebSearchTool,
        OpenAIChat,
        OpenAIResponses,
    )
    assert OpenAIChat is not None
    assert OpenAIResponses is not None
    assert BuiltinFileTool is not None
    assert BuiltinExecuteTool is not None
    assert BuiltinFetchUrlTool is not None
    assert BuiltinWebSearchTool is not None
    assert BuiltinTodoTool is not None
    assert BuiltinTaskTool is not None
    assert BuiltinMemoryTool is not None


def test_api_registry_contains_provider_aliases():
    assert "DeepSeekChat" in PROVIDER_ALIAS_EXPORTS
    assert "MoonshotChat" in PROVIDER_ALIAS_EXPORTS
    assert "ZhipuAIChat" in PROVIDER_ALIAS_EXPORTS
    assert "NvidiaChat" in PROVIDER_ALIAS_EXPORTS
    assert "PROVIDER_FACTORIES" in PROVIDER_ALIAS_EXPORTS


def test_agentica_public_api_uses_registry_names():
    import agentica

    assert agentica.__all__ == PUBLIC_API_ALL
    assert "DeepSeekChat" in agentica.__all__
    assert "SqliteDb" not in agentica.__all__
    assert "Workflow" not in agentica.__all__
    assert "AskUserQuestionTool" in agentica.__all__
    assert "AskUserQuestionRequired" in agentica.__all__
    assert "UserInputTool" not in agentica.__all__
    assert "UserInputRequired" not in agentica.__all__
    for moved in ("DalleTool", "HackerNewsTool", "JinaTool", "WeatherTool", "CodeTool"):
        assert moved not in LAZY_IMPORTS
        assert moved not in agentica.__all__


def test_ask_user_question_tool_lazy_import():
    import agentica
    from agentica.tools.ask_user_question_tool import AskUserQuestionRequired, AskUserQuestionTool

    assert agentica.AskUserQuestionTool is AskUserQuestionTool
    assert agentica.AskUserQuestionRequired is AskUserQuestionRequired


def test_agentica_dir_does_not_expose_registry_internals():
    import agentica

    visible = dir(agentica)
    assert "api_registry" not in visible
    assert "LAZY_IMPORTS" not in visible
    assert "PUBLIC_API_ALL" not in visible


def test_top_level_lazy_access_returns_symbol():
    import agentica
    from agentica.subagents import SubagentConfig

    assert agentica.SubagentConfig is SubagentConfig
    assert "SubagentType" not in dir(agentica)
