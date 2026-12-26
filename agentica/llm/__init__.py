# -*- encoding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Layer 0 — Pure stateless LLM protocol & client package.

Zero runtime coupling to ``agentica.agent`` or ``agentica.runner``.
"""
from agentica.llm.client import complete, complete_sync, stream_llm
from agentica.llm.factory import (
    AnthropicModel,
    GeminiModel,
    KimiModel,
    LiteLLMModel,
    OllamaModel,
    OpenAIModel,
    OpenAIResponsesModel,
    create_model,
    list_llm_providers,
    register_llm_provider,
    unregister_llm_provider,
)
from agentica.model.base import Model
from agentica.model.cost import CostTracker
from agentica.model.message import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from agentica.model.response import ModelResponse
from agentica.model.usage import RequestUsage, TokenDetails, Usage

__all__ = [
    "Model",
    "ModelResponse",
    "Message",
    "UserMessage",
    "AssistantMessage",
    "SystemMessage",
    "ToolMessage",
    "Usage",
    "RequestUsage",
    "TokenDetails",
    "CostTracker",
    "create_model",
    "register_llm_provider",
    "unregister_llm_provider",
    "list_llm_providers",
    "OpenAIModel",
    "OpenAIResponsesModel",
    "AnthropicModel",
    "GeminiModel",
    "OllamaModel",
    "LiteLLMModel",
    "KimiModel",
    "complete",
    "stream_llm",
    "complete_sync",
]
