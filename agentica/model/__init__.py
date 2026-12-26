# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Model providers for Agentica.

Core providers:
    - OpenAIChat: OpenAI Chat Completions API
    - OpenAIResponses: OpenAI Responses API
    - Claude: Anthropic Claude
    - Gemini: Google Gemini native REST API
    - AzureOpenAIChat: Azure OpenAI
    - OllamaChat: Ollama local models
    - LiteLLMChat: Universal gateway (100+ providers)
    - KimiChat: Kimi for Coding (Anthropic protocol)

OpenAI-compatible providers (DeepSeek, Qwen, ZhipuAI, Moonshot, Ark, Together,
Grok, Yi, Nvidia, Sambanova, OpenRouter, Fireworks, InternLM): use the
unified ``create_model("provider:model_id")`` factory (or ``agentica.llm``), e.g.::

    from agentica import create_model
    model = create_model("deepseek:deepseek-v4-pro")
"""
