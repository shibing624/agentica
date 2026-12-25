# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Custom LLM endpoint & local Ollama demo using ``agentica.llm``.

This example shows how to configure OpenAI-compatible custom endpoints,
Anthropic models, and local Ollama models with SDK v2.
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, stream
from agentica.llm import AnthropicModel, OllamaModel, OpenAIModel
from agentica.run.events import TextDeltaEvent


async def main():
    # Example 1: Custom OpenAI-compatible endpoint
    print("=" * 60)
    print("Example 1: Custom Endpoint with OpenAIModel")
    print("=" * 60)

    custom_model = OpenAIModel(
        model="your-model-id",
        api_key="your_api_key",
        base_url="https://api.example.com/v1",
    )
    print(f"Custom OpenAI-compatible model: {custom_model}")

    # Example 2: AnthropicModel & OllamaModel constructors
    print("\n" + "=" * 60)
    print("Example 2: AnthropicModel & OllamaModel Constructors")
    print("=" * 60)

    claude = AnthropicModel(model="claude-sonnet-4-6")
    local_ollama = OllamaModel(model="llama3.2", host="http://localhost:11434")
    print(f"AnthropicModel: {claude}")
    print(f"OllamaModel:    {local_ollama}")

    # Example 3: Agent streaming with OpenAIModel
    print("\n" + "=" * 60)
    print("Example 3: Agent Streaming with OpenAIModel")
    print("=" * 60)

    agent = Agent(
        model=OpenAIModel(model="gpt-4o-mini"),
        debug=True,
    )

    async for ev in stream(agent, "你是谁？详细介绍自己"):
        if isinstance(ev, TextDeltaEvent):
            print(ev.delta, end="", flush=True)
    print()

    # Example 4: Local Ollama usage snippet
    print("\n" + "=" * 60)
    print("Example 4: Local Model (Ollama) Usage")
    print("=" * 60)

    print("""
To run a local Ollama model:

    from agentica import Agent, run
    from agentica.llm import OllamaModel
    from agentica.agent.printer import print_result

    model = OllamaModel(model="llama3.2", host="http://localhost:11434")
    agent = Agent(model=model)
    print_result(await run(agent, "Hello!"))
    """)


if __name__ == "__main__":
    asyncio.run(main())
