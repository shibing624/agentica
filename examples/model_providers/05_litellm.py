# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: LiteLLM model demo — unified access to 100+ LLM APIs via ``agentica.llm.LiteLLMModel``.

Supported providers: OpenAI, Anthropic, Azure, Huggingface, Cohere, Together, Replicate,
Ollama, Bedrock, Vertex AI, and many more.

Install: pip install litellm
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, run, stream
from agentica.llm import LiteLLMModel
from agentica.run.events import TextDeltaEvent


async def main():
    """Run all LiteLLM examples."""
    print("\n" + "=" * 60)
    print("LiteLLM Model Provider Demo")
    print("=" * 60 + "\n")

    # Example 1: Basic
    print("=" * 60)
    print("Example 1: Basic LiteLLMModel with OpenAI")
    print("=" * 60)

    agent = Agent(
        name="Assistant",
        model=LiteLLMModel(model="openai/gpt-4o-mini"),
    )

    response = await run(agent, "一句话介绍北京")
    print(f"Response:\n{response.content}")

    # Example 2: Tool calling
    print("\n" + "=" * 60)
    print("Example 2: LiteLLMModel with Tool Calling")
    print("=" * 60)

    def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        weather_data = {
            "beijing": "Sunny, 25C",
            "shanghai": "Cloudy, 22C",
            "tokyo": "Rainy, 18C",
        }
        return weather_data.get(city.lower(), f"Weather data not available for {city}")

    agent2 = Agent(
        name="Weather Assistant",
        model=LiteLLMModel(model="openai/gpt-4o-mini"),
        tools=[get_weather],
        instructions="You are a weather assistant. Use the get_weather tool to answer weather questions.",
    )

    response = await run(agent2, "What's the weather like in Beijing?")
    print(f"Response:\n{response.content}")

    # Example 3: Streaming
    print("\n" + "=" * 60)
    print("Example 3: LiteLLMModel with Streaming")
    print("=" * 60)

    agent3 = Agent(
        name="Streaming Assistant",
        model=LiteLLMModel(model="openai/gpt-4o-mini"),
    )

    print("Streaming response:")
    async for ev in stream(agent3, "Write a short poem about AI."):
        if isinstance(ev, TextDeltaEvent):
            print(ev.delta, end="", flush=True)
    print()

    # Example 4: Concurrent async
    print("\n" + "=" * 60)
    print("Example 4: LiteLLMModel with Async Concurrency")
    print("=" * 60)

    queries = ["What is Python?", "What is JavaScript?", "What is Rust?"]

    async def run_query(query: str) -> str:
        res = await run(agent, query)
        return f"Q: {query}\nA: {(res.content or '')[:100]}..."

    results = await asyncio.gather(*[run_query(q) for q in queries])

    for result in results:
        print(result)
        print()


if __name__ == "__main__":
    asyncio.run(main())
