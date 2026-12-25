# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: OpenAI model demo — L0 ``agentica.llm`` and L2 ``Agent`` usage.

This example shows how to use OpenAI models via SDK v2:
1. Direct single-turn completion via ``complete()`` + ``OpenAIModel``
2. Direct streaming via ``stream_llm()``
3. Agent streaming via ``stream()`` with typed ``Event``s
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Message, stream
from agentica.llm import OpenAIModel, complete, stream_llm
from agentica.run.events import TextDeltaEvent


async def main():
    # Example 1: Direct L0 completion with OpenAIModel
    print("=" * 60)
    print("Example 1: Direct OpenAIModel Usage (L0 complete)")
    print("=" * 60)

    model = OpenAIModel(model="gpt-4o-mini")
    print(f"Model: {model}")

    messages = [Message(role="user", content="一句话介绍北京")]
    response = await complete(model, messages)
    print(f"Response: {response.content}")

    # Example 2: Direct L0 streaming
    print("\n" + "=" * 60)
    print("Example 2: Direct Streaming (L0 stream_llm)")
    print("=" * 60)

    print("Streaming: ", end="")
    async for chunk in stream_llm(model, messages):
        if chunk.content:
            print(chunk.content, end="", flush=True)
    print()

    # Example 3: Agent with OpenAI
    print("\n" + "=" * 60)
    print("Example 3: Agent with OpenAIModel")
    print("=" * 60)

    agent = Agent(
        model=OpenAIModel(model="gpt-4o"),
        instructions="You are a helpful assistant.",
    )

    async for ev in stream(agent, "介绍一下人工智能的发展历史"):
        if isinstance(ev, TextDeltaEvent):
            print(ev.delta, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
