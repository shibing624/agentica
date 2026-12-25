# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: ZhipuAI model demo — L0 ``agentica.llm`` and L2 ``Agent`` usage.

This example shows how to use ZhipuAI (GLM) models with SDK v2.
Requires: ZHIPUAI_API_KEY environment variable.
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, stream
from agentica.llm import UserMessage, complete, create_model, stream_llm
from agentica.run.events import TextDeltaEvent


async def main():
    # Example 1: Direct L0 completion
    print("=" * 60)
    print("Example 1: Direct ZhipuAI Model Usage (L0 complete)")
    print("=" * 60)

    model = create_model("zhipuai:glm-4.7-flash")
    print(f"Model: {model}")

    messages = [UserMessage("一句话介绍北京")]
    response = await complete(model, messages)
    print(f"Response: {response.content}")

    # Example 2: Direct L0 streaming
    print("\n" + "=" * 60)
    print("Example 2: Direct Streaming (L0 stream_llm)")
    print("=" * 60)

    stream_messages = [UserMessage("一句话介绍上海")]
    print("Streaming: ", end="", flush=True)
    async for chunk in stream_llm(model, stream_messages):
        if chunk.reasoning_content:
            print(chunk.reasoning_content, end="", flush=True)
        if chunk.content:
            print(chunk.content, end="", flush=True)
    print()

    # Example 3: Agent with ZhipuAI
    print("\n" + "=" * 60)
    print("Example 3: Agent with ZhipuAI")
    print("=" * 60)

    agent = Agent(model="zhipuai:glm-4.7-flash")

    async for ev in stream(agent, "一句话简单介绍一下《红楼梦》"):
        if isinstance(ev, TextDeltaEvent):
            print(ev.delta, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
