# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: DeepSeek model demo — L0 ``agentica.llm`` and L2 ``Agent`` usage.

This example shows how to use DeepSeek models with SDK v2.
Requires: DEEPSEEK_API_KEY environment variable.
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Message, stream
from agentica.llm import complete, create_model
from agentica.run.events import ReasoningDeltaEvent, TextDeltaEvent


async def main():
    # Example 1: Direct L0 completion
    print("=" * 60)
    print("Example 1: Direct DeepSeek Model Usage (L0 complete)")
    print("=" * 60)

    model = create_model("deepseek:deepseek-v4-flash")
    print(f"Model: {model}")

    messages = [Message(role="user", content="一句话介绍北京")]
    response = await complete(model, messages)
    print(f"Response: {response.content}")

    # Example 2: Agent with DeepSeek
    print("\n" + "=" * 60)
    print("Example 2: Agent with DeepSeek")
    print("=" * 60)

    agent = Agent(
        model="deepseek:deepseek-v4-flash",
        instructions="You are a helpful assistant. Please respond in Chinese.",
    )

    async for ev in stream(agent, "什么是深度学习?"):
        if isinstance(ev, TextDeltaEvent):
            print(ev.delta, end="", flush=True)
    print()

    # Example 3: DeepSeek Reasoner (if available)
    print("\n" + "=" * 60)
    print("Example 3: DeepSeek Reasoner")
    print("=" * 60)

    try:
        agent_reasoner = Agent(
            model="deepseek:deepseek-reasoner",
            instructions="You are a reasoning assistant. Think step by step.",
        )
        async for ev in stream(agent_reasoner, "计算 15 * 23 + 47"):
            match ev:
                case ReasoningDeltaEvent(delta=text):
                    print(text, end="", flush=True)
                case TextDeltaEvent(delta=text):
                    print(text, end="", flush=True)
        print()
    except Exception as e:
        print(f"DeepSeek Reasoner not available: {e}")


if __name__ == "__main__":
    asyncio.run(main())
