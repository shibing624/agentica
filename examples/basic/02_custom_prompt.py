# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Custom prompt demo - Demonstrates how to customize system prompt and user messages

This example shows:
1. Custom system prompt (instructions)
2. Custom user messages with message list input
3. Agent description and multi-line instructions
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, create_model, run, stream
from agentica.run.events import TextDeltaEvent


async def _print_text_stream(agent: Agent, message: str) -> None:
    async for ev in stream(agent, message):
        if isinstance(ev, TextDeltaEvent):
            print(ev.delta, end="", flush=True)
    print()


async def main():
    # Example 1: Custom system prompt using instructions
    print("=" * 60)
    print("Example 1: Custom System Prompt")
    print("=" * 60)

    agent = Agent(
        model="openai:gpt-4o-mini",
        instructions="你是一个专业的中国历史专家，请用简洁的语言回答问题。",
        debug=True,
    )

    await _print_text_stream(agent, "介绍一下唐朝")

    # Example 2: Custom user messages with message list input
    print("\n" + "=" * 60)
    print("Example 2: Message List Input")
    print("=" * 60)

    agent2 = Agent(
        model=create_model("openai:gpt-4o-mini", stop="</answer>"),
        debug=True,
    )

    response = await run(
        agent2,
        messages=[
            {"role": "user", "content": "What is the color of a banana? Provide your answer in the xml tag <answer>."},
            {"role": "assistant", "content": "<answer>"},
        ],
    )
    print(response.content)

    # Example 3: Using description for agent persona
    print("\n" + "=" * 60)
    print("Example 3: Agent with Description")
    print("=" * 60)

    agent3 = Agent(
        model="openai:gpt-4o-mini",
        description="You are a helpful coding assistant specialized in Python.",
        instructions=[
            "Always provide code examples when explaining concepts.",
            "Use clear variable names and add comments.",
        ],
    )

    await _print_text_stream(agent3, "如何用Python实现快速排序?")


if __name__ == "__main__":
    asyncio.run(main())
