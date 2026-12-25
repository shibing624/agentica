# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Multi-turn conversation demo - Demonstrates conversation history management

This example shows how to:
1. Run without history (stateless)
2. Enable conversation history on an Agent
3. Inspect accumulated conversation history
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, run


async def main():
    # Example 1: Without history (no context)
    print("=" * 60)
    print("Example 1: Without Conversation History")
    print("=" * 60)

    agent_no_history = Agent(
        model="openai:gpt-4o-mini",
        add_history_to_context=False,
    )

    print((await run(agent_no_history, "我叫张三，住在北京")).content)
    print((await run(agent_no_history, "我叫什么名字?")).content)  # Won't remember

    # Example 2: With history enabled
    print("\n" + "=" * 60)
    print("Example 2: With Conversation History")
    print("=" * 60)

    agent_with_history = Agent(
        model="openai:gpt-4o-mini",
        add_history_to_context=True,
    )

    print((await run(agent_with_history, "我叫李四，是一名软件工程师")).content)
    print((await run(agent_with_history, "我叫什么名字？做什么工作?")).content)

    # Example 3: Multi-turn with context
    print("\n" + "=" * 60)
    print("Example 3: Multi-turn Conversation")
    print("=" * 60)

    agent = Agent(
        model="openai:gpt-4o-mini",
        add_history_to_context=True,
        instructions="你是一个友好的助手，请记住用户告诉你的信息。",
    )

    response1 = await run(agent, "我最喜欢的颜色是蓝色")
    print(f"Turn 1: {response1.content}")

    response2 = await run(agent, "我喜欢吃川菜")
    print(f"Turn 2: {response2.content}")

    response3 = await run(agent, "总结一下你了解到的关于我的信息")
    print(f"Turn 3: {response3.content}")

    # Example 4: Check conversation history
    print("\n" + "=" * 60)
    print("Example 4: View Conversation History")
    print("=" * 60)

    messages = agent.working_memory.get_messages()
    print(f"Total messages in history: {len(messages)}")
    for msg in messages[-4:]:
        role = msg.get("role", "unknown")
        content = str(msg.get("content", ""))[:50]
        print(f"  [{role}]: {content}...")


if __name__ == "__main__":
    asyncio.run(main())
