# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Stream output demo — sync first, async further down.

▶ Sync (recommended starting point):
    Example 1: print_stream_sync(agent.run_stream_sync("...")) # one-liner pretty print
    Example 2: for chunk in agent.run_stream_sync("..."):     # manual iteration

▶ Async (use inside an event loop):
    Example 3: await print_stream(agent.run_stream("..."))
    Example 4: async for chunk in agent.run_stream("...")
    Example 5: await agent.run("...")  # non-streaming
"""
import sys
import os
import asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, create_model
from agentica.agent.printer import print_stream, print_stream_sync
from agentica.model.openai.chat import OpenAIChat

# Example 1: Simple streaming with print_stream_sync
print("=" * 60)
print("Example 1: Streaming with print_stream_sync")
print("=" * 60)

agent = Agent(
    model=OpenAIChat(id="gpt-4o-mini"),
)

print_stream_sync(agent.run_stream_sync("hi"))

# Example 2: Manual streaming iteration (sync)
print("\n" + "=" * 60)
print("Example 2: Manual Streaming Iteration (sync)")
print("=" * 60)

print("Response: ", end="")
for chunk in agent.run_stream_sync("hi"):
    if chunk.content:
        print(chunk.content, end="", flush=True)
print()

# Example 3: Async streaming with print_stream
print("\n" + "=" * 60)
print("Example 3: Async Streaming with print_stream")
print("=" * 60)


async def async_print_demo():
    agent = Agent(
        model=OpenAIChat(id="gpt-4o-mini"),
    )
    
    # Use print_stream for async streaming output
    await print_stream(agent.run_stream("hi"))


asyncio.run(async_print_demo())

# Example 4: Async streaming with run_stream (recommended)
print("\n" + "=" * 60)
print("Example 4: Async Streaming with run_stream (recommended)")
print("=" * 60)


async def async_stream_demo():
    agent = Agent(
        model=create_model('deepseek:deepseek-reasoner'),
    )
    
    # Use run_stream for async streaming - this is the recommended way
    # run_stream is an async generator, can be used directly with async for
    reasoning_printed = False
    content_started = False
    async for chunk in agent.run_stream("9.18比9.01大吗"):
        # Stream reasoning content (thinking process)
        if chunk.reasoning_content:
            if not reasoning_printed:
                print("💭 Thinking:")
                reasoning_printed = True
            print(chunk.reasoning_content, end="", flush=True)
        # Stream final content
        if chunk.content:
            if not content_started:
                print("\n\n--- Final Response ---")
                content_started = True
            print(chunk.content, end="", flush=True)
    print()

asyncio.run(async_stream_demo())

# Example 5: Async non-streaming with run
print("\n" + "=" * 60)
print("Example 5: Async Non-Streaming with run")
print("=" * 60)


async def async_run_demo():
    agent = Agent(
        model=OpenAIChat(id="gpt-4o-mini"),
    )
    
    # Use run without streaming - returns a single RunResponse
    response = await agent.run("hi")
    print(f"Response: {response.content}")


asyncio.run(async_run_demo())
