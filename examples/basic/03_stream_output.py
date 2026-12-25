# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Stream output demo — SDK v2 typed Event streaming.

Demonstrates:
    Example 1: ``stream()`` + ``match ev:`` over typed ``Event``s (recommended)
    Example 2: Reasoning + text deltas with ``stream()`` (e.g. deepseek-reasoner)
    Example 3: Sync typed streaming with ``stream_sync()``
    Example 4: Pretty terminal streaming with ``print_stream_sync`` / ``print_result``
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, RunOptions, run, stream, stream_sync, tool
from agentica.agent.printer import print_result
from agentica.run.events import (
    ReasoningDeltaEvent,
    RunFinishedEvent,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)


@tool(read_only=True, concurrency_safe=True)
def lookup_capital(country: str) -> str:
    """Return the capital city for a country."""
    capitals = {"China": "Beijing", "France": "Paris", "Japan": "Tokyo"}
    return capitals.get(country, f"Unknown capital for {country}")


async def demo_typed_stream():
    """Example 1: Async streaming with ``stream()`` + ``match ev:``."""
    print("=" * 60)
    print("Example 1: stream() + match Event (recommended)")
    print("=" * 60)

    agent = Agent(
        model="openai:gpt-4o-mini",
        tools=[lookup_capital],
        instructions="Use lookup_capital when asked about capitals.",
    )

    async for ev in stream(
        agent,
        "What is the capital of Japan? Answer in one sentence.",
        options=RunOptions(max_turns=5),
    ):
        match ev:
            case ToolCallStartEvent(name=name, args=args):
                print(f"\n[tool start] {name}({args})")
            case ToolCallEndEvent(name=name, result=result, elapsed_s=elapsed):
                print(f"[tool end]   {name} -> {result} ({elapsed:.2f}s)")
            case TextDeltaEvent(delta=text):
                print(text, end="", flush=True)
            case RunFinishedEvent(result=res, break_reason=reason):
                print(f"\n[finished] break_reason={reason}, content_len={len(res.content or '') if res else 0}")


async def demo_reasoning_stream():
    """Example 2: Streaming reasoning + text deltas."""
    print("\n" + "=" * 60)
    print("Example 2: Reasoning + Text Deltas with stream()")
    print("=" * 60)

    if not os.getenv("DEEPSEEK_API_KEY"):
        print("[Skipped: set DEEPSEEK_API_KEY to run deepseek-reasoner demo]")
        return

    agent = Agent(model="deepseek:deepseek-reasoner")
    reasoning_printed = False
    content_started = False

    async for ev in stream(agent, "9.18比9.01大吗"):
        match ev:
            case ReasoningDeltaEvent(delta=delta):
                if not reasoning_printed:
                    print("💭 Thinking:")
                    reasoning_printed = True
                print(delta, end="", flush=True)
            case TextDeltaEvent(delta=delta):
                if not content_started:
                    print("\n\n--- Final Response ---")
                    content_started = True
                print(delta, end="", flush=True)
    print()


def demo_sync_stream():
    """Example 3: Synchronous typed streaming with ``stream_sync()``."""
    print("\n" + "=" * 60)
    print("Example 3: Synchronous stream_sync()")
    print("=" * 60)

    agent = Agent(model="openai:gpt-4o-mini")
    print("Response: ", end="", flush=True)
    for ev in stream_sync(agent, "Say hi in one short sentence."):
        if isinstance(ev, TextDeltaEvent):
            print(ev.delta, end="", flush=True)
    print()


async def demo_non_streaming():
    """Example 4: Non-streaming ``run()`` with ``print_result()``."""
    print("\n" + "=" * 60)
    print("Example 4: Non-streaming run() + print_result()")
    print("=" * 60)

    agent = Agent(model="openai:gpt-4o-mini")
    result = await run(agent, "hi")
    print_result(result)


async def main():
    await demo_typed_stream()
    await demo_reasoning_stream()
    await demo_non_streaming()


if __name__ == "__main__":
    demo_sync_stream()
    asyncio.run(main())
