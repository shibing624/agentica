# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Stateless ``agent_loop()`` + ``transform_messages`` and turn-by-turn ``iter_run()``.

Demonstrates two low-level SDK v2 execution primitives:
1. ``agent_loop()`` — stateless ReAct loop directly over a model spec, message list,
   and tools, with ``transform_messages`` applied before every LLM call (zero disk I/O).
2. ``iter_run()`` — async context manager yielding ``TurnStep`` objects so callers can
   inspect, steer (``step.inject_message()``), or stop (``step.cancel()``) turn-by-turn.
"""
import asyncio
import os
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Message, RunOptions, TurnStep, agent_loop, iter_run, tool
from agentica.run.events import (
    RunFinishedEvent,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)


@tool(read_only=True, concurrency_safe=True)
def multiply(a: int, b: int) -> str:
    """Multiply two integers."""
    return str(a * b)


def keep_recent_messages(messages: List[Message], max_keep: int = 20) -> List[Message]:
    """Preserve the system message (if any) and keep only the latest messages."""
    if len(messages) <= max_keep:
        return messages
    if messages and messages[0].role == "system":
        return [messages[0], *messages[-(max_keep - 1):]]
    return messages[-max_keep:]


def build_step_agent() -> Agent:
    """Construct the Agent used in the ``iter_run()`` demo (safe to call without network)."""
    return Agent(
        model="openai:gpt-4o-mini",
        name="StepAgent",
        tools=[multiply],
        instructions="Always use the multiply tool for arithmetic. Keep answers brief.",
    )


async def demo_agent_loop() -> None:
    """Demo 1: Stateless ``agent_loop()`` with ``transform_messages``."""
    print("=" * 60)
    print("Demo 1: Stateless agent_loop() + transform_messages")
    print("=" * 60)

    messages = [Message(role="user", content="Compute 17 * 29 using the multiply tool.")]

    async for ev in agent_loop(
        "openai:gpt-4o-mini",
        messages,
        tools=[multiply],
        system="You are a concise math assistant.",
        transform_messages=lambda ms: keep_recent_messages(ms, max_keep=20),
        max_turns=8,
    ):
        match ev:
            case ToolCallStartEvent(name=name, args=args):
                print(f"\n[tool start] {name}({args})")
            case ToolCallEndEvent(name=name, result=result):
                print(f"[tool end]   {name} -> {result}")
            case TextDeltaEvent(delta=text):
                print(text, end="", flush=True)
            case RunFinishedEvent(result=res, break_reason=reason):
                print(f"\n[done] break_reason={reason}, messages={len(res.messages) if res else 0}")


async def demo_iter_run() -> None:
    """Demo 2: Turn-by-turn stepping with ``iter_run()`` and ``TurnStep``."""
    print("\n" + "=" * 60)
    print("Demo 2: Turn-by-turn iter_run() + TurnStep")
    print("=" * 60)

    agent = build_step_agent()

    async with iter_run(
        agent,
        "Compute 12 * 13, then explain the result in one sentence.",
        options=RunOptions(max_turns=5),
    ) as steps:
        step: TurnStep
        async for step in steps:
            print(
                f"  [step {step.step_index}] is_final={step.is_final} "
                f"tool_calls={[tc.tool_name for tc in step.tool_calls]}"
            )
            if step.step_index == 1 and not step.is_final:
                # Steer the agent before the next LLM call
                step.inject_message("Keep your final explanation under 15 words.")
            if step.is_final and step.result is not None:
                print(f"  [final] {step.result.content}")


async def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY to execute live LLM calls.")
        agent = build_step_agent()
        print(f"Constructed {agent.name} with model={agent.model.id} (dry check OK).")
        return

    await demo_agent_loop()
    await demo_iter_run()


if __name__ == "__main__":
    asyncio.run(main())
