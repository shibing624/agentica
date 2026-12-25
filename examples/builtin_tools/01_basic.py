# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Agent with SDK v2 Toolsets usage examples.

``agentica.toolsets`` provides semantic, composable toolsets:
- ``FileToolset``: read_file, write_file, apply_patch, glob, grep
- ``ShellToolset``: execute shell commands
- ``WebToolset``: web_search, fetch_url
- ``TodoToolset``: write_todos
- ``SubagentToolset``: task (launch subagents for parallel execution)
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, run, stream
from agentica.agent.config import PromptConfig, ToolConfig
from agentica.agent.printer import print_result
from agentica.run.events import TextDeltaEvent, ToolCallEndEvent, ToolCallStartEvent
from agentica.toolsets import (
    FileToolset,
    ShellToolset,
    SubagentToolset,
    TodoToolset,
    WebToolset,
)


def _all_toolsets(work_dir: str | None = None):
    return [
        FileToolset(work_dir=work_dir),
        ShellToolset(work_dir=work_dir),
        WebToolset(),
        TodoToolset(),
        SubagentToolset(),
    ]


async def basic_example():
    """Basic example: Create Agent with standard toolsets."""
    print("=" * 60)
    print("Basic Example: Agent with Built-in Toolsets")
    print("=" * 60)

    agent = Agent(
        model="openai:gpt-4o",
        tools=_all_toolsets(),
        prompt_config=PromptConfig(enable_agentic_prompt=True),
    )

    print(f"Total toolsets: {len(agent.tools)}")

    async for ev in stream(agent, "List all Python files in the current directory"):
        match ev:
            case ToolCallStartEvent(name=name, args=args):
                print(f"\n[tool] {name}({args})")
            case ToolCallEndEvent(name=name):
                print(f"[done] {name}")
            case TextDeltaEvent(delta=text):
                print(text, end="", flush=True)
    print()


async def selective_tools_example():
    """Example: Select specific toolsets."""
    print("\n" + "=" * 60)
    print("Example: Selective Toolsets")
    print("=" * 60)

    # Only include file toolset (no shell, no web, no todos, no subagent)
    agent = Agent(
        model="openai:gpt-4o",
        name="SafeExplorer",
        description="Read-only file explorer",
        tools=[FileToolset()],
    )

    print(f"Toolsets: {[t.name for t in agent.tools]}")


async def add_custom_tools_example():
    """Example: Add custom tools alongside built-in toolsets."""
    print("\n" + "=" * 60)
    print("Example: Add Custom Tools")
    print("=" * 60)

    def multiply(a: float, b: float) -> str:
        """Multiply two numbers."""
        return str(a * b)

    def weather(city: str) -> str:
        """Get weather for a city."""
        return f"Weather in {city}: Sunny, 25°C"

    agent = Agent(
        model="openai:gpt-4o",
        name="Assistant",
        tools=_all_toolsets() + [multiply, weather],
    )

    print(f"Total tools: {len(agent.tools)}")

    print_result(await run(agent, "What is 123 * 456? What's the weather in Tokyo?"))


async def web_research_example():
    """Example: Web research with Agent."""
    print("\n" + "=" * 60)
    print("Example: Web Research")
    print("=" * 60)

    agent = Agent(
        model="openai:gpt-4o",
        tools=[FileToolset(), ShellToolset(), WebToolset(), SubagentToolset()],
    )

    print_result(
        await run(agent, "Research the latest developments in AI agents in 2025"),
        show_tool_calls=True,
    )


async def full_config_example():
    """Example: Full configuration with toolsets and history."""
    print("\n" + "=" * 60)
    print("Example: Full Configuration")
    print("=" * 60)

    work_dir = "."
    agent = Agent(
        model="openai:gpt-4o",
        name="FullAgent",
        description="Full-featured Agent with built-in toolsets",
        work_dir=work_dir,
        tools=_all_toolsets(work_dir=work_dir),
        add_history_to_context=True,
        num_history_turns=4,
        tool_config=ToolConfig(tool_call_limit=40),
        prompt_config=PromptConfig(markdown=True, enable_agentic_prompt=True),
        debug=True,
    )

    print(f"Toolsets count: {len(agent.tools)}")

    print_result(await run(agent, "List current directory files"))


async def parallel_subagent_example():
    """Example: Using SubagentToolset for parallel execution."""
    print("\n" + "=" * 60)
    print("Example: Parallel Subagents")
    print("=" * 60)

    agent = Agent(
        model="openai:gpt-4o",
        tools=[FileToolset(), ShellToolset(), WebToolset(), SubagentToolset()],
    )

    print_result(
        await run(
            agent,
            'I need you to do three things in parallel:\n'
            '1. Use explore subagent to find all .py files in examples/\n'
            '2. Use research subagent to search for "LLM agents 2025"\n'
            '3. Use code subagent to explain how examples/basic/01_hello_world.py works\n\n'
            'Launch all three at once using the task tool.',
        ),
        show_tool_calls=True,
    )


if __name__ == "__main__":
    asyncio.run(basic_example())
    # asyncio.run(selective_tools_example())
    # asyncio.run(add_custom_tools_example())
    # asyncio.run(web_research_example())
    # asyncio.run(full_config_example())
    # asyncio.run(parallel_subagent_example())
