# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Agent with Built-in Tools usage examples

Agent + get_builtin_tools() provides:
- File tools: read_file, write_file, apply_patch, glob, grep
- Execute: execute shell commands
- Web tools: web_search, fetch_url
- Task tools: write_todos
- Subagent: task (launch subagents for parallel execution)
"""
import sys
import os
import asyncio

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent
from agentica.model.openai.chat import OpenAIChat
from agentica.tools.builtin import get_builtin_tools
from agentica.agent.config import ToolConfig, PromptConfig
from agentica.agent.printer import print_result, print_stream


async def basic_example():
    """Basic example: Create Agent with built-in tools."""
    print("=" * 60)
    print("Basic Example: Agent with Built-in Tools")
    print("=" * 60)

    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        tools=get_builtin_tools(),
        prompt_config=PromptConfig(enable_agentic_prompt=True),
    )

    print(f"Total tools: {len(agent.tools)}")

    await print_stream(agent.run_stream('List all Python files in the current directory'), show_tool_calls=True)


async def selective_tools_example():
    """Example: Select specific built-in tools."""
    print("\n" + "=" * 60)
    print("Example: Selective Built-in Tools")
    print("=" * 60)

    # Only include file tools and web search (no execute, no todos, no task)
    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        name="SafeExplorer",
        description="Read-only file explorer",
        tools=get_builtin_tools(
            include_execute=False,
            include_web_search=False,
            include_todos=False,
            include_task=False,
        ),
    )

    print(f"Tools: {[t.name for t in agent.tools]}")


async def add_custom_tools_example():
    """Example: Add custom tools alongside built-in tools."""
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
        model=OpenAIChat(id="gpt-4o"),
        name="Assistant",
        tools=get_builtin_tools() + [multiply, weather],
    )

    print(f"Total tools: {len(agent.tools)}")

    print_result(await agent.run("What is 123 * 456? What's the weather in Tokyo?"))


async def web_research_example():
    """Example: Web research with Agent."""
    print("\n" + "=" * 60)
    print("Example: Web Research")
    print("=" * 60)

    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        tools=get_builtin_tools(include_todos=False),
    )

    print_result(await agent.run('Research the latest developments in AI agents in 2025'), show_tool_calls=True)


async def full_config_example():
    """Example: Full configuration with memory and workspace."""
    print("\n" + "=" * 60)
    print("Example: Full Configuration")
    print("=" * 60)

    work_dir = "."
    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        name="FullAgent",
        description="Full-featured Agent with built-in tools",
        work_dir=work_dir,
        tools=get_builtin_tools(work_dir=work_dir),
        add_history_to_context=True,
        num_history_turns=4,
        tool_config=ToolConfig(tool_call_limit=40),
        prompt_config=PromptConfig(markdown=True, enable_agentic_prompt=True),
        debug=True,
    )

    print(f"Tools count: {len(agent.tools)}")

    print_result(await agent.run('List current directory files'))


async def parallel_subagent_example():
    """Example: Using subagents for parallel execution."""
    print("\n" + "=" * 60)
    print("Example: Parallel Subagents")
    print("=" * 60)

    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        tools=get_builtin_tools(include_todos=False),
    )

    # The model can launch multiple subagents in parallel
    print_result(await agent.run('I need you to do three things in parallel:\n        1. Use explore subagent to find all .py files in examples/\n        2. Use research subagent to search for "LLM agents 2025"\n        3. Use code subagent to create a simple hello.py file\n\n        Launch all three at once using the task tool.'), show_tool_calls=True)


if __name__ == '__main__':
    # Run basic example
    asyncio.run(basic_example())
    # asyncio.run(selective_tools_example())
    # asyncio.run(add_custom_tools_example())
    # asyncio.run(web_research_example())
    # asyncio.run(full_config_example())
    # asyncio.run(parallel_subagent_example())
