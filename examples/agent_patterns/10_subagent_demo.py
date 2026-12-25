# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Subagent Demo - Demonstrates read-only subagent delegation via SubagentToolset.

This example shows how to use the subagent system to:
1. Spawn explore subagents for codebase exploration (read-only)
2. Spawn research subagents for web research
3. Register a runtime-only custom subagent
4. Use parallel subagent execution for independent tasks

Built-in Subagent Types:
- explore: Read-only codebase explorer (fast, low context usage)
- research: Web search and document analysis
- code: Read-only code flow explanation
- review: Correctness and readiness judgement (main model tier)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, run_sync
from agentica.subagents import (
    SubagentRegistry,
    get_available_subagent_types,
    get_custom_subagent_configs,
    get_subagent_config,
    register_custom_subagent,
)
from agentica.toolsets import FileToolset, ShellToolset, SubagentToolset, WebToolset


def show_available_subagent_types():
    """Display available subagent types and their capabilities."""
    print("=" * 60)
    print("Available Subagent Types")
    print("=" * 60)

    for st in get_available_subagent_types():
        print(f"\n[{st['type']}] {st['name']} ({st['source']})")
        print(f"  {st['description'][:100]}...")
    print()


def demo_custom_subagent():
    """Demo: Registering and using a custom subagent type."""
    print("\n" + "=" * 60)
    print("Demo 1: Custom Subagent Registration")
    print("=" * 60)

    register_custom_subagent(
        name="data-finder",
        description="Locates data definitions and reports how they flow through the code",
        system_prompt="""You are a read-only data flow explorer.
Locate schemas, transformations, and consumers. Report facts with path:line references.
Do not edit files or make correctness verdicts.""",
        allowed_tools=["read_file", "glob", "grep"],
        tool_call_limit=10,
    )

    print("\nAfter registration, available subagent types:")
    for st in get_available_subagent_types():
        print(f"  - {st['type']}: {st['name']} ({st['source']})")

    custom_configs = get_custom_subagent_configs()
    print(f"\nCustom subagent configs registered: {list(custom_configs.keys())}")


def demo_explore_subagent():
    """Demo: Using explore subagent for codebase exploration."""
    print("\n" + "=" * 60)
    print("Demo 2: Explore Subagent (Codebase Exploration)")
    print("=" * 60)

    config = get_subagent_config("explore")
    print("\nExplore Agent Config:")
    print(f"  - Allowed tools: {config.allowed_tools}")
    print(f"  - Tool call limit: {config.tool_call_limit}")
    print(f"  - Can spawn subagents: {config.can_spawn_subagents}")

    work_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    agent = Agent(
        model="openai:gpt-4o",
        name="Explorer",
        tools=[FileToolset(work_dir=work_dir), ShellToolset(work_dir=work_dir), SubagentToolset()],
        work_dir=work_dir,
    )

    query = """Use the task tool with subagent_type='explore' to find all Python files
    in the agentica/toolsets directory and summarize what toolsets are available."""

    print(f"\nUser Query: {query}")
    print("\nAgent Response:")
    response = run_sync(agent, query)
    print(response.content if response else "No response")


def demo_parallel_subagents():
    """Demo: Using multiple subagents in parallel."""
    print("\n" + "=" * 60)
    print("Demo 3: Parallel Subagent Execution")
    print("=" * 60)

    work_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    agent = Agent(
        model="openai:gpt-4o",
        name="Coordinator",
        tools=[FileToolset(work_dir=work_dir), ShellToolset(work_dir=work_dir), SubagentToolset()],
        work_dir=work_dir,
    )

    query = """I need to understand this project better. Please launch explore subagents
    IN PARALLEL (multiple task tool calls in one response) to:

    1. Find and summarize the main Agent class structure
    2. List all available toolsets in agentica/toolsets
    3. Find how the memory system works

    After getting results from all subagents, synthesize the findings into a brief summary."""

    print(f"\nUser Query: {query}")
    print("\nAgent Response:")
    response = run_sync(agent, query)
    print(response.content if response else "No response")


def demo_research_subagent():
    """Demo: Using research subagent for web research."""
    print("\n" + "=" * 60)
    print("Demo 4: Research Subagent (Web Research)")
    print("=" * 60)

    config = get_subagent_config("research")
    print("\nResearch Agent Config:")
    print(f"  - Allowed tools: {config.allowed_tools}")
    print(f"  - Tool call limit: {config.tool_call_limit}")

    agent = Agent(
        model="openai:gpt-4o",
        name="Researcher",
        tools=[WebToolset(), SubagentToolset()],
    )

    query = """Use the task tool with subagent_type='research' to find information about
    the latest developments in AI agent frameworks.
    Return a brief summary of the top 3 frameworks and their key features."""

    print(f"\nUser Query: {query}")
    print("\nAgent Response:")
    response = run_sync(agent, query)
    print(response.content if response else "No response")


def demo_subagent_registry():
    """Demo: Using SubagentRegistry to track subagent runs."""
    print("\n" + "=" * 60)
    print("Demo 5: Subagent Registry")
    print("=" * 60)

    registry = SubagentRegistry()

    all_runs = list(registry._runs.values())
    print(f"\nTotal subagent runs tracked: {len(all_runs)}")

    if all_runs:
        print("\nRecent runs:")
        for item in all_runs[-5:]:
            status_icon = "[OK]" if item.status == "completed" else "[ERR]" if item.status == "error" else "[...]"
            print(f"  {status_icon} [{item.subagent_type.value}] {item.task_label}")
            print(f"       Status: {item.status}, Started: {item.started_at.strftime('%H:%M:%S')}")

    cleaned = registry.cleanup_completed(max_age_seconds=3600)
    print(f"\nCleaned up {cleaned} old runs")


def main():
    """Run all demos."""
    show_available_subagent_types()
    demo_custom_subagent()

    print("\n" + "=" * 60)
    print("Running Subagent Demos")
    print("=" * 60)

    demo_explore_subagent()
    demo_parallel_subagents()
    demo_research_subagent()
    demo_subagent_registry()

    print("\n" + "=" * 60)
    print("All demos completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
