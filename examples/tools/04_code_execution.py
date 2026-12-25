# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Code execution demo - Demonstrates code tools.

This example shows how to use code tools:
1. ``ShellToolset`` - Execute shell commands
2. ``CodeTool`` (from ``agentica_contrib_tools``) - Code analysis and quality checking
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, run
from agentica.agent.printer import print_result
from agentica.toolsets import ShellToolset

try:
    from agentica_contrib_tools import CodeTool
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Install optional contrib tools: pip install agentica-contrib-tools"
    ) from exc


async def main():
    print("=" * 60)
    print("Example 1: Execute")
    print("=" * 60)

    agent = Agent(
        model="openai:gpt-4o",
        tools=[ShellToolset()],
        instructions=[
            "You are an expert programmer.",
            "When asked to solve problems, write Python code and use execute to run it.",
        ],
    )

    print_result(await run(agent, "用python计算斐波那契数列的前20个数，直接用shell执行python -c命令"))

    print("\n" + "=" * 60)
    print("Example 2: Code Analysis")
    print("=" * 60)

    agent2 = Agent(
        model="openai:gpt-4o",
        tools=[CodeTool()],
    )

    print_result(await run(agent2, "分析当前目录下的 setup.py 文件结构"))


if __name__ == "__main__":
    asyncio.run(main())
