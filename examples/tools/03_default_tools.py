# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Built-in toolsets + contrib tools overview.

This example shows how to combine SDK v2 toolsets with optional contrib tools:
1. ``ShellToolset`` - Execute shell commands
2. ``JinaTool`` (from ``agentica_contrib_tools``) - Web content reading
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, run
from agentica.agent.config import PromptConfig
from agentica.agent.printer import print_result
from agentica.toolsets import ShellToolset

try:
    from agentica_contrib_tools import JinaTool
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Install optional contrib tools: pip install agentica-contrib-tools"
    ) from exc


async def main():
    agent = Agent(
        model="openai:gpt-4o-mini",
        tools=[
            ShellToolset(),
            JinaTool(),
        ],
        prompt_config=PromptConfig(add_datetime_to_instructions=True),
    )

    print("\n" + "=" * 60)
    print("Example: Execute")
    print("=" * 60)
    print_result(await run(agent, "列出当前目录下的文件"))

    print("\n" + "=" * 60)
    print("Example: Jina Tool (Web Reading)")
    print("=" * 60)
    print_result(await run(agent, "读取 https://httpbin.org/get 的内容摘要"))


if __name__ == "__main__":
    asyncio.run(main())
