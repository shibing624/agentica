# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: File operations demo - Demonstrates ``ShellToolset`` and ``FileToolset``.

This example shows how to use file operation toolsets:
1. ``ShellToolset`` - Shell command execution
2. ``FileToolset`` - File reading, writing, searching, and editing with apply_patch
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, run
from agentica.agent.printer import print_result
from agentica.toolsets import FileToolset, ShellToolset


async def main():
    agent = Agent(
        model="openai:gpt-4o",
        tools=[ShellToolset(), FileToolset()],
    )

    print("=" * 60)
    print("Example 1: List Files")
    print("=" * 60)
    print_result(await run(agent, "列出当前目录下的所有Python文件"))

    print("\n" + "=" * 60)
    print("Example 2: Read File")
    print("=" * 60)
    print_result(await run(agent, "读取当前目录下README.md的前10行"))

    print("\n" + "=" * 60)
    print("Example 3: Create and Edit File")
    print("=" * 60)
    print_result(await run(agent, "在outputs目录下创建一个test_hello.py文件，内容是打印Hello World，然后用patch工具添加一行打印当前时间的代码"))

    print("\n" + "=" * 60)
    print("Cleanup")
    print("=" * 60)
    print_result(await run(agent, "删除outputs/test_hello.py文件"))


if __name__ == "__main__":
    asyncio.run(main())
