# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Agent File Operations Demo

This example demonstrates Agent's built-in file system capabilities:
- read_file: Read file contents
- write_file: Write to files
- apply_patch: Edit existing files
- glob: Find files by pattern
- grep: Search file contents
"""
import sys
import os
import asyncio
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent
from agentica.model.openai.chat import OpenAIChat
from agentica.tools.builtin import get_builtin_tools


async def file_listing_demo():
    """Demo: List files and directories."""
    print("=" * 60)
    print("Demo 1: File Listing (ls)")
    print("=" * 60)

    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        name="FileExplorer",
        tools=get_builtin_tools(include_file_tools=True),
    )

    response = await agent.run("List all Python files in the current directory")
    print(f"\nResponse:\n{response.content}")


async def file_read_write_demo():
    """Demo: Read and write files."""
    print("\n" + "=" * 60)
    print("Demo 2: Read and Write Files")
    print("=" * 60)

    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        name="FileManager",
        tools=get_builtin_tools(include_file_tools=True),
    )

    tmpdir = './tmp/'
    test_file = os.path.join(tmpdir, "test.txt")

    response = await agent.run(
        f"Create a file at {test_file} with the content: 'Hello, Agent!'"
    )
    print(f"\nWrite Response:\n{response.content}")

    response = await agent.run(f"Read the contents of {test_file}")
    print(f"\nRead Response:\n{response.content}")


async def file_search_demo():
    """Demo: Search files with glob and grep."""
    print("\n" + "=" * 60)
    print("Demo 3: File Search (glob and grep)")
    print("=" * 60)

    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        name="FileSearcher",
        tools=get_builtin_tools(include_file_tools=True),
    )

    response = await agent.run(
        "Find all Python files in the current directory that contain the word 'import'"
    )
    print(f"\nSearch Response:\n{response.content}")


async def file_edit_demo():
    """Demo: Edit existing files."""
    print("\n" + "=" * 60)
    print("Demo 4: Edit Files")
    print("=" * 60)

    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        tools=get_builtin_tools(include_file_tools=True),
    )

    tmpdir = './tmp/'
    test_file = os.path.join(tmpdir, "config.py")

    with open(test_file, "w") as f:
        f.write("""# Configuration file
DEBUG = False
VERSION = "1.0.0"
MAX_RETRIES = 3
""")

    print(f"Created test file: {test_file}")

    response = await agent.run(
        f"Edit the file {test_file} to change DEBUG from False to True"
    )
    print(f"\nEdit Response:\n{response.content}")

    with open(test_file, "r") as f:
        print(f"\nFile contents after edit:\n{f.read()}")


if __name__ == "__main__":
    asyncio.run(file_listing_demo())
    asyncio.run(file_read_write_demo())
    asyncio.run(file_search_demo())
    asyncio.run(file_edit_demo())
