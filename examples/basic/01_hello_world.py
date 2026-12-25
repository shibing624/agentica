# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Hello World — the simplest Agentica SDK v2 Agent example.

Two ways to run an Agent. Pick whichever matches your code style.

▶ Async (default, recommended inside an asyncio event loop or for parallel runs):
      result = await run(agent, "...")

▶ Sync (for scripts / Jupyter / non-async entrypoints):
      result = run_sync(agent, "...")
   No asyncio knowledge required. Internally Agentica still runs the
   tool loop concurrently — ``run_sync`` just hides the event loop.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, run, run_sync


def sync_demo():
    """Sync style — no asyncio, no await."""
    agent = Agent(model="openai:gpt-4o-mini")
    result = run_sync(agent, "一句话介绍北京")
    print("[sync]", result.content)


async def async_demo():
    """Async style — for code that already lives inside an event loop."""
    agent = Agent(model="openai:gpt-4o-mini")
    result = await run(agent, "一句话介绍上海")
    print("[async]", result.content)


if __name__ == "__main__":
    sync_demo()
    asyncio.run(async_demo())
