# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Session Resume Demo — SDK v2 ``Session`` + ``JsonlSessionStore``.

Demonstrates:
1. Decoupling conversation history from ``Agent`` using ``Session``
2. Persisting sessions to JSONL on disk with ``JsonlSessionStore``
3. Resuming the same ``session_id`` across separate ``Agent`` instances
4. Compact boundary replay via ``session.log``

Usage:
    python examples/agent_patterns/12_session_resume.py
"""
import asyncio
import os
import sys
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Message, Session, run
from agentica.sessions import InMemorySessionStore, JsonlSessionStore


async def demo_in_memory_session():
    """Demo 1: Ephemeral in-memory Session (zero disk I/O)."""
    print("=" * 60)
    print("Demo 1: In-Memory Session (default InMemorySessionStore)")
    print("=" * 60)

    store = InMemorySessionStore()
    session = Session(session_id="ephemeral-demo", store=store)
    await session.append([
        Message(role="user", content="My name is Alice."),
        Message(role="assistant", content="Nice to meet you, Alice!"),
    ])
    loaded = await session.load()
    print(f"Stored {len(loaded)} messages in {session!r}")
    for msg in loaded:
        print(f"  [{msg.role}] {msg.content}")


async def demo_jsonl_compact_boundary(base_dir: str):
    """Demo 2: JsonlSessionStore + compact boundary (no API key required)."""
    print("\n" + "=" * 60)
    print("Demo 2: JsonlSessionStore + Compact Boundary")
    print("=" * 60)

    store = JsonlSessionStore(base_dir=base_dir)
    session = Session(session_id="compact-demo", store=store)

    await session.append([
        Message(role="user", content="Tell me about Python."),
        Message(role="assistant", content="Python is a versatile programming language..."),
        Message(role="user", content="What about async?"),
        Message(role="assistant", content="Python supports async/await since 3.5..."),
    ])
    print(f"Before compact: {session.log.entry_count()} entries in {session.log.path}")

    # Write a compact boundary (normally done by CompressionManager.auto_compact)
    session.log.append_compact_boundary("")

    await session.append([
        Message(role="user", content="Now tell me about type hints."),
        Message(role="assistant", content="Type hints were introduced in PEP 484..."),
    ])
    print(f"After compact:  {session.log.entry_count()} entries")

    # Resuming loads only messages after the last compact boundary
    resumed_session = Session(session_id="compact-demo", store=store)
    resumed = await resumed_session.load()
    print(f"Resumed messages: {len(resumed)}")
    for msg in resumed:
        print(f"  [{msg.role}] {msg.content}")


async def demo_resume_across_agents(base_dir: str):
    """Demo 3: Resume a JsonlSessionStore-backed Session across separate Agent instances."""
    print("\n" + "=" * 60)
    print("Demo 3: Resume Session Across Separate Agent Instances")
    print("=" * 60)

    store = JsonlSessionStore(base_dir=base_dir)
    session_id = "resume-demo"

    # Instance 1: Start conversation with explicit Session
    agent_v1 = Agent(name="agent-v1", model="openai:gpt-4o-mini")
    session_1 = Session(session_id=session_id, store=store)
    res1 = await run(agent_v1, "Remember this: the secret code is 42.", session=session_1)
    print(f"\n[Instance 1] Assistant: {res1.content}")

    # Instance 2: Brand-new Agent + Session pointing at the same session_id
    agent_v2 = Agent(name="agent-v2", model="openai:gpt-4o-mini")
    session_2 = Session(session_id=session_id, store=store)
    res2 = await run(agent_v2, "What is the secret code?", session=session_2)
    print(f"[Instance 2] Assistant: {res2.content}")

    print(f"\nJSONL log path: {session_2.log.path}")
    print(f"Total entries:  {session_2.log.entry_count()}")


async def main():
    await demo_in_memory_session()

    with tempfile.TemporaryDirectory(prefix="agentica-session-demo-") as tmpdir:
        await demo_jsonl_compact_boundary(tmpdir)

        if os.getenv("OPENAI_API_KEY"):
            await demo_resume_across_agents(tmpdir)
        else:
            print("\n[Skip Demo 3: Set OPENAI_API_KEY to run live LLM resume demo]")


if __name__ == "__main__":
    asyncio.run(main())
