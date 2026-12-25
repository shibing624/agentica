# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Interactive REPL demo using SDK v2 ``Session`` + ``stream_sync()``.

This example shows how to build a minimal multi-turn interactive REPL using
``Session`` and ``stream_sync()`` over typed ``Event`` instances.

For the full-featured CLI with tools, skills, and session management, use:
    from agentica.cli import main

Usage:
    python 08_cli_app.py

Type 'exit', 'quit', or 'bye' to exit.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Session, stream_sync
from agentica.run.events import TextDeltaEvent


def main():
    agent = Agent(
        model="openai:gpt-4o",
        description="You are a helpful assistant.",
    )
    session = Session()

    print("=" * 60)
    print("Agent CLI - Type your message and press Enter")
    print("Commands: exit, quit, bye - to exit")
    print("=" * 60)
    print()

    while True:
        try:
            user_input = input("😎 User: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input or user_input.lower() in {"exit", "quit", "bye"}:
            break
        print("🤖 Assistant: ", end="", flush=True)
        for ev in stream_sync(agent, user_input, session=session):
            if isinstance(ev, TextDeltaEvent):
                print(ev.delta, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    main()
