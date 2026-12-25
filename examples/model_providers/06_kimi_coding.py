# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Kimi for Coding model demo with extended thinking via ``agentica.llm.KimiModel``.

Kimi for Coding uses Anthropic Claude API protocol.
Set KIMI_API_KEY environment variable before running.

Usage:
    export KIMI_API_KEY=your_kimi_api_key
    python 06_kimi_coding.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, stream_sync
from agentica.llm import KimiModel
from agentica.run.events import ReasoningDeltaEvent, TextDeltaEvent


def _print_stream(agent: Agent, prompt: str) -> None:
    for ev in stream_sync(agent, prompt):
        match ev:
            case ReasoningDeltaEvent(delta=text):
                print(text, end="", flush=True)
            case TextDeltaEvent(delta=text):
                print(text, end="", flush=True)
    print()


if __name__ == "__main__":
    # Part 1: Basic streaming output
    print("=" * 60)
    print("Part 1: Basic streaming output")
    print("=" * 60)

    agent = Agent(model=KimiModel(model="k2p5"))
    _print_stream(agent, "write a quick sort in Python")

    # Part 2: Enable extended thinking (Anthropic-compatible thinking protocol)
    print("\n" + "=" * 60)
    print("Part 2: Extended thinking enabled")
    print("=" * 60)

    agent_thinking = Agent(
        model=KimiModel(
            model="k2p5",
            max_tokens=16000,
            thinking={"type": "enabled", "budget_tokens": 8000},
        ),
    )
    _print_stream(agent_thinking, "Prove that there are infinitely many prime numbers")
