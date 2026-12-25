# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Deep Agent Demo — interactive demo of ``agentica.presets.deep_agent()``.
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import stream
from agentica.agent.config import ExperienceConfig, SkillUpgradeConfig
from agentica.presets import deep_agent
from agentica.run.events import (
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
)


async def main():
    """Run ``deep_agent()`` interactively to demonstrate full capabilities."""
    print("=" * 60)
    print("Deep Agent Demo")
    print("=" * 60)

    # Turn on the experience -> SKILL.md upgrade pipeline.
    experience_config = ExperienceConfig(
        capture_tool_errors=True,
        capture_user_corrections=True,
        capture_success_patterns=False,
        skill_upgrade=SkillUpgradeConfig(
            mode="shadow",
            min_repeat_count=3,
            min_tier="hot",
            min_success_applications=1,
        ),
    )
    agent = deep_agent(
        debug=True,
        experience_config=experience_config,
    )
    print(f"Model: {agent.model.id}")
    print(f"Tools: {len(agent.get_tools() or [])} loaded")
    while True:
        query = input("Enter your query: ")
        if query.lower() in ["exit", "quit", "bye"]:
            break
        async for ev in stream(agent, query):
            match ev:
                case ReasoningDeltaEvent(delta=delta):
                    print(delta, end="", flush=True)
                case ToolCallStartEvent(name=name, args=args):
                    print(f"\n[tool] {name}({args})")
                case ToolCallEndEvent(name=name):
                    print(f"[done] {name}")
                case TextDeltaEvent(delta=delta):
                    print(delta, end="", flush=True)
        print()

    print("Goodbye!")


if __name__ == "__main__":
    asyncio.run(main())
