# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: SDK v2 Presets Demo — ``coding_agent``, ``workspace_agent``, and ``deep_agent``.

Demonstrates the three Layer-3 factories from ``agentica.presets``:
1. ``coding_agent()``: coding harness composed from ``FileToolset``, ``ShellToolset``,
   ``TodoToolset``, ``WebToolset``, ``VisionToolset``, ``SubagentToolset``, ``SkillToolset``,
   plus ``CompactionMiddleware``, ``PermissionMiddleware``, ``GitSnapshotMiddleware``.
2. ``workspace_agent()``: lightweight personal-assistant preset with ``MemoryToolset``
   and ``MemoryMiddleware`` (no filesystem write or shell execution by default).
3. ``deep_agent()``: full-product-parity ``DeepAgent`` factory.
"""
import asyncio
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Middleware, RunOptions, run
from agentica.presets import coding_agent, deep_agent, workspace_agent
from agentica.sandbox import SandboxPolicy


class SimpleAudit(Middleware):
    """Minimal audit middleware passed via ``extra_middleware=``."""

    async def wrap_tool_call(self, state, request, call_next):
        print(f"  [audit] {request.name}({request.args})")
        return await call_next(request)


def build_presets(work_dir: str, workspace_dir: str) -> dict[str, Agent]:
    """Construct all three presets cleanly (safe to call without network)."""
    policy = SandboxPolicy.workspace_write(
        writable_dirs=[work_dir],
        max_execution_time=60,
    )

    coder = coding_agent(
        model="openai:gpt-4o-mini",
        work_dir=work_dir,
        permission="auto",
        sandbox_policy=policy,
        extra_middleware=[SimpleAudit()],
    )

    assistant = workspace_agent(
        model="openai:gpt-4o-mini",
        workspace=workspace_dir,
        include_web=False,
        auto_extract=False,
    )

    deep = deep_agent(
        model="openai:gpt-4o-mini",
        work_dir=work_dir,
        workspace=workspace_dir,
        permission="auto",
    )

    return {
        "coding_agent": coder,
        "workspace_agent": assistant,
        "deep_agent": deep,
    }


async def main() -> None:
    with tempfile.TemporaryDirectory(prefix="agentica-presets-demo-") as tmpdir:
        work_dir = os.path.join(tmpdir, "repo")
        workspace_dir = os.path.join(tmpdir, "workspace")
        os.makedirs(work_dir, exist_ok=True)
        os.makedirs(workspace_dir, exist_ok=True)

        presets = build_presets(work_dir=work_dir, workspace_dir=workspace_dir)
        for label, agent in presets.items():
            tool_names = [t.name for t in (agent.tools or [])]
            print(f"[{label}] model={agent.model.id} toolsets={tool_names}")

        if not os.getenv("OPENAI_API_KEY"):
            print("\nSet OPENAI_API_KEY to execute live preset runs.")
            return

        print("\n" + "=" * 60)
        print("Running coding_agent preset")
        print("=" * 60)
        result = await run(
            presets["coding_agent"],
            "List the files in the working directory and reply in one sentence.",
            options=RunOptions(max_turns=5),
        )
        print(f"Answer: {result.content}")


if __name__ == "__main__":
    asyncio.run(main())
