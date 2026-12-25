# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Custom Middleware + ``@tool`` with ``ToolContext[DepsT]`` dependency injection.

Demonstrates two core SDK v2 extension mechanisms:
1. ``Middleware`` onion hooks: ``wrap_model_call``, ``wrap_tool_call``, and ``on_event``.
2. ``@tool`` + ``ToolContext[DepsT]``: per-run dependency injection (``deps=...``)
   where the ``ctx`` parameter is injected at runtime and hidden from the LLM JSON schema.
"""
import asyncio
from dataclasses import dataclass
import os
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Event, Middleware, RunOptions, ToolContext, run, tool
from agentica.middleware import (
    ModelCallNext,
    ModelCallRequest,
    ToolCallNext,
    ToolCallOutcome,
    ToolCallRequest,
)


@dataclass
class AppDeps:
    """Per-run dependency container injected into tools via ``ToolContext[AppDeps]``."""

    tenant_id: str
    quotas: Dict[str, int]


@tool(read_only=True, concurrency_safe=True)
async def get_quota(ctx: ToolContext[AppDeps], resource: str) -> str:
    """Fetch the current quota for a named resource.

    Args:
        resource: Resource name such as 'gpu' or 'storage_gb'.
    """
    limit = ctx.deps.quotas.get(resource, 0)
    return f"tenant={ctx.deps.tenant_id} resource={resource} quota={limit}"


class AuditMiddleware(Middleware):
    """Composable onion middleware observing model calls, tool calls, and events."""

    def __init__(self) -> None:
        self.events: List[str] = []
        self.tool_calls: List[str] = []
        self.model_calls: int = 0

    async def wrap_model_call(
        self,
        state,
        request: ModelCallRequest,
        call_next: ModelCallNext,
    ):
        self.model_calls += 1
        t0 = time.perf_counter()
        print(f"  [middleware] -> model call #{self.model_calls} ({len(request.messages)} msgs)")
        result = await call_next(request)
        print(f"  [middleware] <- model call #{self.model_calls} ({time.perf_counter() - t0:.2f}s)")
        return result

    async def wrap_tool_call(
        self,
        state,
        request: ToolCallRequest,
        call_next: ToolCallNext,
    ) -> ToolCallOutcome:
        self.tool_calls.append(request.name)
        print(f"  [middleware] -> tool {request.name}({request.args})")
        outcome = await call_next(request)
        print(f"  [middleware] <- tool {request.name} error={outcome.is_error}")
        return outcome

    async def on_event(self, state, event: Event) -> None:
        self.events.append(event.type)


def build_agent() -> tuple[Agent, AuditMiddleware]:
    """Construct the demo Agent and AuditMiddleware (safe to call without network)."""
    audit = AuditMiddleware()
    agent = Agent(
        model="openai:gpt-4o-mini",
        name="TenantQuotaAgent",
        instructions="Use get_quota to answer tenant resource questions concisely.",
        tools=[get_quota],
        middleware=[audit],
    )
    return agent, audit


async def main() -> None:
    agent, audit = build_agent()
    deps = AppDeps(tenant_id="acme", quotas={"gpu": 16, "storage_gb": 500})

    if not os.getenv("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY to execute live LLM calls.")
        print(f"Constructed {agent.name} with {len(agent.tools)} tool(s) and {len(agent.middleware)} middleware.")
        return

    print("=" * 60)
    print("Middleware + ToolContext[DepsT] DI Demo")
    print("=" * 60)

    result = await run(
        agent,
        "How many GPUs are allocated to my tenant?",
        deps=deps,
        options=RunOptions(max_turns=5),
    )

    print(f"\nAnswer: {result.content}")
    print(f"Audit summary: model_calls={audit.model_calls}, tool_calls={audit.tool_calls}, events={len(audit.events)}")


if __name__ == "__main__":
    asyncio.run(main())
