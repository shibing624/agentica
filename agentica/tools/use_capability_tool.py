# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Stable `use_capability` proxy (Reasonix TOOL_CONTRACT.zh-CN.md
use_capability 移植).

Optional tools — MCP servers, dynamic skills, anything whose provider-visible
schema is supplied by an external source at runtime — are registered in the host
registry with ``deferred=True`` so they stay executable but do NOT expand into
the top-level provider tool list. The model discovers and invokes them through
this single stable proxy whose name/description/schema never change, so MCP
inventory churn no longer cold-starts the prompt cache from the tools array.

Actions (closed enum, cannot drift):
- ``list``    -> sorted names + descriptions of deferred capabilities
- ``inspect`` -> canonical schema of one deferred capability
- ``call``    -> dispatch a deferred capability by name with its arguments
- ``decline`` -> explicitly refuse a capability (acknowledged, no dispatch)
"""
import json
from typing import Literal

from agentica.tools.base import Tool


def _deferred_server_instructions(agent) -> dict[str, str]:
    """Map MCP server labels to server instructions for deferred MCP tools on ``agent``."""
    from agentica.tools.mcp_tool import CompositeMultiMcpTool, McpTool

    out: dict[str, str] = {}
    for tool in agent.tools or ():
        servers = tool.tools if isinstance(tool, CompositeMultiMcpTool) else ([tool] if isinstance(tool, McpTool) else ())
        for srv in servers:
            if srv.defer_schema and srv._server_instructions:
                out[srv._server_label()] = srv._server_instructions
    return out


class UseCapabilityTool(Tool):
    """Expose a fixed-schema proxy for discovering/calling deferred tools."""

    def __init__(self):
        super().__init__(name="builtin_use_capability", description="Discover and call optional capabilities")
        self.register(self.use_capability)

    def clone_for_background(self) -> "UseCapabilityTool":
        return UseCapabilityTool()

    async def use_capability(
        self,
        agent,
        action: Literal["list", "inspect", "call", "decline"],
        name: str = "",
        arguments: dict | None = None,
    ) -> str:
        """Discover and invoke deferred (optional) capabilities without changing the provider tool schema.

        Args:
            agent: The owning agent (injected by the runtime; not part of the schema).
            action: One of list / inspect / call / decline.
            name: Capability (tool) name for inspect / call / decline.
            arguments: JSON object of arguments passed to the capability on call.
        """
        deferred = {n: f for n, f in agent.model.functions.items() if f.deferred and f.is_available()}

        if action == "list":
            if not deferred:
                return "No optional capabilities are currently available."
            lines = []
            providers_seen: list[str] = []
            for n in sorted(deferred):
                fn = deferred[n]
                desc = (fn.description or "").strip().splitlines()[0] if fn.description else ""
                lines.append(f"- {n}: {desc}")
                if fn.origin is not None and fn.origin.provider_name and fn.origin.provider_name not in providers_seen:
                    providers_seen.append(fn.origin.provider_name)
            instructions = _deferred_server_instructions(agent)
            note_blocks = [
                f"[{provider}] {instructions[provider]}"
                for provider in providers_seen
                if provider in instructions
            ]
            if note_blocks:
                lines.append("")
                lines.append("Server instructions:")
                lines.extend(note_blocks)
            return "\n".join(lines)

        if action == "inspect":
            fn = deferred.get(name)
            if fn is None:
                return f"Unknown capability {name!r}. Use action='list' to see available capabilities."
            payload = fn.to_dict()
            if fn.origin is not None and fn.origin.provider_name:
                inst = _deferred_server_instructions(agent).get(fn.origin.provider_name)
                if inst:
                    payload["server_instructions"] = inst
            return json.dumps(payload, ensure_ascii=False)

        if action == "call":
            # Runtime resolves valid calls to the real tool before scheduling,
            # so it goes through the same approvals, guardrails and output path.
            return f"Unknown or unavailable capability {name!r}. Use action='list' to see available capabilities."

        if action == "decline":
            return f"Declined capability {name!r}." if name else "Declined."

        return f"Unknown action {action!r}. Must be one of list / inspect / call / decline."
