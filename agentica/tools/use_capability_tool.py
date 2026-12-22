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
- ``search``  -> rank matching deferred tools by query (top-k)
- ``list``    -> sorted names + one-line descriptions of deferred tools
- ``inspect`` -> canonical JSON schema of one deferred tool
- ``call``    -> dispatch a deferred tool by name with its arguments
- ``decline`` -> explicitly refuse a tool (acknowledged, no dispatch)
"""
import difflib
import json
import re
from typing import Literal

from agentica.tools.base import Function, Tool

_CATALOG_DESC_MAX_CHARS = 160
_DEFAULT_SEARCH_LIMIT = 10
_MAX_SEARCH_LIMIT = 50
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _deferred_server_instructions(agent) -> dict[str, str]:
    """Map MCP server labels to server instructions for deferred MCP tools on ``agent``."""
    from agentica.tools.mcp_tool import CompositeMultiMcpTool, McpTool

    out: dict[str, str] = {}
    for tool in agent.tools or ():
        servers = tool.tools if isinstance(tool, CompositeMultiMcpTool) else ([tool] if isinstance(tool, McpTool) else ())
        for srv in servers:
            if srv.defer_loading and srv._server_instructions:
                out[srv._server_label()] = srv._server_instructions
    return out


def _tokenize(text: str) -> list[str]:
    """Split identifiers, English words, and CJK runs into lowercase search tokens."""
    if not text:
        return []
    expanded = _CAMEL_SPLIT_RE.sub(" ", text).lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(expanded):
        tokens.append(match)
        if len(match) > 2 and "\u4e00" <= match[0] <= "\u9fff":
            for i in range(len(match) - 1):
                tokens.append(match[i : i + 2])
    return tokens


def _first_line_desc(fn: Function) -> str:
    desc = (fn.description or "").strip().splitlines()[0].strip() if fn.description else ""
    if len(desc) > _CATALOG_DESC_MAX_CHARS:
        return desc[: _CATALOG_DESC_MAX_CHARS - 1].rstrip() + "…"
    return desc


def _provider_name(fn: Function) -> str:
    if fn.origin is not None and fn.origin.provider_name:
        return fn.origin.provider_name
    return ""


def _format_catalog_line(name: str, fn: Function) -> str:
    provider = _provider_name(fn)
    desc = _first_line_desc(fn)
    label = f"{name} [{provider}]" if provider else name
    return f"- {label}: {desc}" if desc else f"- {label}"


def _rank_deferred_tools(
    deferred: dict[str, Function],
    query: str,
    *,
    limit: int,
) -> tuple[int, list[tuple[str, Function]]]:
    """Rank deferred tools against ``query`` deterministically."""
    q_norm = query.strip().lower()
    q_tokens = list(dict.fromkeys(_tokenize(query)))
    scored: list[tuple[int, str, Function]] = []
    for name, fn in deferred.items():
        name_lower = name.lower()
        provider = _provider_name(fn)
        provider_lower = provider.lower()
        desc_lower = (fn.description or "").lower()
        props = (fn.parameters or {}).get("properties")
        param_names = {k.lower() for k in props} if isinstance(props, dict) else set()

        score = 0
        if q_norm:
            if name_lower == q_norm:
                score += 100
            elif name_lower.startswith(q_norm):
                score += 60
            elif q_norm in name_lower:
                score += 40
            if provider_lower:
                if provider_lower == q_norm:
                    score += 55
                elif q_norm in provider_lower:
                    score += 30
            if q_norm in desc_lower:
                score += 20

        name_tokens = set(_tokenize(name))
        provider_tokens = set(_tokenize(provider))
        desc_tokens = set(_tokenize(fn.description or ""))
        for tok in q_tokens:
            if tok in name_tokens:
                score += 18
            elif tok in name_lower:
                score += 10
            if tok in provider_tokens:
                score += 14
            elif provider_lower and tok in provider_lower:
                score += 8
            if tok in desc_tokens or tok in desc_lower:
                score += 5
            if tok in param_names:
                score += 4

        if score > 0:
            scored.append((score, name, fn))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return len(scored), [(n, f) for _, n, f in scored[:limit]]


def _suggest_names(deferred: dict[str, Function], target: str, limit: int = 3) -> list[str]:
    if not deferred or not target:
        return []
    _, ranked = _rank_deferred_tools(deferred, target, limit=limit)
    picks = [n for n, _ in ranked]
    if len(picks) < limit:
        for cand in difflib.get_close_matches(target, sorted(deferred), n=limit, cutoff=0.5):
            if cand not in picks:
                picks.append(cand)
            if len(picks) >= limit:
                break
    return picks


def _render_entries(agent, entries: list[tuple[str, Function]], *, header: str = "") -> str:
    lines: list[str] = [header] if header else []
    providers_seen: list[str] = []
    for n, fn in entries:
        lines.append(_format_catalog_line(n, fn))
        provider = _provider_name(fn)
        if provider and provider not in providers_seen:
            providers_seen.append(provider)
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


class UseCapabilityTool(Tool):
    """Expose a fixed-schema proxy for discovering/calling deferred tools."""

    def __init__(self):
        super().__init__(name="builtin_use_capability", description="Discover, inspect, and call deferred tools")
        self.register(self.use_capability)

    def clone_for_background(self) -> "UseCapabilityTool":
        return UseCapabilityTool()

    async def use_capability(
        self,
        agent,
        action: Literal["search", "list", "inspect", "call", "decline"],
        name: str = "",
        query: str = "",
        arguments: dict | None = None,
        limit: int = _DEFAULT_SEARCH_LIMIT,
    ) -> str:
        """Discover, inspect, and invoke deferred tools (such as on-demand MCP tools) without expanding the top-level tool schema.

        Workflow: use ``search`` with ``query`` (or ``list``) to find relevant deferred tools,
        ``inspect`` with ``name`` to read the full parameter schema, and ``call`` with ``name``
        and ``arguments`` to invoke the tool.

        Args:
            agent: The owning agent (injected by the runtime; not part of the schema).
            action: One of search / list / inspect / call / decline.
            name: Deferred tool name for inspect / call / decline.
            query: Search keywords (tool name, server name, description, or parameter) for search / list.
            arguments: JSON object of arguments passed to the deferred tool on call.
            limit: Max results returned by search (1-50, default 10).
        """
        deferred = {n: f for n, f in agent.model.functions.items() if f.deferred and f.is_available()}
        capped_limit = max(1, min(int(limit) if isinstance(limit, int) else _DEFAULT_SEARCH_LIMIT, _MAX_SEARCH_LIMIT))

        if action == "search" or (action == "list" and query.strip()):
            if not deferred:
                return "No deferred tools are currently available."
            q = query.strip()
            if not q:
                entries = [(n, deferred[n]) for n in sorted(deferred)[:capped_limit]]
                header = (
                    f"Showing {len(entries)} of {len(deferred)} deferred tools "
                    "(pass query to search or action='list' to list all):"
                )
                return _render_entries(agent, entries, header=header)
            total, hits = _rank_deferred_tools(deferred, q, limit=capped_limit)
            if not hits:
                return (
                    f"No deferred tools matched {q!r}. "
                    f"Use action='list' to browse all {len(deferred)} deferred tool(s)."
                )
            header = (
                f"Found {total} matching deferred tool(s) (showing top {len(hits)}):"
                if total > len(hits)
                else f"Found {total} matching deferred tool(s):"
            )
            return _render_entries(agent, hits, header=header)

        if action == "list":
            if not deferred:
                return "No deferred tools are currently available."
            entries = [(n, deferred[n]) for n in sorted(deferred)]
            return _render_entries(agent, entries)

        if action == "inspect":
            fn = deferred.get(name)
            if fn is None:
                direct = agent.model.functions.get(name)
                if direct is not None and not direct.deferred and direct.is_available():
                    return (
                        f"Tool {name!r} is already directly callable (not deferred); "
                        "call it directly instead of via use_capability."
                    )
                suggestions = _suggest_names(deferred, name)
                hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
                return (
                    f"Unknown deferred tool {name!r}.{hint} "
                    "Use action='search' or action='list' to find available deferred tools."
                )
            payload = fn.to_dict()
            provider = _provider_name(fn)
            if provider:
                payload["provider"] = provider
                inst = _deferred_server_instructions(agent).get(provider)
                if inst:
                    payload["server_instructions"] = inst
            return json.dumps(payload, ensure_ascii=False)

        if action == "call":
            # Runtime resolves valid calls to the real tool before scheduling,
            # so it goes through the same approvals, guardrails and output path.
            direct = agent.model.functions.get(name)
            if direct is not None and not direct.deferred and direct.is_available():
                return (
                    f"Tool {name!r} is already directly callable (not deferred); "
                    "call it directly instead of via use_capability."
                )
            suggestions = _suggest_names(deferred, name)
            hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
            return (
                f"Unknown or unavailable deferred tool {name!r}.{hint} "
                "Use action='search' or action='list' to find available deferred tools."
            )

        if action == "decline":
            return f"Declined capability {name!r}." if name else "Declined."

        return f"Unknown action {action!r}. Must be one of search / list / inspect / call / decline."
