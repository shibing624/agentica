# -*- coding: utf-8 -*-
"""Session-level context occupancy, same numbers as CLI ``/usage``.

``measure_context`` is the only source for the window breakdown (system
prompt / rules / skills / tools / conversation). Provider usage on the
cached Agent is the source for billed tokens, API calls, and cost.
"""
from typing import Any, Dict, Iterable, Optional

from agentica.agent import Agent
from agentica.compression.context_usage import measure_context
from agentica.model.usage_summary import ProviderUsageSummary, subagent_usage_rows
from agentica.model.cost import CostTracker
from agentica.model.usage import RequestUsage, split_prompt_usage
from agentica.run.response import RunResponse


def _cost_from_entries(model_id: str, entries: Iterable[RequestUsage]) -> float:
    """Price every recorded request with the same CostTracker the run uses."""
    tracker = CostTracker()
    for entry in entries:
        details: Dict[str, Any] = {}
        token_details = entry.input_tokens_details
        if token_details is not None:
            details = {
                "cached_tokens": token_details.cached_tokens,
                "cache_read_tokens": token_details.cache_read_tokens,
                "cache_creation_tokens": token_details.cache_creation_tokens,
            }
        fresh, cache_read, cache_write = split_prompt_usage(entry.input_tokens, details)
        tracker.record(entry.model_id or model_id, fresh, entry.output_tokens, cache_read, cache_write)
    return tracker.total_cost_usd


async def usage_payload(agent: Any, *, model_provider: str = "") -> Dict[str, Any]:
    """CLI ``/usage`` as JSON: occupancy breakdown plus session billing."""
    breakdown = await measure_context(agent)
    usage = agent.model.usage
    entries = list(usage.request_usage_entries) if usage is not None else []
    model_id = agent.model.id or ""
    cost_usd = _cost_from_entries(model_id, entries)
    if not entries:
        tracker = agent.run_response.cost_tracker if agent.run_response else None
        if tracker is not None:
            summary = ProviderUsageSummary.from_cost_tracker(tracker)
        else:
            summary = ProviderUsageSummary()
    else:
        summary = ProviderUsageSummary.from_request_entries(entries, cost_usd=cost_usd)

    total = breakdown.total
    sections = [
        {
            "label": label,
            "tokens": tokens,
            "share": (tokens / total) if total else 0.0,
        }
        for label, tokens in breakdown.visible_sections()
    ]
    provider = model_provider.strip()
    model = f"{provider}/{model_id}" if provider and model_id else (model_id or provider)

    payload: Dict[str, Any] = {
        "model": model,
        # The working window, so every consumer's ratio matches the policy's.
        "window": breakdown.window,
        "provider_window": breakdown.provider_window,
        "context_tokens": total,
        "percent_full": round(breakdown.percent_full, 1),
        # The same set the Conversation row measured. Counting
        # ``working_memory.messages`` instead read the whole archive, so the
        # count and the token total described different sets.
        "messages": breakdown.history_messages,
        "api_calls": summary.api_calls,
        "cost_usd": round(summary.cost_usd, 6),
        "input_tokens": summary.prompt_tokens,
        "output_tokens": summary.output_tokens,
        "cache_read_tokens": summary.cache_read_tokens,
        "cache_write_tokens": summary.cache_write_tokens,
        "cache_hit_percent": summary.cache_hit_percent,
        "sections": sections,
    }
    sub_rows = subagent_usage_rows(agent._subagent_cost_tracker if isinstance(agent, Agent) else None)
    if sub_rows:
        payload["subagent_usage"] = sub_rows
        payload["subagent_cost_usd"] = round(sum(r["cost_usd"] for r in sub_rows), 6)
    return payload


def turn_usage_payload(agent: Any) -> Optional[Dict[str, Any]]:
    """Per-turn usage from this run's CostTracker — the same split the CLI footer shows.

    Session ``usage_payload`` is cumulative. The message footer needs this
    turn's cache read / hit, which live on ``run_response.cost_tracker``.
    """
    tracker = agent.run_response.cost_tracker if agent.run_response else None
    sub_tracker = agent.run_response.subagent_cost_tracker if isinstance(agent.run_response, RunResponse) else None
    if not isinstance(tracker, CostTracker) and not isinstance(sub_tracker, CostTracker):
        return None
    summary = ProviderUsageSummary.from_cost_tracker(tracker) if isinstance(tracker, CostTracker) else ProviderUsageSummary()
    out: Dict[str, Any] = {
        "input_tokens": summary.prompt_tokens,
        "output_tokens": summary.output_tokens,
        "cache_read_tokens": summary.cache_read_tokens,
        "cache_write_tokens": summary.cache_write_tokens,
        "cache_hit_percent": summary.cache_hit_percent,
        "cost_usd": round(summary.cost_usd, 6),
        "net_new_tokens": summary.net_new_tokens,
        "api_calls": summary.api_calls,
        # Every model this turn called (a fallback or a compaction model can
        # differ from the session's), in first-use order.
        "models": list(tracker.model_usage) if isinstance(tracker, CostTracker) else [],
    }
    sub_rows = subagent_usage_rows(sub_tracker)
    if sub_rows:
        out["subagent_usage"] = sub_rows
    if isinstance(agent.run_response, RunResponse) and agent.run_response.cache_cliff:
        out["cache_cliff"] = True
        if agent.run_response.prefix_reuse_ratio is not None:
            out["prefix_reuse_ratio"] = agent.run_response.prefix_reuse_ratio
        if agent.run_response.prefix_intact is not None:
            out["prefix_intact"] = agent.run_response.prefix_intact
        if agent.run_response.prefix_diverged_at is not None:
            out["prefix_diverged_at"] = agent.run_response.prefix_diverged_at
    return out
