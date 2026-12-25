# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: CostTracker & RunResult.cost_summary demo.

Demonstrates:
  - ``CostTracker``: track token usage and USD cost per API call
  - ``RunResult.cost_summary``: formatted per-model cost summary
  - ``RunResult.total_cost_usd``: numeric total cost in USD

Usage:
    # Full run (requires OPENAI_API_KEY)
    export OPENAI_API_KEY=sk-xxx
    python 09_cost_tracker.py

    # Offline pricing unit test only (no API key needed)
    python 09_cost_tracker.py --unit-test
"""
import argparse
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, run
from agentica.llm import CostTracker
from agentica.model.cost import MODEL_PRICING


# ============================================================================
# Demo 1: CostTracker unit check (no LLM required)
# ============================================================================

def demo_cost_tracker_unit():
    """Verify CostTracker pricing calculations directly."""
    print("=" * 60)
    print("Demo 1: CostTracker Unit Check (no API key needed)")
    print("=" * 60)

    ct = CostTracker()

    calls = [
        ("gpt-4o", 1000, 200, 0, 0),
        ("gpt-4o", 500, 100, 200, 0),  # second call has cache_read
        ("gpt-4o-mini", 800, 150, 0, 0),
    ]
    for model_id, inp, out, cr, cw in calls:
        cost = ct.record(model_id, inp, out, cr, cw)
        pricing = MODEL_PRICING.get(model_id, {})
        expected = (
            inp * pricing.get("input", 0) / 1_000_000
            + out * pricing.get("output", 0) / 1_000_000
            + cr * pricing.get("cache_read", 0) / 1_000_000
        )
        print(
            f"  [{model_id}] in={inp}, out={out}, cache_read={cr}"
            f"  -> ${cost:.6f}  (expected=${expected:.6f})"
        )
        assert abs(cost - expected) < 1e-9, f"Mismatch! {cost} != {expected}"

    print(f"\n{ct.summary()}")

    # Verify unknown model tracking
    ct2 = CostTracker()
    ct2.record("some-unknown-model-xyz", 1000, 100)
    assert ct2.has_unknown_model
    print("\n  Unknown model flag: OK")
    print("\nAll assertions passed\n")


# ============================================================================
# Demo 2: RunResult.cost_summary (requires LLM API key)
# ============================================================================

async def demo_cost_in_response():
    """Access cost summary and total USD spend from RunResult."""
    print("=" * 60)
    print("Demo 2: RunResult.cost_summary (requires API key)")
    print("=" * 60)

    async def fetch_price(symbol: str) -> str:
        """Fetch stock price for symbol.

        Args:
            symbol: Stock ticker symbol.
        """
        await asyncio.sleep(0.05)
        prices = {"AAPL": "$198.50", "MSFT": "$420.10", "GOOGL": "$175.30"}
        return prices.get(symbol.upper(), "$100.00")

    agent = Agent(
        model="openai:gpt-4o-mini",
        tools=[fetch_price],
        instructions=["You are a financial assistant."],
    )

    queries = [
        "What is the current price of AAPL?",
        "Compare MSFT and GOOGL stock prices.",
    ]

    total_cost = 0.0
    for i, q in enumerate(queries, 1):
        print(f"\n--- Query {i}: {q} ---")
        response = await run(agent, q)
        print(response.content)

        lines = "\n".join("    " + line for line in response.cost_summary.splitlines())
        print(f"\n  cost_summary:\n{lines}")
        print(f"  total_cost_usd: ${response.total_cost_usd:.6f}")

        total_cost += response.total_cost_usd

    print(f"\n{'=' * 60}")
    print(f"  Cumulative cost across 2 queries: ${total_cost:.6f}")


# ============================================================================
# Demo 3: Multi-model cost comparison
# ============================================================================

def demo_multi_model_pricing():
    """Compare pricing across models for the same token volume."""
    print("=" * 60)
    print("Demo 3: Per-model cost comparison")
    print("=" * 60)
    print("  Scenario: 1000 input + 500 output tokens\n")

    inp, out = 1000, 500
    results = []
    for model_id, pricing in MODEL_PRICING.items():
        cost = (
            inp * pricing["input"] / 1_000_000
            + out * pricing["output"] / 1_000_000
        )
        results.append((cost, model_id))

    results.sort()
    for cost, model_id in results:
        bar = "#" * int(cost * 500_000) if cost > 0 else "."
        print(f"  {model_id:<35} ${cost:.6f}  {bar}")
    print()


# ============================================================================
# Main
# ============================================================================

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unit-test",
        action="store_true",
        help="Only run unit tests (no API key needed)",
    )
    args, _ = parser.parse_known_args()

    demo_cost_tracker_unit()
    demo_multi_model_pricing()

    if args.unit_test:
        return

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        await demo_cost_in_response()
    else:
        print("=" * 60)
        print("Demo 2: Skipped (set OPENAI_API_KEY to run)")
        print("=" * 60)
        print("Tip: python 09_cost_tracker.py --unit-test  (runs Demos 1 & 3 only)")


if __name__ == "__main__":
    asyncio.run(main())
