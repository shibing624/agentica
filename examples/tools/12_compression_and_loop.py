# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Context compression and Agent Loop state management demo.

Demonstrates:
  - Layer 1 tool-result pruning (head + tail, zero LLM cost)
  - Layer 2 ``CompressionManager`` (new activity window without LLM summary)
  - Agent Loop safety valves and retry tracking
  - Integrating ``CompressionManager`` with ``Agent`` + ``ToolConfig``

Usage:
    # Offline demos (no API key needed)
    python 12_compression_and_loop.py

    # Full run (including Agent demos)
    export OPENAI_API_KEY=sk-xxx
    python 12_compression_and_loop.py
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Message, run
from agentica.agent.config import ToolConfig
from agentica.compression import CompressionManager, prune_tool_results
from agentica.compression.evict import PRUNE_HEAD_CHARS, PRUNE_TAIL_CHARS, PRUNE_TARGET_RATIO
from agentica.compression.manager import AUTO_COMPACT_THRESHOLD_RATIO


# ============================================================================
# Demo 1: prune_tool_results (no LLM required)
# ============================================================================

def demo_prune_tool_results():
    """Demonstrate Layer 1 tool-result pruning (head + tail, all-or-nothing)."""
    print("=" * 60)
    print("Demo 1: Layer 1 tool-result prune (prune or new window)")
    print("=" * 60)
    print(
        f"  Policy: keep first {PRUNE_HEAD_CHARS} + last {PRUNE_TAIL_CHARS} chars of old results;\n"
        f"          apply only if pruning reaches <= {PRUNE_TARGET_RATIO:.0%} of working window.\n"
    )

    def build_conversation(rounds: int):
        messages = [Message(role="user", content="请帮我分析这些文件")]
        for i in range(rounds):
            messages.append(
                Message(
                    role="assistant",
                    content=f"正在读取文件 {i}.py",
                    tool_calls=[{"id": f"call_{i}", "function": {"name": "read_file"}}],
                )
            )
            messages.append(
                Message(
                    role="tool",
                    tool_call_id=f"call_{i}",
                    tool_name="read_file",
                    content=" ".join(f"line{i}-token{w}" for w in range(2000)),
                )
            )
        return messages

    # Scenario 1: pruning reaches target -> applied, window stays intact
    reach = build_conversation(8)
    r1 = prune_tool_results(reach, context_tokens=60_000, target_tokens=50_000)

    # Scenario 2: pruning cannot reach target -> nothing rewritten, defer to Layer 2
    short = build_conversation(8)
    before = [m.content for m in short]
    r2 = prune_tool_results(short, context_tokens=60_000, target_tokens=1_000)

    tool_msgs = [m for m in reach if m.role == "tool"]
    print(f"  Target reachable:   pruned {r1.pruned}, freed ~{r1.freed_tokens:,} tokens")
    print(f"  Target unreachable: pruned {r2.pruned} (history untouched, Layer 2 opens new window)")
    assert r1.pruned == 7, "All results except the unseen trailing round should be pruned"
    assert "pruned from the middle" not in tool_msgs[-1].content, "Trailing round must stay intact"
    assert r2.pruned == 0 and [m.content for m in short] == before
    print("\n  Verified OK")
    print(
        f"  tool_msg[0] marker: "
        f"'{tool_msgs[0].content[PRUNE_HEAD_CHARS:PRUNE_HEAD_CHARS + 70].strip()}'\n"
    )


# ============================================================================
# Demo 2: CompressionManager configuration (no LLM required)
# ============================================================================

def demo_auto_compact_config():
    """Demonstrate Layer 2 CompressionManager configuration."""
    print("=" * 60)
    print("Demo 2: Layer 2 - CompressionManager (new activity window)")
    print("=" * 60)
    print("  Fires when pruning is insufficient: drops old turns and installs <context_window>.")
    print("  Zero LLM summarization calls; full transcript remains in session JSONL.\n")

    cm = CompressionManager(compact_token_limit=80_000)
    print(f"  Custom compact_token_limit: {cm.compact_token_limit:,} tokens")

    auto = CompressionManager()
    print(
        f"  Default compact_token_limit: {auto.compact_token_limit} "
        f"-> auto-resolves to context_window * {AUTO_COMPACT_THRESHOLD_RATIO:.2f}\n"
    )


# ============================================================================
# Demo 3: Agent Loop state management (requires LLM API)
# ============================================================================

async def demo_loop_state_management():
    """Demonstrate multi-step tool loop execution and cost tracking."""
    print("=" * 60)
    print("Demo 3: Agent Loop State Management")
    print("=" * 60)

    call_count = [0]

    async def always_needs_more(step: int = 1) -> str:
        """A tool that asks for follow-up steps until step 4.

        Args:
            step: Current step number.
        """
        call_count[0] += 1
        if call_count[0] <= 3:
            return f"Step {step} done. Need to continue to step {step + 1}."
        return f"All {step} steps completed successfully!"

    agent = Agent(
        model="openai:gpt-4o-mini",
        tools=[always_needs_more],
        instructions=[
            "You are a step-by-step task executor.",
            "Always call always_needs_more tool and follow its instructions.",
        ],
    )

    response = await run(agent, "Execute a 3-step process.")
    print(f"  Tool calls: {call_count[0]}")
    print(f"  Response: {(response.content or '')[:200]}")
    print(f"  Cost: ${response.total_cost_usd:.6f}\n")


# ============================================================================
# Demo 4: Integrating CompressionManager with Agent (requires LLM API)
# ============================================================================

async def demo_compression_with_agent():
    """Demonstrate Agent with a low-threshold CompressionManager."""
    print("=" * 60)
    print("Demo 4: Agent + CompressionManager")
    print("=" * 60)

    file_contents = {
        f"file_{i}.py": f"# File {i}\n" + "x = " + str(i) * 100
        for i in range(10)
    }

    async def read_source_file(filename: str) -> str:
        """Read a Python source file.

        Args:
            filename: Name of the file to read.
        """
        await asyncio.sleep(0.02)
        return file_contents.get(filename, f"# {filename} not found")

    cm = CompressionManager(compact_token_limit=2000)

    agent = Agent(
        model="openai:gpt-4o-mini",
        tools=[read_source_file],
        tool_config=ToolConfig(compression_manager=cm),
        instructions=["You are a code analyzer. Read files and summarize their purpose."],
    )

    response = await run(
        agent,
        "Read file_0.py, file_1.py, file_2.py, file_3.py, file_4.py "
        "and tell me what each one does.",
    )

    print((response.content or "")[:400])
    print(f"\n  Compression stats: {cm.get_stats()}")
    print(f"  Token usage: {response.usage.total_tokens if response.usage else 'N/A'} tokens")
    print(f"  Cost: ${response.total_cost_usd:.6f}")
    lines = "\n".join("    " + line for line in response.cost_summary.splitlines())
    print(f"\n  cost_summary:\n{lines}\n")


# ============================================================================
# Main
# ============================================================================

async def main():
    demo_prune_tool_results()
    demo_auto_compact_config()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        await demo_loop_state_management()
        await demo_compression_with_agent()
    else:
        print("=" * 60)
        print("Demo 3 & 4: Skipped (set OPENAI_API_KEY to run)")
        print("  Run: export OPENAI_API_KEY=sk-xxx && python 12_compression_and_loop.py")
        print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
