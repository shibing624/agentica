# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Cross-Provider Fallback Models Demo.

Real-world problem:
    A provider filters a response, has an outage, or hits a transient failure
    (content_filter / connection / 5xx / timeout / 429).

Solution in Agentica SDK v2:
    Configure a cross-provider ``fallback_models`` chain on ``Agent`` or
    override per run via ``RunOptions(fallback_models=[...])``.

Three guarantees demoed below:
  1. PER-CALL switch: each LLM call starts from the primary; fallback only
     rescues that call. ``agent.model`` is never mutated.
  2. AUDIT trail: every successful fallback rescue emits a structured
     ``fallback.recovered`` event via the agent event bus.
  3. TRUTHFUL ``RunResult.model``: reflects the model that actually answered.

Run:
    export OPENAI_API_KEY=...
    export DEEPSEEK_API_KEY=...
    python examples/agent_patterns/14_fallback_models.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Model, RunOptions, create_model, run_sync


def _build_agent(primary: Model | str, name: str) -> Agent:
    """Build an agent with a cross-provider fallback configured once."""
    return Agent(
        name=name,
        model=primary,
        fallback_models=["deepseek:deepseek-v4-flash"],
        instructions="You are a concise assistant. Answer in ONE sentence.",
    )


def _attach_audit(agent: Agent) -> list:
    """Capture fallback.recovered events for assertion and display."""
    events: list = []

    def _cb(evt: dict) -> None:
        if evt.get("type") == "fallback.recovered":
            events.append(evt)
            print(f"  >>> [audit] {evt}")

    agent._event_callback = _cb
    return events


def demo_happy_path() -> None:
    """Primary answers normally; fallback chain is present but unused."""
    print("=" * 60)
    print("Demo 1: happy path -- primary answers, fallback unused")
    print("=" * 60)

    agent = _build_agent("openai:gpt-4o", name="happy")
    audit = _attach_audit(agent)

    response = run_sync(agent, "用一句话解释什么是 RAG。")

    print(f"  answer model : {response.model}")
    print(f"  answer       : {response.content}")
    print(f"  audit events : {len(audit)} (expected 0)\n")


def demo_provider_outage() -> None:
    """Primary unreachable -> immediate fallback rescues."""
    print("=" * 60)
    print("Demo 2: primary outage -> auto-fallback to deepseek")
    print("=" * 60)

    bad_primary = create_model(
        "openai:gpt-4o",
        base_url="https://unreachable-host-for-fallback-demo.invalid",
        max_retries=0,
    )
    agent = _build_agent(bad_primary, name="fallback")
    audit = _attach_audit(agent)

    response = run_sync(agent, "用一句话解释什么是 ReAct 智能体。")

    print(f"  answer model : {response.model} (truthfully reports fallback)")
    print(f"  answer       : {response.content}")
    print(f"  audit events : {len(audit)} (expected 1)")
    print(f"  agent.model  : {agent.model.id} (primary intact, NOT mutated)\n")


def demo_per_call_recovery() -> None:
    """Same agent, two sequential calls: fallback rescues call 1, primary answers call 2."""
    print("=" * 60)
    print("Demo 3: per-call discipline -- primary recovers next call")
    print("=" * 60)

    bad_primary = create_model(
        "openai:gpt-4o",
        base_url="https://unreachable-host-for-fallback-demo.invalid",
        max_retries=0,
    )
    agent = _build_agent(bad_primary, name="per-call")
    audit = _attach_audit(agent)

    r1 = run_sync(agent, "用一句话解释什么是 LLM。")
    print(f"  call 1 model : {r1.model} (fallback rescued)")

    # Provider recovered: restore primary on the same agent instance
    agent.model = create_model("openai:gpt-4o")
    r2 = run_sync(agent, "用一句话解释什么是工具调用。")
    print(f"  call 2 model : {r2.model} (back to primary)")
    print(f"  total audit  : {len(audit)} (expected 1, only call 1 fired)\n")


def demo_run_options_override() -> None:
    """RunOptions.fallback_models overrides Agent default for a single run."""
    print("=" * 60)
    print("Demo 4: RunOptions overrides Agent default for one run")
    print("=" * 60)

    agent = _build_agent("openai:gpt-4o", name="override")
    print(f"  agent default fallback : {[m.id for m in agent.fallback_models]}")

    response = run_sync(
        agent,
        "用一句话解释什么是 LangChain。",
        options=RunOptions(fallback_models=["deepseek:deepseek-v4-pro"]),
    )

    print(f"  agent default after run: {[m.id for m in agent.fallback_models]} (unchanged)")
    print(f"  answer model           : {response.model}\n")


def main() -> None:
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("DEEPSEEK_API_KEY"):
        print("Set OPENAI_API_KEY and DEEPSEEK_API_KEY first.")
        return

    demo_happy_path()
    demo_provider_outage()
    demo_per_call_recovery()
    demo_run_options_override()

    print("=" * 60)
    print("Done.")
    print("=" * 60)


if __name__ == "__main__":
    main()
