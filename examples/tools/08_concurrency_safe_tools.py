# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Concurrency-safe tool scheduling demo.

Demonstrates ``concurrency_safe``-driven tool execution scheduling:
  - ``concurrency_safe=True`` (read-only tools) -> ``asyncio.gather`` in parallel
  - ``concurrency_safe=False`` (write tools) -> serial execution in call order
  - shell failure -> cancels remaining serial sibling calls

Built-in toolsets automatically mark ``concurrency_safe``:
  True:  ls, read_file, glob, grep, web_search, fetch_url
  False: execute, write_file, apply_patch (default)

Usage:
    python 08_concurrency_safe_tools.py
"""
import asyncio
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agentica import Agent, Tool, create_model, run, tool
from agentica.tools.base import FunctionCall


# ============================================================================
# Demo 1: Compare concurrency_safe=True vs False (no LLM required)
# ============================================================================

async def demo_concurrency_split():
    """Demonstrate parallel vs serial execution timing via run_function_calls."""
    print("=" * 60)
    print("Demo 1: Read-only vs Write tool concurrency scheduling")
    print("=" * 60)

    model = create_model("openai:gpt-4o-mini", api_key="fake")
    model.function_call_stack = None
    model.tool_call_limit = None

    async def read_a(path: str = "a") -> str:
        """Read file a."""
        await asyncio.sleep(0.2)
        return f"<content:{path}>"

    async def read_b(path: str = "b") -> str:
        """Read file b."""
        await asyncio.sleep(0.2)
        return f"<content:{path}>"

    async def read_c(path: str = "c") -> str:
        """Read file c."""
        await asyncio.sleep(0.2)
        return f"<content:{path}>"

    async def write_x(path: str = "x") -> str:
        """Write file x."""
        await asyncio.sleep(0.2)
        return f"wrote {path}"

    async def write_y(path: str = "y") -> str:
        """Write file y."""
        await asyncio.sleep(0.2)
        return f"wrote {path}"

    def _make_fc(fn, safe: bool) -> FunctionCall:
        f = Tool.from_callable(fn)
        f.concurrency_safe = safe
        return FunctionCall(function=f, arguments={}, call_id=fn.__name__)

    # Case 1: 3 read-only tools (parallel) -> ~0.2s
    safe_fcs = [_make_fc(read_a, True), _make_fc(read_b, True), _make_fc(read_c, True)]
    results = []
    t0 = time.perf_counter()
    async for _ in model.run_function_calls(safe_fcs, results):
        pass
    safe_time = time.perf_counter() - t0
    print("\n[Read-only tools x 3, concurrency_safe=True]")
    print(f"  Elapsed: {safe_time:.2f}s  (expected ~0.2s, parallel)")
    for r in results:
        print(f"  {r.tool_name}: {r.content}")

    # Case 2: 2 write tools (serial) -> ~0.4s
    unsafe_fcs = [_make_fc(write_x, False), _make_fc(write_y, False)]
    results2 = []
    t0 = time.perf_counter()
    async for _ in model.run_function_calls(unsafe_fcs, results2):
        pass
    unsafe_time = time.perf_counter() - t0
    print("\n[Write tools x 2, concurrency_safe=False]")
    print(f"  Elapsed: {unsafe_time:.2f}s  (expected ~0.4s, serial)")

    print(
        f"\n  Parallel speedup: {unsafe_time / safe_time:.1f}x  "
        f"({safe_time:.2f}s vs {unsafe_time:.2f}s)"
    )


# ============================================================================
# Demo 2: @tool(concurrency_safe=True) decorator usage (requires LLM API)
# ============================================================================

@tool(concurrency_safe=True, description="Read a config file (safe, read-only)")
async def read_config(filename: str) -> str:
    """Read a config file.

    Args:
        filename: Config filename to read.
    """
    await asyncio.sleep(0.1)
    configs = {
        "db.yaml": "host: localhost\nport: 5432",
        "app.yaml": "debug: true\nport: 8080",
        "cache.yaml": "backend: redis\nttl: 3600",
    }
    return configs.get(filename, f"# {filename} not found")


@tool(concurrency_safe=True, description="Fetch API status (safe, read-only)")
async def fetch_api_status(service: str) -> str:
    """Fetch service health status.

    Args:
        service: Service name to check.
    """
    await asyncio.sleep(0.1)
    return f"{service}: OK (latency 12ms)"


@tool(concurrency_safe=False, description="Write a config file (unsafe, write)")
async def write_config(filename: str, content: str) -> str:
    """Write a config file.

    Args:
        filename: Target filename.
        content: File content.
    """
    await asyncio.sleep(0.1)
    return f"Written {len(content)} chars to {filename}"


async def demo_agent_concurrency_safe():
    """Agent with mixed read-only and write tools scheduled automatically."""
    print("\n" + "=" * 60)
    print("Demo 2: Agent with mixed tools - automatic concurrency split")
    print("=" * 60)
    print("read_config x 3 -> concurrency_safe=True  -> parallel")
    print("write_config x 1 -> concurrency_safe=False -> serial\n")

    agent = Agent(
        model="openai:gpt-4o-mini",
        tools=[read_config, fetch_api_status, write_config],
        instructions=[
            "你是一个配置管理助手。",
            "读取多个配置文件时，请一次性发起所有读取操作。",
        ],
    )

    t0 = time.perf_counter()
    response = await run(
        agent,
        "请同时读取 db.yaml、app.yaml、cache.yaml 三个配置文件，并检查 api-gateway 服务状态。"
        "最后把汇总信息写入 summary.yaml。",
    )
    elapsed = time.perf_counter() - t0

    print(response.content)
    print(f"\n  Wall-clock: {elapsed:.2f}s")

    if response.tool_calls:
        for t in response.tool_calls:
            print(f"  [{t.tool_name}] {t.elapsed:.2f}s")


# ============================================================================
# Main
# ============================================================================

async def main():
    await demo_concurrency_split()

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        await demo_agent_concurrency_safe()
    else:
        print("\n[Demo 2 skipped — set OPENAI_API_KEY to run Agent demo]")


if __name__ == "__main__":
    asyncio.run(main())
