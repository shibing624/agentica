# Quickstart

把 Agentica 嵌进自己的 Python 项目。桌面端、网页和 CLI 的安装在 [安装与配置](installation.md)。

```bash
uv add agentica
uv add "agentica[mcp]"          # 需要 MCP 时
uv add agentica-contrib-tools   # 需要第三方扩展工具（Arxiv/YFinance/SQL 等）时
uv add pypdf                    # 需要解析 PDF 时
uv add python-docx              # 需要解析 Word 时
```

API Key 仍用 [安装与配置](installation.md) 里的环境变量，或写在 `~/.agentica/config.yaml`。

## 第一个 Agent

SDK v2 采用统一的 `"provider:model_id"` 模型字符串和模块级 `run()` / `stream()` 执行入口：

```python
import asyncio
from agentica import Agent, run

async def main():
    agent = Agent(model="zhipuai:glm-4.7-flash")
    result = await run(agent, "一句话介绍北京")
    print(result.content)

asyncio.run(main())
```

输出：

```
北京是中国的首都，是一座拥有三千多年历史的文化名城，也是全国的政治、文化和国际交流中心。
```

## 同步调用

如果你不需要 async，可以使用同步入口 `run_sync()`：

```python
from agentica import Agent, run_sync

agent = Agent(model="openai:gpt-4o-mini")
result = run_sync(agent, "什么是量子计算?")
print(result.content)
```

## 流式输出

`stream()` 产出强类型判别联合 `Event`（`TextDeltaEvent`、`ToolCallStartEvent`、`RunFinishedEvent` 等），可直接用 `match` 分发：

### 异步流式（推荐）

```python
import asyncio
from agentica import Agent, stream
from agentica.run.events import TextDeltaEvent, ToolCallStartEvent, RunFinishedEvent

async def main():
    agent = Agent(model="openai:gpt-4o-mini")
    async for ev in stream(agent, "写一首关于春天的诗"):
        match ev:
            case TextDeltaEvent(delta=text):
                print(text, end="", flush=True)
            case ToolCallStartEvent(name=name):
                print(f"\n[tool] {name}")
            case RunFinishedEvent(result=res):
                print(f"\nDone ({res.break_reason})")

asyncio.run(main())
```

### 同步流式

```python
from agentica import Agent, stream_sync
from agentica.run.events import TextDeltaEvent

agent = Agent(model="openai:gpt-4o-mini")
for ev in stream_sync(agent, "写一首关于春天的诗"):
    if isinstance(ev, TextDeltaEvent):
        print(ev.delta, end="", flush=True)
print()
```

## 使用工具与依赖注入

给 Agent 配备内置工具集（`agentica.toolsets`）或用 `@tool` + `ToolContext[DepsT]` 自定义工具：

```python
import asyncio
from dataclasses import dataclass
from agentica import Agent, run, tool, ToolContext
from agentica.toolsets import WebToolset

@dataclass
class AppDeps:
    tenant: str

@tool(read_only=True, concurrency_safe=True)
async def get_quota(ctx: ToolContext[AppDeps], resource: str) -> str:
    """查询指定租户的资源配额。"""
    return f"{ctx.deps.tenant}:{resource}=100"

async def main():
    agent = Agent(
        model="openai:gpt-4o",
        tools=[WebToolset(provider="baidu"), get_quota],
        instructions=["使用工具获取最新信息，用中文回答"],
    )
    result = await run(agent, "查询我的 gpu 配额，并搜一下今天的科技新闻", deps=AppDeps(tenant="acme"))
    print(result.content)

asyncio.run(main())
```

## 结构化输出

通过 `RunOptions(output_type=...)` 或 `Agent(response_model=...)` 获取 Pydantic 结构化数据：

```python
import asyncio
from pydantic import BaseModel, Field
from agentica import Agent, run, RunOptions

class CityInfo(BaseModel):
    name: str = Field(description="城市名称")
    country: str = Field(description="所属国家")
    population: str = Field(description="人口")
    highlights: list[str] = Field(description="主要特色")

async def main():
    agent = Agent(model="openai:gpt-4o-mini")
    result = await run(agent, "介绍北京", options=RunOptions(output_type=CityInfo))
    city: CityInfo = result.content
    print(f"{city.name} ({city.country})")
    print(f"人口: {city.population}")
    for h in city.highlights:
        print(f"  - {h}")

asyncio.run(main())
```

## 开箱即用的 Presets

代码开发、工作区记忆与完整产品能力可直接从 `agentica.presets` 创建：

```python
import asyncio
from agentica import run
from agentica.presets import coding_agent, workspace_agent, deep_agent

async def main():
    agent = coding_agent(model="openai:gpt-4o", work_dir=".", permission="auto")
    res = await run(agent, "总结当前目录的项目结构")
    print(res.content)

asyncio.run(main())
```

## 选择模型

Agentica 通过 `"provider:model_id"` 字符串或 `create_model()` 支持多家模型提供商，详见 [模型提供商指南](../guides/models.md)：

```python
from agentica import Agent, create_model

agent = Agent(model="openai:gpt-4o-mini")
agent = Agent(model="deepseek:deepseek-chat")
agent = Agent(model="zhipuai:glm-4.7-flash")
agent = Agent(model="anthropic:claude-sonnet-4-6")
agent = Agent(model="qwen:qwen-plus")
agent = Agent(model="moonshot:moonshot-v1-128k")
agent = Agent(model="ark:doubao-pro-32k")
agent = Agent(model="ollama:llama3.1")

# 需要自定义参数（temperature / base_url / timeout 等）时用 create_model
model = create_model("deepseek:deepseek-chat", temperature=0.2, max_tokens=4096)
agent = Agent(model=model)
```

## 下一步

- [SDK v2.0 速查规范](../SDK_V2_SPEC.md) -- 一页纸完整 API 契约
- [Agent 核心概念](../concepts/agent.md) -- 深入理解 Agent、Session 与 Presets
- [Subagent](../multi-agent/subagent.md) -- 多智能体委派与协作
- [工具系统](../concepts/tools.md) -- Toolsets 与 `@tool` 自定义工具
- [MCP 集成](../advanced/mcp.md) -- Model Context Protocol (`MCPToolset`)
- [CLI 终端指南](terminal.md) -- CLI 完整功能
