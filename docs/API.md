# Agentica Public API（Tier 稳定度合约）

> **适用版本**：v1.6.0 及之后（1.6.0 起会话 transcript 在 `agentica.session.*`，旧 `agentica.memory.session_log` 等路径已删除）
> **维护原则**：每次发版前检查本文档与代码的一致性。未列出的符号均视为 Internal，不承诺稳定。

---

## 稳定度分层

| Tier | 含义 | 变更规则 |
|------|------|----------|
| **Tier 1** | 最小稳定面 | 在 v1.x / v2.x 内不做破坏性变更；新增必须默认值 |
| **Tier 2** | 主仓可选能力 | minor 内尽量不 break；major 允许调整 |
| **Tier 3** | 实验 / 过渡 | 可能随时演进；文档需明确标注 |
| Internal | 内部实现 | 不承诺稳定；不建议外部直接 import |

## 产品分层

稳定度 Tier 只说明“破坏性变更风险”，不等于“默认应该使用”。Agentica 的公开能力按产品层分为四类：

```text
+--------------------------------------------------------------+
| Product Surface                                              |
| CLI / Gateway / ACP / scheduled daily tasks / channels       |
+--------------------------------------------------------------+
| Product Presets                                              |
| DeepAgent / future daily_preset() / coding_preset()          |
+--------------------------------------------------------------+
| Stable SDK Core                                              |
| Agent / Runner behavior via Agent.run() / RunConfig / Tool   |
| Model / RunResponse / RunContext / hooks interfaces          |
+--------------------------------------------------------------+
| Optional Capabilities                                        |
| Workspace / Skills / Experience / Subagent                   |
+--------------------------------------------------------------+
```

- **Stable SDK Core** 是新代码的默认起点：用 `Agent` 组合模型、工具、`RunConfig` 和 hooks。
- **Product Presets** 是有观点的开箱组合：`DeepAgent` 默认启用文件、网页、任务、记忆、压缩和经验捕获，更适合 CLI/Gateway/dogfood，不代表最小 SDK 面。
- **Product Surface** 是最终用户入口：CLI、Gateway、ACP、渠道和定时任务可以使用 presets，但不应反向决定 SDK Core 的签名。
- **Optional Capabilities** 可与 Core 组合；只有业务确实需要持久资产、技能、自进化或多 Agent 编排时再启用。

---

## Tier 1：核心最小稳定面

### Agent 运行时

```python
from agentica import Agent

agent = Agent(
    model=...,        # Required: a Model instance
    tools=[...],      # Optional: list of @tool-decorated functions or Tool instances
    hooks=[...],      # Optional: list of Hook instances
    workspace=...,    # Optional: Workspace instance
    ...
)

await agent.run(message)              # async non-stream
async for chunk in agent.run_stream(message): ...  # async stream (deltas)
agent.run_sync(message)               # sync adapter (wraps run())
```

关键方法：

- `Agent.run(message, *, stream=False, ...) -> RunResponse`
- `Agent.run_stream(message, ...) -> AsyncIterator[RunResponse]`
- `Agent.run_sync(message, ...) -> RunResponse`
- `Agent.run_stream_sync(message, ...) -> Iterator[RunResponse]`

> **注意：`run_stream()` / `run_stream_sync()` 产出的是增量 delta，不是累积快照。**
> `content` 与 `reasoning_content` 各自只带「自上一个 chunk 以来新增的文本」，
> 消费方需要自己拼接（`"".join(...)`）才是完整回复；连续两个值相同的 delta
> 完全正常（例如两个 `"\n"`），**不要按值去重**，否则会吞字。
> `tools` 只在工具事件 / metadata 事件上携带，纯文本 chunk 上是 `None`，
> 因此不能假设每个 chunk 都带完整工具列表。
>
> 这些 chunk 也不是 `RunEvent` 枚举值：`RunEvent` 只是 `RunResponse.event` 字段上的
> 字符串标签（`RunResponse` 同时兼任流式 chunk 与终态结果，属 v1 历史包袱）。
> v2 的 `agentica.run.stream()` 才返回判别联合 `Event`，两者不要混用。

### Model 基础

```python
from agentica.model.base import Model
from agentica.model.message import Message, UserMessage, AssistantMessage, SystemMessage, ToolMessage
from agentica.model.response import ModelResponse
```

### Model Providers（默认装）

```python
from agentica.model.openai import OpenAIChat          # 默认可用
from agentica.model.anthropic.claude import Claude    # 默认可用
```

### Tool 基础

```python
from agentica.tools.base import Tool, Function, FunctionCall
from agentica.tools.decorators import tool
```

### 运行配置

```python
from agentica.run.response import RunResponse, RunEvent
from agentica.run.config import RunConfig
```

### Hook 接口

```python
from agentica.agent.hooks import RunHooks, AgentHooks
```

### Workspace（默认装）

```python
from agentica.workspace import Workspace
```

### Session Log（默认装，需显式 `session_id`）

三端写的是同一份 JSONL。Web `/traces`、CLI `/trace` `/export`、SDK 下面这组方法都是对这份文件的读时分析，不是第二套存储。不传 `session_id` 不落盘；`enable_session_log=False` 关掉落盘。

```python
from agentica import Agent
from agentica.session.log import SessionLog  # 也可从已有文件打开

agent = Agent(model=..., session_id="my-session-001")
log = agent.session_log          # Optional[SessionLog]
log.analyze()                    # 与 GET /api/sessions/{id}/trace/analysis 同一 payload
log.format_trace()               # 与 CLI /trace 同一份文本；format_trace(round_n=1) 展开一轮
log.export("out.jsonl")          # kind="jsonl"（默认）| "analysis"
```

CLI 对应：`/trace`、`/trace <n>`、`/export`（默认拷贝 jsonl）、`/status` 的 **Session log** 行。

Web、IM 与 CLI 的会话目录由 `agentica.session.catalog.list_catalog` 统一产出；它是内部读模型，不列入稳定 API。

---

## Product Presets（默认装，但有产品观点）

### DeepAgent

```python
from agentica import DeepAgent

agent = DeepAgent()
```

`DeepAgent` 是 batteries-included preset：默认启用 builtin tools、Workspace memory、conversation archive、memory extraction、context overflow handling、tool-result compression 和 experience capture。它是 CLI/Gateway 的推荐底座，但不是最小 SDK Core；库集成默认应从 `Agent` 开始，再显式打开需要的能力。

---

## Tier 2：主仓可选能力（`agentica[xxx]`）

### 终端渲染（独立函数，`agentica.agent.printer`）

打印结果不属于核心 `Agent` 实体：改用模块级独立函数，先拿到结果/流再渲染，
不需要 `PrinterMixin`，也不需要 `Agent` 子类。

```python
from agentica.agent.printer import print_result, print_stream, print_stream_sync
from agentica.run.config import RunConfig

# 1) 终态结果
response = await agent.run("总结 README.md")
print_result(response, work_dir=agent.work_dir)

# 2) 异步流式：工具/思考事件要流出来，必须 stream_intermediate_steps=True
await print_stream(
    agent.run_stream("重构 parser.py", config=RunConfig(stream_intermediate_steps=True)),
    work_dir=agent.work_dir,
)

# 3) 同步流式（run_stream_sync 已接受同样参数）
print_stream_sync(
    agent.run_stream_sync("...", config=RunConfig(stream_intermediate_steps=True)),
)
```

- `print_result(response, *, show_reasoning=True, show_tool_calls=True, work_dir=None, model_resolver=None)`
- `await print_stream(stream_iter, *, show_reasoning=True, show_tool_calls=True, work_dir=None, model_resolver=None)`
- `print_stream_sync(stream_iter, ...)`：接受 `AsyncIterator` 或 `Iterator`；传入
  coroutine 对象会直接 `TypeError`（`run()` 不是流）。

> 注意：`stream_intermediate_steps` 默认是 `False`，此时 `run_stream()` 只吐文本 delta，
> 工具调用与思考事件不会出现。要让 `print_stream` 打印 `🔧` 工具行，请在 `RunConfig` 里
> 打开 `stream_intermediate_steps=True`。`print_stream` 只渲染，**不会**替你改配置。

`Agent.print_response*` / `Agent.cli_app` 在 v1.x 保留为**过渡兼容层**，内部委托到上述函数，
docstring 已标注 deprecated；完整 CLI 请用 `from agentica.cli import main`。
删除计划见 [SDK v2 RFC](rfcs/sdk-v2-ai-agent-first-refactor.md) 第 2.3 节。

### Guardrails

```python
from agentica.guardrails import (
    InputGuardrail, OutputGuardrail,
    ToolInputGuardrail, ToolOutputGuardrail,
    input_guardrail, output_guardrail,
)
```

### Gateway — 独立发行包 `agentica-gateway`（产品用 `uv tool install "agentica[gateway]"`；当库用 `uv add agentica-gateway`）

```python
from agentica_gateway.main import app, main  # FastAPI app
from agentica_gateway.channels import (
    Channel, ChannelType, Message,
    FeishuChannel,    # 需 agentica-gateway[feishu]（agentica[gateway] 已含）
    TelegramChannel,  # 需 agentica-gateway[telegram]
    DiscordChannel,   # 需 agentica-gateway[discord]
    QQChannel,        # 需 agentica-gateway[qq]
    WeComChannel,     # 需 agentica-gateway[wecom]
    DingTalkChannel,  # 需 agentica-gateway[dingtalk]
    WeChatChannel,    # 需 agentica-gateway[wechat]
)
```

`agentica-gateway` 与 `agentica` 同版本发布，并精确锁定同版本的 `agentica`。旧路径 `agentica.gateway.*` 已移除，请改用 `agentica_gateway.*`。

详见 [Web 与桌面端](advanced/gateway.md)、[微信与 IM](advanced/im.md)。

### CLI（默认装的 Product Surface）

```bash
agentica             # 交互式模式
agentica --query "..."
```

CLI 是面向最终用户的产品入口，默认使用 `DeepAgent` 体验。CLI 参数、权限模式、技能安装、日常任务命令和 TUI 行为属于 Product Surface，不应作为嵌入式 SDK 的最小依赖假设。

### ACP（IDE 集成）— 基础安装自带，无需额外依赖

```python
from agentica.acp import ACPServer
```

ACP 走 stdio NDJSON，日志与 Agent 输出一律到 stderr；协议细节、会话恢复和第三方客户端示例见 [ACP 集成](advanced/acp.md)。

### MCP（Model Context Protocol）— `uv add "agentica[mcp]"`

```python
from agentica.mcp import MCPClient, MCPServer
```

### Tools 扩展 — 细粒度 extras

```python
# uv add "agentica[arxiv]"
from agentica.tools.arxiv_tool import ArxivTool

# uv add "agentica[yfinance]"
from agentica.tools.yfinance_tool import YFinanceTool

# uv add "agentica[crawl]"
from agentica.tools.url_crawler_tool import UrlCrawlerTool

# uv add "agentica[ddg]"
from agentica.tools.duckduckgo_tool import DuckDuckGoTool
```

超级组合（自己的项目用 `uv add`；产品隔离环境用 `uv tool install --force "agentica[…]"`）：

```bash
uv add "agentica[tools-search]"      # DDG + Wikipedia + Serper + Exa + Bocha
uv add "agentica[tools-research]"    # arxiv + wikipedia + newspaper + dblp
uv add "agentica[tools-finance]"     # yfinance
uv add "agentica[tools-media]"       # dalle + cogview + cogvideo + ocr + image/video analysis
```

---

## Tier 3：实验 / 过渡能力

以下能力**可能随时演进**。新代码不建议深度依赖；现有用户可继续使用，但 major 版本可能调整。

```python
# 子 Agent（建议新代码用 @tool + Agent() 组合）
from agentica.subagents import SubagentRegistry

# 技能 / 经验（自进化能力）
from agentica.skills import SkillRegistry
from agentica.experience import (
    ExperienceCompiler,
    SkillEvolutionManager,
    SkillLifecycleHooks,        # v1.4.3+ 扩展协议（admission / promotion / failure）
    NoopSkillLifecycleHooks,    # 默认 no-op 实现
)

# 压缩（引擎内部，尽量不直接依赖）
from agentica.compression import CompressionManager
```

---

## Internal（不对外承诺）

以下模块/路径属于内部实现，**外部代码不建议直接 import**，API 可能在任何 patch 版本变化：

- `agentica._internal.*`（如果未来新增）
- `agentica.utils.markdown_converter.MarkdownConverter`（内部文档转换工具）
- `agentica.runner.Runner`（Agent 的执行引擎，通过 Agent.run() 访问）
- `agentica.compression.*`（内部压缩管道）
- `agentica.session.*` 的读模型（`catalog` / `rows` / `trace` / `index` / `search`）属内部，不承诺稳定

---

## 默认 `__all__`（顶层 export）

`agentica/__init__.py` 的 `__all__` 保留了向后兼容的大量 export，包括便捷 alias 如：

- `Agent` / `RunResponse` / `RunEvent` / `Message` ...
- `OpenAIChat` / `DeepSeek` / `Claude` / ... (所有 model provider 别名)
- `BuiltinFileTool` / `BuiltinExecuteTool` / `CodeTool` / `McpTool` / ... (常用 tool)

**推荐的新代码风格**（明确的 import 路径，对标 agno）：

```python
# ✅ 推荐
from agentica import Agent, tool
from agentica.model.openai import OpenAIChat
from agentica.tools.builtin import BuiltinFileTool, BuiltinExecuteTool

# ✅ 也可以（顶层快捷 import 作为 v1.x 稳定 API 长期支持）
from agentica import Agent, OpenAIChat, BuiltinFileTool, BuiltinExecuteTool
```

---


## SDK v2 演进方向（AI-Agent-First）

完整方案见 [SDK v2 RFC](rfcs/sdk-v2-ai-agent-first-refactor.md)。本文档描述**当下可用**的
兼容面；下面是已经定下的方向性变更，供提前对齐：

| 方向 | v1 现状 | v2 目标 |
|---|---|---|
| 扩展机制 | `AgentHooks` + `RunHooks` + Guardrails + `HistoryFilter` 四套 | 统一洋葱模型 `Middleware` |
| 事件流 | `RunResponse` 兼任流式 chunk + `RunEvent` 字符串枚举 | `RunResult`（终态）+ `Event` 判别联合家族 |
| 工具 | `Tool` 实为工具集、`Function` 为单工具 | `Tool`（单工具）/ `Toolset`（工具集）/ `HostedTool` |
| 模型 | `OpenAIChat(id=...)` + 22 个 provider 别名 | `model="openai:gpt-4o"` / `OpenAIModel(model=...)` |
| Preset | `DeepAgent`（64 参子类） | `agentica.presets.coding_agent()` / `deep_agent()` |
| 终端渲染 | `Agent` 上的 `PrinterMixin` | 独立 `print_result()` / `print_stream()`（见上文） |

两个新入口已在 RFC 中定型（v1.x 尚未提供，届时以本文件的 Tier 1 列表为准）：

- `agent.subscribe(...)` / 统一事件总线 —— 取代 `agent._event_callback`，订阅一次即可
  收到流式文本、工具调用、压缩、重试、审批、子代理等全部事件。
- `agentica.run.stream(...)` —— 一等公民的 `AsyncIterator[Event]` 入口，与
  `agentica.run.run(...)` 成对，替代 v1 的 `agent.run_stream()` / `run_stream_sync()`。

### TypeScript 包：`@agentica-ai/sdk` 是 Gateway Client，不是 Agent SDK

`@agentica-ai/sdk`（目录 `sdk-ts/`）是**运行中的 `agentica-gateway` 的 HTTP/SSE 客户端**，
面向 Node/TypeScript 应用。模型、工具、记忆都留在 Python 进程里，浏览器/脚本只发起与
Web UI 相同的 REST/SSE 调用。它与本文档描述的**进程内嵌入式 Python Agent Harness SDK**
是两个不同的东西，请不要用 `@agentica-ai/sdk` 去找 `Agent` / `Middleware` / `stream()` 这些
Python SDK 概念。RFC 建议 v2 将其品牌收拢为 `@agentica-ai/client`（代码层零破坏）。

---

## 变更流程

对 Tier 1 / Tier 2 符号的任何变更（新增字段、改签名、重命名、删除）必须：

1. 在 PR 中说明变更理由与影响范围
2. Tier 1 变更需写 RFC 到 `docs/rfcs/`
3. 删除或改现有行为 → 必须 major bump
4. 新增参数必须有默认值，不破坏现有调用
5. `CHANGELOG.md` 列出变更

Tier 3 变更不要求 RFC，但建议说明 dogfood 发现与选择依据。
