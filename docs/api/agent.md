# SDK API 参考

> 一页纸 AI-Agent-First 速查规范见 [`docs/SDK_V2_SPEC.md`](../SDK_V2_SPEC.md)；完整稳定度分层见 [`docs/API.md`](../API.md)。

## Tier 1 顶层导出（24 个符号）

```python
from agentica import (
    __version__,
    Agent,
    run, stream, run_sync, stream_sync,
    agent_loop, iter_run, TurnStep,
    Tool, Toolset, HostedTool, tool, ToolContext,
    Middleware,
    Event,
    RunResult, RunOptions, RunMetadata, RunBreakReason,
    Session,
    Model, Message, create_model,
)
```

---

## Agent

```python
from agentica import Agent
```

核心 Agent 类，声明模型、指令、工具集与中间件链。

### 构造参数

#### 第一层：核心定义

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model` | `str \| Model` | `None` | `"provider:model_id"` 字符串或 `Model` 实例 |
| `auxiliary_model` | `Model` | `None` | 低成本副模型（记忆抽取、自动审查、goal 裁判等） |
| `fallback_models` | `List[Model]` | `[]` | 跨厂商备用模型链（按调用切换） |
| `name` | `str` | `None` | Agent 名称 |
| `agent_id` | `str` | 自动 UUID | Agent 唯一标识 |
| `description` | `str` | `None` | Agent 描述（用于 `as_tool()` / 多代理协作） |
| `instructions` | `str \| List[str] \| Callable` | `None` | 行为指令 |
| `tools` | `List[Tool \| Toolset \| HostedTool \| Callable]` | `None` | 工具与工具集列表 |
| `middleware` | `List[Middleware]` | `None` | 洋葱模型中间件列表 |
| `workspace` | `Workspace \| str` | `None` | 持久化工作空间 |
| `session_id` | `str` | `None` | 会话 ID（启用 JSONL SessionLog） |
| `response_model` | `Type[BaseModel]` | `None` | Pydantic 结构化输出模型 |

#### 第二层：会话历史与可观测性

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enable_long_term_memory` | `bool` | `False` | 启用长期记忆工具与 hooks |
| `enable_experience_capture` | `bool` | `False` | 启用经验捕获 hooks |
| `add_history_to_context` | `bool` | `False` | 将历史消息加入上下文 |
| `num_history_turns` | `Optional[int]` | `None` | 保留历史轮数上限（`None` 表示当前窗口全部轮次） |
| `use_structured_outputs` | `bool` | `False` | 严格 JSON 结构化输出 |
| `debug` | `bool` | `False` | 调试日志 |
| `enable_tracing` | `bool` | `False` | Langfuse 追踪 |

#### 第三层：打包配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `prompt_config` | `PromptConfig` | `PromptConfig()` | 提示词构建配置 |
| `tool_config` | `ToolConfig` | `ToolConfig()` | 工具调用与压缩底层配置 |
| `long_term_memory_config` | `WorkspaceMemoryConfig` | `WorkspaceMemoryConfig()` | 工作空间记忆配置 |

### 常用方法

| 方法 | 说明 |
|------|------|
| `as_tool(tool_name=None, tool_description=None)` | 将 Agent 封装为可被其他 Agent 调用的工具 |
| `clone()` | 创建独立副本（重置运行时状态与模型连接，用于并发） |
| `cancel()` | 协作式取消当前运行 |
| `working_memory.messages` | 当前会话消息列表（`List[Message]`） |

---

## 执行入口（Layer 1：`agentica` / `agentica.run`）

```python
from agentica import run, stream, run_sync, stream_sync, agent_loop, iter_run, TurnStep
```

### `async run(...) -> RunResult`

```python
res = await run(
    agent,
    "分析当前目录代码",
    session=session,              # 可选 Session
    deps=my_deps,                 # 可选 DI 依赖，注入到 ToolContext[DepsT]
    options=RunOptions(max_turns=10, max_cost_usd=0.5),
)
```

### `async stream(...) -> AsyncIterator[Event]`

```python
from agentica.run.events import TextDeltaEvent, ToolCallStartEvent, ToolCallEndEvent, RunFinishedEvent

async for ev in stream(agent, "总结 README.md", session=session, deps=my_deps, options=opts):
    match ev:
        case TextDeltaEvent(delta=t):
            print(t, end="", flush=True)
        case ToolCallStartEvent(name=n):
            print(f"\n[tool] {n}")
        case RunFinishedEvent(result=res):
            print(f"\nDone ({res.break_reason})")
```

### `run_sync(...)` / `stream_sync(...)` 及 `Agent` 实例方法

- 同步包装 `run_sync(agent, ...)` / `stream_sync(agent, ...)` 的签名与 `run()` / `stream()` 一致，适合脚本与 Jupyter。
- `Agent` 实例也提供对称的方法式入口：`await agent.run(...)`、`async for ev in agent.stream(...)`、`agent.run_sync(...)`、`agent.stream_sync(...)`，语义与顶层函数完全一致。

### `agent_loop(...) -> AsyncIterator[Event]`

无状态 ReAct 循环，直接驱动 `Model` + `messages` + `tools`，零 `Workspace` / 零磁盘 I/O，不修改调用方传入的列表和模型：

```python
async for ev in agent_loop(
    "deepseek:deepseek-chat",
    [Message(role="user", content="计算 17 * 29")],
    tools=[my_tool],
    system="Be concise.",
    transform_messages=lambda ms: ms[-20:],
    max_turns=10,
    max_cost_usd=0.2,
    deps=my_deps,
    middleware=[my_mw],
):
    ...
```

### `iter_run(...)`

逐轮异步上下文管理器，每轮产出 `TurnStep`，支持在轮间观察、中途纠偏或中止：

```python
async with iter_run(agent, "重构 parser.py", session=session, options=opts) as steps:
    async for step in steps:
        print(step.turn, len(step.tool_calls))
```

### 终端格式化打印（`agentica.agent.printer`）

使用模块级独立函数渲染运行结果或流式输出：

```python
from agentica import run, stream, stream_sync
from agentica.agent.printer import print_result, print_stream, print_stream_sync

print_result(await run(agent, "解释量子计算"), work_dir=agent.work_dir)
await print_stream(stream(agent, "解释量子计算"), work_dir=agent.work_dir)
print_stream_sync(stream_sync(agent, "解释量子计算"))
```

---

## RunOptions 与 RunMetadata

```python
from agentica import RunOptions, RunMetadata
```

### `RunOptions`

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_turns` | `Optional[int]` | `None` | 最大循环轮数 |
| `max_cost_usd` | `Optional[float]` | `None` | 单次运行费用上限（USD） |
| `timeout` | `Optional[float]` | `None` | 总运行超时秒数 |
| `first_token_timeout` | `Optional[float]` | `None` | 首 token 超时秒数 |
| `idle_timeout` | `Optional[float]` | `None` | 流式静默超时秒数 |
| `output_type` | `Optional[Type[Any]]` | `None` | 本次运行的结构化输出 Pydantic 类型 |
| `tool_choice` | `Optional[str \| Dict]` | `None` | 工具选择策略 |
| `enabled_tools` | `Optional[List[str]]` | `None` | 本次运行允许的工具白名单 |
| `fallback_models` | `List[Model \| str]` | `[]` | 本次运行的备用模型链 |
| `metadata` | `Optional[RunMetadata]` | `None` | 产品面来源与调度元数据 |

### `RunMetadata`

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `source` | `RunSource` | `RunSource.sdk` | 运行来源（sdk / cli / gateway / cron / acp） |
| `channel` | `Optional[str]` | `None` | 具体渠道（如 `"wechat"` / `"web"`） |
| `automated_input` | `bool` | `False` | 是否为软件自动投递消息 |
| `input_meta` | `Optional[Dict[str, Any]]` | `None` | 写入 session log 的附加结构化元数据 |
| `ticket_id` | `Optional[str]` | `None` | 调度追踪 ID |
| `on_user_logged` | `Optional[Callable[[], None]]` | `None` | `user` 条目落盘后的回调 |

---

## RunResult 与 RunBreakReason

```python
from agentica import RunResult, RunBreakReason
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `content` | `Any` | 响应正文（`str` 或 Pydantic `BaseModel`） |
| `model` | `str` | 实际应答的模型 ID |
| `run_id` | `str` | 运行 ID |
| `session_id` | `str` | 会话 ID |
| `messages` | `List[Message]` | 消息历史 |
| `usage` | `Optional[Usage]` | 标准化 Token 用量 |
| `metrics` | `Dict` | 性能指标（token、耗时） |
| `tool_calls` | `List[ToolCallInfo]` | 扁平化的工具调用列表（`tool_name`, `tool_args`, `content`, `is_error`, `elapsed`） |
| `reasoning_content` | `Optional[str]` | 推理模型思考链 |
| `is_complete` | `bool` | 是否正常完成 |
| `break_reason` | `Optional[RunBreakReason]` | 中断原因（`DEATH_SPIRAL` / `MAX_TURNS` / `COST_BUDGET` / `OUTPUT_TRUNCATED` / `EMPTY_RESPONSE`） |
| `context_compactions` | `int` | Layer 2 换窗次数 |
| `fallback_used` | `bool` | 是否使用了备用模型 |

---

## Event（15 种强类型判别联合）

```python
from agentica.run.events import (
    Event,
    RunStartedEvent,
    TextDeltaEvent,
    ReasoningDeltaEvent,
    ToolCallStartEvent,
    ToolCallEndEvent,
    CompactionStartEvent,
    CompactionEndEvent,
    ApprovalRequestedEvent,
    SteerInjectedEvent,
    SubagentEvent,
    GoalEvent,
    RetryEvent,
    RunFailedEvent,
    RunCancelledEvent,
    RunFinishedEvent,
)
```

每个事件均带有字面量 `ev.type`（如 `"text.delta"`、`"tool.call.start"`、`"run.finished"`）和 `ev.to_dict()`。

---

## Presets（`agentica.presets`）

```python
from agentica.presets import coding_agent, workspace_agent, deep_agent
```

| 工厂函数 | 说明 |
|----------|------|
| `coding_agent(model=None, *, work_dir=None, permission="auto", os_sandbox=False, sandbox_policy=None, approval_handler=None, extra_tools=None, extra_middleware=None, ...)` | 透明组合的代码开发 Agent |
| `workspace_agent(model=None, *, workspace=None, permission="auto", auto_archive=True, auto_extract=True, recall_memories=False, extra_tools=None, extra_middleware=None, ...)` | 轻量工作区记忆助手（无文件写/Shell 工具） |
| `deep_agent(model=None, *, work_dir=None, workspace=None, permission=None, os_sandbox=False, sandbox_policy=None, approval_handler=None, extra_tools=None, extra_middleware=None, ...)` | 完整产品级 `DeepAgent` 工厂 |

---

## Session（`agentica.sessions`）

```python
from agentica import Session
from agentica.sessions import SessionStore, InMemorySessionStore, JsonlSessionStore

session = Session("my-session", store=JsonlSessionStore("./sessions"))
await run(agent, "你好", session=session)
```

---

## Model 与 LLM 层（`agentica.llm`）

```python
from agentica import create_model, Model, Message
from agentica.llm import (
    OpenAIModel, OpenAIResponsesModel, AnthropicModel, GeminiModel,
    OllamaModel, LiteLLMModel, KimiModel,
    complete, stream_llm, complete_sync,
    register_llm_provider, list_llm_providers,
)
```

---

## PromptConfig / ToolConfig / WorkspaceMemoryConfig

```python
from agentica.agent.config import PromptConfig, ToolConfig, WorkspaceMemoryConfig
```

- `PromptConfig`：`system_prompt`, `task`, `role`, `guidelines`, `expected_output`, `additional_context`, `add_datetime_to_instructions`, `enable_agentic_prompt`, `output_language`, `markdown`, `minimal`。
- `ToolConfig`：`support_tool_calls`, `tool_call_limit`, `tool_choice`, `enable_evict`, `enable_auto_compact`, `compact_token_limit`, `compression_manager`（压缩相关字段推荐通过 `CompactionMiddleware` 配置）。
- `WorkspaceMemoryConfig`：`load_workspace_context`, `load_workspace_memory`, `recall_memories`, `max_memory_entries`, `recall_timeout`, `auto_archive`, `auto_extract_memory`（推荐通过 `MemoryMiddleware` 配置）。

---

## 实用工具

```python
from agentica.utils.tokens import count_tokens, count_text_tokens
from agentica.utils.log import set_log_level_to_debug, set_log_level_to_info, logger

tokens = count_text_tokens("Hello, world!", model_id="gpt-4o")
tokens = count_tokens(messages, tools=tools, model_id="gpt-4o")
```
