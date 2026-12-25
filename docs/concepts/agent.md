# Agent 与 Presets

`Agent` 是 Agentica SDK v2 的核心抽象——它声明身份、模型、工具集与中间件，并通过统一的 `run()` / `stream()` / `iter_run()` 入口执行。

## 基本结构

```text
Agent
├── Model          # L0 (agentica.llm): LLM 推理与流式协议
├── Tools/Toolsets # L2 (agentica.toolsets): 与外部世界交互的能力集合
├── Middleware     # L2 (agentica.middleware): 洋葱拦截链（权限/压缩/守卫/记忆）
├── Session        # L2 (agentica.sessions): 与 Agent 解耦的会话存储
├── Workspace      # 持久化工作区（AGENTS.md / MEMORY.md / 经验）
└── Instructions   # 行为指令与 PromptConfig
```

## 创建与运行 Agent

### 最小示例

```python
import asyncio
from agentica import Agent, run

async def main():
    agent = Agent(model="zhipuai:glm-4.7-flash")
    result = await run(agent, "一句话介绍北京")
    print(result.content)

asyncio.run(main())
```

### 完整配置示例（Agent + Toolsets + Middleware）

```python
import asyncio
from agentica import Agent, run, RunOptions
from agentica.toolsets import WebToolset
from agentica.middleware import CompactionMiddleware, MemoryMiddleware
from agentica.agent.config import PromptConfig, ToolConfig
from agentica.workspace import Workspace

async def main():
    agent = Agent(
        name="Research Assistant",
        model="openai:gpt-4o",
        instructions=[
            "你是一个专业的研究助手，擅长收集和整理最新信息",
            "搜索时使用多个关键词进行验证，确保信息准确",
            "用中文回答，条理清晰，附上信息来源",
        ],
        tools=[WebToolset(provider="duckduckgo")],
        middleware=[
            CompactionMiddleware(enable_evict=True, enable_auto_compact=True),
            MemoryMiddleware(
                workspace=Workspace("./workspace"),
                load_memory=True,
                auto_archive=True,
            ),
        ],
        prompt_config=PromptConfig(
            markdown=True,
            add_datetime_to_instructions=True,
        ),
        tool_config=ToolConfig(tool_call_limit=20),
        add_history_to_context=True,
        num_history_turns=5,
    )

    result = await run(
        agent,
        "2026 年 AI Agent 工程领域最重要的进展有哪些？",
        options=RunOptions(max_turns=10, max_cost_usd=0.5),
    )
    print(result.content)

asyncio.run(main())
```

## 参数分层

### 第一层：核心定义

| 参数 | 类型 | 说明 |
|------|------|------|
| `model` | `str \| Model` | `"provider:model_id"` 字符串或 `Model` 实例 |
| `name` | `str` | Agent 名称，注入到 System Prompt |
| `description` | `str` | Agent 描述，作为 System Prompt 开头 |
| `instructions` | `str \| List[str] \| Callable` | 行为指令，支持动态计算 |
| `tools` | `List[Tool \| Toolset \| Callable]` | 工具与工具集列表 |
| `middleware` | `List[Middleware]` | 洋葱模型中间件链 |
| `workspace` | `Workspace \| str` | 持久化工作空间 |
| `session_id` | `str` | 会话 ID（启用 JSONL 会话持久化与恢复） |
| `response_model` | `Type[BaseModel]` | 结构化输出（Pydantic 模型） |

### 第二层：会话历史与可观测性

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enable_long_term_memory` | `bool` | `False` | 启用长期记忆工具、检索和相关 hooks |
| `enable_experience_capture` | `bool` | `False` | 启用 experience 捕获与自进化 hooks |
| `add_history_to_context` | `bool` | `False` | 将历史消息加入上下文 |
| `num_history_turns` | `Optional[int]` | `None` | 保留最近 N 轮历史；`None` 表示重放当前上下文窗口内全部轮次 |
| `use_structured_outputs` | `bool` | `False` | 严格 JSON 结构化输出（部分 API 支持） |
| `debug` | `bool` | `False` | 启用调试日志 |
| `enable_tracing` | `bool` | `False` | 启用 Langfuse tracing |

### 第三层：打包配置

| 参数 | 类型 | 说明 |
|------|------|------|
| `prompt_config` | `PromptConfig` | 提示词工程配置 |
| `tool_config` | `ToolConfig` | 工具调用与压缩底层配置 |
| `long_term_memory_config` | `WorkspaceMemoryConfig` | 工作空间记忆配置 |

## 运行方式

Agentica SDK v2 提供统一的模块级执行原语（async-first）：

```python
import asyncio
from agentica import Agent, run, stream, run_sync, stream_sync, iter_run, agent_loop, Message
from agentica.run.events import TextDeltaEvent, ToolCallStartEvent, RunFinishedEvent

agent = Agent(model="zhipuai:glm-4.7-flash")

# 1. 异步非流式（推荐，生产环境）
async def example_async():
    res = await run(agent, "你好")
    print(res.content)

# 2. 异步流式（15 种强类型 Event）
async def example_stream():
    async for ev in stream(agent, "写一首诗"):
        match ev:
            case TextDeltaEvent(delta=t):
                print(t, end="", flush=True)
            case ToolCallStartEvent(name=n):
                print(f"\n[tool] {n}")
            case RunFinishedEvent(result=r):
                print(f"\n完成 | break_reason={r.break_reason}")

# 3. 逐轮步进控制（可在轮间检查、steer 或 cancel）
async def example_iter():
    async with iter_run(agent, "检查当前项目并给建议") as steps:
        async for step in steps:
            print(f"Turn {step.turn}: tools={len(step.tool_calls)}")

# 4. 同步入口（脚本 / Jupyter）
res = run_sync(agent, "你好")
for ev in stream_sync(agent, "写一首诗"):
    if isinstance(ev, TextDeltaEvent):
        print(ev.delta, end="", flush=True)

# 5. 无状态底层循环（零 Workspace、零磁盘 I/O）
async def example_loop():
    async for ev in agent_loop(
        "deepseek:deepseek-chat",
        [Message(role="user", content="17 * 29 = ?")],
        transform_messages=lambda ms: ms[-20:],
        max_turns=8,
    ):
        if isinstance(ev, TextDeltaEvent):
            print(ev.delta, end="", flush=True)
```

| 入口 | 类型 | 适用场景 |
|------|------|----------|
| `run(agent, msg, ...)` | `async -> RunResult` | FastAPI、异步服务、生产环境 |
| `stream(agent, msg, ...)` | `AsyncIterator[Event]` | 实时流式响应与事件驱动 UI |
| `run_sync(agent, msg, ...)` | `sync -> RunResult` | 脚本、Jupyter |
| `stream_sync(agent, msg, ...)` | `Iterator[Event]` | 同步代码中的流式输出 |
| `iter_run(agent, msg, ...)` | `async with -> AsyncIterator[TurnStep]` | 逐轮观测、人工审批、中途注入 |
| `agent_loop(model, messages, ...)` | `AsyncIterator[Event]` | 无状态自定义编排、零副作用循环 |
| `print_result(await run(agent, msg))` | `agentica.agent.printer` | 终端格式化打印 |

## Instructions（指令）

### 静态指令

```python
from agentica import Agent

agent = Agent(
    model="openai:gpt-4o-mini",
    instructions=[
        "你是一个 Python 代码审查专家",
        "重点检查：安全漏洞、性能瓶颈、代码可读性",
        "发现问题时，提供具体的修复建议和代码示例",
        "使用中文回复，格式清晰",
    ],
)
```

### 动态指令（基于上下文计算）

```python
from datetime import date
from agentica import Agent

def get_instructions(agent) -> list[str]:
    instructions = ["你是一个智能助手"]
    if date.today().weekday() >= 5:
        instructions.append("今天是周末，优先考虑娱乐和生活类问题")
    if agent.session_state.get("expert_mode"):
        instructions.append("使用专业术语，提供深度分析")
    return instructions

agent = Agent(model="openai:gpt-4o-mini", instructions=get_instructions)
```

### 完整 System Prompt

```python
from datetime import date
from agentica import Agent
from agentica.agent.config import PromptConfig

agent = Agent(
    model="openai:gpt-4o-mini",
    prompt_config=PromptConfig(
        system_prompt=lambda a: f"你是 {a.name}，今天是 {date.today()}。",
    ),
)
```

## PromptConfig（进阶）

```python
from agentica import Agent
from agentica.agent.config import PromptConfig

agent = Agent(
    model="zhipuai:glm-4.7-flash",
    prompt_config=PromptConfig(
        task="分析用户提供的数据并给出洞察",
        role="数据分析师",
        guidelines=["使用统计方法验证结论", "图表描述要详细"],
        expected_output="分析报告：问题→数据→结论→建议",
        markdown=True,
        output_language="中文",
        add_datetime_to_instructions=True,
        enable_agentic_prompt=False,
        minimal=False,
    ),
)
```

> 如需注入防幻觉、防提示词泄露或工具约束策略，直接在 `Agent(instructions=...)` 中声明，或通过 `agentica.middleware.GuardrailMiddleware` 统一拦截。

### `enable_agentic_prompt`：自主 Agent 模式

开启后，System Prompt 注入 `soul.md`、`tools.md`（仅当注册文件工具时）、`heartbeat.md` 三个模块，适合多步骤工程任务（`coding_agent()` / `deep_agent()` 默认开启）。

### `minimal` 模式

跳过常规 Prompt 组装，最低 token 消耗：

```python
agent = Agent(
    model="zhipuai:glm-4.7-flash",
    prompt_config=PromptConfig(minimal=True),
)
```

也可通过环境变量 `AGENTICA_SIMPLE=1` 启用。

## RunResult 与强类型 Event

`run()` 返回 `RunResult`（即终态结果对象）：

```python
from agentica import Agent, run, RunBreakReason

agent = Agent(model="zhipuai:glm-4.7-flash")
result = await run(agent, "分析这段代码的时间复杂度")

result.content           # str 或 Pydantic BaseModel
result.model             # 实际使用的模型 ID
result.run_id            # 本次运行唯一 ID
result.agent_id          # Agent 唯一 ID
result.metrics           # token 用量与耗时
result.tool_calls        # List[ToolCallInfo]（扁平属性：tc.tool_name / tc.tool_args / tc.is_error）
result.reasoning_content # 推理链文本（DeepSeek-R1 等推理模型）
result.is_complete       # 是否正常完成
result.break_reason      # None 或 RunBreakReason 枚举值
result.context_compactions  # Layer 2 换窗次数
```

`stream()` 产出的 15 种 `Event`（均位于 `agentica.run.events`，以 `ev.type` 字面量判别）：
`RunStartedEvent`, `TextDeltaEvent`, `ReasoningDeltaEvent`, `ToolCallStartEvent`, `ToolCallEndEvent`, `CompactionStartEvent`, `CompactionEndEvent`, `ApprovalRequestedEvent`, `SteerInjectedEvent`, `SubagentEvent`, `GoalEvent`, `RetryEvent`, `RunFailedEvent`, `RunCancelledEvent`, `RunFinishedEvent`。

## Presets（Layer 3：`agentica.presets`）

SDK v2 将预配置工厂统一收口到 `agentica.presets`：

| Preset | 组成 | 适用场景 |
|--------|------|----------|
| `coding_agent()` | `FileToolset` + `ShellToolset` + `TodoToolset` + 可选 Web/Vision/Subagent/Skill + `CompactionMiddleware` + `PermissionMiddleware` + `GitSnapshotMiddleware` | 代码开发、测试、仓库自动化（不隐式读写 `~/.agentica/workspace`） |
| `workspace_agent()` | `MemoryToolset` + `MemoryMiddleware` + `CompactionMiddleware` + `PermissionMiddleware` | 个人知识助手、跨会话记忆（默认无文件写/Shell 权限） |
| `deep_agent()` | 完整产品级 `DeepAgent` 底座（含所有内置工具、Workspace、压缩、经验捕获） | CLI / Gateway / ACP / 无人值守全功能任务 |

```python
from agentica import run, Middleware
from agentica.presets import coding_agent, workspace_agent, deep_agent

class AuditMiddleware(Middleware):
    async def wrap_tool_call(self, state, req, call_next):
        print(f"CALL {req.name}")
        return await call_next(req)

# 1. 代码开发 Preset（透明组合，可挂载 extra_tools / extra_middleware）
coder = coding_agent(
    model="openai:gpt-4o",
    work_dir="./my-project",
    permission="auto",
    os_sandbox=True,
    extra_middleware=[AuditMiddleware()],
)

# 2. 记忆助手 Preset
assistant = workspace_agent(
    model="openai:gpt-4o-mini",
    workspace="./workspace",
    user_id="alice",
)

# 3. 全产品能力 Preset
full = deep_agent(
    model="openai:gpt-4o",
    work_dir="./my-project",
    workspace="./workspace",
    permission="auto",
)

result = await run(coder, "运行 pytest 并总结失败原因")
```

### 系统沙箱（`agentica.sandbox`）

SDK 和 CLI 一样，默认在本机直接执行（`os_sandbox=False`）。开启 OS 沙箱后，`execute` 的每条命令由内核约束（macOS Seatbelt / Linux bubblewrap）：仅允许写入 `work_dir`、临时目录和包缓存，屏蔽 `~/.ssh` / `.env`，默认断网。

```python
from agentica.presets import coding_agent
from agentica.sandbox import SandboxPolicy

policy = SandboxPolicy(
    enabled=True,
    writable_dirs=["./my-project"],
    os_sandbox=True,
)
agent = coding_agent(
    model="openai:gpt-4o",
    work_dir="./my-project",
    permission="auto",
    sandbox_policy=policy,
    approval_handler=my_approval_handler,
)
```

- 沙箱可用性通过实际运行只读 profile 功能探测，不可用时构造阶段直接报错，不会静默降级为本机直跑。
- 单独组装 `Agent` 时，可将 `SandboxPolicy(...).to_sandbox_config()` 传给 `ShellToolset(sandbox_config=...)` 与 `FileToolset(sandbox_config=...)`。

## Session 与多轮对话（`agentica.sessions`）

SDK v2 推荐通过显式 `Session` 解耦会话历史与不可变的 `Agent` 定义：

```python
import asyncio
from agentica import Agent, Session, run
from agentica.sessions import InMemorySessionStore, JsonlSessionStore

async def main():
    agent = Agent(model="zhipuai:glm-4.7-flash")

    # 1. 内存会话（零磁盘副作用）
    session = Session("chat-001", store=InMemorySessionStore())
    r1 = await run(agent, "我叫小明，是一名 Python 开发者", session=session)
    r2 = await run(agent, "你还记得我的名字吗？", session=session)
    print(r2.content)

    # 2. 持久化 JSONL 会话（可跨进程恢复）
    disk_session = Session("research-001", store=JsonlSessionStore("./sessions"))
    await run(agent, "我在研究上下文压缩算法", session=disk_session)

asyncio.run(main())
```

如果直接在 `Agent` 上传入 `session_id="..."` 与 `add_history_to_context=True`，也可以沿用 `agent.session_log` 写入与 CLI `/resume`、`/trace` 同源的 JSONL：

```python
agent = Agent(model="openai:gpt-4o-mini", session_id="my-session-001", add_history_to_context=True)
await run(agent, "继续上次的话题")

log = agent.session_log
print(log.format_trace())
log.export("my-session-001.jsonl")
```

## clone()：并行 Agent

`clone()` 创建独立副本，重置运行时状态并隔离 HTTP 客户端，适合并发执行：

```python
import asyncio
from agentica import Agent, run

async def main():
    base = Agent(model="openai:gpt-4o", instructions=["你是一个代码审查专家"])
    files = ["auth.py", "database.py", "api.py"]
    results = await asyncio.gather(*(run(base.clone(), f"审查 {f}") for f in files))
    for f, r in zip(files, results):
        print(f"=== {f} ===\n{r.content}")

asyncio.run(main())
```

## System Prompt 前缀缓存结构

Agentica 将整个 System Message 冻结在会话生命周期内，最大化 LLM Prefix Cache 命中率：

```text
┌─ STATIC ZONE（跨会话不变）──────────────────────────────┐
│  description, task, role, instructions, guidelines     │
├─ SEMI-STATIC ZONE（会话首轮冻结）───────────────────────┤
│  workspace context (AGENTS.md 链), session guidance     │
── VOLATILE_SYSTEM_MARKER ──
├─ VOLATILE ZONE（冻结快照 + 日期精确到天）───────────────┤
│  workspace memory (冻结), experiences (冻结), datetime  │
└────────────────────────────────────────────────────────┘
```

## 长期记忆（Workspace & MemoryMiddleware）

跨会话持久化记忆可通过 `MemoryMiddleware` + `MemoryToolset`（或直接使用 `workspace_agent()`）：

```python
from agentica import Agent, run
from agentica.workspace import Workspace
from agentica.middleware import MemoryMiddleware
from agentica.toolsets import MemoryToolset

ws = Workspace(path="./my_workspace", user_id="alice")
agent = Agent(
    model="openai:gpt-4o-mini",
    tools=[MemoryToolset()],
    middleware=[
        MemoryMiddleware(
            workspace=ws,
            load_context=True,
            load_memory=True,
            recall_memories=True,
            auto_archive=True,
        ),
    ],
)
```

直接读写 Workspace 记忆（不经过 LLM）：

```python
from agentica.workspace import Workspace

ws = Workspace("./my_workspace", user_id="alice")
ws.initialize()
await ws.write_memory_entry(
    title="Python 风格偏好",
    content="优先使用类型注解和简洁的函数拆分。",
    memory_type="feedback",
    description="python coding style type hints",
)
hits = ws.search_memory("python 风格", limit=5)
```

## 长任务（Goal Loop）

```python
from agentica import Agent, create_model
from agentica.run.events import RunEventType

agent = Agent(
    session_id="refactor-task",
    model=create_model("deepseek:deepseek-chat"),
    auxiliary_model=create_model("deepseek:deepseek-chat", max_tokens=4096),
)

def on_goal_event(event_type: RunEventType, payload: dict) -> None:
    print(event_type.value, payload)

result = await agent.run_goal(
    "在 examples/ 下新增一个 mcp_client 示例并验证可运行",
    token_budget=200_000,
    wall_clock_budget_sec=1800,
    turn_budget=None,
    event_callback=on_goal_event,
)
print(result.status, result.turns_used, result.response_content)
```

## 下一步

- [Model 与 LLM 层](model.md) -- `create_model`、多提供商与安全机制
- [工具系统](tools.md) -- Toolsets、`@tool` 与 `ToolContext[DepsT]`
- [Memory & Workspace](memory.md) -- 长期记忆机制
- [Middleware & Hooks](../advanced/hooks.md) -- 洋葱中间件与生命周期扩展
- [Guardrails](../advanced/guardrails.md) -- `GuardrailMiddleware` 安全守卫
- [RunOptions](../advanced/run-config.md) -- 运行时配置（Cost Budget、超时、Fallback）
- [API 参考](../api/agent.md) -- 完整 API 文档
