# Agentica Examples (SDK v2)

Agentica 是一个 **Async-First**、分层清晰的 Python AI Agent SDK。所有顶层入口均从 `agentica` 导出，按需向下组合 `agentica.llm`、`agentica.toolsets`、`agentica.presets`、`agentica.middleware`、`agentica.sessions` 与 `agentica.sandbox`。

```python
# 核心执行 API（from agentica import ...）
result = await run(agent, "...")                    # async 非流式 -> RunResult
async for ev in stream(agent, "..."): ...           # async 流式   -> Event
result = run_sync(agent, "...")                     # sync 适配器  -> RunResult
for ev in stream_sync(agent, "..."): ...            # sync 流式    -> Event
async for ev in agent_loop(model, messages, ...): ...  # L1 无状态循环
async with iter_run(agent, "...") as steps: ...        # 逐步控制 TurnStep
```

## 快速开始

### 安装

```bash
uv add agentica
# 本地开发：pip install -e .
```

### 5 个核心 SDK v2 模式

#### 1. 最简 Agent 与 `run()` / `stream()`

```python
import asyncio
from agentica import Agent, run, stream
from agentica.run.events import TextDeltaEvent

async def main():
    agent = Agent(model="openai:gpt-4o-mini", instructions="Answer concisely.")
    res = await run(agent, "一句话介绍北京")
    print(res.content)

    async for ev in stream(agent, "再介绍一下上海"):
        if isinstance(ev, TextDeltaEvent):
            print(ev.delta, end="", flush=True)

asyncio.run(main())
```

#### 2. 无状态 L0 LLM 与 L1 `agent_loop()`

```python
from agentica import agent_loop
from agentica.llm import complete
from agentica.run.events import TextDeltaEvent

# L0：单轮无状态模型调用
reply = await complete("openai:gpt-4o-mini", ["一句话介绍 Agentica"])

# L1：无状态多轮 tool-calling 循环（不绑定 Agent 实例）
async for ev in agent_loop(
    "openai:gpt-4o-mini",
    [{"role": "user", "content": "查一下天气"}],
    tools=[get_weather],
):
    if isinstance(ev, TextDeltaEvent):
        print(ev.delta, end="", flush=True)
```

#### 3. 语义化 Toolset、Middleware 与依赖注入 (`ToolContext[DepsT]`)

```python
from dataclasses import dataclass
from agentica import Agent, Middleware, ToolContext, run, tool
from agentica.toolsets import FileToolset, ShellToolset

@dataclass
class AppDeps:
    user_id: str

@tool(is_read_only=True, concurrency_safe=True)
async def whoami(ctx: ToolContext[AppDeps]) -> str:
    """Return the active user id."""
    return ctx.deps.user_id

agent = Agent(
    model="openai:gpt-4o-mini",
    tools=[whoami, FileToolset(), ShellToolset()],
    middleware=[MyAuditMiddleware()],
)
res = await run(agent, "Who am I?", deps=AppDeps(user_id="alice"))
```

#### 4. 持久化 `Session` + `JsonlSessionStore`

```python
from agentica import Agent, Session, run
from agentica.sessions import JsonlSessionStore

store = JsonlSessionStore(base_dir="./sessions")
session = Session(session_id="demo-001", store=store)
agent = Agent(model="openai:gpt-4o-mini")

await run(agent, "记住暗号 42", session=session)
res = await run(agent, "我刚才说的暗号是多少？", session=session)
```

#### 5. 场景预设工厂 (`agentica.presets`)

```python
from agentica import run
from agentica.presets import coding_agent, workspace_agent, deep_agent
from agentica.sandbox import SandboxPolicy

coder = coding_agent(
    work_dir=".",
    sandbox_policy=SandboxPolicy(enabled=True, allowed_commands=["python", "pytest", "git"]),
)
res = await run(coder, "Run pytest and summarize failures")
```

---

## 示例目录

### 1. 基础用法 (`basic/`)

| # | 示例 | 描述 | 关键概念 |
|---|------|------|----------|
| 01 | [01_hello_world.py](basic/01_hello_world.py) | 最简单的 Agent：`await run(agent, ...)` 与 `run_sync()` | `Agent`, `run`, `run_sync` |
| 02 | [02_custom_prompt.py](basic/02_custom_prompt.py) | 自定义系统提示词、消息列表输入 | `instructions`, `description`, `Message` |
| 03 | [03_stream_output.py](basic/03_stream_output.py) | 流式输出与类型化事件 `match ev:` | `stream`, `stream_sync`, `TextDeltaEvent`, `ToolCallStartEvent` |
| 04 | [04_structured_output.py](basic/04_structured_output.py) | Pydantic 结构化输出 | `response_model`, `BaseModel` |
| 05 | [05_multi_turn.py](basic/05_multi_turn.py) | 多轮对话与历史记忆 | `add_history_to_context` |
| 06 | [06_vision.py](basic/06_vision.py) | 多模态：图片理解（URL / Base64） | `images`, 多模态输入 |
| 07 | [07_function_calling_auto_demo.py](basic/07_function_calling_auto_demo.py) | 手动 Loop vs Runner 自动 Agentic Loop | Function Calling, Agentic Loop |
| 07b | [07b_function_calling_sync.py](basic/07b_function_calling_sync.py) | 同步接口下的自动工具调用 | `run_sync` |
| 08 | [08_cli_app.py](basic/08_cli_app.py) | 终端交互式对话循环 | 交互式 REPL, `run` |
| 09 | [09_agent_loop_and_iter_run.py](basic/09_agent_loop_and_iter_run.py) | L1 无状态 `agent_loop` 与逐步控制 `iter_run` | `agent_loop`, `transform_messages`, `iter_run`, `TurnStep` |

### 2. 工具系统 (`tools/`)

| # | 示例 | 描述 | 关键概念 |
|---|------|------|----------|
| 01 | [01_custom_tool.py](tools/01_custom_tool.py) | 自定义函数工具 + `Toolset` 类工具 | `tools=[func]`, `Toolset`, `ShellToolset` |
| 02 | [02_async_tool.py](tools/02_async_tool.py) | async 工具（原生 `await`，零阻塞） | `async def` 工具, `run_in_executor` 自动包装 |
| 03 | [03_default_tools.py](tools/03_default_tools.py) | `ShellToolset` + 可选 contrib 工具（`JinaTool`） | `ShellToolset`, `agentica_contrib_tools` |
| 04 | [04_code_execution.py](tools/04_code_execution.py) | 代码执行与分析工具 | `ShellToolset`, `CodeTool` |
| 05 | [05_file_operations.py](tools/05_file_operations.py) | 文件操作工具集 | `FileToolset`, `ShellToolset` |
| 07 | [07_parallel_tools.py](tools/07_parallel_tools.py) | 多工具并行执行耗时对比 | `asyncio.gather()`, 并行 vs 串行 |
| 08 | [08_concurrency_safe_tools.py](tools/08_concurrency_safe_tools.py) | 并发安全分流：读工具并行、写工具串行 | `@tool(concurrency_safe=True)` |
| 09 | [09_cost_tracker.py](tools/09_cost_tracker.py) | 成本追踪：Token 用量 + USD 成本 | `CostTracker`, `RunResult.cost_summary` |
| 10 | [10_sandbox_config.py](tools/10_sandbox_config.py) | 沙箱策略：路径/命令隔离 | `SandboxPolicy`, `SandboxConfig`, `FileToolset`, `ShellToolset` |
| 11 | [11_cron_tool.py](tools/11_cron_tool.py) | 定时任务管理与 `CronToolset` | `CronToolset`, `cron_jobs` |
| 12 | [12_compression_and_loop.py](tools/12_compression_and_loop.py) | 上下文压缩 + Agent Loop 状态管理 | `prune_tool_results`, `CompressionManager` |
| 12b | [12_safety_demo.py](tools/12_safety_demo.py) | 危险命令检测、密钥脱敏与中断信号 | `check_command_safety`, `redact_sensitive_text` |

### 3. Agent 设计模式 (`agent_patterns/`)

| # | 示例 | 描述 | 关键概念 |
|---|------|------|----------|
| 01 | [01_agent_as_tool.py](agent_patterns/01_agent_as_tool.py) | Agent 作为工具嵌套调用 | `agent.as_tool()`, 编排器模式 |
| 02 | [02_parallelization.py](agent_patterns/02_parallelization.py) | `asyncio.gather` 多 Agent 并行执行 | `asyncio.gather(run(...))` |
| 03 | [03_team_collaboration.py](agent_patterns/03_team_collaboration.py) | 多 Agent 协作（`as_tool` 编排） | `agent.as_tool()`, 编排器模式 |
| 05 | [05_context_passing.py](agent_patterns/05_context_passing.py) | 上下文传递与共享 | `context={}`, `add_context=True` |
| 06 | [06_lifecycle_hooks.py](agent_patterns/06_lifecycle_hooks.py) | 生命周期钩子：Agent/Run/Archive 事件 | `AgentHooks`, `RunHooks`, `ConversationArchiveHooks` |
| 07 | [07_routing.py](agent_patterns/07_routing.py) | 路由模式：分诊 Agent 按语言分发 | Triage Agent, 路由分发 |
| 09 | [09_runtime_config.py](agent_patterns/09_runtime_config.py) | 运行时配置与预算控制 | `RunOptions`, `enable_tool`, `disable_tool` |
| 10 | [10_subagent_demo.py](agent_patterns/10_subagent_demo.py) | 文件配置驱动的只读子 Agent 委派 | `SubagentRegistry`, `agents/*.md` |
| 12 | [12_session_resume.py](agent_patterns/12_session_resume.py) | 持久化会话与断点续传 | `Session`, `InMemorySessionStore`, `JsonlSessionStore` |
| 14 | [14_fallback_models.py](agent_patterns/14_fallback_models.py) | 模型容灾自动降级 | `fallback_models`, `RunOptions(fallback_models=...)` |
| 15 | [15_middleware_and_di.py](agent_patterns/15_middleware_and_di.py) | 自定义 `Middleware` 与 `ToolContext[DepsT]` 依赖注入 | `Middleware`, `wrap_model_call`, `wrap_tool_call`, `ToolContext` |
| 16 | [16_presets.py](agent_patterns/16_presets.py) | 场景预设工厂：`coding_agent` / `workspace_agent` / `deep_agent` | `agentica.presets`, `SandboxPolicy` |

### 4. 安全护栏 (`guardrails/`)

| # | 示例 | 描述 | 关键概念 |
|---|------|------|----------|
| 01 | [01_input_guardrail.py](guardrails/01_input_guardrail.py) | 输入检查（关键词过滤、长度限制） | `@input_guardrail`, `GuardrailFunctionOutput` |
| 02 | [02_output_guardrail.py](guardrails/02_output_guardrail.py) | 输出检查 | `@output_guardrail` |
| 03 | [03_tool_guardrail.py](guardrails/03_tool_guardrail.py) | 工具输入/输出护栏 | `@tool_input_guardrail`, `@tool_output_guardrail`, `Toolset` |
| 04 | [04_streaming_guardrail.py](guardrails/04_streaming_guardrail.py) | 流式护栏：实时检测 + 提前终止 | `stream()`, `TextDeltaEvent`, 并行 guardrail agent |

### 5. 记忆系统 (`memory/`)

| # | 示例 | 描述 | 关键概念 |
|---|------|------|----------|
| 01 | [01_session_history.py](memory/01_session_history.py) | 会话历史：无历史 vs 多轮对话 vs 会话摘要 | `add_history_to_context`, `WorkingMemory.with_summary()` |
| 02 | [02_working_memory.py](memory/02_working_memory.py) | WorkingMemory：隔离、共享记忆、窗口控制 | `WorkingMemory`, `num_history_turns`, `max_messages` |
| 03 | [03_compression.py](memory/03_compression.py) | Token 计数与两层压缩 | `CompressionManager`, `prune_tool_results`, `ToolConfig` |
| 03b | [03_history_filter.py](memory/03_history_filter.py) | 历史消息过滤与裁剪 | `HistoryConfig`, `history_filter`, `run_sync` |
| 04 | [04_long_term_memory.py](memory/04_long_term_memory.py) | 长期记忆：持久化存取、多用户隔离、相关性召回 | `enable_long_term_memory`, `WorkspaceMemoryConfig` |
| 05 | [05_auto_memory.py](memory/05_auto_memory.py) | LLM 自动长期记忆与后台抽取 | `enable_long_term_memory`, `MemoryToolset`, `auxiliary_model` |

### 6. MCP 协议 (`mcp/`)

| # | 示例 | 描述 | 关键概念 |
|---|------|------|----------|
| 01 | [01_stdio.py](mcp/01_stdio.py) | Stdio 传输 | `MCPToolset`, `MCPServerStdio` |
| 02 | [02_sse_server.py](mcp/02_sse_server.py) / [02_sse_client.py](mcp/02_sse_client.py) | SSE 传输 | `MCPToolset`, Server / Client |
| 03 | [03_http_server.py](mcp/03_http_server.py) / [03_http_client.py](mcp/03_http_client.py) | Streamable HTTP 传输 | `MCPToolset`, Server / Client |
| 04 | [04_json_config.py](mcp/04_json_config.py) | JSON 配置加载 | `MCPToolset.from_config`, `MCPConfig` |

### 7. 模型提供商 (`model_providers/`)

基于 L0 `agentica.llm` 统一接口，支持无状态 `complete()` / `stream_llm()` 与 `Agent` 集成。

| # | 示例 | 描述 | 关键概念 |
|---|------|------|----------|
| 01 | [01_openai.py](model_providers/01_openai.py) | OpenAI | `OpenAIModel`, `complete`, `stream_llm` |
| 02 | [02_deepseek.py](model_providers/02_deepseek.py) | DeepSeek（含推理模型） | `create_model("deepseek:...")`, `ReasoningDeltaEvent` |
| 03 | [03_zhipuai.py](model_providers/03_zhipuai.py) | 智谱 AI (GLM) | `create_model("zhipuai:...")`, `UserMessage`, `stream_llm` |
| 04 | [04_custom_endpoint.py](model_providers/04_custom_endpoint.py) | 自定义 OpenAI 兼容端点、Anthropic、Ollama | `OpenAIModel`, `AnthropicModel`, `OllamaModel` |
| 05 | [05_litellm.py](model_providers/05_litellm.py) | LiteLLM 统一接口（100+ 提供商） | `LiteLLMModel` |
| 06 | [06_kimi_coding.py](model_providers/06_kimi_coding.py) | Kimi for Coding（扩展思考） | `KimiModel`, `stream_sync`, `ReasoningDeltaEvent` |

### 8. 技能系统 (`skills/`)

| # | 示例 | 描述 | 关键概念 |
|---|------|------|----------|
| 01 | [01_skill_basics.py](skills/01_skill_basics.py) | 技能基础 | `register_skill`, `get_skill_registry` |
| 02 | [02_web_research.py](skills/02_web_research.py) | 网络研究技能 | `FileToolset`, `ShellToolset`, `WebToolset`, `SubagentToolset` |
| 03 | [03_custom_skill.py](skills/03_custom_skill.py) | 自定义技能 | `SkillToolset`, YAML frontmatter |
| 04 | [04_skills_with_agent.py](skills/04_skills_with_agent.py) | 技能与 Agent 集成 | `SkillToolset`, `ShellToolset`, `run_sync` |

### 9. 内置工具集场景 (`builtin_tools/`)

| # | 示例 | 描述 | 关键概念 |
|---|------|------|----------|
| 01 | [01_basic.py](builtin_tools/01_basic.py) | 组合内置 Toolset | `FileToolset`, `ShellToolset`, `WebToolset`, `TodoToolset`, `SubagentToolset` |
| 02 | [02_file_operations.py](builtin_tools/02_file_operations.py) | 文件操作 | `FileToolset` (`read_file`, `write_file`, `apply_patch`, `glob`, `grep`) |
| 03 | [03_code_execute_demo.py](builtin_tools/03_code_execute_demo.py) | 代码执行与修复 | `FileToolset`, `ShellToolset` |
| 04 | [04_web_search_demo.py](builtin_tools/04_web_search_demo.py) | 网页搜索与抓取 | `WebToolset` |

### 10. 可观测性 (`observability/`)

| # | 示例 | 描述 | 关键概念 |
|---|------|------|----------|
| 01 | [01_langfuse.py](observability/01_langfuse.py) | Langfuse 追踪集成 | `create_model(..., langfuse_tags=...)` |
| 02 | [02_token_tracking.py](observability/02_token_tracking.py) | Token 用量统计与成本估算 | `count_text_tokens`, `response.metrics` |
| 03 | [03_usage_tracking.py](observability/03_usage_tracking.py) | 跨请求 Usage 聚合 | `Usage`, `RequestUsage`, `TokenDetails` |

### 11. CLI / 自进化 / ACP / 目标循环 / 完整应用

| 目录 | 示例 | 描述 |
|------|------|------|
| `cli/` | [01_cli_demo.py](cli/01_cli_demo.py) | `agentica` 命令行工具多种用法 |
| `cli/` | [02_deep_agent_demo.py](cli/02_deep_agent_demo.py) | `deep_agent()` 预设交互式演示 |
| `cli/` | [03_goal_loop_demo.py](cli/03_goal_loop_demo.py) | Goal Loop 驱动与暂停恢复 |
| `self_evolution/` | [01_self_evolution_e2e.py](self_evolution/01_self_evolution_e2e.py) | 经验采集 -> 技能生成 -> 跨会话应用闭环 |
| `acp/` | [acp_demo.py](acp/acp_demo.py) | ACP (Agent Communication Protocol) 演示 |
| `goal/` | [task_runner.py](goal/task_runner.py) / [task_dag_runner.py](goal/task_dag_runner.py) | `deep_agent()` + `run_goal()` 多任务调度 |
| `applications/` | [deep_research/main.py](applications/deep_research/main.py) | 深度研究助手 (`deep_agent()`, `RunOptions`) |
| `applications/` | [customer_service/main.py](applications/customer_service/main.py) | 意图分类 + 客服响应双 Agent |
| `applications/` | [financial_research/main.py](applications/financial_research/main.py) | 6-Agent 金融研究流水线 |

---

## 学习路径

### 入门

1. `basic/01_hello_world.py` — 第一个 Agent（`await run(agent, ...)`）
2. `basic/03_stream_output.py` — 流式输出与类型化事件（`stream()` + `match ev:`）
3. `basic/06_vision.py` — 多模态图片理解
4. `tools/01_custom_tool.py` — 自定义工具与 `Toolset`

### 进阶

1. `basic/09_agent_loop_and_iter_run.py` — L1 `agent_loop` 与逐步控制 `iter_run`
2. `agent_patterns/15_middleware_and_di.py` — `Middleware` 拦截与 `ToolContext[DepsT]` 依赖注入
3. `agent_patterns/12_session_resume.py` — `Session` + `JsonlSessionStore` 持久化与恢复
4. `agent_patterns/16_presets.py` — `coding_agent` / `workspace_agent` / `deep_agent` 预设
5. `agent_patterns/02_parallelization.py` — `asyncio.gather(run(...))` 并行执行
6. `guardrails/04_streaming_guardrail.py` — 流式实时护栏

### 高级

1. `agent_patterns/03_team_collaboration.py` — 多 Agent 协作（`as_tool()` 编排）
2. `agent_patterns/10_subagent_demo.py` — 只读子 Agent 委派
3. `goal/task_runner.py` — `run_goal()` 多任务循环
4. `mcp/01_stdio.py` — `MCPToolset` 协议集成
5. `applications/financial_research/main.py` — 6-Agent 金融研究流水线

---

## 分层架构速览

```
┌──────────────────────────────────────────────────────────────────┐
│                     L3 预设与编排层 (Presets)                      │
│  coding_agent() / workspace_agent() / deep_agent()               │
├──────────────────────────────────────────────────────────────────┤
│                     L2 Agent 执行与会话层                         │
│  run() / stream() / run_sync() / stream_sync() / iter_run()      │
│  Agent / Session / Middleware / ToolContext / RunOptions         │
├──────────────────────────────────────────────────────────────────┤
│                     L1 无状态循环层                               │
│  agent_loop()  — LLM <-> tool_calls 循环，产出类型化 Event         │
├──────────────────────────────────────────────────────────────────┤
│                     L0 模型与工具层                               │
│  agentica.llm:      create_model / complete / stream_llm         │
│  agentica.toolsets: FileToolset / ShellToolset / WebToolset ...  │
│  agentica.sandbox:  SandboxPolicy / OSSandboxPolicy              │
└──────────────────────────────────────────────────────────────────┘
```
