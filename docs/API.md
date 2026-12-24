# Agentica Public API（SDK v2.0 分层与稳定度合约）

> **适用版本**：SDK v2.0（单页 AI-Agent-First 速查规范见 [`docs/SDK_V2_SPEC.md`](SDK_V2_SPEC.md)）
> **维护原则**：每次发版前检查本文档与代码的一致性。未列出的符号均视为 Internal，不承诺稳定。

---

## 稳定度分层

| Tier | 含义 | 变更规则 |
|------|------|----------|
| **Tier 1** | 顶层最小稳定面（24 个符号） | 在 v2.x 内不做破坏性变更；新增参数必须带默认值 |
| **Tier 2** | 命名空间模块化能力（Layer 0–3 & 可选扩展） | minor 内尽量不 break；major 允许调整 |
| **Tier 3** | 实验 / 进阶能力 | 可能演进；文档明确标注 |
| Internal | 内部实现 | 不承诺稳定；不建议外部直接 import |

## 四层架构（Layer 0–3）

```text
+-------------------------------------------------------------------+
| Product Surface                                                   |
| CLI (`agentica.cli`) / Gateway (`agentica-gateway`) / ACP / Cron  |
+-------------------------------------------------------------------+
| Layer 3: Product Presets (`agentica.presets`)                     |
| coding_agent() / workspace_agent() / deep_agent()                 |
+-------------------------------------------------------------------+
| Layer 2: Composable Capabilities                                  |
| agentica.middleware / agentica.toolsets / agentica.sessions       |
| agentica.sandbox / agentica.workspace / agentica.skills           |
+-------------------------------------------------------------------+
| Layer 1: Execution Loop & Events (`agentica`, `agentica.run`)     |
| Agent / run / stream / agent_loop / iter_run / Event / RunResult  |
+-------------------------------------------------------------------+
| Layer 0: Pure LLM Protocol (`agentica.llm`)                       |
| create_model / OpenAIModel / AnthropicModel / complete / stream   |
+-------------------------------------------------------------------+
```

---

## Tier 1：顶层 24 个稳定导出（`agentica/__init__.py`）

`import agentica` 仅急切加载 `__version__`（冷启动 <20ms，零重型依赖导入），其余 23 个符号全部通过 `__getattr__` 惰性加载：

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

核心语义约定（v2.0 破坏性收敛）：
- **`Tool`** = 单个可调用工具（`agentica.tools.base.Function`，与 `@tool` 一致）。
- **`Toolset`** = 工具集合基类（`agentica.tools.base.Toolset`）；**`HostedTool`** = 厂商托管工具（`agentica.tools.base.HostedTool`）。
- **`ToolContext[DepsT]`** = 泛型依赖注入上下文（`agentica.tools.context.ToolContext`，包含 `deps`/`session_id`/`run_id`/`tool_call_id`/`agent`，注入工具时自动从 LLM JSON Schema 隐藏）；Guardrail 专用 `ToolContext` 请从 `agentica.guardrails` 导入。
- **`run()` / `stream()` / `run_sync()` / `stream_sync()`** = 一等公民的异步/同步执行入口；`stream()` 产出 15 种强类型判别联合 `Event`（`ev.type` 字面量），与终态 `RunResult` 彻底分离。
  - **导入约定**：顶层 `agentica.run` 始终解析为异步协程函数 `agentica.run.streaming.run`（不会被 `agentica.run` 子包遮蔽）；导入子包符号请一律使用 `from agentica.run import ...` 或 `from agentica.run.response import ...`，不要写 `import agentica.run.streaming as s`。
- **`agent_loop()` / `iter_run()` / `TurnStep`** = 无状态底层循环与单步控制原语。
- **`create_model("provider:model_id", **kwargs)`** = 统一模型构造入口（取代 v1 的 `DeepSeekChat`/`QwenChat`/`PROVIDER_FACTORIES` 别名）。

---

## Tier 2：模块化子系统（Layer 0–3）

### Layer 0：纯 LLM 协议层（`agentica.llm`）

```python
from agentica.llm import (
    create_model,
    OpenAIModel, OpenAIResponsesModel, AnthropicModel,
    OllamaModel, LiteLLMModel, KimiModel,
    complete, stream_llm, complete_sync,
    register_llm_provider, unregister_llm_provider, list_llm_providers,
    Model, ModelResponse, Message, UserMessage, AssistantMessage, SystemMessage, ToolMessage,
    Usage, RequestUsage, TokenDetails, CostTracker,
)
```

底层厂商类也可从 `agentica.model.openai.chat.OpenAIChat`、`agentica.model.anthropic.claude.Claude` 等规范路径导入；`agentica.model.providers` 提供插件注册与 entry-point 发现。

### Layer 1：运行控制与强类型事件（`agentica.run`）

```python
from agentica.run import (
    run, stream, run_sync, stream_sync,
    agent_loop, iter_run, TurnStep,
    RunResult, RunResponse, RunBreakReason, RunOptions, RunMetadata, RunConfig, RunState,
    Event, RunStartedEvent, TextDeltaEvent, ReasoningDeltaEvent,
    ToolCallStartEvent, ToolCallEndEvent, CompactionStartEvent, CompactionEndEvent,
    ApprovalRequestedEvent, SteerInjectedEvent, SubagentEvent, GoalEvent,
    RetryEvent, RunFailedEvent, RunCancelledEvent, RunFinishedEvent,
)
```

### Layer 2：Middleware 洋葱模型（`agentica.middleware`）

```python
from agentica.middleware import (
    Middleware, MiddlewareChain,
    ModelCallRequest, ToolCallRequest, ToolCallOutcome,
    PermissionMiddleware, PermissionPolicy, ApprovalHandler,
    CompactionMiddleware, MemoryMiddleware, GuardrailMiddleware,
    SkillMiddleware, EvolutionMiddleware, GitSnapshotMiddleware, ShellHookMiddleware,
)
```

### Layer 2：标准化工具集（`agentica.toolsets`）

```python
from agentica.toolsets import (
    Toolset, FileToolset, ShellToolset, WebToolset, TodoToolset,
    MemoryToolset, VisionToolset, SubagentToolset, SkillToolset,
    MCPToolset, MultiMCPToolset, BrowserToolset, WorktreeToolset,
    AskUserToolset, CronToolset, SupervisionToolset, GoalToolset,
)
```

### Layer 2：Session 与 Sandbox（`agentica.sessions` / `agentica.sandbox`）

```python
from agentica.sessions import Session, SessionStore, InMemorySessionStore, JsonlSessionStore
from agentica.sandbox import (
    SandboxPolicy, SandboxConfig, OSSandboxPolicy,
    check_command_safety, is_read_only_command, is_catastrophic,
    redact_sensitive_text, sandbox_command, is_os_sandbox_available,
)
```

Session Log（单真相源 JSONL，需显式 `session_id`）：

```python
from agentica import Agent
from agentica.session.log import SessionLog

agent = Agent(model="openai:gpt-4o", session_id="my-session-001")
log = agent.session_log          # Optional[SessionLog]
log.analyze()                    # 与 GET /api/sessions/{id}/trace/analysis 同一 payload
log.format_trace()               # 与 CLI /trace 同一份文本
log.export("out.jsonl")          # kind="jsonl"（默认）| "analysis"
```

### Layer 3：产品预设（`agentica.presets`）

```python
from agentica.presets import coding_agent, workspace_agent, deep_agent

agent = coding_agent(model="openai:gpt-4o", work_dir=".", permission="auto", os_sandbox=True)
```

- `coding_agent()`：代码开发 preset（文件、Shell、Web、Vision、Subagent、Skills + `PermissionMiddleware` + 可选 OS Sandbox）。
- `workspace_agent()`：工作区持久记忆 preset（Workspace + `MemoryMiddleware` + 自动归档/抽取）。
- `deep_agent()`：完整 batteries-included preset（CLI / Gateway 默认底座；底层类 `DeepAgent` 仍在 `agentica.agent.deep`）。

### 终端渲染（独立函数，`agentica.agent.printer`）

v2.0 已从 `Agent` 继承链中移除 `PrinterMixin`（不再提供 `agent.print_response*()` / `agent.cli_app()`）。终端输出请使用模块级独立函数：

```python
from agentica.agent.printer import print_result, print_stream, print_stream_sync
from agentica.run.config import RunConfig

print_result(await agent.run("总结 README.md"), work_dir=agent.work_dir)
await print_stream(
    agent.run_stream("重构 parser.py", config=RunConfig(stream_intermediate_steps=True)),
    work_dir=agent.work_dir,
)
print_stream_sync(
    agent.run_stream_sync("...", config=RunConfig(stream_intermediate_steps=True)),
)
```

### Guardrails / Workspace / MCP / ACP

```python
from agentica.guardrails import (
    InputGuardrail, OutputGuardrail, ToolInputGuardrail, ToolOutputGuardrail,
    ToolContext, input_guardrail, output_guardrail,
)
from agentica.workspace import Workspace, WorkspaceConfig
from agentica.mcp import MCPClient, MCPServer        # pip install "agentica[mcp]"
from agentica.acp import ACPServer                   # stdio ACP server（零额外依赖）
```

### 第三方扩展工具包（`agentica-contrib-tools`）

22 个第三方集成工具已从核心 SDK 拆分至独立子包 `agentica-contrib-tools`（`pip install agentica-contrib-tools`）：

```python
from agentica_contrib_tools import (
    ArxivTool, CodeTool, DalleTool, DblpTool, E2BExecuteTool,
    HackerNewsTool, JinaTool, MemoriTool, NewspaperTool, SQLTool,
    WeatherTool, WikipediaTool, YFinanceTool,  # 等 22 个工具
)
```

### Gateway & TypeScript Client

- **Gateway**（`agentica-gateway`）：`from agentica_gateway.main import app, main`，独立同版本发行包。
- **CLI**：`agentica` / `from agentica.cli import main`，产品入口。
- **`@agentica-ai/sdk`（`sdk-ts/`）**：运行中 `agentica-gateway` 的 HTTP/SSE 客户端，而非进程内 Python Agent SDK。

---

## Tier 3：实验 / 进阶能力

```python
from agentica.subagents import SubagentRegistry, SubagentConfig
from agentica.skills import SkillRegistry, SkillLoader
from agentica.experience import (
    ExperienceCompiler, SkillEvolutionManager,
    SkillLifecycleHooks, NoopSkillLifecycleHooks,
)
```

---

## Internal（不对外承诺）

- `agentica.runner.Runner`（通过 `run()` / `stream()` / `agent_loop()` 访问）
- `agentica.compression.*`（内部压缩管道，外部请用 `CompactionMiddleware`）
- `agentica.session.*` 读模型（`catalog` / `rows` / `trace` / `index` / `search`）

---

## 变更流程

1. Tier 1 变更须在 `docs/rfcs/` 提出 RFC。
2. 删除或修改现有行为必须 major bump。
3. 新增参数必须带默认值，不破坏现有调用。
4. `CHANGELOG.md` 必须列出变更与迁移指引。
