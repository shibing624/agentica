# RFC: Agentica SDK v2 重构方案 — 面向 AI-Agent-First 的极简正交 Harness 架构

- **状态**：Implemented（Phases 1–4 全部落地，单页契约见 `docs/SDK_V2_SPEC.md`）
- **基线**：`agentica` v1.6.x（`main` 分支，337 个 Python 文件 / 122,946 行）
- **范围**：`agentica` Python SDK 内核、模块分层与命名规范、工具包裁剪、下游产品面（CLI / Gateway / IM / Web / Desktop / ACP / Cron / TS SDK）影响评估与迁移路线
- **关联文档**：`docs/API.md`、`docs/rfcs/dependency-layering.md`、`docs/rfcs/thin-gateway-common-backend-api.md`

---

## 0. 背景与第一设计原则

### 0.1 为什么必须重构

Agentica 当前的内核实战能力很强（Prompt Cache 稳定性、跨厂商协议与 thinking 兼容、OS 级沙箱、单真相源 JSONL `SessionLog`、精确 `CostTracker`、`RunBreakReason` 机器码、惰性导入启动优化），但对外 SDK 接口在支撑自家 CLI / Desktop / Gateway / IM 产品演进的过程中持续膨胀，已经呈现出明显的**“哑铃型失衡”**：

- **顶层过厚**：产品开关和科研特性不断倒灌进 `Agent` / `DeepAgent` / `XxxConfig`。
- **中间层缺位**：缺少统一的洋葱模型 Middleware 和强类型事件流。
- **底层原语暴露不够**：`Model` 承担了 700+ 行工具执行、`Agent` 挂载 20+ 瞬态运行字段无法安全并发、没有公开的无状态 `agent_loop()` 原语，外部扩展（甚至自家 CLI/Gateway）被迫直接操作 `_event_callback` 等私有属性。

### 0.2 核心设计原则：**AI-Agent-First + Async-First**

过去 SDK 设计的隐含前提是“人类开发者在 IDE 里敲点号看自动补全”。**这个前提已经过时**——未来调用、组装、维护 SDK 的第一使用者是 **AI Coding Agent**。本重构方案以 **AI-Agent-First** 为最高优先级，同时坚决保留 **Async-First**：

1. **零歧义、单一真相源（One Way to Do It）**
   - AI 写代码最大的失误来源不是“不会查文档”，而是**同一个概念存在多套写法、别名和隐式覆盖规则**（例如 `id=` vs `model=`、`permission_mode` vs `sandbox` vs `sandbox_config`、`AgentHooks` vs `RunHooks` vs `Guardrails`、`RunEvent` vs `RunEventType`）。
   - 重构后：**每一种意图只有唯一一条规范路径**，消灭静默覆盖与历史双别名。
2. **语义自解释，拒绝无意义缩写**
   - 模块名、类名、参数名必须一眼表达业务职责，**禁止 `ext`、`misc`、`common`、`helpers` 这类无语义命名**（开发者和 AI 看到 `agentica.ext` 根本不知道里面有什么）。
   - 按职责直白命名：`agentica.llm`、`agentica.middleware`、`agentica.toolsets`、`agentica.sessions`、`agentica.presets`、`agentica.sandbox`、`agentica.subagents`。
3. **正交小原语 + 可组合洋葱模型（借鉴 Pi + LangChain 1.0）**
   - 借鉴 **Pi (`pi-mono`)**：把 Harness 拆成严格分层的乐高（纯 LLM 协议层 → 无状态 `agent_loop` → 薄 `Agent` / `Session` → 产品预设），每层可独立替换。
   - 借鉴 **LangChain 1.0 / DeepAgents**：用统一的 **Middleware 洋葱模型** 吸收所有横切逻辑（压缩、权限、审批、记忆、脱敏、Guardrail、自进化、日志），让 `Agent` 构造函数永远保持 ≤12 个核心参数。
4. **Token 友好的紧凑 API 面**
   - 将 Tier 1 公开 API 收敛到 **≤25 个符号**，整份 SDK 契约（类型签名 + 关键语义）可控制在 ~2,000 tokens 内，AI 一次读完即可零幻觉正确编码。
5. **Fail-Loud + 机器可决策契约**
   - 非法参数组合在构造期立即抛出带修复建议的异常；运行状态、事件流、中断原因（`RunBreakReason`）全部强类型化，绝不要求调用方 regex 猜文本。
6. **保留 Async-First（性能与并发基石）**
   - 核心执行路径保持原生 `asyncio`（`async def run()`、`AsyncIterator[Event]`、并发只读工具调度、协作/强取消、异步子代理、流式背压）。
   - `run_sync()` / `stream_sync()` 仅作为极薄外层适配保留，不反向污染核心设计。

---

## 1. 现状定量诊断与竞品 PK

### 1.1 当前 SDK 公开面实测数据

| 指标 | 当前实测值 | 代码出处 | 问题性质 |
|---|---|---|---|
| 顶层 `__all__` 导出数 | **238 个符号**（eager 14 + provider 别名 22 + lazy 202） | `agentica/api_registry.py` | 顶层沦为杂物间，Tier 1/2/3/Internal 混杂 |
| `Agent.__init__` 参数量 | **41 个关键字参数** | `agentica/agent/base.py:337-387` | 职责过载，产品/科研开关耦合进核心 |
| `DeepAgent.__init__` 参数量 | **64 个关键字参数** | `agentica/agent/deep.py:128-202` | 完整抄写 `Agent` 参数 + 10+ `include_*` 开关 |
| `Agent` 公开成员 | **56 个公开方法 + 38 个公开属性**（5 个 Mixin，2,287 行） | `agentica/agent/base.py` | 大量内部协调方法未私有化；20+ `_run_*` 瞬态字段导致无法安全并发 |
| Config Dataclass 字段总数 | **8 个类，共 109 个字段** | `agentica/agent/config.py`, `agentica/run/config.py` | 归属错乱（`ToolConfig` 含压缩/权限/配额/子代理） |
| `Model` 基类体量 | **2,098 行，40 个公开方法** | `agentica/model/base.py` | 内含 700+ 行工具执行、guardrails、审批、脱敏、图片压缩，强耦合无法复用 |
| 扩展 / 拦截体系数量 | **4 套并存**（`AgentHooks` + `RunHooks` + 22 符号 `Guardrails` + `shell_hooks`） | `agent/hooks.py`, `guardrails/`, `shell_hooks/` | 职责重叠且 `RunHooks` 只能观察不能改写 |
| 事件系统数量 | **2 套割裂**（`RunEvent` 14 项 + `RunEventType` 10 项 + 私有 `_event_callback`） | `run/response.py`, `run/events.py` | `run_stream()` yield 29 字段 `RunResponse`；`docs/API.md:68` 甚至把返回类型错写成 `AsyncIterator[RunEvent]` |

### 1.2 与主流 Agent / Harness SDK 横向对比

| 维度 | **Agentica（现状）** | **Pi (`pi-mono`)** | **LangChain 1.0 / DeepAgents** | **OpenAI Agents SDK** | **PydanticAI** | **Agentica v2（目标）** |
|---|---|---|---|---|---|---|
| **顶层导出数** | 238 | <20 / 包 | 极简入口 + 分层子包 | ~30 | ~25 | **≤25（Tier 1 最小面）** |
| **核心构造参数** | 41 (`Agent`) / 64 (`DeepAgent`) | ~10 | ~10 + `middleware=[]` | ~12 | ~12 | **≤12 + `middleware=[]`** |
| **Agent 并发安全** | 否（瞬态字段挂实例） | 是（无状态 `agentLoop`） | 是（Graph State 隔离） | 是（不可变 Agent + 静态 Runner） | 是（无状态 Agent） | **是（不可变定义 + 独立 `RunState`）** |
| **Model 层纯粹度** | 差（2098 行含工具执行） | 极佳（`pi-ai` 纯协议） | 极佳 | 极佳 | 极佳 | **极佳（`agentica.llm` 纯无状态适配）** |
| **扩展与拦截** | 4 套机制割裂，仅旁路观察 | `transformContext` + `subscribe` | 统一洋葱 Middleware | Hooks + Guardrails | 强类型 `RunContext[DepsT]` | **统一洋葱 Middleware + 强类型 `ToolContext[DepsT]`** |
| **流式事件流** | `RunResponse` + 私有 `_event_callback` | 判别联合 `AgentEvent` | 统一事件流 | 判别联合 `StreamEvent` | 强类型事件 + `iter()` | **单一判别联合 `Event` + `stream()` + `agent_loop()`** |
| **AI 编码友好度** | 低（多别名、隐式覆盖、私有逃生舱） | 高（原语少、边界硬） | 高（Middleware 一致） | 高（概念少） | 高（全强类型） | **极高（AI-Agent-First 原生设计）** |

---

## 2. 全仓代码盘点：保留 / 抽象改造 / 剥离 / 删除清单

对 `agentica/` 全部 30 个目录与文件（337 文件，122,946 行）逐一盘点，明确哪些是核心资产、哪些需要抽象重构、哪些应当剥离出核心包或直接删除。

### 2.1 `agentica/` 全量模块处置矩阵

| 模块 / 文件 | 现状规模 | 处置结论 | 具体问题与改造动作 |
|---|---:|---|---|
| **`agentica/model/`** | 37 files / 11,499 L | **重度抽象解耦** | 拆出纯净无状态 `agentica.llm`（仅负责协议适配、流式解析、Prompt Cache、thinking 兼容、cost/usage）。**将 `Model.run_function_calls()`（700+ 行）、guardrails、审批、工具脱敏彻底迁出到 `runner/tool_executor.py`**；消除 `detached_copy()` / `_agent_ref` 等补丁。 |
| **`agentica/agent/`** | 19 files / 12,344 L | **重度瘦身 + 拆分** | 1. `base.py`（2287 L）拆为不可变 `Agent`（≤350 L）+ `RunState`；移除 5 个 Mixin 中的 `PrinterMixin`（删 `cli_app`/`print_response*`）；内部方法全部私有化或下沉。<br>2. `deep.py`（64 参子类）重写为 `agentica.presets` 薄工厂函数。<br>3. `config.py`（109 字段）拆散归位到对应 Middleware / Toolset / Sandbox。<br>4. `hooks.py`（1852 L）拆掉业务实现，仅保留核心 `Middleware` 协议；`ConversationArchiveHooks` / `MemoryExtractHooks` / `IntentTrackHooks` 迁入 `agentica.middleware.memory`，`ExperienceCaptureHooks` 迁入 `agentica.experience`。<br>5. `approvals.py`（1444 L）+ `permissions.py` + `reviewer.py` 封装为清晰的 `PermissionMiddleware` + 公开 `ApprovalHandler` 协议。<br>6. `goals.py` / `goal_gates.py` / `goal_mixin.py` 从 `Agent` 继承链解耦，改为独立 `GoalRunner` / `GoalMiddleware`。 |
| **`agentica/runner/`** | 11 files / 6,532 L | **提升为公开原语** | 解除 Internal 黑盒限制：抽离 `ToolExecutor`，公开无状态底层原语 `agent_loop()` 与单步迭代器 `iter_run()`；将 6 个 Mixin 的共享状态收拢进显式 `RunState` 对象；**统一发射强类型 `Event`，彻底移除 `_event_callback` / `_subagent_event_callback`**。 |
| **`agentica/run/`** | 7 files / 1,085 L | **合并与精简** | 1. **合并 `RunEvent` 与 `RunEventType`** 为单一强类型判别联合 `Event`（`TextDelta`、`ReasoningDelta`、`ToolStart`、`ToolEnd`、`CompactStart`、`SubagentEvent`、`RunFinished` 等）。<br>2. `RunResponse` 瘦身为 `RunResult`（仅作为终态结果，不再兼任流式 chunk）。<br>3. `RunConfig`（22 字段）瘦身为 `RunOptions`（≤8 个通用参数），Gateway/CLI 专用的 `channel` / `automated_input` / `input_meta` / `ticket_id` / `on_user_logged` 移入 `RunMetadata`。 |
| **`agentica/tools/`** | 69 files / 25,844 L | **大规模拆分 + 命名修正 + 裁剪** | 详见 §2.2 专项盘点：重命名 `Tool`↔`Toolset`、`Function`→`Tool`；内置 Harness 工具迁入 `agentica.toolsets`；**将 30+ 个历史第三方集成工具（~15,000 行）移出核心包或废弃删除**。 |
| **`agentica/guardrails/`** | 4 files / 1,040 L | **精简合并（大裁剪）** | **22 个导出符号过度设计**。并入 `Middleware`（提供薄封装 `InputGuardrail` / `OutputGuardrail` / `ToolGuardrail` 3 个辅助类 + 1 个 `GuardrailViolation` 异常，删掉其余 18 个笛卡尔积样板类与独立 runner）。 |
| **`agentica/compression/`** | 13 files / 3,628 L | **保留内核 + Middleware 化** | 核心算法（校准、prune、换窗、reactive compact）非常优秀，保持不动；对外封装为 `CompactionMiddleware`，从 `ToolConfig` 解耦。 |
| **`agentica/session/`** | 9 files / 9,652 L | **保留并提为一线抽象** | 单真相源 JSONL transcript 与读模型设计极佳；对外抽象出 `SessionStore` Protocol + 默认 `JsonlSessionStore`，使 `Agent` / `run()` 可原生插拔内存态或磁盘态会话，不再通过 `session_id` + `enable_session_log` 隐式触发落盘。 |
| **`agentica/memory/`** | 7 files / 1,491 L | **收敛职责** | `WorkingMemory` 与 `Session` 消息态统一，消灭两份内存历史副本；跨会话 recall / intents / summarizer 封装为 `MemoryMiddleware`。 |
| **`agentica/workspace.py`** | 1 file / 1,641 L | **拆分瘦身** | 1641 行单文件职责过杂（路径管理 + AGENTS.md + MEMORY.md + 日记 + 候选记忆 + 归档 + 报告）。拆为 `workspace/` 目录下的小模块，并作为 `WorkspaceMemoryMiddleware` 的存储后端，不再硬编码进 `Agent.__init__`。 |
| **`agentica/experience/`** | 9 files / 2,807 L | **剥离为独立可选能力** | 自进化与论文实验链路（`ExperienceConfig` 15 参 + `SkillUpgradeConfig` 9 参）完全从 `Agent` 构造函数剥离，对外仅通过 `EvolutionMiddleware` 挂载。 |
| **`agentica/skills/`** | 8 files / 2,867 L | **保留 + Toolset/Middleware 化** | 封装为 `SkillToolset` + `SkillMiddleware`（负责 `<available_skills>` 提示注入与 `/skill` 展开），从 `Agent` 构造函数剥离。 |
| **`agentica/subagents/`** | 5 files / 3,031 L | **保留 + 统一事件冒泡** | 封装为 `SubagentToolset`，子代理事件直接接入统一 `Event` 总线，去掉 `parent._subagent_event_callback` 暗通道；`Agent.as_tool()` 增强支持结构化入参、取消传播、usage 汇总。 |
| **`agentica/mcp/`** | 6 files / 1,226 L | **保留 + Toolset 化** | 封装为 `MCPToolset`（async context manager 管理连接生命周期），替换 `ToolConfig.auto_load_mcp` 隐式自动加载魔法。 |
| **`agentica/shell_hooks/`** | 8 files / 1,338 L | **保留 + Middleware 化** | 实现为 `ShellHookMiddleware`，与其他中间件走同一条拦截管线，消除命名歧义。 |
| **`agentica/supervision/`** | 3 files / 650 L | **保留（产品/长程扩展）** | 保持在 `agentica.supervision`，作为 `SupervisionToolset` 按需挂载，不进顶层 `__all__`。 |
| **`agentica/live/`** | 2 files / 1,788 L | **保留（跨会话协作扩展）** | 保持在 `agentica.live`，移出顶层 `__all__`。 |
| **`agentica/git/`** | 4 files / 1,347 L | **保留（Coding Harness 能力）** | 作为 `WorktreeToolset` 与 `GitSnapshotMiddleware` 的底层支撑。 |
| **`agentica/prompts/`** | 12 files / 423 L | **保留 + 简化** | 配合精简 `PromptConfig`（删掉过时的 `prevent_hallucinations`、`prevent_prompt_leakage`、`limit_tool_access`、`use_default_user_message` 等早期 phidata 遗留开关）。 |
| **`agentica/config/`** | 6 files / 1,339 L | **保留（仅限产品与 CLI/Gateway 共享）** | Profiles / prefs / env 解析供 `agentica.presets`、CLI、Gateway 复用；**核心 `Agent` 构造不再隐式读全局 `~/.agentica` 副作用**；移出顶层 `__all__`。 |
| **`agentica/security/`** | 2 files / 242 L | **保留** | 与 `tools/os_sandbox.py`、`tools/safety.py` 合并归入 `agentica.sandbox`（语义统一）。 |
| **`agentica/notify/`** | 4 files / 1,057 L | **保留 + 改为 Event 订阅者** | 改成订阅统一 `Event` 总线的普通 listener，不再硬编码写死在 `Runner._emit_event()` 里（`runner/core.py:104-110`）。 |
| **`agentica/ticket.py`** | 1 file / 163 L | **保留（作为 RunMetadata 字段）** | 保持轻量上下文追踪，但不作为顶层一等参数暴露给普通 SDK 用户。 |
| **`agentica/utils/`** | 24 files / 4,461 L | **内部化（全部移出顶层导出）** | 清理 `write_audio_to_file`、`count_*_tokens` 等顶层导出；仅保留必要公共工具函数在 `agentica.utils`。 |
| **`agentica/__init__.py` & `api_registry.py`** | 2 files / 641 L | **彻底重写** | 顶层 `__all__` 从 **238 缩减到 ≤25**；删除 13 个硬编码过时模型名的 Provider 工厂函数及其 22 个别名（改用统一的 `model="provider:model_id"` 字符串解析 + `agentica.llm` 显式类）。 |
| **`agentica/cli/`** | 49 files / 20,642 L | **Product Surface（适配新 SDK）** | 见 §4 详细改造评估。 |
| **`agentica/acp/`** | 7 files / 2,231 L | **Product Surface（适配新 SDK）** | 见 §4 详细改造评估。 |
| **`agentica/cron/`** | 5 files / 1,936 L | **Product Surface（适配新 SDK）** | 见 §4 详细改造评估。 |

### 2.2 `agentica/tools/` 专项裁剪清单（69 文件 / 25,844 行）

`agentica/tools/` 占全仓 21% 的代码量，里面混杂了 **4 类完全不同层次的东西**，必须做清晰切分与断舍离：

1. **核心工具原语（留 `agentica/tools/`）**：
   - `base.py`（重构为 `Tool`、`Toolset`、`HostedTool`、`ToolCall`、`ToolContext`）、`decorators.py`（`@tool`）、`origin.py`、`helpers.py`、`interrupt.py`、`patch.py`。
2. **Harness 内置工具集（迁入 `agentica/toolsets/`）**：
   - `builtin/file_tool.py` → `FileToolset`
   - `builtin/execute_tool.py` + `background_processes.py` + `job_watch.py` → `ShellToolset`
   - `builtin/web_tools.py` → `WebToolset`
   - `builtin/task_state_tools.py` → `TodoToolset` + `MemoryToolset`
   - `builtin/vision_tool.py` → `VisionToolset`
   - `builtin_task_tool.py` → `SubagentToolset`
   - `skill_tool.py` → `SkillToolset`
   - `mcp_tool.py` + `use_capability_tool.py` → `MCPToolset`
   - `ask_user_question_tool.py`、`worktree_tool.py`、`cron_tool.py`、`supervise_tool.py`、`self_manage_tool.py`、`goal_tool.py`、`browser_tool.py`、`lsp_tool.py`、`lsp_diagnostics.py` → 产品级 Toolset（归 `agentica/toolsets/`，按需组合）。
3. **沙箱与安全（迁入 `agentica/sandbox/`）**：
   - `os_sandbox.py`、`safety.py` + `agentica/security/`。
4. **建议直接剥离出主包 / 移入独立 `agentica-tools-contrib` 或废弃删除的历史第三方工具（~32 个文件，约 12,000+ 行）**：
   - 明显与 Harness 核心无关的早期 phidata 风格单点封装：
     - `airflow_tool.py`、`apify_tool.py`、`arxiv_tool.py`、`baidu_search_tool.py`、`cli_tool.py`（与 `execute` 重复）、`code_tool.py`、`cogvideo_tool.py`、`cogview_tool.py`、`dalle_tool.py`、`dblp_tool.py`、`duckduckgo_tool.py`、`e2b_tool.py`、`hackernews_tool.py`、`jina_tool.py`、`memori_tool.py`、`newspaper_tool.py`、`persistent_python_tool.py`、`resend_tools.py`、`run_nb_code_tool.py`、`search_bocha_tool.py`、`search_exa_tool.py`、`search_mcp_tool.py`、`search_serper_tool.py`、`sql_tool.py`、`url_crawler_tool.py`、`video_analysis_tool.py`、`video_download_tool.py`、`volc_tts_tool.py`、`weather_tool.py`、`wikipedia_tool.py`、`yfinance_tool.py`、`zhipu_web_search_tool.py`、`cos_tool.py`、`registry.py`。
   - **处置建议**：
     - 保留仍有产品使用的少量适配器（如 `cos_tool.py`、`search_serper_tool.py` / `search_exa_tool.py` / `search_bocha_tool.py` / `duckduckgo_tool.py` 作为 `WebToolset` 的可插拔 backend）。
     - 其余 ~25 个低频第三方工具在 v2.0 迁出为独立社区包 `agentica-contrib-tools`（或直接下线，改为推荐 MCP / 5 行 `@tool`），可一次性为 `agentica` 减重 **10,000+ 行维护负担** 和大量 `pyproject.toml` 碎片 extras。

### 2.3 明确可删除的冗余抽象清单

| 待删除项 | 位置 | 删除理由 |
|---|---|---|
| 13 个 Provider 工厂函数 + 22 个顶层别名 | `agentica/__init__.py:96-306` | 硬编码过时模型名（`grok-beta`、`doubao-1.5-pro-32k` 等）；统一改为 `model="deepseek:deepseek-chat"` 或 `OpenAIModel(...)` |
| `Agent` 上的 `PrinterMixin`（`cli_app` + 4 个 `print_response*`） | `agentica/agent/printer.py` | 终端打印不属于核心 `Agent` 实体，拆为独立函数 `agentica.cli.print_result()` |
| `AgentHooks` 基类 | `agentica/agent/hooks.py:49-72` | 只有 `on_start`/`on_end`，与 `Middleware` 完全重复 |
| 18 个冗余 Guardrail 样板类/异常/Runner | `agentica/guardrails/` | 保留 3 个薄封装并入 `Middleware`，砍掉四维笛卡尔积类爆炸 |
| `RunEvent`（CamelCase）与 `RunEventType`（dot-case）双枚举 | `run/response.py:24`, `run/events.py:27` | 合并为单一强类型 `Event` 判别联合类 |
| `PromptConfig` 中的历史遗留布尔开关 | `agent/config.py:48,70-72` | `use_default_user_message`、`prevent_hallucinations`、`prevent_prompt_leakage`、`limit_tool_access` 属于早期 prompt 拼接遗留，应由显式 `instructions` 或 `Middleware` 控制 |
| `Model.run_function_calls()` 及其 700 行工具循环状态机 | `agentica/model/base.py:991-1710` | 归属严重错误，彻底迁移到 `ToolExecutor` |
| `agent._event_callback` / `agent._subagent_event_callback` | `agentica/agent/base.py:260,673` | 用统一的 `stream()` / `Middleware.on_event()` 替代 |

---

## 3. 目标架构与语义化 API 设计

### 3.1 四层正交包结构（全语义化命名，拒绝 `ext`）

```text
Layer 3 — Product Surfaces & Presets（有产品观点的开箱组装，绝不反向污染 Core）
├── agentica.presets            # coding_agent(), workspace_agent(), deep_agent()
├── agentica.cli                # 终端产品
├── agentica.acp                # IDE stdio 协议服务
├── agentica.cron               # 定时调度
└── agentica-gateway / web / desktop / sdk-ts (GatewayClient)

Layer 2 — Composable Harness Capabilities（按职责直白命名的正交组件）
├── agentica.middleware         # 洋葱模型横切能力：
│                               #   CompactionMiddleware, PermissionMiddleware,
│                               #   MemoryMiddleware, GuardrailMiddleware,
│                               #   ShellHookMiddleware, EvolutionMiddleware,
│                               #   GitSnapshotMiddleware, SkillMiddleware
├── agentica.toolsets           # 内置工具集：
│                               #   FileToolset, ShellToolset, WebToolset,
│                               #   TodoToolset, SubagentToolset, SkillToolset,
│                               #   MCPToolset, BrowserToolset, WorktreeToolset
├── agentica.sessions           # SessionStore 协议 + JsonlSessionStore + catalog/trace/search
├── agentica.sandbox            # OS 沙箱 (Seatbelt/bwrap) + 路径/命令安全策略 + 脱敏
├── agentica.workspace          # Workspace 文件存储后端 (AGENTS.md / MEMORY.md)
└── agentica.subagents          # 持久化子代理运行时

Layer 1 — Stable SDK Core（顶层 `from agentica import ...`，≤25 符号，不可变 + 并发安全）
├── Agent                       # 不可变定义（≤12 参数），支持并发安全复用
├── run() / stream()            # 异步一等公民执行入口（+ run_sync / stream_sync 薄封装）
├── agent_loop() / iter_run()   # 公开的无状态底层单步循环原语（对标 Pi agentLoop）
├── Tool / Toolset / @tool      # 语义修正：Tool=单工具，Toolset=工具集，HostedTool=厂商托管工具
├── ToolContext[DepsT]          # 强类型依赖注入 + 取消信号 + 事件发射上下文
├── Middleware                  # 统一洋葱模型扩展协议（可看、可改、可拦截、可短路）
├── Event（判别联合家族）         # 单一强类型事件流（流式文本、工具、压缩、重试、审批、子代理）
├── RunResult / RunOptions      # 干净的终态结果与精简 per-run 覆盖项（≤8 参数）
└── Session                     # 显式会话对象（消息历史 + 持久化句柄 + steer/cancel）

Layer 0 — Pure LLM Layer（零 Agent 耦合，可作为独立轻量库复用，对标 Pi `pi-ai`）
└── agentica.llm                # 无状态 Model, OpenAIModel, AnthropicModel, OllamaModel,
                                # Message, complete(), stream(), Usage, CostTracker
```

### 3.2 关键命名修正总表

| 旧命名（问题） | 新命名（AI-Agent-First 语义直白） | 说明 |
|---|---|---|
| `Function`（单工具） / `Tool`（工具集） / `ModelTool`（托管工具） | `Tool`（单工具） / `Toolset`（工具集） / `HostedTool`（厂商托管工具） | 对齐全行业与 `@tool` 直觉，`@tool` 直接返回 `Tool` |
| `OpenAIChat(id="gpt-4o")` + 22 个 Provider 别名 | `model="openai:gpt-4o"` 或 `OpenAIModel(model="gpt-4o")` | 统一用 `model=`，消灭 `id=` 与 22 个重复别名 |
| `DeepAgent`（64 参子类） | `agentica.presets.coding_agent(...)` / `deep_agent(...)` | 明确它是 Preset 工厂而非特殊继承子类 |
| `ToolConfig`（混装压缩/权限/配额/子代理） | `CompactionMiddleware` / `PermissionMiddleware` / `SubagentToolset` / `QuotaParkPolicy` | 按职责归位，彻底删除大杂烩 `ToolConfig` |
| `AgentHooks` + `RunHooks` + `Guardrails` + `HistoryFilter` | `Middleware`（+ `ShellHookMiddleware`） | 4 合 1，支持观测与改写 |
| `permission_mode="auto"` vs `sandbox="workspace-write"` vs `SandboxConfig` | `PermissionMiddleware(policy="auto", approval_handler=...)` + `SandboxPolicy(os_sandbox=True, writable_dirs=[...])` | 两个正交维度，彻底消除参数冲突与文案重名 |
| `RunResponse`（兼任流式 chunk） + `RunEvent` + `RunEventType` | `RunResult`（终态） + `Event` 判别联合家族（流式/总线统一） | 终态与流式事件彻底分离 |
| `long_term_memory_config: WorkspaceMemoryConfig` | `MemoryMiddleware(workspace=..., ...)` | 参数名与能力名完全一致 |
| `sdk-ts` (`@agentica-ai/sdk`) | 明确为 `@agentica-ai/client`（Gateway HTTP/SSE Client） | 避免与本地嵌入式 Agent SDK 概念混淆 |

### 3.3 目标 Core 接口契约（Python 伪代码）

#### (1) `Agent`（不可变蓝图，≤12 参数）与并发安全执行

```python
from agentica import Agent, Middleware, RunOptions, Session, run, stream, tool, ToolContext
from agentica.middleware import CompactionMiddleware, PermissionMiddleware
from agentica.toolsets import FileToolset, ShellToolset

@tool(read_only=True, concurrency_safe=True)
async def lookup_order(ctx: ToolContext[AppDeps], order_id: str) -> str:
    """Query order status by ID."""
    return await ctx.deps.db.get_order(order_id)

# 不可变定义：可作为全局单例安全并发服务 N 个用户请求
agent = Agent(
    model="deepseek:deepseek-chat",          # 或 OpenAIModel(model="gpt-4o", ...)
    auxiliary_model="deepseek:deepseek-chat",
    fallback_models=["anthropic:claude-sonnet-4-6"],
    name="coder",
    instructions="You are a concise software engineering assistant.",
    tools=[FileToolset(work_dir="."), ShellToolset(work_dir="."), lookup_order],
    middleware=[
        CompactionMiddleware(token_limit=120_000),
        PermissionMiddleware(policy="auto", handler=my_approval_handler),
    ],
    output_type=None,                        # 替代 response_model + use_structured_outputs 双开关
)

# 每次调用拥有独立的 RunState，互不串台
result = await run(agent, "Check order #42", deps=AppDeps(db=db), session=session)

# 统一强类型流式事件（覆盖文本、思考、工具、压缩、重试、审批、子代理）
async for event in stream(agent, "Refactor parser.py", session=session, options=RunOptions(max_cost_usd=1.0)):
    match event:
        case TextDelta(delta=text): ...
        case ReasoningDelta(delta=thought): ...
        case ToolCallStart(call_id=cid, name=name, args=args): ...
        case ToolCallEnd(call_id=cid, result=res, is_error=err, elapsed_s=dt): ...
        case CompactionStart(reason=r): ...
        case ApprovalRequested(call_id=cid, tool=name, args=args): ...
        case RunFinished(result=result): ...
```

#### (2) 底层无状态原语 `agent_loop()`（对标 Pi `agentLoop`）

```python
from agentica import agent_loop, iter_run
from agentica.llm import OpenAIModel, UserMessage

# 场景 A：直接跑无状态纯循环，无 Workspace / Session / Preset 副作用
async for event in agent_loop(
    model=OpenAIModel(model="gpt-4o"),
    messages=[UserMessage("List files and summarize")],
    tools=[FileToolset(work_dir=".")],
    transform_messages=my_custom_context_pruner,   # 每轮 LLM 调用前可自由裁剪/改写上下文
    max_turns=10,
):
    ...

# 场景 B：单步人工驱动（调试、自定义状态机、多 Agent 精细编排）
async with iter_run(agent, "Debug test failure", session=session) as steps:
    async for step in steps:
        # 可在每轮模型调用或工具执行前后检查、修改状态、注入 steer 或提前终止
        ...
```

#### (3) 统一 `Middleware` 洋葱协议（替代 Hooks + Guardrails + HistoryFilter）

```python
class Middleware:
    """所有方法均可选覆盖；支持观察、修改、短路或抛错阻断。"""

    async def transform_messages(
        self, state: RunState, messages: list[Message]
    ) -> list[Message]:
        """每轮 LLM 调用前执行：支持历史过滤、压缩、RAG/记忆注入、推理标签清洗。"""
        return messages

    async def wrap_model_call(
        self, state: RunState, request: ModelRequest, call_next: ModelCaller
    ) -> ModelResponse:
        """包裹单次 LLM 调用：支持重试、Fallback、配额暂停、计费、Guardrail、Tracing。"""
        return await call_next(request)

    async def wrap_tool_call(
        self, state: RunState, call: ToolCall, call_next: ToolCaller
    ) -> ToolResult:
        """包裹单次工具调用：支持权限审批、OS 沙箱、参数校验、结果脱敏、结果缓存、错误捕获。"""
        return await call_next(call)

    async def on_event(self, state: RunState, event: Event) -> None:
        """旁路事件订阅：支持日志落盘、SessionLog、Notify Sink、Langfuse、UI 推送。"""
        pass

    async def on_run_end(self, state: RunState, result: RunResult) -> None:
        """轮次结束收尾：支持会话归档、记忆抽取、经验沉淀。"""
        pass
```

#### (4) 产品 Preset 工厂（替代 64 参数 `DeepAgent`）

```python
from agentica.presets import coding_agent

# 组合透明：CLI / Gateway / 个人脚本按需开启，不再靠 64 个布尔开关猜内部组装
agent = coding_agent(
    model="deepseek:deepseek-chat",
    work_dir=".",
    workspace="~/.agentica/workspace",
    permission="auto",
    os_sandbox=False,
    extra_tools=[my_custom_tool],
    extra_middleware=[my_audit_middleware],
)
```

---

## 4. 下游产品矩阵影响量评估与改造方案

基于全仓代码扫描（排除 `desktop/runtime/` 打包产物），实际耦合面呈现出非常健康的**分层隔离特征**：

### 4.1 全产品影响量总表

| 产品面 | 仓库目录 | 源码规模 | 实际受影响文件数 | 影响等级 | 核心耦合点 |
|---|---|---:|---:|---|---|
| **CLI** | `agentica/cli/` | 49 文件 / 20.6k L | **~12 文件** | **中高** | `runtime.py`（组装 DeepAgent）、`interactive/stream_loop.py`（消费 `run_stream` + `_event_callback` + `working_memory`）、`interactive/app.py`（`_subagent_event_callback`）、`approvals.py`、`rewind.py`、`commands/runtime.py` |
| **Gateway** | `gateway/src/agentica_gateway/` | 66 文件 / 22.0k L | **~10 文件** | **中高** | 高度集中在 `services/agent_service/`（`builder.py`, `execution.py`, `subagents.py`, `core.py`）、`services/model_factory.py`、`routes/chat.py`；对外 HTTP/SSE 协议可保持 **100% 不变** |
| **IM 渠道** | `gateway/.../channels/` | 11 文件 / 3.0k L | **0 文件** | **无** | 全部经 `AgentService` 抽象调用，不直接 import `Agent`/`DeepAgent`/`Model` |
| **Web 前端** | `web/src/` | 131 文件 / 48.7k L | **0 文件** | **无** | 纯消费 Gateway REST + SSE 协议（`thin-gateway` RFC 已完成业务下沉） |
| **Desktop 桌面壳** | `desktop/` | 19 真实源码文件 / 4.4k L | **0–1 文件** | **极低** | Electron 壳只启动 Gateway 子进程并加载 Web，无 Python SDK 耦合；仅需验证 `scripts/prepare-runtime.js` 和 `check-packaged-app.js` 打包后依赖完整性 |
| **ACP（IDE 服务）** | `agentica/acp/` | 7 文件 / 2.2k L | **2 文件** | **低** | `handlers.py`（DeepAgent 构造、RunEvent 映射、approve）、`server.py` |
| **Cron（定时任务）** | `agentica/cron/` | 5 文件 / 1.9k L | **4 文件** | **低** | `cli_runner.py`（RunConfig、session_log、permission_mode）、`scheduler.py`、`types.py`、`jobs.py` |
| **TypeScript SDK** | `sdk-ts/src/` | 7 文件 / 468 L | **0 文件（代码）** | **极低** | 纯 Gateway HTTP/SSE 瘦客户端；代码零破坏，仅建议明确品牌定位为 Gateway Client |
| **Tests & Examples** | `tests/` + `examples/` | 348 + 87 文件 | **~180+ 文件** | **高（机械量）** | 覆盖全部旧 import、旧构造签名与 Mock 对象，需要分 Phase 批量迁移 |

> **关键发现**：得益于此前 `thin-gateway-common-backend-api.md` 和 `agentica/agent/runtime_spec.py` 的收敛工作，**Web、Desktop、IM 三大终端产品与 Python SDK 几乎完全解耦**。真正需要改动的产品代码集中在 **CLI（~12 文件）+ Gateway（~10 文件）+ ACP（2 文件）+ Cron（4 文件）= 约 28 个业务文件**，完全可控。

### 4.2 各产品具体改造方案

#### 1. CLI (`agentica/cli/`, ~12 个核心文件)
- **`cli/runtime.py`**（构建入口）：
  - 用 `agentica.presets.coding_agent(...)` 替代手工拼接 `DeepAgent` + `ToolConfig` + `WorkspaceMemoryConfig` + `ExperienceConfig`。
  - 删除对 `PROVIDER_FACTORIES` / `DeepSeekChat` 等别名的引用，改走统一的 `agentica.llm.create_model(provider, model_id, ...)`。
  - `active_tool_names()` 直接读 `agent.toolsets` / `agent.list_tools()`，不再 inspect `tool.functions`。
- **`cli/interactive/stream_loop.py` & `cli/interactive/app.py`**（流式渲染与后台事件）：
  - **彻底删除 `current_agent._event_callback = ...` 和 `parent._subagent_event_callback = ...`**。
  - 统一改用 `async for event in stream(agent, ...)`，用 `match event:` 分发 `TextDelta` / `ReasoningDelta` / `ToolCallStart` / `ToolCallEnd` / `CompactionStart` / `SubagentEvent` / `SteerInjected` / `RunFinished`——代码量预计减少 30% 以上，且消灭 `classify_run_response()` 猜测逻辑。
- **`cli/approvals.py`**：
  - 将 TUI 审批弹窗直接实现为公开的 `ApprovalHandler` 协议传给 `PermissionMiddleware`。
- **`cli/rewind.py` & `cli/commands/runtime.py` & `cli/interactive/btw.py`**：
  - 所有读/改 `agent.working_memory`、`agent.session_log` 的逻辑（92 处命中）统一收口到 `Session` 对象的方法（`session.messages`、`session.log`、`session.rewind(...)`、`session.compact(...)`、`session.steer(...)`）。

#### 2. Gateway (`gateway/src/agentica_gateway/`, ~10 个核心文件)
- **改造策略：Gateway 做版本防火墙，对外 REST / SSE 协议保持 100% 稳定，不波及 Web / Desktop / IM / TS SDK**。
- **`services/agent_service/builder.py`**：
  - 将缓存的“有状态 `DeepAgent` 实例”逐步演进为“不可变 `Agent` + 每会话轻量的 `Session` 句柄”。
  - **额外红利**：当前 `builder.py` 需要维护复杂的 `_agent_builds` Future 锁、`_disposed_agents` 清理与 `agent.clone()` 逻辑，本质是为了兜底旧 `Agent` 有状态不可共享的问题；切换到不可变 `Agent` + `Session` 后，Gateway 的会话内存占用与缓存复杂度将显著下降。
- **`services/agent_service/execution.py` & `subagents.py`**：
  - 移除 `agent._event_callback` / `agent._subagent_event_callback` 赋值；通过 `stream(agent, ..., session=session)` 直接将强类型 `Event` 映射为现有 SSE frame（`content` / `thinking` / `tool_start` / `tool_end` / `subagent` / `done`）。
  - Gateway 专属的 `channel`、`automated_input`、`input_meta`、`ticket_id`、`on_user_logged` 放入 `RunOptions(metadata=RunMetadata(...))`。
- **`services/model_factory.py`**：
  - 去掉对顶层 `PROVIDER_FACTORIES` 的依赖，统一调用 `agentica.llm` 工厂接口。

#### 3. ACP (`agentica/acp/`, 2 文件) & Cron (`agentica/cron/`, 4 文件)
- **ACP (`handlers.py`, `server.py`)**：将 `DeepAgent` 切换为 `presets.coding_agent()`；`RunEvent` 映射切换为新 `Event` 联合类型；审批回调接入 `ApprovalHandler`。工作量 < 0.5 天。
- **Cron (`cli_runner.py`, `scheduler.py`, `types.py`, `jobs.py`)**：权限比较复用 `agentica.middleware.permission` 暴露的 `PermissionPolicy` 序关系；执行入口改走 `run(agent, ..., session=session, options=...)`。工作量 < 0.5 天。

#### 4. Web (`web/src/`)、Desktop (`desktop/`)、IM (`channels/`)、TS SDK (`sdk-ts/`)
- **代码零改动**。
- Desktop 仅在发版前执行 `npm run check-packaged-app` 验证新模块路径与精简后的依赖打包无缺失。
- `sdk-ts`：保留现有 HTTP/SSE 接口兼容，在 README 与包描述中明确标注为 Gateway Client，避免外部用户误以为它具备本地运行 Agent 的能力。

---

## 5. 分阶段重构路线（渐进式演进，拒绝一次性大爆炸）

每个 Phase 独立合入、独立可测、独立可回滚。

### Phase 1：事件流统一与接口止血（v1.x 兼容期，低风险）

**目标**：先解决外部调用方（和 CLI/Gateway）最痛的“不得不碰私有属性”和“文档与代码打架”问题，不破坏现有公开 API。

- **改动**：
  1. 在 `agentica/run/events.py` 定义统一强类型 `Event` 判别联合类，合并 `RunEvent` 与 `RunEventType`。
  2. 新增 `stream()` 通道或公开事件订阅接口；将 CLI（`stream_loop.py`, `app.py`）、Gateway（`execution.py`, `subagents.py`）、Notify（`notify/sink.py`）迁离 `_event_callback` / `_subagent_event_callback`。
  3. 私有化 `Agent` 上 ~20 个内部协调方法（`take_external_file_change_note`、`consume_pending_compact_request`、`freeze_session_guidance` 等）。
  4. 修正 `docs/API.md` 中 `run_stream` 返回签名错误与 `sdk-ts` 定位说明。
- **验证门禁**：全量 `pytest`、Gateway/CLI 冒烟测试、`scripts/check_bare_ci_imports.py`。

### Phase 2：内核解耦 — `Model` 纯净化 + `RunState` 并发化 + `agent_loop()` 原语（核心重头戏）

**目标**：根治两大结构性债务（2098 行有状态 `Model` + 不可并发 `Agent`），补齐底层逃生舱。

- **改动**：
  1. 建立 `agentica/llm/`，将协议适配、流式解析、Prompt Cache、cost/usage 抽离为无状态 `Model` 基类；参数名统一为 `model=`（短期保留 `id=` deprecated alias）。
  2. 将 `Model.run_function_calls()`（700+ 行）及 guardrails/审批/脱敏抽离到独立的 `agentica/runner/tool_executor.py`。
  3. 将 `Agent` 上 20+ `_run_*` 瞬态字段与 `WorkingMemory` 抽离为单次运行对象 `RunState` + 显式 `Session` 对象，使同一 `Agent` 实例可安全并发执行多个 `asyncio.gather(run(agent, ...), run(agent, ...))`。
  4. 公开无状态底层原语 `agent_loop()` 与单步迭代器 `iter_run()`，作为 `Agent.run()` 的唯一底层实现。
- **验证门禁**：新增并发安全压测（同一 `Agent` + 同一 `Model` 并发 20 路 `run()` 零串台）、`Model` 独立单测（不 import `Agent`/`Runner` 即可调用 `complete()`/`stream()`）、全量 `pytest`。

### Phase 3：引入统一 `Middleware` 与 `Toolset`，拆分上帝类

**目标**：用洋葱模型替代 4 套割裂扩展机制与 109 字段的 Config 迷宫。

- **改动**：
  1. 引入 `agentica/middleware/`，将压缩、权限/审批、记忆/归档、Guardrails、Shell Hooks、自进化、Git Snapshot、Skill 注入逐一改写为独立 Middleware。
  2. 重构 `agentica/tools/` 与 `agentica/toolsets/`：落地 `Tool`（单工具）/ `Toolset`（工具集）/ `HostedTool` 命名与强类型 `ToolContext[DepsT]`；拆离 `agentica/sandbox/`。
  3. 用 `agentica/presets/`（`coding_agent()` / `deep_agent()`）替代 64 参数 `DeepAgent` 继承树；删除 `Agent` 上的 5 个 Mixin（`PrinterMixin`、`GoalMixin` 等）。
  4. 同步迁移 CLI（~12 文件）、Gateway（~10 文件）、ACP（2 文件）、Cron（4 文件）。
- **验证门禁**：CLI TUI 交互验证、Gateway + Web 端到端测试、ACP stdio 协议测试、Cron 调度测试。

### Phase 4：v2.0 公开面收口与第三方工具大裁剪（Breaking Release）

**目标**：完成向 AI-Agent-First SDK v2.0 的正式切换。

- **改动**：
  1. 顶层 `agentica/__init__.py` `__all__` 收敛至 **≤25 个 Tier 1 符号**，移除 22 个过时 Provider 别名及全部内部工具函数顶层导出。
  2. 将 ~25 个低频第三方集成工具（`airflow_tool`、`dblp_tool`、`resend_tools`、`volc_tts_tool` 等）剥离至 `agentica-contrib-tools` 或下线，清理 `pyproject.toml` 冗余 extras。
  3. 移除 Phase 1–3 的兼容 shim；生成面向 AI Coding Agent 的精炼单页契约 `docs/SDK_V2_SPEC.md`（≤2,000 tokens，配合 `llms.txt` 发布）。
  4. 批量迁移 `tests/` 与 `examples/`，发布 `CHANGELOG.md` v2.0 迁移指南。
- **验证门禁**：冷启动 import 时间基准（保持 <100ms）、全量 `pytest`、Web `npm run build`、Desktop 打包校验脚本、用独立 AI Coding Agent 仅凭 `SDK_V2_SPEC.md` 完成 5 个典型集成任务的一次通过率验收。

---

## 6. 风险评估与回滚策略

| 风险类型 | 具体表现 | 缓解与回滚手段 |
|---|---|---|
| **效果 / 回归风险** | `Model.run_function_calls` 拆离与 `RunState` 重构涉及流式工具并发、审批挂起、Prompt Cache 字节级一致性、压缩换窗等高复杂度路径，稍有不慎可能引入流式死锁或 Cache 命中率下跌 | 1. Phase 2 优先保留现有 `tests/compression/`、`tests/core/`、cache cliff 断言测试作为铁栅栏。<br>2. 每个 Phase 拆为小步原子 commit，保留完整可 `git revert` 粒度。 |
| **多产品联动风险** | CLI 与 Gateway 同时消费 `Agent` / `SessionLog` / 审批状态机，若改造不同步会导致两套行为漂移 | 保持 `agentica.presets.coding_agent()` 作为 CLI 与 Gateway 共同组装入口（延续 `runtime_spec.py` 单真相源原则）；Gateway 对外 HTTP/SSE 协议锁定不变，隔绝 Web / Desktop / IM 波动。 |
| **耗时 / 范围蔓延风险** | 全仓 348 个测试文件 + 87 个示例文件改写体量较大；如果在同一个分支同时做“架构解耦”和“重命名裁剪”，PR 会失控无法审查 | 严格按 Phase 1 → 2 → 3 → 4 分支推进，每个 Phase 单独在 git worktree 内实现并合回 `main`；Phase 1–3 期间允许薄 shim 过渡，把纯改名/删除的机械改动集中到 Phase 4 一次性清理。 |
| **外部老用户兼容风险** | v2.0 删除顶层 200+ 导出和 22 个 Provider 别名属于明确 breaking change | 仅在 v2.0 major bump 执行删除；v1.x 阶段提供清晰 `DeprecationWarning` 与一键迁移对照表（甚至提供一个简单的 codemod 脚本）。 |

---

## 7. 待评审确认的决策点

在正式启动 Phase 1 前，需拍板以下 4 个关键问题：

1. **Breaking Change 节奏**：是否接受直接以 **v2.0** 为目标、在 Phase 1–3 用内部过渡层保证 `main` 始终可发布，到 Phase 4 一次性清理所有旧导出（不留长期历史 shim）？
2. **第三方工具包处置**：§2.2 列出的 ~25 个低频第三方工具（`airflow`、`apify`、`dblp`、`hackernews`、`resend`、`volc_tts`、`weather`、`yfinance` 等），是**彻底删除**还是迁到独立仓库/子包 `agentica-contrib-tools`？
3. **Model 声明风格**：是否确立 `model="provider:model_id"`（如 `"deepseek:deepseek-chat"`、`"openai:gpt-4o"`、`"anthropic:claude-sonnet-4-6"`）作为首选简洁入口，同时保留显式 `OpenAIModel(model=...)` / `AnthropicModel(model=...)` 满足自定义 `base_url` / `headers` / `reasoning_effort` 需求？
4. **首期切入点**：优先从 **Phase 1（统一强类型 `Event` + 消灭 `_event_callback`）** 启动，还是直接从 **Phase 2（`Model` 剥离工具执行 + `RunState` 并发化）** 开刀？
