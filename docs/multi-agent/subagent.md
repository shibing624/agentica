# Subagent

Subagent 在独立上下文里完成边界清楚的任务。主 Agent 负责拆分、协调、核验和集成；只读专家负责调查，`worker` 可以在父会话授权范围内执行任务。

模型通过 **`task` 工具**启动同进程子代理，支持前台等待和 `background=True` 后台执行。用 `send_input`、`get_task_result`、`stop_task` 追问、获取结果和停止。若需要独立进程或不同的工作目录，可用 `execute(background=True)` 运行 `agentica --query ...`，经 `/ps` / `wait` 托管，见[终端文档](../getting-started/terminal.md)。

## 选择协作方式

需要多个 Agent 时，先用能满足控制边界的最小方案：

| 方式 | 适用场景 | 控制方式 | 成本可预期性 |
|------|----------|----------|--------------|
| `Agent.as_tool()` | 父 Agent 调用专门的辅助 Agent | 由 LLM 决定何时调用 | 中 |
| Subagent（`task`） | 需要隔离的委派任务 | 运行时限制工具、深度和时长 | 中 |

- 如果步骤顺序固定，直接写一个普通的 `async def` 流水线依次调用各 Agent，不必让 LLM 来协调。
- 如果子 Agent 存在的唯一理由是专业分工，先试 `Agent.as_tool()`。
- 如果子 Agent 不应继承父 Agent 的全部工具，或需要独立的提示词、模型、权限和运行预算，使用 Subagent，并显式配置 `allowed_tools` 或 `denied_tools`。
- 在 CLI 里默认用 `task`；几次工具调用或几个并行 `task` 能完成的事，不要再起一个独立进程。

## 内置 Subagent

`task(description, prompt)` 默认启动 `worker`，使用当前主模型，在父会话的权限和沙箱内独立工作。只想让子代理查找文件或梳理仓库时，显式指定 `subagent_type="explore"`。三个只读专家默认使用辅助模型。

| ID | 用途 | 是否继承主上下文 |
|----|------|------------------|
| `worker`（默认） | 实现功能、测试、数据分析、调用可委派的 MCP | 是，限交接摘要 |
| `explore` | 定位文件、搜索源码、梳理仓库结构 | 否 |
| `research` | 网页搜索、资料收集和证据整理 | 否 |
| `code` | 解释代码、追踪调用链和数据流 | 是，限交接摘要 |

默认不提供 `review`。代码审查依赖完整对话、diff 和实现意图，应由主 Agent 完成。

### 并行 Worker

例如直接说「并行 3 个 subagent，分别统计最近两天的平均耗时、搜索调用占比和模型总 token，最后汇总」。主 Agent 根据需求规划范围，在同一轮发出三个独立的 `task(description, prompt)`。需要一起收结果时用前台并行；主 Agent 还要继续工作或中途纠偏时用后台。实际并发受会话配额限制，人数不是靠关键词匹配强制执行的。

- **模型**：主 Agent 尊重用户指定的模型，否则按每个子任务的难度、风险和可验证性选档，同一批可以混用。复杂推理、高风险修改或范围不明时，Worker 默认沿用当前主模型；常规 MCP 查询、格式转换、执行已有检查等低风险且易验证的工作可选 `model_tier="auxiliary"`。结果不可靠时，主 Agent 核验后自行处理或另开主模型 Worker。续跑保留原模型，自定义定义固定的 `profile` 优先。多个 Worker 分别计费。
- **工具**：前后台 Worker 都只拿父会话已启用、可隔离克隆的工具，包括文件、Shell、网页、技能读取、普通及组合 MCP。不会重新扫描 MCP 配置或复用父连接。外部注入会话、不能安全克隆的工具不委派；`unavailable_tools` 会列出跳过的候选工具或缺失的白名单项。未注册的服务无法凭任务描述自动获得。Worker 不接管用户问答、任务调度、配置、工作树管理和内置记忆写入，也不能派生子代理。
- **审批**：沿用父会话的权限模式，主模型不负责审批。需要决策时，由用户或 `auto` 模式下已启用的专用快审处理。卡片显示角色、`agent_id` 和 `run_id`；停止任务会撤销未决请求。原回合结束、审批通道不可用或请求超时，需审批的操作不会执行，也不会转到下一轮。后台任务若可能需要审批，请保持原回合并用 `get_task_result(..., wait=True)` 等待。静态策略允许的操作可继续。
- **MCP**：Worker 不复用父代理的 MCP 交互回调，需要交互的调用交回主代理。`execute_policy` 只约束 Shell，不能把有副作用的 MCP 变成只读工具。
- **范围**：Worker 共用父工作目录，独立上下文不等于独立文件系统。提前约定文件归属和验证标准；冲突修改要串行，或由主代理另开绑定独立 worktree 的会话。主代理统一审查、集成和提交。

为兼容已有脚本，直接调用 SDK 的 `SubagentRegistry.spawn()` / `spawn_batch()` 仍默认 `explore`。需要 Worker 时传 `agent_type="worker"`，批量调用用 `await SubagentRegistry().spawn_batch(parent, [{"type": "worker", "task": brief} for brief in briefs])`，返回顺序与 `briefs` 相同。

## Markdown 配置格式

每个 Subagent 是一个 `*.md` 文件：YAML frontmatter 保存运行配置，Markdown 正文就是 system prompt。文件名 stem 是调用时使用的 ID，必须为小写，只能包含字母、数字、`-` 和 `_`；`name` 只是展示名称。

下面是可直接保存为 `.agentica/agents/data-analyst.md` 的完整示例：

```markdown
---
name: Data Analyst
description: >-
  Read-only analyst for inspecting local CSV and JSON data and reporting
  reproducible findings.
allowed_tools: [read_file, glob, grep, execute]
denied_tools: [write_file, apply_patch, task]
execute_policy: read_only
model_tier: auxiliary
tool_call_limit: 40
max_turns: 80
timeout: 900
can_spawn_subagents: false
inherit_context: false
inherit_workspace: false
---
You are a read-only data analyst.

Inspect the requested data, run reproducible read-only checks, and return:
1. the files and columns examined;
2. the commands or calculations used;
3. findings with concrete values;
4. uncertainties or missing data.

Do not create or modify files. Do not make product decisions for the caller.
```

`description` 和 Markdown 正文不能为空。其他字段可省略并使用默认值。

## 配置目录与覆盖顺序

同名 ID 按以下顺序覆盖，越靠前优先级越高：

1. `<cwd>/.agentica/agents/*.md`：当前项目
2. `~/.agentica/agents/*.md`：当前用户；设置 `AGENTICA_HOME` 后改为 `$AGENTICA_HOME/agents/*.md`
3. `$AGENTICA_AGENT_DIR/*.md`：额外托管目录
4. 安装包内的 `agentica/subagents/bundled/*.md`：内置默认定义

高优先级文件会完整替换同名定义，不会与低优先级 frontmatter 或正文合并。

### 项目级自定义

项目级定义随仓库共享，只在该项目中生效：

```text
my-project/
└── .agentica/
    └── agents/
        └── data-analyst.md
```

在项目根目录启动 `agentica`，然后执行 `/agents reload` 即可加载新文件。

### 用户级自定义

用户级定义对所有项目生效。将同样格式的文件保存为：

```text
~/.agentica/agents/security-research.md
```

例如：

```markdown
---
name: Security Research
description: Collects security evidence without changing the repository.
allowed_tools: [read_file, ls, glob, grep, web_search, fetch_url, execute]
denied_tools: [write_file, apply_patch, task]
execute_policy: read_only
model_tier: main
max_turns: 120
timeout: 1800
---
You investigate the requested security question and return evidence with exact
file locations or source URLs. Separate confirmed behavior from inference.
Never modify files, dependencies, Git state, or external systems.
```

### 覆盖内置定义

要定制内置 `research`，创建项目级 `.agentica/agents/research.md` 或用户级 `~/.agentica/agents/research.md`。文件必须包含完整 frontmatter 和完整 system prompt；删除覆盖文件并执行 `/agents reload` 后，低优先级定义会重新生效。

不要把安装包内的默认文件复制到用户目录作为初始化步骤，否则后续升级的默认配置会一直被旧副本遮蔽。

## 字段参考

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `name` | 文件 ID | 展示名称，不参与调用 |
| `description` | 必填 | 主 Agent 判断何时委派时看到的能力描述 |
| `allowed_tools` | 省略 | 省略表示从父 Agent 继承可用工具；`[]` 表示不提供工具 |
| `denied_tools` | 省略 | 显式禁用工具，优先于 `allowed_tools` |
| `execute_policy` | `inherit` | `inherit` 或 `read_only`；仅在 `execute` 已被允许时生效 |
| `model_tier` | `auxiliary` | `auxiliary` 使用 task 辅助模型，`main` 使用父 Agent 主模型 |
| `profile` | 省略 | 固定使用 `config.yaml` 中某个 profile 的模型（写 profile 名）。设置后忽略 `model_tier` 和调用时的 `model_tier` 参数；profile 不存在时直接报错，不回退 |
| `tool_call_limit` | 无限制 | 工具调用总上限，必须为正整数 |
| `max_turns` | `100` | 最大模型循环轮数，必须为正整数 |
| `timeout` | `3600` | 定义未指定时的执行时限（秒）；`0` 表示不设时限，内置 `worker` 使用 `0` |
| `can_spawn_subagents` | `false` | 是否允许继续委派；运行时仍限制最大深度 |
| `inherit_context` | `false` | 是否注入父 Agent 的指令摘要、近期历史等交接上下文 |
| `inherit_workspace` | `false` | 是否共享父 Agent 的 Workspace 记忆 |

默认隔离是刻意设计的：委派描述应像交给一个没有读过当前对话的同事一样自包含。只有子任务确实依赖父上下文或长期数据时，才开启对应的继承字段。

`model_tier: auxiliary` 的解析顺序是 task 专用模型、`auxiliary_model`、主模型。CLI 配置辅助模型的方法见 [OpenAI Responses API](../guides/openai-responses.md) 和 [CLI 终端指南](../getting-started/terminal.md)。

## CLI 管理

```text
/agents                         # 列出最终生效的定义、来源、模型层级和工具
/agents list                    # 同上
/agents create data-analyst     # 交互创建项目级 Markdown 文件
/agents reload                  # 重新扫描并加载磁盘配置
/agents remove data-analyst     # 删除最高优先级的用户/项目定义
```

`/agents create` 会询问 `description` 和允许的工具，并生成 `.agentica/agents/<id>.md`。随后编辑生成文件中的 system prompt 和高级字段，再执行 `/agents reload`。

## SDK 调用

`DeepAgent` 已内置 `task` 工具。主 Agent 会根据各定义的 `description` 选择是否委派，也可以在提示词中明确指定：

```python
from agentica import DeepAgent, OpenAIChat

agent = DeepAgent(model=OpenAIChat(id="gpt-4o-mini"))
result = agent.run_sync("用 data-analyst subagent 检查 data/events.csv 的异常值")
print(result.content)
```

需要由应用代码直接控制时，可调用同一个 registry：

```python
from agentica import DeepAgent, OpenAIChat
from agentica.subagents import SubagentRegistry

parent = DeepAgent(model=OpenAIChat(id="gpt-4o-mini"))
result = await SubagentRegistry().spawn(
    parent_agent=parent,
    task="定位请求进入服务后经过的主要函数，返回 path:line 证据",
    agent_type="explore",
)

if result["status"] == "completed":
    print(result["content"])
```

`register_custom_subagent()` 也能在 Python 进程内注册相同字段，但它只对当前进程有效。需要跨 CLI、Gateway 和后续运行持久生效时，应使用 Markdown 文件。

## 后台调查、纠偏与追问

默认的 `task` 等子代理完成才返回。要同时推进别的工作，用 `background=True` 立即返回 `agent_id` 与 `run_id`（状态为 `queued` 或 `running`），主代理可以继续调用其他工具或结束当前轮而不中断后台子代理。

### 模型侧工具流

1. **启动**：`task(description=..., prompt=..., subagent_type=..., background=True)` 启动子会话，返回稳定 `agent_id`（`sa_…`）与本次执行 `run_id`（`r_…`）。
2. **持续发消息（中途纠偏 / 空闲续聊）**：`send_input(agent_id, message)` 立即返回回执而不阻塞等待答案：
   - 子代理运行中：`delivery="steered"`，消息在下一次模型推理前注入（不影响已经发出的推理/工具）；
   - 排队、启动或收尾中：`delivery="queued"`，按发送顺序转交或衔接下一轮；
   - 空闲（已结束/已停止/超时）：`delivery="resumed"`，基于子代理保留的上下文开启新 `run_id` 继续作答；
   - 正在停止（`stopping`）阶段调用会返回拒绝错误。
3. **查看进度与等待结果**：`get_task_result(agent_id, run_id=None, wait=False, timeout=300)`
   - `wait=False` 立即返回状态快照（当前工具、已完成工具数、最近工具摘要、`latest_report` 或终态结果）；
   - `wait=True` 阻塞等待指定执行完成或收到新的 `report_to_parent` 重要汇报（单次等待上限 `3600` 秒）；`wait_timed_out=true` 仅表示本次等待超时，不会取消后台子代理。
4. **主动停止**：`stop_task(agent_id, run_id=None)` 取消排队或运行中的执行，不销毁子会话上下文；之后仍可用 `send_input` 再次唤醒。
5. **子代理主动汇报与长输出落盘**：仅对 `background=True` 的子代理注入 `report_to_parent(message)`（单轮最多 8 条不重复汇报，不限制字数，不重置超时）。正在 `wait=True` 时优先唤醒等待者；否则经 `steer` 或宿主回报机制送达父代理。后台完成通知与主动汇报超过 2,000 字符时（以及 `task` / `get_task_result` 返回的 `result` / `latest_report` / `reports` 超过 50,000 字符时），若父代理拥有 `read_file` / `execute` / `run_python`，会将完整文本写入父会话 `tool-results/` 文件并把文件路径与 2,000 字符预览交给父代理按需读取；无文件读取能力时退化为 `<truncated-output>` 预览。

> 在 CLI 与 Gateway（Web/Desktop/IM）中，后台子代理的实时进度会分别通过 CLI 终端状态与 SSE/会话快照（顶部后台任务面板）展示；最终完成通知与普通后台命令共用 `background_report_mode`（`wakeup` / `quiet`）与 `background_report_max_wakes` 预算控制。

### SDK 异步调用示例

以下示例沿用上面的 `parent`：

```python
registry = SubagentRegistry()
try:
    ticket = await registry.spawn(parent, "定位请求入口与重试逻辑", background=True)
    agent_id = ticket["agent_id"]
    receipt = await registry.send_input(parent, agent_id, "只分析重试次数的上限")
    snapshot = await registry.get_task_result(parent, agent_id, receipt["run_id"], wait=True)
    print(snapshot)
finally:
    await parent.close()
```

- `send_input` 返回接收回执，运行中是插话（`steered`），排队/收尾中为 `queued`，空闲时新开一轮（`resumed`）。若消息错过最后一次推理，正常完成的旧轮会返回 `continued_by_run_id`，用它查询新轮。旧版 `resume_from_run_id` 已删除。
- `get_task_result(agent_id)` 不阻塞；`wait=True` 等待指定执行（默认 `timeout=300`，上限 `3600` 秒），收到新的 `report_to_parent` 重要汇报可提前返回。`wait_timed_out=true` 只表示本次等待超时，子代理仍在运行。纯 SDK 不自动开父轮，应用需要自行处理报告和结果。
- `stop_task(agent_id, run_id)` 停止指定执行，SDK 对应 `registry.stop_task(parent, agent_id, run_id)`。`parent.close()` 会停止并等待其余执行。交互终端用 `/ps` 查看、`/stop sa_…` 停止。命令的 `wait` 不接受子代理 ID。
- 每个父会话默认并发 **8** 个，允许设置为 **1–16** 的整数；所有子代理类型共用这一额度，前台、后台、追问唤醒和 `spawn_batch` 也按提交顺序共用，最多另排 32 个。Web / Desktop 保留全部活动任务和最近 16 条完成记录。
- 提高到 16 并发时，在 `config.yaml` 的 `settings` 下写 `max_concurrent_subagents: 16`（数字不要加引号，且须在 1–16 之间），SDK 则传 `tool_config=ToolConfig(max_concurrent_subagents=16)`。配置在构建 Agent 时读取，已有缓存不会热更新；重启 CLI 或 Gateway 可确保生效。并发越高，模型请求峰值与费用也可能越高，需留意上游限流。
- 后台不跨进程存活；仅实现了 `Tool.clone_for_background()` 的工具可在后台继承（内置文件/执行/网页/任务工具及非外部注入会话的 `McpTool` / `CompositeMultiMcpTool`）。对 MCP 刻意采用连接所有权隔离而非共享父代理活连接——后台子代理会在首次调用时懒建立独立连接，并在结束时仅关闭自身连接；外部注入 `session` 的 `McpTool`（含包含此类成员的组合 MCP）及未支持后台克隆的自定义工具仍禁止跨事件循环共享，配置在 `allowed_tools` 中时将报错提示改用 `background=False`，通配（`allowed_tools: null`）模式下跳过并记录 warning。

## 预算中断与续跑

正常完成时，`task` 返回结果、精简工具调用摘要、耗时、工具次数，以及 `run_id`、`child_session_id`、`transcript_path`。子代理的会话轨迹会作为独立 `SessionLog` 落盘（单行工具输出仍受会话日志 50,000 字符上限约束）；sidecar 记录 `source=subagent` 与 `parent_session_id` / `parent_run_id` / `subagent_run_id`，便于把完整轨迹关联回父会话。每个子工具调用如果产生文本输出，摘要里会带 `output_path`，主 Agent 可用 `read_file` 按需取回脱敏后的输出，而不是依赖计数摘要或重复的工具参数；完整过程数据留在子会话轨迹或工具结果文件里。若子代理侧已对该输出做过 spill，`output_path` 直接指向那份全文，不再产生第二层预览。若最终回答过大，`task` 返回给父 Agent 的 `result` 也会变成 `<persisted-output>` 预览加全文路径；只有当前会话确实带 `read_file` / `execute` 时才这样落盘，否则退化为 `<truncated-output>` 并提示缩小调用范围。

恢复范围是原用户、项目、父会话。启用会话日志时，父会话重新打开后可以接续已停止的子会话，沿用普通 `/resume` 可见的历史窗口，不还原被压缩掉的原文。禁用日志时只在原父实例保留最近 16 个空闲子会话的上下文；被淘汰后追问返回 `context_unavailable`。工具结果文件仍按工具自身策略保存。

内置 `worker` 默认不设执行时限，不发定时收尾提醒，仍有默认 200 轮上限，可用 `stop_task` 主动停止。确有硬性截止时间时，`task(timeout=900)` 会给 Worker 设置 900 秒的执行时限，包括等待审批和工具调用的时间。`explore`、`code` 和 `research` 默认 3600 秒，调用时只能延长。`get_task_result` 的等待超时不影响这些执行时限。

遇到 `timeout`、`max_turns`、`tool_call_limit` 或截断时，前台结果标记 `success: false`、`partial: true`。优先使用已有证据；确需继续时，用 `send_input` 发送增量要求。停止、超时或错误不会自动重跑。

配置错误的项目级或用户级文件会记录 warning 并跳过；安装包内置定义错误会直接抛出异常，因为这表示安装内容损坏。

## 只读边界

`execute_policy: read_only` 允许 `rg`/`grep`/`find`/`head`/`cat` 等检查管道，以及 `git diff`、`git log`、测试和 lint；拒绝提交、安装、Shell 重定向写文件等明显的状态修改。

这是命令级 best-effort 约束，不是 OS 沙箱。测试代码本身仍可能写文件，复杂命令也不能只靠字符串分类获得强隔离。处理不可信输入时，应使用 Docker、seccomp 或其他系统级沙箱。

> 注：`execute_policy: read_only` 仅约束 Shell `execute` 命令，不覆盖 MCP 工具。若自定义子代理（如只读分析角色）通过 `allowed_tools` 显式放行了 MCP 工具，其实际读写能力由所配置的 MCP 服务端与白名单工具列表本身决定。

## 下一步

- [多会话共用仓库 (Worktree)](worktrees.md)
- [CLI 终端指南](../getting-started/terminal.md)
