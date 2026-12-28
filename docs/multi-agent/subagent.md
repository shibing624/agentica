# Subagent（`SubagentToolset` / `SubagentRegistry`）

Subagent 在独立上下文里完成边界清楚的任务。主 Agent 负责拆分、协调、核验和集成；只读专家负责调查，`worker` 可以在父会话授权范围内执行任务。

模型通过 **`SubagentToolset` 提供的 `task` 工具**启动同进程子代理，支持前台等待和 `background=True` 后台执行，并配合 `send_input`、`get_task_result`、`stop_task` 追问、获取结果和停止。若需要独立进程或不同工作目录，可用 `execute(background=True)` 运行 `agentica --query ...`，经 `/ps` / `wait` 托管，见[终端文档](../getting-started/terminal.md)。

## 选择协作方式

需要多个 Agent 时，先用能满足控制边界的最小方案：

| 方式 | 适用场景 | 控制方式 | 成本可预期性 |
|------|----------|----------|--------------|
| 固定 `async def` 流水线 | 步骤顺序已知 | 应用代码显式串联 `await run(...)` | 高 |
| `Agent.as_tool()` | 父 Agent 调用专门的辅助 Agent | 由 LLM 决定何时调用 | 中 |
| Subagent（`SubagentToolset` / `task`） | 需要隔离的委派任务 | 运行时限制工具、深度、模型档位和时长 | 中 |

## 内置 Subagent

`task(description, prompt)` 默认启动 `worker`，使用当前主模型，在父会话的权限和沙箱内独立工作。只想让子代理查找文件或梳理仓库时，显式指定 `subagent_type="explore"`。三个只读专家默认使用辅助模型。

| ID | 用途 | 是否继承主上下文 |
|----|------|------------------|
| `worker`（默认） | 实现功能、测试、数据分析、调用可委派的 MCP | 是，限交接摘要 |
| `explore` | 定位文件、搜索源码、梳理仓库结构 | 否 |
| `research` | 网页搜索、资料收集和证据整理 | 否 |
| `code` | 解释代码、追踪调用链和数据流 | 是，限交接摘要 |

### 并行 Worker

主 Agent 可以在同一轮发出多个独立的 `task(description, prompt)` 并行执行（`task` 注册为 `concurrency_safe=True`，并发上限由 `SubagentRegistry` 信号量管控）：

- **模型**：`worker` 默认沿用当前主模型；常规查询、格式转换或只读探索可选 `model_tier="auxiliary"`。多个 Worker 分别计费。
- **工具**：前后台 Worker 只继承父会话已启用、可安全克隆的工具（文件、Shell、网页、技能读取、普通及组合 MCP），不接管用户问答、定时任务、配置、Worktree 管理或内置记忆写入，也不能继续派生子代理。
- **审批**：沿用父会话权限模式。需要决策时由用户或 `auto` 模式的专用审查器处理；停止任务会撤销未决请求。
- **范围**：Worker 共用父工作目录，独立上下文不等于独立文件系统。涉及冲突文件修改时应串行，或使用独立 worktree。

## Markdown 配置格式

每个 Subagent 是一个 `*.md` 文件：YAML frontmatter 保存运行配置，Markdown 正文即 system prompt。文件名 stem 为调用 ID（小写字母、数字、`-`、`_`）。

示例（保存为 `.agentica/agents/data-analyst.md`）：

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

Do not create or modify files.
```

### 配置目录与覆盖顺序（优先级从高到低）

1. `<cwd>/.agentica/agents/*.md`：当前项目
2. `~/.agentica/agents/*.md`：当前用户（设置 `AGENTICA_HOME` 时为 `$AGENTICA_HOME/agents/*.md`）
3. `$AGENTICA_AGENT_DIR/*.md`：额外托管目录
4. 包内 `agentica/subagents/bundled/*.md`：内置默认定义

高优先级文件完整替换同名定义，不与低优先级合并。

### 字段参考

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `name` | 文件 ID | 展示名称 |
| `description` | 必填 | 主 Agent 判断何时委派时看到的能力描述 |
| `allowed_tools` | 省略 | 省略表示从父 Agent 继承可用工具；`[]` 表示无工具 |
| `denied_tools` | 省略 | 显式禁用工具，优先于 `allowed_tools` |
| `execute_policy` | `inherit` | `inherit` 或 `read_only`（仅约束 Shell `execute`） |
| `model_tier` | `auxiliary` | `auxiliary`（副模型）或 `main`（父主模型） |
| `profile` | 省略 | 固定使用 `config.yaml` 中某个 profile |
| `tool_call_limit` | 无限制 | 工具调用总上限 |
| `max_turns` | `100` | 最大模型循环轮数 |
| `timeout` | `3600` | 执行时限（秒）；`0` 表示不设时限（内置 `worker` 为 `0`） |
| `can_spawn_subagents` | `false` | 是否允许继续委派 |
| `inherit_context` | `false` | 是否注入父 Agent 交接上下文 |
| `inherit_workspace` | `false` | 是否共享父 Agent Workspace 记忆 |

## CLI 管理

```text
/agents                         # 列出最终生效的定义、来源、模型层级和工具
/agents create data-analyst     # 交互创建项目级 Markdown 文件
/agents reload                  # 重新扫描磁盘配置
/agents remove data-analyst     # 删除最高优先级的用户/项目定义
```

## Web 与桌面端

在 [Web 与桌面端](../advanced/gateway.md) 中，当前会话的子智能体列在右上角后台任务面板和会话详情面板里。标题固定为首轮任务，后续追问不会改名。

- **打开**：在会话详情面板点击子智能体行，或在后台任务面板展开该行后点「进入对话」，即可在主区打开，左上角面包屑可返回主会话或切换同会话的其他子智能体（含嵌套子智能体）；点击行尾 `>` 在右侧栏标签页并排打开。
- **追问与停止**：两处都使用与主聊天相同的输入框，运行中或已结束的子智能体都可以继续追问。对已结束的子智能体追问时，新一轮的结果不自动回报主会话；并入主 Agent 正在运行的一轮时，该轮仍照常回报。主 Agent 委派的内容以「主智能体委派」卡片区分。
- **回复操作**：支持复制、点赞、点踩、分享，以及从某条回复分叉出一条新的顶层会话。

## SDK v2 调用

### 1. 通过 Preset 或 `SubagentToolset` 让宿主 Agent 自动委派

`coding_agent()`（默认 `include_subagents=True`）与 `deep_agent()` 已内置 `SubagentToolset`；也可以在普通 `Agent` 上显式挂载：

```python
import asyncio
from agentica import Agent, run
from agentica.toolsets import FileToolset, ShellToolset, SubagentToolset
from agentica.presets import coding_agent

async def main():
    # 方式一：直接使用 coding_agent preset
    host = coding_agent(model="openai:gpt-4o", work_dir=".", permission="auto")
    res = await run(host, "用 data-analyst subagent 检查 data/events.csv 的异常值")
    print(res.content)

    # 方式二：在自定义 Agent 上显式挂载 SubagentToolset
    custom_host = Agent(
        model="openai:gpt-4o-mini",
        tools=[FileToolset(work_dir="."), ShellToolset(work_dir="."), SubagentToolset()],
    )
    res2 = await run(custom_host, "并行派 2 个 explore subagent 分别检查 agentica/llm 与 agentica/run")
    print(res2.content)

asyncio.run(main())
```

### 2. 应用代码直接驱动 `SubagentRegistry`

```python
import asyncio
from agentica.presets import coding_agent
from agentica.subagents import SubagentRegistry

async def main():
    parent = coding_agent(model="openai:gpt-4o-mini", work_dir=".")
    registry = SubagentRegistry()

    try:
        # 前台单次委派
        result = await registry.spawn(
            parent_agent=parent,
            task="定位请求进入服务后经过的主要函数，返回 path:line 证据",
            agent_type="explore",
        )
        if result["status"] == "completed":
            print(result["content"])

        # 批量并行 Worker（返回顺序与输入一致）
        briefs = ["检查认证模块测试覆盖", "检查重试与超时逻辑"]
        batch = await registry.spawn_batch(
            parent,
            [{"type": "worker", "task": b} for b in briefs],
        )
        for item in batch:
            print(item["status"], len(item.get("content", "")))
    finally:
        await parent.close()

asyncio.run(main())
```

### 3. 后台调查、纠偏与追问

`background=True` 立即返回 `agent_id`（`sa_…`）与 `run_id`（`r_…`），支持运行中 `send_input` 纠偏（`steered`）、排队（`queued`）或空闲续跑（`resumed`）：

```python
import asyncio
from agentica.presets import coding_agent
from agentica.subagents import SubagentRegistry

async def main():
    parent = coding_agent(model="openai:gpt-4o-mini", work_dir=".")
    registry = SubagentRegistry()
    try:
        ticket = await registry.spawn(parent, "定位请求入口与重试逻辑", background=True)
        agent_id = ticket["agent_id"]
        receipt = await registry.send_input(parent, agent_id, "只分析重试次数的上限")
        snapshot = await registry.get_task_result(parent, agent_id, receipt["run_id"], wait=True)
        print(snapshot)
    finally:
        await parent.close()

asyncio.run(main())
```

- **用户直发追问**：`registry.send_input(parent, agent_id, message, from_user=True)` 以用户身份投递，不加父代理前缀。由它新开的一轮结束后不自动回报父代理；若并入父代理发起的运行中一轮，该轮仍照常回报。子代理调用 `report_to_parent` 仍会通知父代理。
- **并发上限**：每个父会话默认并发 **8** 个（可配置 1–16：`config.yaml` 中 `settings.max_concurrent_subagents` 或 SDK `ToolConfig(max_concurrent_subagents=16)`）。
- **主动汇报**：后台子代理可调用 `report_to_parent(message)` 推送阶段性重要进展；长输出自动按父会话文件读取能力落盘到 `tool-results/` 或截断。
- **停止与清理**：`registry.stop_task(parent, agent_id, run_id)` 仅取消当前执行并保留子会话上下文；`await parent.close()` 停止并等待全部剩余后台任务。

## 预算中断、轨迹落盘与只读边界

- 子代理会话轨迹作为独立 `SessionLog` 落盘，sidecar 记录 `source=subagent` 与 `parent_session_id` / `parent_run_id` / `subagent_run_id`，每个子工具结果带 `output_path` 供父代理按需 `read_file`。
- 内置 `worker` 默认不设执行时限（默认 200 轮上限），需要硬截止时间时传 `task(timeout=900)`。遇到中断时前台返回 `success: false, partial: true`，可用 `send_input` 续跑。
- `execute_policy: read_only` 是命令级 best-effort 约束（允许 `rg`/`git diff`/`pytest` 等，拒绝提交/安装/重定向写文件），并非 OS 沙箱；强隔离请启用 `os_sandbox=True` 或容器隔离。

## 下一步

- [多会话共用仓库 (Worktree)](worktrees.md)
- [CLI 终端指南](../getting-started/terminal.md)
- [Agent 与 Presets](../concepts/agent.md)
