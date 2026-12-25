# RunOptions 与 RunMetadata

`RunOptions` 提供 per-run 级别的执行覆盖，把"每次运行可能不同"的预算、超时、结构化输出和工具白名单从 `Agent` 构造中彻底分离；产品面（CLI / Gateway / IM / Cron）的来源与调度元数据收口在 `RunMetadata` 中。

## 基本用法

```python
from agentica import Agent, run, RunOptions, RunMetadata

agent = Agent(model="openai:gpt-4o")

result = await run(
    agent,
    "分析当前项目性能数据",
    options=RunOptions(
        timeout=60,
        max_turns=20,
        max_cost_usd=0.5,
        enabled_tools=["web_search", "read_file"],
    ),
)
```

## `RunOptions` 全部参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_turns` | `Optional[int]` | `None` | 单次运行的最大模型循环轮数（`None` = 继承 Agent 默认，主 Agent 不限） |
| `max_cost_usd` | `Optional[float]` | `None` | 单次运行成本上限（美元） |
| `timeout` | `Optional[float]` | `None` | 运行总超时（秒） |
| `first_token_timeout` | `Optional[float]` | `None` | 等待首个 token 超时（秒） |
| `idle_timeout` | `Optional[float]` | `None` | 流式相邻 token 最大静默间隔（秒） |
| `output_type` | `Optional[Type[Any]]` | `None` | 本次运行的结构化输出 Pydantic 类型 |
| `tool_choice` | `Optional[str \| Dict]` | `None` | 工具选择策略 |
| `enabled_tools` | `Optional[List[str]]` | `None` | 本次运行允许调用的工具白名单（`None` = 使用 Agent 默认） |
| `fallback_models` | `List[Model \| str]` | `[]` | 本次运行的跨厂商备用模型链（支持 `"provider:model_id"` 字符串） |
| `metadata` | `Optional[RunMetadata]` | `None` | 产品面来源与调度元数据 |

## `RunMetadata` 参数（产品面集成）

```python
from agentica import RunOptions, RunMetadata
from agentica.run.context import RunSource

opts = RunOptions(
    timeout=120,
    metadata=RunMetadata(
        source=RunSource.gateway,
        channel="wechat",
        automated_input=False,
        ticket_id="ticket-2026-001",
    ),
)
```

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `source` | `RunSource` | `RunSource.sdk` | 运行来源标识（`sdk` / `cli` / `gateway` / `cron` / `acp`） |
| `channel` | `Optional[str]` | `None` | 具体接入渠道（如 `"web"` / `"wechat"` / `"feishu"`） |
| `automated_input` | `bool` | `False` | 标记输入由软件自动投递而非人类键入 |
| `input_meta` | `Optional[Dict[str, Any]]` | `None` | 写入 `SessionLog` 的结构化来源信息（不发给模型） |
| `ticket_id` | `Optional[str]` | `None` | 分布式调度追踪 ID |
| `on_user_logged` | `Optional[Callable[[], None]]` | `None` | `user` 条目落盘后的回调 |

## 超时控制

### `timeout`（总超时与 75% 收尾提醒）

```python
result = await run(agent, "复杂任务", options=RunOptions(timeout=60))
```

当 `timeout >= 30` 秒且已耗时达到 **75%** 时，Runner 会自动注入一条一次性提醒，引导模型收敛并把已有成果落盘总结，避免硬超时取消时丢失成果。

### `first_token_timeout` 与 `idle_timeout`

```python
from agentica import stream, RunOptions
from agentica.run.events import TextDeltaEvent

async for ev in stream(
    agent,
    "写一份详细方案",
    options=RunOptions(
        first_token_timeout=10,  # 10 秒内必须收到首个 token
        idle_timeout=30,         # 相邻 token 间隔不超过 30 秒
    ),
):
    if isinstance(ev, TextDeltaEvent):
        print(ev.delta, end="", flush=True)
```

## 成本预算（`max_cost_usd`）

```python
from agentica import run, RunOptions, RunBreakReason

result = await run(agent, "分析大量数据", options=RunOptions(max_cost_usd=1.0))
if result.break_reason == RunBreakReason.COST_BUDGET:
    print("触发预算上限")
```

## 轮数上限（`max_turns`）与优雅收尾

- **交互场景**默认不限（`None`），避免误截断复杂重构或 `/goal` 长任务；
- **无人值守 / 批处理 / 评测场景**建议显式设置 `max_turns`（如 `65`–`100`）+ `timeout` + `CompactionMiddleware(token_limit=...)`；
- 当 `max_turns >= 3` 且距上限仅剩 **2 轮**时，Runner 自动注入一次性收尾提醒；耗尽仍未结束时以 `RunBreakReason.MAX_TURNS` 终止。

```python
from agentica import run, RunOptions
from agentica.presets import deep_agent
from agentica.middleware import CompactionMiddleware

agent = deep_agent(
    model="openai:gpt-4o",
    extra_middleware=[CompactionMiddleware(token_limit=160_000)],
)
result = await run(
    agent,
    "完成调研并生成报告",
    options=RunOptions(
        timeout=1500,      # 75% 时注入收尾提醒
        max_turns=65,      # 第 63 轮时注入收尾提醒
        fallback_models=["deepseek:deepseek-chat"],
    ),
)
```

## 工具白名单与结构化输出

```python
from pydantic import BaseModel
from agentica import run, RunOptions

class Report(BaseModel):
    title: str
    summary: str
    score: float

result = await run(
    agent,
    "搜索并评估这个方案",
    options=RunOptions(
        enabled_tools=["web_search", "read_file"],
        output_type=Report,
    ),
)
report: Report = result.content
```

> 底层 `agentica.run.config.RunConfig` 仍作为内部配置对象保留（`RunOptions.to_run_config()` 负责转换），常规 SDK 调用统一使用 `run(..., options=RunOptions(...))`。

## 下一步

- [Middleware & Hooks](hooks.md) -- 洋葱模型中间件与生命周期钩子
- [Context Compression](compression.md) -- `CompactionMiddleware` 与单触发点压缩
- [Agent 与 Presets](../concepts/agent.md) -- Agent 核心概念
