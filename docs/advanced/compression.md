# 上下文压缩与长会话管理 (`/compact`)

在长对话、连续读大文件或跑复杂重构时，你**不需要手动清理上下文**。Agentica 默认开启全自动上下文管理：尽量保留近期对话和关键细节，同时把完整原始记录留在本地会话日志里，需要时随时查回。

---

## 工作机制（单触发点三层管道）

Agentica 只有一个压缩触发点：工作窗口的换窗线。线以下历史一个字节都不改，每次请求都是上一次的严格前缀延伸，前缀缓存全部命中；到了线上，先试修剪，不够再换窗，所以每次越线最多只有一次缓存断点。

| 阶段 | 触发时机 | 做了什么 | 如何拿回细节 |
|---|---|---|---|
| **Layer 0: 超大输出落盘** | 单条工具输出超限（如 `execute` > 20,000 字符），或单轮并行总输出超窗口 25% | 完整输出写入 `tool-results/<id>.txt`，上下文保留 2,000 字首尾预览和路径（无文件读取能力时诚实截断为 `<truncated-output>`） | Agent 用 `read_file` / `grep` 按需读取对应片段 |
| **Layer 1: 修剪旧工具结果** | 到达换窗线：`compact_token_limit`（未设置时 `>= 900K` 窗口默认 `400,000`，其余为窗口的 **95%**） | 把早期轮次超过 4,096 字符的工具结果一次性修剪为「前 1,000 + 中段标记 + 后 1,000」。优先保护近期已读输出，只有修剪后能降到工作窗口 **50%** 以下才应用；仍不够则一个字都不改，直接进入 Layer 2。工具参数与当前活跃轮绝不触碰 | 中段标记附带 tool-call id，Agent 用 `search_session(uuid="<id>")` 取回全文 |
| **Layer 2: 开启新窗口并交接笔记** | 同一换窗线上修剪不够时（或手动 `/compact`） | 主模型按两段式结构（`## Standing Facts & Constraints`、`## Active Working State`）更新 `<session>.notes.md`（覆盖前快照到 `<session>.notes.history.json`）；随后开启新窗口，注入 `<context_window>`（含 Window TOC）、`<session_notes>`、`<recent_context>`、`<active_work>` 与 `<dropped_span>` | 完整原始历史仍在 `.jsonl` 里，通过 `search_session` 按关键词、`[uuid]` 或 `recent_windows` 查回 |

`<recent_context>` 保留最近的原文对话，默认剔除失败的工具调用及其报错输出，并注明这些内容只是历史参考。若写交接笔记的请求超出窗口，会改用逐级压缩的对话摘要重试，并按剩余窗口空间收紧输出上限。

> **水位校准**：不同厂商对推理块、图片或长文本的计数可能高于本地估算。Agentica 根据接口实际返回的 prompt token 数自动校准水位比例，防止本地估算偏低漏触发。

---

## 在 CLI 和 Web 里使用

### 1. 日常使用（全自动）

默认无需任何配置：状态栏实时显示上下文占用（如 `120.4K/512K 24%`），越线时自动修剪或换窗。

### 2. 手动换窗：`/compact`

```text
> /compact
  New context window 1: 40 messages -> 6. Prior turns stay in the session log.
```

`/compact` 先由主模型更新 `<session>.notes.md`，再开启新窗口。

### 3. 设置工作上限：`compact_token_limit`

- **常规窗口（`< 900,000` token）**：默认按模型真实 `context_window × 95%` 触发。
- **超长窗口（`>= 900,000` token，如 1M）**：默认启用 **`400,000`** token 软上限；需要用满原生 95% 线时设为 `"off"` / `"max"` / `"unlimited"`。

| 场景 | 建议 `compact_token_limit` | 说明 |
|---|---|---|
| 128K / 200K 窗口 | 保持默认（未设置） | 原生 95% 线已足够紧凑 |
| 1M 窗口日常交互 | 默认 `400000`（或 `300000`–`512000`） | 兼顾长文件阅读与费用/注意力稳定性；`"off"` 解除软上限 |
| 1M 窗口无人值守 / 批量评测 | `160000`–`200000` | 配合 [`RunOptions(max_turns=..., timeout=...)`](run-config.md) 控制总消耗 |

CLI 设置：

```bash
agentica --compact-token-limit 300000
agentica --compact-token-limit off
# 交互会话内：/config set compact_token_limit 300000
```

`~/.agentica/config.yaml` 设置：

```yaml
profiles:
  default:
    model_provider: deepseek
    model_name: deepseek-v4-flash
    context_window: 1000000
    compact_token_limit: 300000

settings:
  enable_evict: true
  enable_auto_compact: true
```

### 4. 关闭自动压缩（可选）

```bash
agentica --no-evict --no-auto-compact
```

（即使关闭自动换窗，手动 `/compact` 依然可用。）

---

## 换窗后查回早期内容

```text
~/.agentica/projects/<user>/<项目目录>/<session-id>.jsonl
~/.agentica/projects/<user>/<项目目录>/<session-id>.notes.md
~/.agentica/projects/<user>/<项目目录>/<session-id>.notes.history.json
```

| 工具 | 查什么 | 适用场景 |
|---|---|---|
| **`search_session`** | 当前会话完整 JSONL 日志（含所有换窗前对话、思考过程、工具调用与结果）及 `<session>.notes.md` | 找回本会话早期的报错、文件内容或命令输出 |
| **`search_memory`** | 跨会话长期记忆（`MEMORY.md` 条目与归档） | 查找以前其他会话沉淀的偏好与规范 |

---

## 在 Python SDK 中配置

### 1. 推荐方式：`CompactionMiddleware`（SDK v2）

`CompactionMiddleware` 以声明式中间件配置 Layer 1 修剪与 Layer 2 自动换窗；传入 `session_id` 即可启用本地 JSONL、`<session>.notes.md` 与 `search_session` 找回：

```python
from agentica import Agent, run
from agentica.middleware import CompactionMiddleware

agent = Agent(
    model="openai:gpt-4o",
    session_id="my-long-task-001",
    add_history_to_context=True,
    middleware=[
        CompactionMiddleware(
            enable_evict=True,        # Layer 1：到换窗线先修剪旧工具结果
            enable_auto_compact=True, # Layer 2：修剪不够时自动换窗
            token_limit=300_000,      # 可选：限制单窗工作 token 上限（支持 "off"）
        ),
    ],
)

res = await run(agent, "继续分析剩余模块")
if res.context_compactions:
    print(f"本轮自动换了 {res.context_compactions} 次上下文窗口")
```

### 2. 自定义 `CompressionManager` / `ToolConfig`（底层控制）

如需传入自定义的 `CompressionManager` 实例，可通过 `CompactionMiddleware(manager=...)` 或底层 `ToolConfig` 配置：

```python
from agentica import Agent
from agentica.compression import CompressionManager
from agentica.middleware import CompactionMiddleware
from agentica.agent.config import ToolConfig

custom_mgr = CompressionManager(compact_token_limit=200_000)

# 方式 A：通过 CompactionMiddleware 挂载
agent = Agent(
    model="openai:gpt-4o",
    middleware=[CompactionMiddleware(token_limit=200_000, manager=custom_mgr)],
)

# 方式 B：直接配置 ToolConfig
agent_lowlevel = Agent(
    model="openai:gpt-4o",
    tool_config=ToolConfig(
        enable_evict=True,
        enable_auto_compact=True,
        compact_token_limit=200_000,
        compression_manager=custom_mgr,
    ),
)
```

### 3. 监听压缩事件（`stream()` + `Event` / `Middleware`）

流式运行时可直接匹配 `CompactionStartEvent` / `CompactionEndEvent`，或在自定义 `Middleware.on_event()` 中记录遥测：

```python
from agentica import stream, Middleware
from agentica.run.events import CompactionStartEvent, CompactionEndEvent

class CompactionObserver(Middleware):
    async def on_event(self, state, event):
        if isinstance(event, CompactionStartEvent):
            print("即将换窗...")
        elif isinstance(event, CompactionEndEvent):
            print("换窗完成")
```

---

## 下一步

- [记忆与常驻规则](../concepts/memory.md) -- 跨会话长期记忆与 `AGENTS.md`
- [RunOptions](run-config.md) -- 搭配 `max_turns` / `timeout` 控制长任务
- [架构与内部实现](../introduction/architecture.md) -- 四层 SDK 架构与压缩管道
