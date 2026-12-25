# Agentica 最佳实践

> Agent 开发的推荐模式、技巧和常见问题解决方案（SDK v2）

## 目录

- [Agent 配方（Recipes）](#agent-配方recipes)
- [Agent 设计原则](#agent-设计原则)
- [提示词工程](#提示词工程)
- [工具使用](#工具使用)
- [会话与记忆管理](#会话与记忆管理)
- [历史消息定制](#历史消息定制)
- [长对话与上下文压缩](#长对话与上下文压缩)
- [多 Agent 协作](#多-agent-协作)
- [性能优化](#性能优化)
- [错误处理](#错误处理)
- [生产部署](#生产部署)
- [常见问题](#常见问题)

---

## Agent 配方（Recipes）

90% 的场景用以下 5 种模板即可覆盖，直接复制修改即可运行。

### 1. 一次性脚本（最简）

```python
from agentica import Agent, run_sync

agent = Agent(model="openai:gpt-4o-mini")
print(run_sync(agent, "一句话介绍北京").content)
```

适用：脚本、Jupyter 实验、单次调用。

### 2. 多轮对话（显式 `Session`）

```python
import asyncio
from agentica import Agent, Session, run
from agentica.sessions import InMemorySessionStore

async def main():
    agent = Agent(model="openai:gpt-4o-mini", instructions="You are a helpful assistant.")
    session = Session("chat-001", store=InMemorySessionStore())

    r1 = await run(agent, "我叫小明", session=session)
    r2 = await run(agent, "我叫什么名字？", session=session)
    print(r2.content)

asyncio.run(main())
```

适用：聊天机器人、客服 Bot、多租户服务（共享一个不可变 `Agent`，每个会话持有一个 `Session`）。

### 3. 工具型 Agent（按需组合 Toolsets）

```python
from agentica import Agent, run
from agentica.toolsets import WebToolset, FileToolset, ShellToolset

WORK_DIR = "./workspace"
agent = Agent(
    model="openai:gpt-4o-mini",
    tools=[
        WebToolset(),
        FileToolset(work_dir=WORK_DIR),
        ShellToolset(work_dir=WORK_DIR),
    ],
    instructions="You can search the web, read/write files, and run shell commands.",
)
```

适用：定制化场景，只装需要的工具集。**注意 `FileToolset` / `ShellToolset` 应传入 `work_dir` 限定文件操作基准目录**。

### 4. 多用户 + 长期记忆 + 会话归档

每个用户一个 `workspace_agent()` 或带独立 `Workspace(user_id=...)` 的 `Agent`。**不要**在同一次 `run()` 期间切换 `user_id`。

```python
from agentica import Agent
from agentica.presets import workspace_agent

def create_user_agent(user_id: str) -> Agent:
    return workspace_agent(
        model="openai:gpt-4o-mini",
        workspace="~/.agentica/workspace",
        user_id=user_id,
        session_id=user_id,
        auto_archive=True,
        auto_extract=True,
        recall_memories=True,
    )
```

适用：客服系统、多租户 SaaS、需要跨会话长期记忆的产品。

### 5. 代码开发 / 完全体 Preset

```python
from agentica import run_sync
from agentica.presets import coding_agent, deep_agent

# 透明组合的代码开发 Agent（不隐式读写 ~/.agentica/workspace）
coder = coding_agent(model="openai:gpt-4o", work_dir=".", permission="auto", os_sandbox=True)

# 完整产品级 DeepAgent（含内置工具 + 压缩 + 长期记忆 + skills + MCP）
agent = deep_agent(model="openai:gpt-4o")
print(run_sync(agent, "调研 RAG 最新进展并写到 report.md").content)
```

适用：CLI、Gateway、代码工程与长程无人值守任务。

### 常用参数速查

| 参数 / 组件 | 何时使用 | 默认 |
|-------------|----------|------|
| `Session` + `InMemorySessionStore` / `JsonlSessionStore` | 多轮对话、与 `Agent` 解耦的会话持久化 | 按需传入 `run(..., session=...)` |
| `add_history_to_context` / `num_history_turns` | Agent 内置工作记忆多轮对话 | `False` / `None` |
| `MemoryMiddleware` / `workspace_agent()` | 跨会话记忆、自动归档与召回 | 关闭 |
| `CompactionMiddleware(token_limit=...)` | 控制长会话换窗水位 | 自动开启（按窗口 95% / 400K 软上限） |
| `PermissionMiddleware(policy=...)` | 控制工具审批与沙箱策略 | `"auto"` (presets) |
| `GuardrailMiddleware` | 输入/输出/工具安全拦截 | 关闭 |
| `RunOptions(max_turns=..., max_cost_usd=..., timeout=...)` | 单次运行预算与超时 | 不限 |
| `enable_tracing=True` + `LANGFUSE_*` env | 生产可观测性 | `False` |

---

## Agent 设计原则

### 1. 单一职责

每个 Agent 应专注于边界清晰的任务：

```python
from agentica import Agent
from agentica.toolsets import WebToolset
from agentica_contrib_tools import ArxivTool

researcher = Agent(
    name="Researcher",
    model="openai:gpt-4o-mini",
    instructions=["专注于信息搜索和整理"],
    tools=[WebToolset(provider="duckduckgo"), ArxivTool()],
)

writer = Agent(
    name="Writer",
    model="openai:gpt-4o",
    instructions=["专注于内容写作"],
)
```

### 2. 清晰的指令与适度的工具数

- 提供具体、可验证的指令，避免"你是一个助手"这类泛化描述。
- 单 Agent 建议保持 3–10 个高内聚工具；工具过多会显著降低模型选择准确率。

---

## 提示词工程

### 1. 结构化指令与动态指令

```python
from agentica import Agent

def get_instructions(agent) -> list[str]:
    base = [
        "你是一个专业的数据分析师",
        "分析时始终验证数据质量",
        "报告格式：摘要 -> 详细分析 -> 结论",
    ]
    if agent.session_state.get("mode") == "expert":
        base.append("使用专业术语回答")
    return base

agent = Agent(model="openai:gpt-4o-mini", instructions=get_instructions)
```

### 2. System Prompt 前缀缓存友好

尽量不要把每轮变化的变量（精确到秒的时间、实时 git status 等）放进 System Prompt，否则会破坏 LLM Prefix Cache。日期用 `PromptConfig(add_datetime_to_instructions=True)`，按天注入且不污染系统提示。

---

## 工具使用

### 1. 清晰的类型注解与 Docstring

```python
import json
from typing import Literal, Optional
from agentica import tool

@tool(read_only=True, concurrency_safe=True)
def search_products(
    query: str,
    category: Optional[Literal["electronics", "clothing", "books"]] = None,
    max_price: Optional[float] = None,
) -> str:
    """在产品目录中搜索匹配的商品并返回 JSON 列表。

    Args:
        query: 搜索关键词，如 "笔记本电脑"
        category: 产品类别
        max_price: 最高价格限制（人民币）
    """
    return json.dumps([{"name": query, "category": category, "max_price": max_price}], ensure_ascii=False)
```

### 2. 工具错误处理与调用上限

捕获预期 I/O 异常并返回可供模型修正的描述文本；通过 `ToolConfig(tool_call_limit=...)` 限制单次运行工具调用总次数。

---

## 会话与记忆管理

```python
from agentica import Agent, Session, run
from agentica.sessions import JsonlSessionStore

# 方式 A：显式 Session（推荐，Agent 可跨请求复用）
session = Session("user-123-session", store=JsonlSessionStore("./sessions"))
agent = Agent(model="openai:gpt-4o-mini")
res = await run(agent, "记录下我的项目叫 Alpha", session=session)

# 方式 B：Agent 内置 session_id（与 CLI /resume、/trace 同源 JSONL）
agent = Agent(model="openai:gpt-4o-mini", session_id="user-123-session", add_history_to_context=True)
await run(agent, "继续上次的任务")
```

长期记忆请使用 `MemoryMiddleware` + `MemoryToolset`（或 `workspace_agent()`），详见 [Memory & Workspace](../concepts/memory.md)。

---

## 历史消息定制

对于不希望带入后续上下文的大型工具结果或冗长回复，可使用 `HistoryConfig`（声明式）或 `history_filter`（自定义函数），也可在无状态 `agent_loop()` 中使用 `transform_messages`：

```python
from agentica import Agent
from agentica.agent.config import HistoryConfig

agent = Agent(
    model="openai:gpt-4o-mini",
    add_history_to_context=True,
    num_history_turns=10,
    history_config=HistoryConfig(
        excluded_tools=["search_*", "web_search"],  # glob 匹配，自动同步清理对应 tool_calls
        assistant_max_chars=200,
    ),
)
```

自定义过滤函数（不修改原始 `working_memory.runs`，仅作用于送给模型的副本）：

```python
def my_filter(history):
    out = []
    for m in history:
        if m.role == "user" and isinstance(m.content, str):
            m = m.model_copy(update={"content": m.content.removeprefix("用纯文本回复 ")})
        if m.role == "assistant" and m.tool_call_error:
            continue
        out.append(m)
    return out

agent = Agent(
    model="openai:gpt-4o-mini",
    add_history_to_context=True,
    history_filter=my_filter,
)
```

---

## 检索增强（RAG）

框架不强制绑定向量库。将检索封装成普通函数或 `@tool` 交给 Agent 按需调用：

```python
from agentica import Agent, tool

@tool(read_only=True, concurrency_safe=True)
def search_docs(query: str, top_k: int = 5) -> str:
    """检索内部知识库并返回最相关段落。"""
    ...

agent = Agent(
    model="openai:gpt-4o-mini",
    tools=[search_docs],
    instructions=["遇到业务问题先调用 search_docs 检索，并在回答中标注来源文档。"],
)
```

---

## 长对话与上下文压缩

### 1. 控制单次运行轮数与预算（`RunOptions`）

```python
from agentica import Agent, run, RunOptions

agent = Agent(model="openai:gpt-4o")
res = await run(
    agent,
    "分析整个代码库并生成报告",
    options=RunOptions(max_turns=50, max_cost_usd=2.0, timeout=600),
)
```

### 2. 实时观测流式事件（`stream` + `Event`）

```python
from agentica import stream
from agentica.run.events import TextDeltaEvent, ToolCallStartEvent, ToolCallEndEvent, CompactionEndEvent

async for ev in stream(agent, "complex task"):
    match ev:
        case ToolCallStartEvent(name=n):
            print(f"\n[tool start] {n}")
        case ToolCallEndEvent(name=n, is_error=err):
            print(f" [tool end] {n} err={err}")
        case CompactionEndEvent():
            print("\n[compacted]")
        case TextDeltaEvent(delta=t):
            print(t, end="", flush=True)
```

### 3. 上下文压缩（`CompactionMiddleware`）

```python
from agentica import Agent
from agentica.middleware import CompactionMiddleware

agent = Agent(
    model="openai:gpt-4o",
    session_id="long-task-001",
    middleware=[
        CompactionMiddleware(
            enable_evict=True,
            enable_auto_compact=True,
            token_limit=200_000,
        ),
    ],
)
```

---

## 多 Agent 协作

### 1. Agent 作为工具（`as_tool()`）

```python
import asyncio
from agentica import Agent, run
from agentica.toolsets import WebToolset

async def main():
    researcher = Agent(
        name="Researcher",
        model="openai:gpt-4o-mini",
        instructions=["负责信息搜索与证据整理"],
        tools=[WebToolset(provider="duckduckgo")],
    )
    writer = Agent(
        name="Writer",
        model="openai:gpt-4o",
        instructions=["负责撰写结构清晰的文章"],
    )
    leader = Agent(
        name="Leader",
        model="openai:gpt-4o",
        instructions=["需要研究时调用 research，需要写作时调用 write"],
        tools=[
            researcher.as_tool(tool_name="research", tool_description="进行深度研究"),
            writer.as_tool(tool_name="write", tool_description="撰写文章"),
        ],
    )
    res = await run(leader, "写一篇关于 AI Agent 架构演进的短文")
    print(res.content)

asyncio.run(main())
```

### 2. 固定步骤流水线

步骤顺序固定时直接用普通 `async def` 串联，不必引入额外 LLM 调度：

```python
async def write_article(topic: str) -> str:
    research = await run(researcher, f"研究: {topic}")
    draft = await run(writer, f"基于研究写文章:\n{research.content}")
    final = await run(reviewer, f"审核并改进:\n{draft.content}")
    return final.content
```

### 3. 隔离委派（`SubagentToolset`）

需要独立上下文、工具白名单、只读边界或后台并发时，使用 `SubagentToolset` / `SubagentRegistry`，详见 [Subagent](../multi-agent/subagent.md)。

---

## 性能优化

1. **流式输出**：用 `stream()` / `stream_sync()` 降低首字延迟感知。
2. **并发独立任务**：用 `asyncio.gather(*(run(agent.clone(), q) for q in queries))` 隔离运行时状态与连接。
3. **模型分层**：主推理用强模型，记忆抽取/自动审查/只读探索用低成本 `auxiliary_model`。
4. **只读工具并发**：给无副作用的工具标 `@tool(read_only=True, concurrency_safe=True)`。
5. **Token 估算**：通过 `from agentica.utils.tokens import count_tokens` 预先评估上下文开销。

---

## 错误处理

```python
from agentica import Agent, run, RunOptions, RunBreakReason, create_model

agent = Agent(
    model=create_model("openai:gpt-4o", timeout=60),
    fallback_models=[create_model("deepseek:deepseek-chat")],
    fallback_on_break=True,
)

res = await run(
    agent,
    "分析日志",
    options=RunOptions(timeout=120, max_turns=20, max_cost_usd=0.5),
)
if not res.is_complete:
    print(f"循环中断: {res.break_reason} | fallback_used={res.fallback_used}")
print(res.content)
```

---

## 生产部署

### FastAPI 服务示例

```python
from fastapi import FastAPI
from pydantic import BaseModel
from agentica import Agent, Session, run
from agentica.sessions import JsonlSessionStore

app = FastAPI()
agent = Agent(model="openai:gpt-4o-mini", instructions="Be concise.")
store = JsonlSessionStore("./sessions")

class Query(BaseModel):
    message: str
    session_id: str

@app.post("/chat")
async def chat(query: Query):
    session = Session(query.session_id, store=store)
    res = await run(agent, query.message, session=session)
    return {"content": res.content, "usage": res.metrics}
```

### 安全与权限隔离

```python
from agentica.presets import coding_agent
from agentica.sandbox import SandboxPolicy
from agentica.middleware import GuardrailMiddleware, InputGuardrail

def reject_too_long(text: str) -> tuple[bool, str]:
    if len(text) > 10_000:
        return False, "输入过长，请控制在 10000 字符以内"
    return True, ""

agent = coding_agent(
    model="openai:gpt-4o",
    work_dir="./safe_dir",
    permission="auto",
    sandbox_policy=SandboxPolicy(enabled=True, writable_dirs=["./safe_dir"], os_sandbox=True),
    extra_middleware=[GuardrailMiddleware(input_guardrails=[InputGuardrail(check=reject_too_long)])],
)
```

---

## 常见问题

### Q: 会话日志没有落盘到 `~/.agentica/projects/...`？

`Agent` 默认 `session_id=None`（零磁盘副作用）。需要落盘 JSONL 日志时，显式传入 `session_id` 或使用 `Session(id, store=JsonlSessionStore(...))`。不需要落盘时传 `enable_session_log=False`。

### Q: 配了 `Workspace`，为什么长期记忆没有自动抽取或归档？

使用 `MemoryMiddleware(workspace=..., auto_archive=True, auto_extract=True)`（或 `workspace_agent()`）会自动挂载对应能力；若手动配置 `Agent`，需同时设置 `workspace=...` 与 `enable_long_term_memory=True`。

### Q: 多用户场景怎么隔离会话和记忆？

推荐共享 `Agent` + 每用户一个 `Session(user_id, store=...)`；如果启用了 `Workspace` 长期记忆，按用户创建独立的 `Workspace(path="./workspace", user_id=user_id)` 并构造对应用户 `Agent`，不要在 `run()` 期间动态修改 `user_id`。
