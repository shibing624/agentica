# Tools 与 Toolsets

工具赋予 Agent 与外部世界交互的能力。SDK v2 严格区分三个概念：

- **`Tool`**：单个可调用工具（`agentica.tools.base.Function`，与 `@tool` 装饰器一一对应）
- **`Toolset`**：一组相关工具的容器（`agentica.toolsets.*` 及自定义子类）
- **`HostedTool`**：模型厂商服务端托管工具（如 OpenAI Responses 内置搜索/代码解释器）

## 创建自定义工具

### 方式一：普通函数（最简）

任何带**类型注解**和 **docstring** 的同步或异步 Python 函数都可以直接传给 `Agent(tools=[...])`：

```python
from agentica import Agent, run_sync

def get_weather(city: str, unit: str = "celsius") -> str:
    """获取指定城市的实时天气。

    Args:
        city: 城市名称，如 "北京"、"上海"
        unit: 温度单位，"celsius" 或 "fahrenheit"
    """
    return f"{city}: 晴天，22°C"

agent = Agent(model="zhipuai:glm-4.7-flash", tools=[get_weather])
result = run_sync(agent, "上海今天天气怎么样？")
print(result.content)
```

同步函数在 async 环境下自动通过线程池执行，不阻塞事件循环；I/O 密集型工具推荐使用 `async def`。

### 方式二：`@tool` 装饰器与 `ToolContext[DepsT]` 依赖注入

`@tool` 从顶层 `agentica` 导入，可声明只读、破坏性、并发安全等元数据；声明 `ctx: ToolContext[MyDeps]` 参数即可自动注入每次 `run(..., deps=...)` 传入的依赖，且该参数**自动从 LLM JSON Schema 中隐藏**：

```python
import asyncio
from dataclasses import dataclass
from agentica import Agent, run, tool, ToolContext

@dataclass
class AppDeps:
    tenant: str
    db_url: str

@tool(read_only=True, concurrency_safe=True)
async def fetch_quota(ctx: ToolContext[AppDeps], resource: str) -> str:
    """查询当前租户的资源配额。

    Args:
        resource: 资源名称，如 "gpu"、"storage"
    """
    return f"{ctx.deps.tenant}:{resource}=100 (session={ctx.session_id})"

@tool(name="delete_record", destructive=True, stop_after_tool_call=True)
async def delete_record(ctx: ToolContext[AppDeps], record_id: str) -> str:
    """删除指定记录（不可恢复）。"""
    return f"Deleted {record_id} for {ctx.deps.tenant}"

async def main():
    agent = Agent(model="openai:gpt-4o-mini", tools=[fetch_quota, delete_record])
    res = await run(agent, "查看我的 gpu 配额", deps=AppDeps(tenant="acme", db_url="sqlite:///app.db"))
    print(res.content)

asyncio.run(main())
```

**`@tool` 装饰器常用参数**：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `name` | `str` | 函数名 | 覆盖工具名 |
| `description` | `str` | docstring | 覆盖工具描述 |
| `read_only` | `bool` | `False` | 声明为只读（不修改状态） |
| `destructive` | `bool` | `False` | 声明为破坏性操作（删除、覆写、外发） |
| `concurrency_safe` | `bool` | `False` | 允许与同批其他安全工具 `asyncio.gather` 并行 |
| `stop_after_tool_call` | `bool` | `False` | 执行完毕后立即结束本轮 Agent |
| `show_result` | `bool` | `False` | 工具结果直接展示给用户 |

**`ToolContext[DepsT]` 属性**：
- `ctx.deps`：`run(..., deps=...)` / `stream(..., deps=...)` / `agent_loop(..., deps=...)` 传入的业务依赖
- `ctx.session_id` / `ctx.run_id` / `ctx.tool_call_id` / `ctx.agent` / `ctx.cancelled` / `ctx.emit(...)`

### 方式三：自定义 `Toolset`（封装一组相关工具）

继承 `Toolset`（顶层 `from agentica import Toolset`），适合有内部状态或共享连接的工具组：

```python
from agentica import Agent, Toolset, run_sync

class DatabaseToolset(Toolset):
    """数据库查询工具集。"""

    def __init__(self, connection_string: str):
        super().__init__(name="database")
        self.conn_str = connection_string
        self.register(self.query, is_read_only=True, concurrency_safe=True)
        self.register(self.insert, is_destructive=True)
        self.register(self.list_tables, is_read_only=True, concurrency_safe=True)

    def query(self, sql: str, limit: int = 100) -> str:
        """执行 SELECT 查询并返回结果。"""
        return f"Query results for: {sql} (limit={limit})"

    def insert(self, table: str, data: dict) -> str:
        """向表中插入一行数据。"""
        return f"Inserted into {table}: {data}"

    def list_tables(self) -> str:
        """列出数据库中所有表。"""
        return "users, orders, products"

    def get_system_prompt(self) -> str:
        return "## Database Guidelines\n- Always use SELECT before INSERT."

agent = Agent(model="zhipuai:glm-4.7-flash", tools=[DatabaseToolset("sqlite:///app.db")])
```

## 并发工具执行

当 LLM 单轮返回多个工具调用时：
- 所有 `concurrency_safe=True` 的调用通过 `asyncio.gather()` **并发执行**；
- 其余写操作/有状态调用按模型发出顺序**串行执行**；
- `execute` 通过调用级参数 `parallel_safe=True` 决定同批只读命令能否并行，以及 `background=True` 将长命令放入后台（配合 `wait`）。

## 流控异常

工具可抛出流控异常控制循环：

```python
from agentica.tools.base import StopAgentRun, RetryAgentRun

def validate_query(query: str) -> str:
    """验证查询内容。"""
    if not query.strip():
        raise RetryAgentRun("query 不能为空，请提供具体关键词")
    if any(w in query.lower() for w in ("drop ", "truncate ")):
        raise StopAgentRun("检测到高危 SQL 关键字，已终止执行")
    return f"OK: {query}"
```

## 标准化内置 Toolsets（`agentica.toolsets`）

SDK v2 将全部内置工具集收口到 `agentica.toolsets`（惰性加载，零额外导入开销）：

```python
from agentica.toolsets import (
    FileToolset,        # read_file, write_file, edit_file, apply_patch, glob, grep, ls
    ShellToolset,       # execute, wait
    WebToolset,         # web_search, fetch_url
    TodoToolset,        # write_todos
    MemoryToolset,      # save_memory, search_memory
    VisionToolset,      # analyze_image(images=[...], question=...), up to 8 images
    SubagentToolset,    # task, send_input, get_task_result, stop_task
    SkillToolset,       # list_skills, get_skill_info
    MCPToolset,         # 单服务 MCP 工具集 (async with)
    MultiMCPToolset,    # 多服务 MCP 工具集
    BrowserToolset,     # 浏览器自动化
    WorktreeToolset,    # Git worktree 管理
    AskUserToolset,     # ask_user_question (Human-in-the-loop)
    CronToolset,        # 定时任务管理
    SupervisionToolset, # 监督巡检
    GoalToolset,        # 长任务目标工具
)
```

### 典型组合

```python
from agentica import Agent, run
from agentica.toolsets import FileToolset, ShellToolset, WebToolset, TodoToolset

agent = Agent(
    model="openai:gpt-4o",
    tools=[
        FileToolset(work_dir="./my-project"),
        ShellToolset(work_dir="./my-project", timeout=60),
        WebToolset(provider="exa"),
        TodoToolset(),
    ],
)
```

> 如果想要开箱即用的完整组合，直接使用 `agentica.presets.coding_agent()` / `workspace_agent()` / `deep_agent()`。

### 文件变更感知与外部内容隔离

- `FileToolset` 记录 `read_file` / `write_file` / `apply_patch` 触碰文件的 `mtime` 与大小；文件在外部被改动时，下一轮自动注入 `[File change notice]` 提醒模型重读。
- `WebToolset` 的 `web_search` 与 `fetch_url` 输出包裹在 `<external_content source="...">` 中，缓解网页提示注入。

### 替换 Web 搜索引擎（`WebToolset`）

优先级：`WebToolset(provider=...)` > `AGENTICA_WEB_SEARCH` 环境变量 > 默认 `exa`（不按 API Key 自动猜测）。

| `provider` | 引擎 | API Key 环境变量 | 说明 |
|------------|------|------------------|------|
| `exa` | Exa (MCP) | 可选 `EXA_API_KEY` | 默认 |
| `baidu` | 百度 | 无需 | 中文可用 |
| `duckduckgo` | DuckDuckGo | 无需 | 零额外依赖 |
| `bocha` | 博查 | `BOCHA_API_KEY` | 中文效果好 |
| `serper` | Google/Serper | `SERPER_API_KEY` | |
| `zhipu` | 智谱 Web Search | `ZAI_API_KEY` | 通过 `AGENTICA_ZHIPU_SEARCH_ENGINE` 选档（`search_std`/`search_pro`/`search_pro_sogou`/`search_pro_quark`） |
| `mcp` | 任意 MCP 搜索服务 | 可选 `AGENTICA_WEB_SEARCH_API_KEY` | 配合 `AGENTICA_WEB_SEARCH_MCP_URL` / `AGENTICA_WEB_SEARCH_MCP_TOOL` |

```python
from agentica import Agent
from agentica.toolsets import WebToolset

# 指定内置引擎
agent = Agent(model="openai:gpt-4o", tools=[WebToolset(provider="bocha")])

# 或注入自定义异步搜索函数: async (queries: str | list[str], max_results: int) -> str
async def my_search(queries, max_results: int = 5) -> str:
    return f"results for {queries}"

agent = Agent(model="openai:gpt-4o", tools=[WebToolset(search_fn=my_search)])
```

注册命名引擎（CLI 与环境变量均可选用）：

```python
from agentica.toolsets import register_web_search_backend

register_web_search_backend(
    "bing",
    lambda api_key: MyBingTool(api_key=api_key),
    "bing_search",
    key_env="BING_API_KEY",
    key_required=True,
)
```

### Human-in-the-loop：`AskUserToolset`

```python
from agentica import Agent
from agentica.toolsets import AskUserToolset

def my_input_handler(prompt: str, options=None) -> str:
    print(f"Agent asks: {prompt}")
    return input("> ")

agent = Agent(
    model="zhipuai:glm-4.7-flash",
    tools=[AskUserToolset(input_callback=my_input_handler)],
)
```

### MCP 工具集：`MCPToolset` / `MultiMCPToolset`

```python
from agentica import Agent, run
from agentica.toolsets import MCPToolset

async with MCPToolset("python mcp_server.py") as mcp:
    agent = Agent(model="openai:gpt-4o-mini", tools=[mcp])
    result = await run(agent, "用 MCP 工具做计算")
```

详见 [MCP 集成](../advanced/mcp.md)。

### 第三方扩展工具包（`agentica-contrib-tools`）

Arxiv、Wikipedia、YFinance、Weather、SQL、DALL-E、Jina、CodeTool、E2B、HackerNews 等 22 个第三方工具已独立为可选包：

```bash
pip install agentica-contrib-tools
```

```python
from agentica import Agent, run_sync
from agentica_contrib_tools import ArxivTool, YFinanceTool, SQLTool, WeatherTool

agent = Agent(
    model="openai:gpt-4o-mini",
    tools=[ArxivTool(max_results=5), YFinanceTool()],
)
```

## 工具安全与守卫

推荐使用 `GuardrailMiddleware` + `PermissionMiddleware` 在统一中间件链上拦截危险工具调用：

```python
from agentica import Agent
from agentica.toolsets import ShellToolset
from agentica.middleware import GuardrailMiddleware, ToolGuardrail, PermissionMiddleware

def block_rm_rf(req) -> tuple[bool, str]:
    if req.name == "execute" and "rm -rf" in req.args.get("command", ""):
        return False, "禁止执行 rm -rf"
    return True, ""

agent = Agent(
    model="openai:gpt-4o",
    tools=[ShellToolset(work_dir=".")],
    middleware=[
        PermissionMiddleware(policy="auto"),
        GuardrailMiddleware(tool_guardrails=[ToolGuardrail(check=block_rm_rf, tool_names=["execute"])]),
    ],
)
```

详见 [Guardrails](../advanced/guardrails.md) 与 [Middleware & Hooks](../advanced/hooks.md)。

## 技能（`SkillToolset`）

```python
from agentica import Agent, run
from agentica.toolsets import SkillToolset

agent = Agent(
    model="openai:gpt-4o",
    tools=[SkillToolset(custom_skill_dirs=["./team-skills/data-engineering"])],
)
result = await run(agent, "用 data-engineering skill 帮我设计数据管道")
```

详见 [Skills](../advanced/skills.md)。

## 工具设计最佳实践

1. **精确的 docstring**：工具名、第一段描述与 `Args:` 会直接构成 LLM 的函数定义，避免模糊描述。
2. **使用 `Literal` 约束枚举参数**：自动生成 JSON Schema `enum`，显著降低参数幻觉。
3. **返回可恢复的错误提示**：捕获预期业务异常并返回包含修复提示的字符串，让模型自我修正。
4. **控制单 Agent 工具数**：每个 Agent 建议保持 3–10 个高内聚工具；更复杂的工作流拆给 `SubagentToolset` 或 `SkillToolset`。
5. **只读工具显式标 `read_only=True, concurrency_safe=True`**：默认是串行，忘记标注会静默丢失并发能力。

## 下一步

- [Agent 与 Presets](agent.md)
- [Guardrails](../advanced/guardrails.md)
- [MCP 集成](../advanced/mcp.md)
- [Middleware & Hooks](../advanced/hooks.md)
