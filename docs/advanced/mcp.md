# MCP 集成（`MCPToolset` / `MultiMCPToolset`）

[Model Context Protocol (MCP)](https://spec.modelcontextprotocol.io/) 是标准化的工具集成协议，让 Agent 能安全调用外部 MCP Server 提供的工具。

## 特性

- 支持 stdio 与 SSE 传输模式
- `async with MCPToolset(...)` 显式连接生命周期管理
- 多服务聚合：`MultiMCPToolset` / `MCPToolset.combine([...])` / `MCPToolset.from_config(...)`
- 工具自动发现、白名单/黑名单过滤与延迟加载（`defer_loading`）

## 安装

```bash
uv add "agentica[mcp]"
# 或只装协议库：uv add mcp
```

## 基本用法

### `MCPToolset`（单服务）

```python
import asyncio
from agentica import Agent, run
from agentica.toolsets import MCPToolset

async def main():
    # stdio 传输（启动本地子进程）
    async with MCPToolset(command="python path/to/mcp_server.py") as mcp:
        agent = Agent(model="openai:gpt-4o", tools=[mcp])
        res = await run(agent, "查询北京天气")
        print(res.content)

    # SSE 传输（连接已运行的远程服务）
    async with MCPToolset(
        url="http://localhost:8081/sse",
        sse_timeout=5.0,
        sse_read_timeout=300.0,
    ) as mcp:
        agent = Agent(model="openai:gpt-4o", tools=[mcp])
        res = await run(agent, "查询上海天气")
        print(res.content)

asyncio.run(main())
```

### `MultiMCPToolset`（多服务组合）

使用 `MCPToolset.combine([...])` 或 `MCPToolset.from_config(...)` 同时管理多个 MCP Server，`async with` 会并发建立与关闭全部连接：

```python
import asyncio
from agentica import Agent, run
from agentica.toolsets import MCPToolset, MultiMCPToolset

async def main():
    # 方式一：显式组合多个 MCPToolset
    multi: MultiMCPToolset = MCPToolset.combine([
        MCPToolset(command="python weather_server.py"),
        MCPToolset(url="http://localhost:8081/sse"),
    ])
    async with multi:
        agent = Agent(model="openai:gpt-4o", tools=[multi])
        res = await run(agent, "结合天气和日历帮我安排明天行程")
        print(res.content)

    # 方式二：直接从 mcp.json / mcp_config.json 加载指定或全部服务
    configured = MCPToolset.from_config(
        server_names=["filesystem", "github"],
        config_path="/path/to/mcp.json",
    )
    async with configured:
        agent = Agent(model="openai:gpt-4o", tools=[configured])
        res = await run(agent, "列出最近打开的 issue")
        print(res.content)

asyncio.run(main())
```

### `MCPClient`（底层协议 API）

如需不经过 `Agent` 直接调用 MCP Server：

```python
from agentica.mcp.client import MCPClient
from agentica.mcp.server import MCPServerStdio

async def stdio_example():
    server = MCPServerStdio(
        name="MathTools",
        params={"command": "python", "args": ["mcp_server.py"]},
    )
    async with MCPClient(server=server) as client:
        tools = await client.list_tools()
        result = await client.call_tool("add", {"a": 5, "b": 7})
        print(client.extract_result_text(result))
```

## JSON 配置文件与自动发现

CLI 与 `MCPToolset.from_config()` 按当前目录向上查找，最后兜底 `$AGENTICA_HOME`（默认 `~/.agentica/`），支持文件名优先级：

`mcp.json` → `mcp_config.json` → `mcp_config.yaml` → `mcp_config.yml`

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@anthropic/mcp-filesystem", "/path/to/dir"],
      "defer_loading": false
    }
  }
}
```

### 从其他编码工具导入

```bash
agentica mcp list
agentica mcp import --dry-run                     # 预览全部来源，不写入
agentica mcp import claude-code --defer-loading   # 只导入指定来源
agentica mcp import --overwrite                   # 覆盖同名服务
```

| 来源 | 读取位置 | 说明 |
|---|---|---|
| `claude-code` | `~/.claude.json`（或 `$CLAUDE_CONFIG_DIR/.claude.json`） | `mcpServers` |
| `codex` | `~/.codex/config.toml`（或 `$CODEX_HOME/config.toml`） | `mcp_servers`；跳过非本地 `environment_id` |
| `kimi-code` | `~/.kimi-code/mcp.json`（或 `$KIMI_CODE_HOME/mcp.json`） | `mcpServers`；跳过非本地 `environment_id` / `executor` 及 `stdio`、`http` 以外的传输 |
| `zcode` | `~/.zcode/cli/config.json` | `mcp.servers`；仅导入 `stdio`、`http`、`remote`、`streamableHttp` |
| `antigravity` | `~/.gemini/config/mcp_config.json` | `mcpServers`；远程服务可用 `serverUrl`，空文件直接忽略 |

不指定来源或传 `all` 时导入全部来源。已禁用的服务会被跳过；同名服务默认保留现有配置。Web / 桌面端的插件页也能使用同一套导入。

### 延迟加载（`defer_loading`）与 `use_capability` 代理

为避免大型 MCP 服务撑爆工具列表或破坏 Prompt Cache 前缀，可将 server 设为 `"defer_loading": true`；未显式设置时，满足以下任一阈值也会自动延迟加载：

- 单服务工具数阈值：`AUTO_DEFER_MCP_TOOL_THRESHOLD = 8`
- 单服务 schema 字符阈值：`AUTO_DEFER_MCP_SCHEMA_CHARS_THRESHOLD = 6000`
- 总 schema 字符阈值：`AUTO_DEFER_MCP_TOTAL_SCHEMA_CHARS_THRESHOLD = 12000`

被延迟的 MCP 工具通过固定三字段的 `use_capability` 代理工具按需访问：

| `action` | 作用 |
|----------|------|
| `search` | 按关键词检索匹配的 deferred 工具 |
| `list` | 列出所有 deferred 工具名与简介 |
| `inspect` | 查看单个 deferred 工具的完整 JSON schema |
| `call` | 按名称与参数调用（仍走审批与护栏） |
| `decline` | 显式拒绝调用某个工具 |

## 工具过滤

```python
from agentica.toolsets import MCPToolset

mcp_tool = MCPToolset(
    url="http://localhost:8081/sse",
    include_tools=["get_weather", "get_forecast"],
    exclude_tools=["admin_tool"],
)
```

## MCP Server 实现示例

```python
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("My MCP Server")

@mcp.tool()
def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"Weather for {city}: Sunny, 25C"

if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=8081)
```

## 下一步

- [ACP 集成](acp.md) -- Agent Client Protocol
- [Tools 与 Toolsets](../concepts/tools.md) -- 工具系统
- [Agent 与 Presets](../concepts/agent.md) -- Agent 组合方式
