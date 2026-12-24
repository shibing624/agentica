# MCP Integration

[Model Context Protocol (MCP)](https://spec.modelcontextprotocol.io/) 是一个标准化的工具集成协议，让 Agent 能调用外部服务提供的工具。

## Features

- 支持 stdio 和 SSE 两种传输模式
- Async context manager API
- 工具自动发现和注册
- 工具缓存和过滤

## 安装

```bash
uv add "agentica[mcp]"
# 或只装协议库：uv add mcp
```

## 基本用法

### McpTool（推荐）

```python
from agentica import Agent, OpenAIChat
from agentica.tools.mcp_tool import McpTool

# SSE 传输（连接已运行的服务器）
mcp_tool = McpTool(
    url="http://localhost:8081/sse",
    sse_timeout=5.0,
    sse_read_timeout=300.0,
)

# stdio 传输（启动子进程）
mcp_tool = McpTool(
    command="python path/to/mcp_server.py",
)

# 使用
async with mcp_tool:
    agent = Agent(
        model=OpenAIChat(id="gpt-4o"),
        tools=[mcp_tool],
    )
    await agent.print_response("查询北京天气")
```

### MCPClient（低级 API）

```python
from agentica.mcp.client import MCPClient
from agentica.mcp.server import MCPServerStdio, MCPServerSse

async def stdio_example():
    server = MCPServerStdio(
        name="MathTools",
        params={
            "command": "python",
            "args": ["mcp_server.py"],
        }
    )
    async with MCPClient(server=server) as client:
        tools = await client.list_tools()
        result = await client.call_tool("add", {"a": 5, "b": 7})
        print(client.extract_result_text(result))
```

### JSON 配置文件与自动发现

Agentica 按当前目录向上查找，最后兜底用户目录 `$AGENTICA_HOME`（默认 `~/.agentica/`），支持的文件名优先级为：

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

```python
from agentica import Agent, MCPConfig

config = MCPConfig(config_path="/path/to/mcp.json")
agent = Agent(mcp_config=config)
```

### 从 Claude Code / Codex 导入

可以直接把外部工具里已配置的 MCP 服务导入 Agentica（也可在 Web 插件页预览并一键导入）：

```bash
agentica mcp list
agentica mcp import --dry-run
agentica mcp import claude-code --defer-loading   # 支持 claude-code / codex / all
agentica mcp import --overwrite
```

### 延迟加载（`defer_loading`）与 `use_capability` 代理

为避免动态增删大型 MCP 服务破坏 Prompt Cache 前缀，可以将单个 server 设为 `"defer_loading": true`；未显式设置时，满足以下任一预算阈值也会自动延迟加载：

- 单服务工具数阈值：`AUTO_DEFER_MCP_TOOL_THRESHOLD = 8`
- 单服务 schema 字符阈值：`AUTO_DEFER_MCP_SCHEMA_CHARS_THRESHOLD = 6000`
- 总 schema 字符阈值：`AUTO_DEFER_MCP_TOTAL_SCHEMA_CHARS_THRESHOLD = 12000`

被延迟的 MCP 工具不会直接展开到顶层 tools schema，而是通过固定三字段的 `use_capability` 代理工具按需访问：

| `action` | 作用 |
|---|---|
| `search` | 按关键词检索匹配的 deferred 工具 |
| `list` | 列出所有 deferred 工具名与简介 |
| `inspect` | 查看单个 deferred 工具的完整 JSON schema |
| `call` | 按名称与参数调用（仍走原有审批与护栏） |
| `decline` | 显式拒绝调用某个工具 |

## 工具过滤

```python
mcp_tool = McpTool(
    url="http://localhost:8081/sse",
    include_tools=["get_weather", "get_forecast"],
    exclude_tools=["admin_tool"],
)
```

## MCP Server 实现

```python
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("My MCP Server")

@mcp.tool()
def get_weather(city: str) -> str:
    """Get weather for a city"""
    return f"Weather for {city}: Sunny, 25C"

if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=8081)
```

## 示例

- `examples/41_mcp_stdio_demo.py` -- stdio 传输示例
- `examples/42_mcp_sse_server.py` -- SSE 服务器示例
- `examples/42_mcp_sse_client.py` -- SSE 客户端示例

## 下一步

- [ACP 集成](acp.md) -- Agent Client Protocol
- [Tools](../concepts/tools.md) -- 工具系统
- [Agent 概念](../concepts/agent.md) -- Agent 工具集成
