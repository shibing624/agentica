# Model 与 LLM 协议层（`agentica.llm`）

Layer 0 (`agentica.llm`) 是纯无状态的 LLM 协议与客户端层，与 `Agent` / `Runner` 零运行时耦合。你可以用它构造 `Model` 传给 `Agent` / `agent_loop`，也可以直接调用 `complete()` / `stream_llm()`。

## 统一模型工厂：`create_model()`

SDK v2 移除了 v1 顶层分散的 `OpenAIChat` / `DeepSeekChat` / `ZhipuAI` 等数十个别名，统一使用 `"provider:model_id"` 字符串或 `create_model()`：

```python
from agentica import Agent, create_model

# 方式一：直接传 "provider:model_id" 字符串给 Agent / agent_loop / presets
agent = Agent(model="openai:gpt-4o-mini")
agent = Agent(model="anthropic:claude-sonnet-4-6")
agent = Agent(model="gemini:gemini-2.5-flash")
agent = Agent(model="deepseek:deepseek-chat")
agent = Agent(model="zhipuai:glm-4.7-flash")
agent = Agent(model="qwen:qwen-plus")
agent = Agent(model="ollama:llama3.1")

# 方式二：需要传 temperature / max_tokens / base_url / api_key 等参数时使用 create_model()
model = create_model(
    "deepseek:deepseek-chat",
    temperature=0.2,
    max_tokens=4096,
    timeout=60,
)
agent = Agent(model=model)
```

### 内置 Provider Slugs

| Provider Slug | 默认 API Key 环境变量 | 说明 |
|---------------|----------------------|------|
| `openai` | `OPENAI_API_KEY` | OpenAI Chat Completions (`OpenAIModel`) |
| `openai-responses` | `OPENAI_API_KEY` | OpenAI Responses API (`OpenAIResponsesModel`) |
| `anthropic` | `ANTHROPIC_API_KEY` | Anthropic Claude (`AnthropicModel`) |
| `gemini` / `google` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | 原生 Google Gemini (`GeminiModel`) |
| `ollama` | 无需 Key | 本地 Ollama (`OllamaModel`) |
| `litellm` | 按路由 | LiteLLM 通用适配 (`LiteLLMModel`) |
| `kimi` / `moonshot` | `MOONSHOT_API_KEY` | Moonshot / Kimi (`KimiModel`) |
| `deepseek` | `DEEPSEEK_API_KEY` | DeepSeek (`deepseek-chat`, `deepseek-reasoner`) |
| `qwen` | `DASHSCOPE_API_KEY` | 阿里通义千问 (`qwen-plus`, `qwen-max`) |
| `zhipuai` / `zai` | `ZAI_API_KEY` / `ZHIPUAI_API_KEY` | 智谱 GLM (`glm-4.7-flash` 等) |
| `ark` | `ARK_API_KEY` | 火山引擎方舟 (`doubao-pro-32k` 等) |
| `xai` / `grok` | `XAI_API_KEY` | xAI Grok |
| `openrouter` | `OPENROUTER_API_KEY` | OpenRouter |
| `together`, `yi`, `nvidia`, `sambanova`, `fireworks`, `internlm` | 对应 `*_API_KEY` | OpenAI 兼容端点预设 |

动态查询或扩展 Provider：

```python
from agentica.llm import list_llm_providers, register_llm_provider, create_model

print(list_llm_providers())

# 注册自定义提供商
register_llm_provider(
    "my-gateway",
    lambda model_id, **kw: create_model(f"openai:{model_id}", base_url="https://llm.internal/v1", **kw),
)
model = create_model("my-gateway:internal-72b")
```

### 具名模型类（`agentica.llm`）

如需直接实例化具体客户端类，从 `agentica.llm` 导入：

```python
from agentica.llm import (
    OpenAIModel,
    OpenAIResponsesModel,
    AnthropicModel,
    GeminiModel,
    OllamaModel,
    LiteLLMModel,
    KimiModel,
)

model = OpenAIModel(id="gpt-4o", temperature=0.7, max_tokens=4096)
claude = AnthropicModel(id="claude-sonnet-4-6", max_tokens=8192)
gemini = GeminiModel(id="gemini-2.5-flash", reasoning_effort="low")
local = OllamaModel(id="llama3.1")
```

> 兼容 OpenAI API 的任意自定义端点：`OpenAIModel(id="...", api_key="...", base_url="https://...")` 或 `create_model("openai:my-model", base_url="https://...")`。

## 纯 LLM 直调（无 Agent）

不需要工具循环时，可直接调用 Layer 0 的无状态客户端函数：

```python
import asyncio
from agentica.llm import complete, stream_llm, complete_sync, Message

async def main():
    msgs = [Message(role="user", content="用一句话解释 TCP 三次握手")]
    resp = await complete("openai:gpt-4o-mini", msgs)
    print(resp.content)

    async for chunk in stream_llm("deepseek:deepseek-chat", msgs):
        if chunk.content:
            print(chunk.content, end="", flush=True)

asyncio.run(main())

# 同步直调
resp = complete_sync("zhipuai:glm-4.7-flash", [Message(role="user", content="你好")])
```

## 副模型与备用模型

CLI 和网页把这两项写在 [config.yaml](../guides/config.md) 的 profile 里；在 SDK 中直接传 `Model` 或 `"provider:model_id"`：

```python
from agentica import Agent, create_model

agent = Agent(
    model="openai:gpt-4o",
    auxiliary_model=create_model("deepseek:deepseek-chat"),    # 记忆抽取、纠正分类、/goal 裁判
    fallback_models=[create_model("zhipuai:glm-4.7-flash")],   # 主模型 5xx / 429 / 404 / 超时后切换
)
```

`auto` 权限档的审查需要单独模型时，传 `auxiliary_task_models={"auto_review": review_model}`（优先于 `auxiliary_model`）。换窗写 `notes.md` 始终复用主模型（命中 prompt cache）。

## 通用参数

```python
from agentica.llm import OpenAIModel

model = OpenAIModel(
    id="gpt-4o",
    api_key="sk-xxx",
    base_url="https://...",
    temperature=0.7,
    max_tokens=4096,
    timeout=60,
    context_window=128000,
)
```

| 参数 | 类型 | 说明 |
|------|------|------|
| `id` | `str` | 模型 ID |
| `api_key` | `str` | API 密钥（默认读对应环境变量） |
| `base_url` | `str` | API 地址（可覆盖代理/私部署） |
| `temperature` | `float` | 生成温度 (0-2) |
| `max_tokens` | `int` | 最大输出 token 数 |
| `timeout` | `int` | 请求超时秒数 |
| `context_window` | `int` | 上下文窗口大小（自动按模型目录解析，可覆盖） |
| `supports_images` | `bool` | 是否支持图片输入（自动按模型目录解析，可覆盖） |
| `response_format` | `Any` | 响应格式 |

## 内置运行时安全机制

| 机制 | 说明 |
|------|------|
| **Death Spiral 检测** | 连续 5 轮全部工具调用失败时自动停止 |
| **Cost Budget** | `CostTracker` 实时计费，超过 `RunOptions(max_cost_usd=...)` 自动停止 |
| **Max Tokens Recovery** | 输出因 `max_tokens` 截断时自动续写重试 |
| **API 重试与跨厂商切换** | 429 / 503 / timeout 指数退避重试，耗尽后按 `fallback_models` 逐调用切换；404 不重试，直接切换到备用模型 |
| **单触发点上下文压缩** | 到 `compact_token_limit` 线先由 Layer 1 修剪旧工具结果头尾，达不到 50% 水位则由 Layer 2 空窗换窗 |

当安全检查中断循环时，Runner 不会把英文错误拼进回复正文，而是写入 `RunResult.break_reason`（`RunBreakReason` 枚举）：

```python
from agentica import Agent, run, RunBreakReason

agent = Agent(model="openai:gpt-4o")
res = await run(agent, "...")
if not res.is_complete:
    if res.break_reason == RunBreakReason.DEATH_SPIRAL:
        ...  # 软降级 / 告警；res.content 保持干净
```

`RunBreakReason` 取值：`DEATH_SPIRAL` / `MAX_TURNS` / `COST_BUDGET` / `OUTPUT_TRUNCATED` / `EMPTY_RESPONSE`。

### 断点自动兜底（`fallback_on_break`）

```python
from agentica import Agent, run, create_model

agent = Agent(
    model="openai:gpt-4o",
    fallback_models=[create_model("deepseek:deepseek-chat")],
    fallback_on_break=True,  # 仅 loop-break 触发，不吞异常
)
res = await run(agent, "...")
reply = res.content          # 兜底回复写入 content；res.fallback_used=True
```

开启 `fallback_on_break` 后，`res.is_complete` 仍为 `False`（保留供观测）。判断是否有可发送回复应看 `res.content` / `res.fallback_used`，并确保兜底模型与主模型是不同实例（最好跨 provider）。

## 下一步

- [Agent 与 Presets](agent.md) -- Agent 如何调度 Model 与 Middleware
- [模型提供商完整指南](../guides/models.md) -- 各提供商环境变量与进阶参数
- [OpenAI Responses API](../guides/openai-responses.md) -- `OpenAIResponsesModel` 指南
- [RunOptions](../advanced/run-config.md) -- 运行时超时、预算与 Fallback 配置
