# 模型提供商（`agentica.llm`）

Agentica SDK v2 统一通过 `"provider:model_id"` 字符串、`create_model()` 或 `agentica.llm` 下的具名模型类接入各家模型提供商，所有模型遵循统一协议，可随时无缝切换。

## 支持的模型提供商

| Provider Slug | 具名模型类（`agentica.llm`） | 典型模型 ID | API Key 环境变量 |
|---------------|------------------------------|-------------|------------------|
| `openai` | `OpenAIModel` | `gpt-4o`, `gpt-4o-mini` | `OPENAI_API_KEY` |
| `openai-responses` | `OpenAIResponsesModel` | `gpt-5.6-sol` | `OPENAI_API_KEY` |
| `anthropic` | `AnthropicModel` | `claude-sonnet-4-6` | `ANTHROPIC_API_KEY` |
| `gemini` / `google` | `GeminiModel` | `gemini-2.5-flash` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` |
| `deepseek` | `create_model("deepseek:...")` | `deepseek-chat`, `deepseek-reasoner` | `DEEPSEEK_API_KEY` |
| `zhipuai` / `zai` | `create_model("zhipuai:...")` | `glm-4.7-flash` | `ZAI_API_KEY` / `ZHIPUAI_API_KEY` |
| `qwen` | `create_model("qwen:...")` | `qwen-plus`, `qwen-max` | `DASHSCOPE_API_KEY` |
| `moonshot` / `kimi` | `KimiModel` | `moonshot-v1-128k`, `k2p5` | `MOONSHOT_API_KEY` / `KIMI_API_KEY` |
| `ark` | `create_model("ark:...")` | `doubao-pro-32k`, `doubao-1.5-pro-32k` | `ARK_API_KEY` |
| `xai` / `grok` | `create_model("xai:...")` | `grok-3` | `XAI_API_KEY` |
| `yi` | `create_model("yi:...")` | `yi-lightning` | `YI_API_KEY` |
| `openrouter` | `create_model("openrouter:...")` | `openai/gpt-4o` 等 | `OPENROUTER_API_KEY` |
| `together` | `create_model("together:...")` | 开源模型 | `TOGETHER_API_KEY` |
| `ollama` | `OllamaModel` | `llama3.1`, `qwen2.5` | 无需 Key（本地） |
| `litellm` | `LiteLLMModel` | `provider/model-id` | 按路由模型而定 |

> 可用 `from agentica.llm import list_llm_providers` 列出全部内置与已注册提供商，或用 `register_llm_provider()` 注册自有网关。

## 基本用法

### 通过环境变量配置 API Key（推荐）

```bash
export OPENAI_API_KEY="sk-xxx"
export ZAI_API_KEY="your-key"
```

```python
from agentica import Agent, run_sync

agent = Agent(model="openai:gpt-4o-mini")
print(run_sync(agent, "Hello!").content)
```

### 显式传入 API Key / 自定义参数

```python
from agentica import Agent, create_model

model = create_model(
    "deepseek:deepseek-chat",
    api_key="your-key",
    temperature=0.2,
    max_tokens=4096,
)
agent = Agent(model=model)
```

## 各提供商示例

### OpenAI（Chat Completions & Responses API）

```python
from agentica import Agent, run_sync
from agentica.llm import OpenAIModel, OpenAIResponsesModel

# Chat Completions
agent = Agent(model=OpenAIModel(id="gpt-4o"))
print(run_sync(agent, "Hello!").content)

# Responses API（支持原生 reasoning 状态回放）
responses_agent = Agent(
    model=OpenAIResponsesModel(
        id="gpt-5.6-sol",
        reasoning="high",
        max_output_tokens=4096,
    )
)
```

参数差异与 CLI/Gateway 配置详见 [OpenAI Responses API](openai-responses.md)。

### DeepSeek

```python
from agentica import Agent, run_sync

agent = Agent(model="deepseek:deepseek-chat")
print(run_sync(agent, "写一个快速排序").content)
```

### 智谱 AI（免费模型）

```python
from agentica import Agent, run_sync

# glm-4.7-flash 免费，支持工具调用，128k 上下文
agent = Agent(model="zhipuai:glm-4.7-flash")
print(run_sync(agent, "一句话介绍北京").content)
```

### Claude (Anthropic)

```python
from agentica import Agent, run_sync
from agentica.llm import AnthropicModel

agent = Agent(model=AnthropicModel(id="claude-sonnet-4-6"))
print(run_sync(agent, "Explain quantum computing").content)
```

### Google Gemini（原生协议）

`GeminiModel` 直接调用 Gemini 原生 `generateContent` / `streamGenerateContent` 接口，无需额外 SDK，支持流式输出、工具调用、结构化输出、思考，以及图片、PDF、音频和视频输入。

```python
from agentica import Agent, run_sync
from agentica.llm import GeminiModel

agent = Agent(model=GeminiModel(id="gemini-2.5-flash", reasoning_effort="low"))
print(run_sync(agent, "用一句话介绍杭州").content)

# Gemini 协议中转网关（如 NewAPI / XHub）
relay = GeminiModel(
    id="gemini-2.5-flash",
    base_url="https://your-relay.example.com",
    api_key="your-relay-key",
)
```

- `reasoning_effort` 可取 `off` / `none` / `minimal` / `low` / `medium` / `high` / `max` 或整数预算字符串；`thinking_config` 可直接传入 Gemini 的 `thinkingConfig`，优先级更高。
- 自定义 `base_url` 指向非 `googleapis.com` 域名时，除 `x-goog-api-key` 外还会附带 `Authorization: Bearer <api_key>`。
- CLI 与 Web 在 profile 中写 `model_provider: gemini` 即可。

### Kimi Coding

```python
from agentica import Agent, run_sync
from agentica.llm import KimiModel

agent = Agent(model=KimiModel(id="k2p5"))
print(run_sync(agent, "写一个二分查找").content)
```

### Ollama（本地模型）

```python
from agentica import Agent, run_sync
from agentica.llm import OllamaModel

agent = Agent(model=OllamaModel(id="llama3.1"))
print(run_sync(agent, "What is Python?").content)
```

### LiteLLM（统一接口）

```python
from agentica import Agent
from agentica.llm import LiteLLMModel

agent = Agent(model=LiteLLMModel(id="provider/your-model-id"))
agent = Agent(model=LiteLLMModel(id="azure/gpt-4"))
```

### 自定义 OpenAI 兼容端点

```python
from agentica import Agent, create_model

model = create_model(
    "openai:my-internal-model",
    base_url="https://llm-proxy.internal/v1",
    api_key="sk-internal",
)
agent = Agent(model=model)
```

## 切换模型

切换提供商只需修改 `"provider:model_id"` 字符串：

```python
from agentica import Agent

# 开发阶段用免费模型
agent = Agent(model="zhipuai:glm-4.7-flash")

# 生产环境切换为更强模型
agent = Agent(model="openai:gpt-4o")

# 或使用 DeepSeek
agent = Agent(model="deepseek:deepseek-chat")
```
