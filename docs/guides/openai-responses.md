# OpenAI Responses API

Agentica 的 `OpenAIResponsesModel`（及 `"openai-responses:<model_id>"` 工厂规格）适配 OpenAI Responses API，同时保留与其他模型一致的 `Agent` / `run()` / `stream()` 运行方式。它支持普通和流式文本、reasoning summary、图片输入、函数工具调用、结构化输出和多轮工具状态回放。上下文满时走本地空窗换窗，不调用 `/responses/compact`。

如果现有 OpenAI-compatible 服务只实现 Chat Completions，请继续使用 `"openai:<model_id>"` / `OpenAIModel`。Responses API 不是简单的 URL 别名，两者的请求结构、推理参数和工具结果格式不同。

## SDK 快速开始

```python
from agentica import Agent, run_sync, create_model
from agentica.llm import OpenAIResponsesModel

# 方式一：具名类
agent = Agent(
    model=OpenAIResponsesModel(
        id="gpt-5.6-sol",
        reasoning="high",
        max_output_tokens=4096,
    )
)

# 方式二：统一工厂
model = create_model("openai-responses:gpt-5.6-sol", reasoning="high", max_output_tokens=4096)
agent = Agent(model=model)

result = run_sync(agent, "解释这个仓库的主要模块")
print(result.content)
```

API Key 默认读取 `OPENAI_API_KEY`，也可以显式传入：

```python
from agentica.llm import OpenAIResponsesModel

model = OpenAIResponsesModel(
    id="gpt-5.6-sol",
    api_key="sk-...",
    base_url="https://api.openai.com/v1",
)
```

自定义 `base_url` 适用于真正兼容 Responses API 的代理或私有端点；只兼容 `/chat/completions` 的服务仍应使用 `OpenAIModel`。

`OpenAIResponsesModel` 依赖 `openai>=2.51.0`（已包含在 Agentica 默认依赖中）。

## 主要参数

| 参数 | 说明 |
|------|------|
| `reasoning` | 推理强度：`none`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max` |
| `max_output_tokens` | Responses API 的最大输出 token 数 |
| `parallel_tool_calls` | 是否允许模型请求并行函数调用 |
| `truncation` | Responses API 的截断策略 |
| `base_url` | OpenAI 或兼容端点的 API 根地址 |

推理参数必须使用 `reasoning`，不能传 Chat Completions 的 `reasoning_effort`（同时传入会直接报错）。

在多轮工具调用中，Agentica 会把工具结果映射为 `function_call_output`，并回放响应中的函数调用和 reasoning 状态。启用 reasoning 且不使用服务端存储时，会请求 `reasoning.encrypted_content`，让后续轮次继续推理而不暴露内部推理文本。

## 上下文压缩

Layer 2 不调用 `/responses/compact`。满窗和 `/compact` 走本地空窗换窗，有 session log 时先用主模型重写 notes；`prompt_too_long` 的 reactive 换窗不重写 notes。详见 [上下文压缩](../advanced/compression.md)。

## CLI 和 Gateway 配置

CLI 与 Gateway 共用 `~/.agentica/config.yaml`。通过 `wire_api: responses` 选择 Responses API：

```yaml
active_profile: responses

profiles:
  responses:
    model_provider: openai
    model_name: gpt-5.6-sol
    api_key: sk-...
    base_url: https://api.openai.com/v1
    wire_api: responses
    reasoning: high
    max_tokens: 4096
    context_window: 200000
```

配置文件中的 `max_tokens` 会映射为 Responses API 的 `max_output_tokens`。`wire_api: responses` 只支持 `model_provider: openai`。

省略 `wire_api` 时默认使用 `chat_completions`。同一配置块中不要同时设置 `reasoning` 和 `reasoning_effort`：

```yaml
# Responses API
wire_api: responses
reasoning: high

# Chat Completions
wire_api: chat_completions
reasoning_effort: high
```

## 为 Subagent 配置辅助模型

`model_tier: auxiliary` 的 Subagent 会优先使用 task 专用模型，其次使用 `auxiliary_model`，最后回退到主模型。辅助模型也可以独立选择 Responses API：

```yaml
active_profile: default

profiles:
  default:
    model_provider: openai
    model_name: gpt-5.6-sol
    wire_api: responses
    reasoning: high

    auxiliary_model:
      model_provider: openai
      model_name: gpt-5-mini
      wire_api: responses
      reasoning: medium
      max_tokens: 4096
```

## Chat Completions 还是 Responses

| 场景 | 建议 |
|------|------|
| OpenAI 新模型，需要原生 reasoning 状态或 Responses 工具协议 | `OpenAIResponsesModel` / `"openai-responses:..."` |
| 现有代码或代理仅实现 `/chat/completions` | `OpenAIModel` / `"openai:..."` |
| 代理明确实现 `/responses` 和对应事件格式 | `OpenAIResponsesModel(base_url=...)` |

两者共用统一的 `run()` / `stream()` / `run_sync()` 接口，切换 wire API 无需修改业务调用代码。
