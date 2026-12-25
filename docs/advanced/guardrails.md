# Guardrails（安全守卫）

Guardrails 为 Agent 运行时提供输入、输出与工具调用的多层验证，在不当内容进入模型、返回用户或执行危险工具之前及时拦截。

SDK v2 推荐首选 **`GuardrailMiddleware`**（统一运行在 Middleware 洋葱管线中，拦截时统一抛出 `GuardrailViolation`），同时也保留 `agentica.guardrails` 下的声明式装饰器原语。

## 拦截管线

```text
用户输入 -> [InputGuardrail] -> LLM 推理 -> [OutputGuardrail] -> 返回用户
                                   │
                            [ToolGuardrail(stage="input")]  -> 工具执行
                            [ToolGuardrail(stage="output")] <- 工具结果
```

## 首选方式：`GuardrailMiddleware`（`agentica.middleware`）

`GuardrailMiddleware` 接收三组薄声明式守卫：`InputGuardrail`、`OutputGuardrail`、`ToolGuardrail`，也支持直接传普通 sync/async 函数。

守卫函数的返回值约定：
- `True` / `None`：放行
- `False`：使用默认消息拦截
- `(False, "原因")` 或非空字符串 `"原因"`：以自定义原因拦截并抛出 `GuardrailViolation`
- 直接 `raise GuardrailViolation(...)`：原样透传

```python
import asyncio
import re
from agentica import Agent, run
from agentica.toolsets import ShellToolset
from agentica.middleware import (
    GuardrailMiddleware,
    InputGuardrail,
    OutputGuardrail,
    ToolGuardrail,
    GuardrailViolation,
)

def block_sensitive_input(text: str):
    """阻止包含个人敏感信息的输入。"""
    for kw in ("密码", "身份证", "银行卡"):
        if kw in text:
            return False, f"检测到敏感信息（{kw}），请勿输入个人隐私数据。"
    return True

def block_secret_output(output: str):
    """阻止在最终回复中泄露 API Key。"""
    if isinstance(output, str) and re.search(r"sk-[a-zA-Z0-9]{20,}", output):
        return False, "输出疑似包含密钥，已拦截。"
    return True

def block_dangerous_shell(req):
    """拦截高危 Shell 命令。"""
    cmd = req.args.get("command", "")
    for bad in ("rm -rf", "mkfs", "chmod 777"):
        if bad in cmd:
            return False, f"禁止执行高危命令片段: {bad}"
    return True

def check_tool_output(req, outcome):
    """检查工具返回值是否泄露敏感凭证。"""
    if isinstance(outcome.result, str) and "PRIVATE KEY" in outcome.result:
        return False, "工具输出包含私钥内容，已阻断。"
    return True

async def main():
    agent = Agent(
        model="openai:gpt-4o-mini",
        tools=[ShellToolset(work_dir=".")],
        middleware=[
            GuardrailMiddleware(
                input_guardrails=[InputGuardrail(check=block_sensitive_input, name="pii_guard")],
                output_guardrails=[OutputGuardrail(check=block_secret_output, name="secret_guard")],
                tool_guardrails=[
                    ToolGuardrail(check=block_dangerous_shell, tool_names=["execute"], stage="input"),
                    ToolGuardrail(check=check_tool_output, stage="output"),
                ],
            ),
        ],
    )

    try:
        res = await run(agent, "请记住我的银行卡号 6222...")
        print(res.content)
    except GuardrailViolation as exc:
        print(f"已拦截 [{exc.stage}/{exc.guardrail_name}]: {exc.reason}")

asyncio.run(main())
```

### `GuardrailViolation` 属性

| 属性 | 类型 | 说明 |
|------|------|------|
| `guardrail_name` | `str` | 触发拦截的守卫名称 |
| `stage` | `"input" \| "output" \| "tool_input" \| "tool_output"` | 拦截发生的阶段 |
| `reason` | `str` | 拦截原因说明 |
| `details` | `Any` | 可选附加元数据 |

## 原生 Guardrail 装饰器（`agentica.guardrails`）

如果需要在 `Agent` 上直接挂载原生的 `input_guardrails` / `output_guardrails` / `tool_input_guardrails` / `tool_output_guardrails`（返回 `GuardrailOutput` / `ToolGuardrailFunctionOutput`），所有类型统一从 `agentica.guardrails` 导入：

```python
from agentica import Agent
from agentica.toolsets import ShellToolset
from agentica.guardrails import (
    GuardrailOutput,
    ToolGuardrailFunctionOutput,
    ToolContext,
    input_guardrail,
    output_guardrail,
    tool_input_guardrail,
    tool_output_guardrail,
)

@input_guardrail
async def no_empty_prompt(agent, user_input: str) -> GuardrailOutput:
    if not user_input.strip():
        return GuardrailOutput(tripwire_triggered=True, output_info="输入不能为空")
    return GuardrailOutput(tripwire_triggered=False)

@output_guardrail
async def min_length_guard(agent, output: str) -> GuardrailOutput:
    if isinstance(output, str) and len(output) < 5:
        return GuardrailOutput(tripwire_triggered=True, output_info="回答过短")
    return GuardrailOutput(tripwire_triggered=False)

@tool_input_guardrail
async def no_sudo(data) -> ToolGuardrailFunctionOutput:
    if data.context.tool_name == "execute" and "sudo " in str(data.context.tool_arguments):
        return ToolGuardrailFunctionOutput.reject_content("不允许执行 sudo 命令")
    return ToolGuardrailFunctionOutput.allow()

agent = Agent(
    model="openai:gpt-4o-mini",
    tools=[ShellToolset(work_dir=".")],
    input_guardrails=[no_empty_prompt],
    output_guardrails=[min_length_guard],
    tool_input_guardrails=[no_sudo],
)
```

> **命名提示**：顶层 `from agentica import ToolContext` 是泛型依赖注入上下文 `ToolContext[DepsT]`；Guardrail 专用的工具上下文请从 `from agentica.guardrails import ToolContext` 导入。

## 下一步

- [Middleware & Hooks](hooks.md) -- 统一洋葱模型中间件
- [Tools 与 Toolsets](../concepts/tools.md) -- 工具元数据与并发安全
- [Agent 与 Presets](../concepts/agent.md) -- 在 `coding_agent()` / `deep_agent()` 中传入 `extra_middleware`
