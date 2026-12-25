# Middleware 与 Hooks

SDK v2 将运行时扩展统一收敛为**洋葱模型 `Middleware`**（`agentica.middleware`）：一个协议同时覆盖 Agent 配置、消息变换、LLM 调用拦截、工具调用拦截、事件订阅与运行收尾。

## Middleware 洋葱模型（首选）

```text
middleware = [m1, m2]

wrap_model_call / wrap_tool_call（洋葱包裹顺序）：
    m1 enter -> m2 enter -> 实际执行 -> m2 exit -> m1 exit

configure_agent / transform_messages / on_event / on_run_end（列表顺序）：
    m1 -> m2
```

### 6 个可选钩子方法

```python
from agentica import Middleware

class MyMiddleware(Middleware):
    def configure_agent(self, agent):
        """Agent 初始化时执行一次，用于挂载或修改配置。"""

    async def transform_messages(self, state, messages):
        """每次 LLM 调用前执行，可检查、裁剪、注入或压缩消息列表。"""
        return messages

    async def wrap_model_call(self, state, request, call_next):
        """包裹单次 LLM 调用（ModelCallRequest），可记录耗时、改写参数或缓存。"""
        return await call_next(request)

    async def wrap_tool_call(self, state, request, call_next):
        """包裹单次工具调用（ToolCallRequest -> ToolCallOutcome），可审计、改参、审批或短路返回。"""
        return await call_next(request)

    async def on_event(self, state, event):
        """订阅运行过程中产出的强类型 Event。"""

    async def on_run_end(self, state, result):
        """整次 run 结束时执行（记录指标、清理资源）。"""
```

### 实战示例：审计 + 耗时统计 + 工具短路

```python
import asyncio
import time
from agentica import Agent, Middleware, run
from agentica.middleware import ToolCallOutcome
from agentica.presets import coding_agent

class AuditAndTimingMiddleware(Middleware):
    async def wrap_model_call(self, state, request, call_next):
        t0 = time.perf_counter()
        resp = await call_next(request)
        print(f"[LLM] {request.model.id} took {time.perf_counter() - t0:.2f}s")
        return resp

    async def wrap_tool_call(self, state, request, call_next):
        if request.name == "execute" and "curl " in request.args.get("command", ""):
            return ToolCallOutcome(
                result="Blocked by policy: curl is disabled in this environment.",
                is_error=True,
                short_circuited=True,
            )
        t0 = time.perf_counter()
        outcome = await call_next(request)
        print(f"[TOOL] {request.name} err={outcome.is_error} {time.perf_counter() - t0:.2f}s")
        return outcome

    async def on_run_end(self, state, result):
        print(f"[RUN END] complete={result.is_complete} break={result.break_reason}")

async def main():
    agent = coding_agent(
        model="openai:gpt-4o",
        work_dir=".",
        permission="auto",
        extra_middleware=[AuditAndTimingMiddleware()],
    )
    res = await run(agent, "列出当前目录的 Python 测试文件")
    print(res.content)

asyncio.run(main())
```

### 内置语义化 Middlewares（`agentica.middleware`）

| Middleware | 作用 |
|------------|------|
| `PermissionMiddleware` | 工具权限模式（`read-only` / `auto` / `allow-all`）、沙箱绑定与自定义 `ApprovalHandler` |
| `CompactionMiddleware` | Layer 1 工具结果修剪 + Layer 2 自动换窗与 `token_limit` 配置 |
| `GuardrailMiddleware` | 统一输入 / 输出 / 工具守卫（`InputGuardrail` / `OutputGuardrail` / `ToolGuardrail`） |
| `MemoryMiddleware` | 绑定 `Workspace`，控制上下文加载、记忆召回、自动归档与抽取 |
| `SkillMiddleware` | 技能加载与按需注入 |
| `EvolutionMiddleware` | 经验捕获与技能自进化 |
| `GitSnapshotMiddleware` | 编辑前创建 Git 快照便于回滚 |
| `ShellHookMiddleware` | 接入外部 Shell Hooks（见 [Shell Hooks](../getting-started/shell-hooks.md)） |

```python
from agentica import Agent
from agentica.middleware import (
    CompactionMiddleware,
    PermissionMiddleware,
    GuardrailMiddleware,
    MemoryMiddleware,
)
from agentica.workspace import Workspace

agent = Agent(
    model="openai:gpt-4o",
    middleware=[
        PermissionMiddleware(policy="auto"),
        CompactionMiddleware(token_limit=200_000),
        MemoryMiddleware(workspace=Workspace("./workspace"), auto_archive=True),
        GuardrailMiddleware(input_guardrails=[lambda text: len(text) < 20_000]),
    ],
)
```

---

## 底层回调 Hooks（`RunHooks` / `AgentHooks`）

如果你需要接入既有基于事件回调的集成（例如 `on_user_prompt`、`on_pre_compact` / `on_post_compact`、`ConversationArchiveHooks`），`agentica.agent.hooks` 中的 `RunHooks` 与 `AgentHooks` 仍保持可用：

```python
from agentica import Agent, run
from agentica.agent.hooks import RunHooks, AgentHooks

class ExternalMemoryHook(RunHooks):
    async def on_user_prompt(self, agent, message, **kwargs):
        # 在用户消息拼装前注入外部检索上下文（不改写用户原话）
        return None

    async def on_pre_compact(self, agent, messages, **kwargs):
        print(f"Compacting {len(messages)} messages")

    async def on_post_compact(self, agent, messages, **kwargs):
        print(f"After compact: {len(messages)} messages")

agent = Agent(model="openai:gpt-4o-mini")
result = await run(agent, "你好", hooks=ExternalMemoryHook())
```

> 新代码请优先编写 `Middleware`：它同时支持 `run()`、`stream()`、`iter_run()` 与无状态 `agent_loop()`，并能直接改写请求或短路工具调用。

## 下一步

- [Guardrails](guardrails.md) -- `GuardrailMiddleware` 详细用法
- [RunOptions](run-config.md) -- 运行时预算与超时
- [Context Compression](compression.md) -- `CompactionMiddleware`
- [Shell Hooks](../getting-started/shell-hooks.md) -- 外部命令行钩子
