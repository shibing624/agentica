# Agentica SDK v2.0 Spec (AI-Agent-First)

Async-first, strictly layered contract for Agentica SDK v2.0.
`import agentica` loads only `__version__` eagerly (<20ms, zero provider SDKs); the other 23 Tier 1 symbols lazy-load via `__getattr__`.

## 1. Tier 1 Top-Level Exports (24 Symbols)

```python
from agentica import (
    __version__, Agent,
    run, stream, run_sync, stream_sync,
    agent_loop, iter_run, TurnStep,
    Tool, Toolset, HostedTool, tool, ToolContext,
    Middleware, Event,
    RunResult, RunOptions, RunMetadata, RunBreakReason,
    Session, Model, Message, create_model,
)
```

- `Tool`: single callable tool (`agentica.tools.base.Function`, matches `@tool`).
- `Toolset`: tool collection (`agentica.tools.base.Toolset`); `HostedTool`: provider-hosted tool.
- `ToolContext[DepsT]`: generic DI context (`agentica.tools.context.ToolContext`: `deps`, `session_id`, `run_id`, `tool_call_id`, `agent`; distinct from `agentica.guardrails.ToolContext`).
- `Event`: 15-variant discriminated union (`ev.type`): RunStartedEvent, TextDeltaEvent, ReasoningDeltaEvent, ToolCallStartEvent, ToolCallEndEvent, CompactionStartEvent, CompactionEndEvent, ApprovalRequestedEvent, SteerInjectedEvent, SubagentEvent, GoalEvent, RetryEvent, RunFailedEvent, RunCancelledEvent, RunFinishedEvent.

## 2. Layered Module Map

| Layer | Module | Exports |
|---|---|---|
| L0 LLM | `agentica.llm` | create_model, OpenAIModel, OpenAIResponsesModel, AnthropicModel, OllamaModel, LiteLLMModel, KimiModel, complete, stream_llm, complete_sync, register_llm_provider, list_llm_providers, Model, Message, Usage, CostTracker |
| L1 Loop | `agentica.run` | run, stream, run_sync, stream_sync, agent_loop, iter_run, TurnStep, Event, 15 `*Event` classes, RunResult, RunOptions, RunMetadata, RunBreakReason, RunConfig, RunState |
| L2 Middleware | `agentica.middleware` | Middleware, MiddlewareChain, ModelCallRequest, ToolCallRequest, ToolCallOutcome, PermissionMiddleware, PermissionPolicy, ApprovalHandler, CompactionMiddleware, MemoryMiddleware, GuardrailMiddleware, SkillMiddleware, EvolutionMiddleware, GitSnapshotMiddleware, ShellHookMiddleware |
| L2 Toolsets | `agentica.toolsets` | Toolset, FileToolset, ShellToolset, WebToolset, TodoToolset, MemoryToolset, VisionToolset, SubagentToolset, SkillToolset, MCPToolset, MultiMCPToolset, BrowserToolset, WorktreeToolset, AskUserToolset, CronToolset, SupervisionToolset, GoalToolset |
| L2 Sessions | `agentica.sessions` | Session, SessionStore, InMemorySessionStore, JsonlSessionStore |
| L2 Sandbox | `agentica.sandbox` | SandboxPolicy, SandboxConfig, OSSandboxPolicy, check_command_safety, is_read_only_command, is_catastrophic, redact_sensitive_text, sandbox_command, is_os_sandbox_available |
| L3 Presets | `agentica.presets` | coding_agent, workspace_agent, deep_agent |
| Printer | `agentica.agent.printer` | print_result, print_stream, print_stream_sync |
| Contrib | `agentica_contrib_tools` | Optional (`pip install agentica-contrib-tools`): ArxivTool, CodeTool, DalleTool, E2BExecuteTool, HackerNewsTool, JinaTool, MemoriTool, SQLTool, WeatherTool, WikipediaTool, YFinanceTool, etc. |

## 3. Core Signatures

```python
create_model(spec: str | Model, **kwargs) -> Model  # "provider:model_id"
async def run(agent, message=None, *, messages=None, session=None, deps=None, options=None) -> RunResult
async def stream(agent, message=None, *, messages=None, session=None, deps=None, options=None) -> AsyncIterator[Event]
def run_sync(agent, message=None, **kw) -> RunResult
def stream_sync(agent, message=None, **kw) -> Iterator[Event]
async def agent_loop(model, messages, tools=None, *, system=None, transform_messages=None,
                     max_turns=20, max_cost_usd=None, deps=None, middleware=None) -> AsyncIterator[Event]
async def iter_run(agent, message=None, *, session=None, deps=None, options=None) -> AsyncIterator[TurnStep]
# Middleware hooks: configure_agent, transform_messages, wrap_model_call, wrap_tool_call, on_event, on_run_end
coding_agent(model=None, *, work_dir=None, permission="auto", os_sandbox=False,
             sandbox_policy=None, approval_handler=None, extra_tools=None, extra_middleware=None) -> Agent
```

## 4. Five Canonical Patterns

```python
# 1) Agent + run
from agentica import Agent, run, RunOptions
res = await run(Agent(model="openai:gpt-4o", instructions="Be concise."), "Explain prompt caching.", options=RunOptions(max_turns=5))
print(res.content, res.break_reason)

# 2) stream + match Event
from agentica import Agent, stream
from agentica.run.events import TextDeltaEvent, ToolCallStartEvent, RunFinishedEvent
async for ev in stream(Agent(model="anthropic:claude-sonnet-4-6"), "Summarize README.md"):
    match ev:
        case TextDeltaEvent(delta=t): print(t, end="", flush=True)
        case ToolCallStartEvent(tool_name=n): print(f"\n[tool] {n}")
        case RunFinishedEvent(result=r): print(f"\nDone ({r.break_reason})")

# 3) Stateless agent_loop + transform_messages
from agentica import agent_loop, Message
from agentica.run.events import TextDeltaEvent
async for ev in agent_loop("deepseek:deepseek-chat", [Message(role="user", content="17*29")],
                           transform_messages=lambda ms: ms[-20:], max_turns=8):
    if isinstance(ev, TextDeltaEvent): print(ev.delta, end="", flush=True)

# 4) @tool + ToolContext[DepsT] DI (ctx injected, hidden from LLM schema)
from dataclasses import dataclass
from agentica import Agent, run, tool, ToolContext
@dataclass
class Deps: tenant: str
@tool(read_only=True, concurrency_safe=True)
async def quota(ctx: ToolContext[Deps], resource: str) -> str:
    """Fetch tenant quota."""
    return f"{ctx.deps.tenant}:{resource}=100"
res = await run(Agent(model="openai:gpt-4o-mini", tools=[quota]), "Check gpu", deps=Deps("acme"))

# 5) Custom Middleware + coding_agent preset
from agentica import Middleware, run
from agentica.presets import coding_agent
class Audit(Middleware):
    async def wrap_tool_call(self, req, call_next):
        print(f"CALL {req.tool_name}"); return await call_next(req)
agent = coding_agent(model="openai:gpt-4o", work_dir=".", permission="auto", os_sandbox=True, extra_middleware=[Audit()])
res = await run(agent, "Run pytest and summarize failures")
```

## 5. Breaking Changes (v1 -> v2)

| v1 (Removed / Changed) | v2 Canonical Replacement |
|---|---|
| `from agentica import OpenAIChat, DeepSeekChat, PROVIDER_FACTORIES` | `from agentica import create_model` (`create_model("deepseek:deepseek-chat")`) / `agentica.llm.OpenAIModel` |
| `from agentica import DeepAgent` | `from agentica.presets import coding_agent, workspace_agent, deep_agent` |
| `from agentica import Tool` (collection) | `from agentica import Toolset` (`Tool` is now single-tool `Function`) |
| `from agentica import ToolContext` (guardrail) | `from agentica.guardrails import ToolContext` (top-level is generic DI) |
| `from agentica import BuiltinFileTool, BuiltinExecuteTool` | `from agentica.toolsets import FileToolset, ShellToolset, WebToolset, ...` |
| `from agentica import DalleTool, WeatherTool, JinaTool, CodeTool` | `pip install agentica-contrib-tools` -> `from agentica_contrib_tools import ...` |
| `agent.print_response*()` / `agent.cli_app()` | `from agentica.agent.printer import print_result, print_stream, print_stream_sync` |
| `PromptConfig(use_default_user_message, prevent_hallucinations, prevent_prompt_leakage, limit_tool_access)` | Explicit `Agent(instructions=...)` or `Middleware` |
| `from agentica import RunResponse, RunConfig, Workspace, InputGuardrail` | Import from `agentica.run.*`, `agentica.workspace`, `agentica.guardrails` |
