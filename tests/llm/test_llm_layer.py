# -*- coding: utf-8 -*-
"""Comprehensive tests for the pure stateless ``agentica.llm`` layer."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

import pytest
from pydantic import BaseModel

import agentica.llm as llm
from agentica.llm import (
    AnthropicModel,
    AssistantMessage,
    CostTracker,
    KimiModel,
    LiteLLMModel,
    Message,
    Model,
    ModelResponse,
    OllamaModel,
    OpenAIModel,
    OpenAIResponsesModel,
    RequestUsage,
    SystemMessage,
    TokenDetails,
    ToolMessage,
    Usage,
    UserMessage,
    complete,
    complete_sync,
    create_model,
    register_llm_provider,
    stream_llm,
)
from agentica.llm.factory import list_llm_providers, unregister_llm_provider


# ── Helpers ──────────────────────────────────────────────────────────────────


@dataclass
class _FakeAsyncModel(Model):
    """In-memory async Model used to test statelessness & concurrency."""

    id: str = "fake-model"
    name: str = "FakeModel"
    provider: str = "Fake"
    temperature: Optional[float] = None
    delay_s: float = 0.0
    http_client: Optional[Any] = None
    client: Optional[Any] = None
    # Shared log list across detached_copy() clones to observe every call.
    call_log: List[Dict[str, Any]] = field(default_factory=list)
    closed_count: List[int] = field(default_factory=list)

    @property
    def request_kwargs(self) -> Dict[str, Any]:
        return {"temperature": self.temperature}

    async def invoke(self, messages: List[Message]) -> Any:
        raise NotImplementedError

    async def invoke_stream(self, messages: List[Message]) -> Any:
        if False:
            yield None

    async def close_client(self) -> None:
        self.closed_count.append(1)

    async def response(self, messages: List[Message]) -> ModelResponse:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        snapshot = {
            "messages": [(m.role, m.content) for m in messages],
            "response_format": self.response_format,
            "tools": list(self.tools) if self.tools is not None else None,
            "functions": sorted(self.functions.keys()) if self.functions else None,
            "run_tools": self.run_tools,
            "temperature": self.temperature,
            "http_client": self.http_client,
            "cost_tracker": self._cost_tracker,
            "instance_id": id(self),
        }
        self.call_log.append(snapshot)
        # Mutate self.metrics / messages to prove caller's Model & list are untouched.
        self.metrics["calls"] = self.metrics.get("calls", 0) + 1
        # Simulate real provider usage & cost recording.
        from agentica.model.metrics import Metrics

        metrics = Metrics()
        metrics.input_tokens = 100
        metrics.output_tokens = 25
        metrics.total_tokens = 125
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        assistant_msg = AssistantMessage(f"echo:{last_user}")
        self._record_usage_entry(assistant_msg, metrics)
        messages.append(assistant_msg)
        return ModelResponse(content=f"echo:{last_user}")

    async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
        snapshot = {
            "messages": [(m.role, m.content) for m in messages],
            "tools": list(self.tools) if self.tools is not None else None,
            "run_tools": self.run_tools,
            "temperature": self.temperature,
            "http_client": self.http_client,
            "cost_tracker": self._cost_tracker,
            "instance_id": id(self),
        }
        self.call_log.append(snapshot)
        from agentica.model.metrics import Metrics

        metrics = Metrics()
        metrics.input_tokens = 50
        metrics.output_tokens = 10
        metrics.total_tokens = 60
        self._record_usage_entry(AssistantMessage(""), metrics)
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        for part in ("part1:", str(last_user), ":end"):
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield ModelResponse(content=part)


class _DummySchema(BaseModel):
    answer: str


# ── 1. Zero-coupling subprocess import tests ─────────────────────────────────


def test_import_llm_has_zero_agent_or_runner_coupling():
    """Importing agentica.llm must never load agentica.agent or agentica.runner."""
    code = (
        "import json, sys\n"
        "import agentica.llm\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('agentica.'))\n"
        "assert 'agentica.agent' not in sys.modules, f'agent loaded: {loaded}'\n"
        "assert 'agentica.runner' not in sys.modules, f'runner loaded: {loaded}'\n"
        "assert not any(m.startswith('agentica.agent.') for m in sys.modules), loaded\n"
        "assert not any(m.startswith('agentica.runner.') for m in sys.modules), loaded\n"
        "print(json.dumps({'ok': True, 'count': len(loaded)}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    data = json.loads(proc.stdout.strip())
    assert data["ok"] is True


def test_llm_public_exports():
    """Verify all required Layer 0 exports are present in agentica.llm."""
    required = {
        "Model",
        "ModelResponse",
        "Message",
        "UserMessage",
        "AssistantMessage",
        "SystemMessage",
        "ToolMessage",
        "Usage",
        "RequestUsage",
        "TokenDetails",
        "CostTracker",
        "create_model",
        "register_llm_provider",
        "OpenAIModel",
        "OpenAIResponsesModel",
        "AnthropicModel",
        "OllamaModel",
        "LiteLLMModel",
        "KimiModel",
        "complete",
        "stream_llm",
        "complete_sync",
    }
    assert required.issubset(set(llm.__all__))
    for name in required:
        assert hasattr(llm, name), f"Missing export: {name}"
    assert issubclass(UserMessage, Message)
    assert issubclass(AssistantMessage, Message)
    assert issubclass(SystemMessage, Message)
    assert issubclass(ToolMessage, Message)
    assert Usage is not None and RequestUsage is not None and TokenDetails is not None
    assert CostTracker is not None


# ── 2. create_model & provider factory tests ─────────────────────────────────


def test_create_model_passthrough_and_fail_loud_kwargs():
    existing = _FakeAsyncModel(id="keep-me")
    assert create_model(existing) is existing

    with pytest.raises(ValueError, match="already-constructed"):
        create_model(existing, temperature=0.5)


def test_create_model_direct_builtin_providers(monkeypatch):
    import types

    from agentica.model.anthropic.claude import Claude
    from agentica.model.azure.openai_chat import AzureOpenAIChat
    from agentica.model.kimi.chat import KimiChat
    from agentica.model.litellm.chat import LiteLLMChat
    from agentica.model.ollama.chat import Ollama
    from agentica.model.openai.chat import OpenAIChat
    from agentica.model.openai.responses import OpenAIResponses

    # Provide a stub litellm module so the test passes even in bare CI without litellm installed.
    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = lambda **kw: None  # type: ignore[attr-defined]
    fake_litellm.acompletion = lambda **kw: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    m_openai = create_model("openai:gpt-4o-mini", api_key="sk-test", temperature=0.1)
    assert isinstance(m_openai, OpenAIChat)
    assert m_openai.id == "gpt-4o-mini"
    assert m_openai.temperature == 0.1

    m_resp = create_model("openai-responses:gpt-4.1", api_key="sk-test")
    assert isinstance(m_resp, OpenAIResponses)
    assert m_resp.id == "gpt-4.1"

    m_anth = create_model("anthropic:claude-sonnet-4-6", api_key="sk-ant-test")
    assert isinstance(m_anth, Claude)
    assert m_anth.id == "claude-sonnet-4-6"

    m_ollama = create_model("ollama:qwen2.5:7b")
    assert isinstance(m_ollama, Ollama)
    # Split on first ':' preserves ':7b' tag in model_id!
    assert m_ollama.id == "qwen2.5:7b"

    m_lite = create_model("litellm:openai/gpt-4o")
    assert isinstance(m_lite, LiteLLMChat)
    assert m_lite.id == "openai/gpt-4o"

    m_azure = create_model("azure:gpt-4o-deploy", api_key="az-test")
    assert isinstance(m_azure, AzureOpenAIChat)
    assert m_azure.id == "gpt-4o-deploy"

    m_kimi = create_model("kimi:kimi-k2-thinking", api_key="km-test")
    assert isinstance(m_kimi, KimiChat)
    assert m_kimi.id == "kimi-k2-thinking"


@pytest.mark.parametrize(
    "slug,env_var,expected_base_url,expected_provider",
    [
        ("deepseek", "DEEPSEEK_API_KEY", "https://api.deepseek.com", "DeepSeek"),
        ("moonshot", "MOONSHOT_API_KEY", "https://api.moonshot.cn/v1", "MoonShot"),
        ("ark", "ARK_API_KEY", "https://ark.cn-beijing.volces.com/api/v3", "ByteDance Volcengine Ark"),
        ("together", "TOGETHER_API_KEY", "https://api.together.xyz/v1", "Together"),
        ("xai", "XAI_API_KEY", "https://api.x.ai/v1", "xAI"),
        ("grok", "XAI_API_KEY", "https://api.x.ai/v1", "xAI"),
        ("yi", "YI_API_KEY", "https://api.lingyiwanwu.com/v1", "01.ai"),
        ("qwen", "DASHSCOPE_API_KEY", "https://dashscope.aliyuncs.com/compatible-mode/v1", "Alibaba"),
        ("zhipuai", "ZAI_API_KEY", "https://open.bigmodel.cn/api/paas/v4", "ZhipuAI"),
        ("zai", "ZHIPUAI_API_KEY", "https://open.bigmodel.cn/api/paas/v4", "ZhipuAI"),
        ("nvidia", "NVIDIA_API_KEY", "https://integrate.api.nvidia.com/v1", "Nvidia"),
        ("sambanova", "SAMBANOVA_API_KEY", "https://api.sambanova.ai/v1", "Sambanova"),
        ("openrouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1", "OpenRouter"),
        ("fireworks", "FIREWORKS_API_KEY", "https://api.fireworks.ai/inference/v1", "Fireworks"),
        (
            "internlm",
            "INTERNLM_API_KEY",
            "https://internlm-chat.intern-ai.org.cn/puyu/api/v1/chat/completions",
            "InternLM",
        ),
    ],
)
def test_create_model_openai_compat_presets(
    monkeypatch, slug, env_var, expected_base_url, expected_provider
):
    from agentica.model.openai.chat import OpenAIChat

    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.delenv("ZHIPUAI_API_KEY", raising=False)
    monkeypatch.setenv(env_var, f"env-key-{slug}")

    model = create_model(f"{slug}:my-explicit-model-v9")
    assert isinstance(model, OpenAIChat)
    assert model.id == "my-explicit-model-v9"
    assert model.base_url == expected_base_url
    assert model.provider == expected_provider
    assert model.api_key == f"env-key-{slug}"

    # Explicit kwargs override preset defaults.
    overridden = create_model(
        f"{slug}:my-explicit-model-v9",
        api_key="explicit-key",
        base_url="https://custom.proxy/v1",
    )
    assert overridden.api_key == "explicit-key"
    assert overridden.base_url == "https://custom.proxy/v1"


@pytest.mark.parametrize(
    "bad_spec",
    [
        "gpt-4o",
        "",
        "deepseek:",
        "openai:   ",
        ":gpt-4o",
        "unknownprovider:foo-model",
    ],
)
def test_create_model_error_cases(bad_spec):
    with pytest.raises(ValueError) as exc_info:
        create_model(bad_spec)
    msg = str(exc_info.value)
    assert "openai:gpt-4o" in msg
    assert "Supported providers:" in msg


def test_create_model_rejects_non_string_and_duplicate_id_kwarg():
    with pytest.raises(ValueError, match="provider:model_id"):
        create_model(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Do not pass 'id' or 'model'"):
        create_model("openai:gpt-4o", id="other")

    with pytest.raises(ValueError, match="Do not pass 'id' or 'model'"):
        create_model("openai:gpt-4o", model="other")


def test_register_custom_llm_provider():
    slug = "test_custom_prov"
    try:
        register_llm_provider(
            slug,
            lambda model_id, **kw: _FakeAsyncModel(id=model_id, provider="Custom", **kw),
        )
        assert slug in list_llm_providers()
        m = create_model(f"{slug}:custom-7b", temperature=0.42)
        assert isinstance(m, _FakeAsyncModel)
        assert m.id == "custom-7b"
        assert m.provider == "Custom"
        assert m.temperature == 0.42

        # Duplicate registration without overwrite fails loud.
        with pytest.raises(ValueError, match="already registered"):
            register_llm_provider(slug, lambda model_id, **kw: _FakeAsyncModel(id=model_id))

        # overwrite=True replaces cleanly (also verify **kw-only factory support).
        register_llm_provider(
            slug,
            lambda **kw: _FakeAsyncModel(provider="Overwritten", **kw),
            overwrite=True,
        )
        m2 = create_model(f"{slug}:custom-14b")
        assert m2.id == "custom-14b"
        assert m2.provider == "Overwritten"
    finally:
        assert unregister_llm_provider(slug) is True
        assert unregister_llm_provider(slug) is False


# ── 3. Explicit constructor wrappers ─────────────────────────────────────────


def test_explicit_constructor_wrappers(monkeypatch):
    import types

    from agentica.model.anthropic.claude import Claude
    from agentica.model.kimi.chat import KimiChat
    from agentica.model.litellm.chat import LiteLLMChat
    from agentica.model.ollama.chat import Ollama
    from agentica.model.openai.chat import OpenAIChat
    from agentica.model.openai.responses import OpenAIResponses

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = lambda **kw: None  # type: ignore[attr-defined]
    fake_litellm.acompletion = lambda **kw: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    # Positional, keyword `model=`, legacy `id=`, and default
    m1 = OpenAIModel()
    assert isinstance(m1, OpenAIChat) and m1.id == "gpt-4o"
    assert OpenAIModel("gpt-4o-mini").id == "gpt-4o-mini"
    assert OpenAIModel(model="gpt-4.1", temperature=0.3).id == "gpt-4.1"
    assert OpenAIModel(id="gpt-4.1-mini").id == "gpt-4.1-mini"

    # Conflicting model= and id= raises fail-loud ValueError
    with pytest.raises(ValueError, match="conflicting"):
        OpenAIModel(model="a", id="b")

    mr = OpenAIResponsesModel(model="gpt-4o")
    assert isinstance(mr, OpenAIResponses) and mr.id == "gpt-4o"

    ma = AnthropicModel()
    assert isinstance(ma, Claude) and ma.id == "claude-sonnet-4-6"
    assert AnthropicModel(model="claude-opus-4-6").id == "claude-opus-4-6"

    mo = OllamaModel()
    assert isinstance(mo, Ollama) and mo.id == "llama3.2"
    assert OllamaModel(model="llama3.1:8b").id == "llama3.1:8b"

    ml = LiteLLMModel(model="openai/gpt-4o")
    assert isinstance(ml, LiteLLMChat) and ml.id == "openai/gpt-4o"
    assert LiteLLMModel(id="anthropic/claude-3-5-sonnet").id == "anthropic/claude-3-5-sonnet"
    with pytest.raises(ValueError, match="requires a non-empty 'model'"):
        LiteLLMModel()

    mk = KimiModel()
    assert isinstance(mk, KimiChat) and mk.id == "k2p5"
    assert KimiModel(model="kimi-k2-thinking").id == "kimi-k2-thinking"


# ── 4. Stateless concurrent complete() / stream_llm() / complete_sync() ─────


def test_complete_and_stream_are_stateless_and_concurrency_safe():
    shared = _FakeAsyncModel(id="shared-llm", delay_s=0.02, temperature=0.7)
    shared.run_tools = True  # Intentionally True on caller's Model
    assert shared.response_format is None
    assert shared.tools is None
    assert shared.functions is None

    def tool_a(x: str) -> str:
        """Tool A."""
        return x

    def tool_b(y: int) -> str:
        """Tool B."""
        return str(y)

    caller_messages = ["hello-from-list"]

    async def _run():
        r1, r2, r3 = await asyncio.gather(
            complete(
                shared,
                caller_messages,
                system="sys-1",
                tools=[tool_a],
                response_format=_DummySchema,
                temperature=0.1,
            ),
            complete(
                shared,
                [{"role": "user", "content": "msg-2"}],
                system="sys-2",
                tools=[tool_b],
                temperature=0.9,
            ),
            complete(
                shared,
                [UserMessage("msg-3")],
            ),
        )
        return r1, r2, r3

    r1, r2, r3 = asyncio.run(_run())
    assert r1.content == "echo:hello-from-list"
    assert r2.content == "echo:msg-2"
    assert r3.content == "echo:msg-3"

    # Caller's input list was NOT mutated
    assert caller_messages == ["hello-from-list"]

    # Shared Model instance was NEVER mutated
    assert shared.response_format is None
    assert shared.tools is None
    assert shared.functions is None
    assert shared.metrics == {}
    assert shared.temperature == 0.7
    assert shared.run_tools is True

    # Each concurrent call used a distinct detached clone with isolated config
    assert len(shared.call_log) == 3
    instance_ids = {entry["instance_id"] for entry in shared.call_log}
    assert len(instance_ids) == 3
    assert id(shared) not in instance_ids
    assert len(shared.closed_count) == 3

    by_user = {entry["messages"][-1][1]: entry for entry in shared.call_log}
    assert by_user["hello-from-list"]["response_format"] is _DummySchema
    assert by_user["hello-from-list"]["functions"] == ["tool_a"]
    assert by_user["hello-from-list"]["temperature"] == 0.1
    assert by_user["hello-from-list"]["messages"][0] == ("system", "sys-1")
    assert by_user["hello-from-list"]["run_tools"] is False

    assert by_user["msg-2"]["response_format"] is None
    assert by_user["msg-2"]["functions"] == ["tool_b"]
    assert by_user["msg-2"]["temperature"] == 0.9
    assert by_user["msg-2"]["messages"][0] == ("system", "sys-2")

    assert by_user["msg-3"]["response_format"] is None
    assert by_user["msg-3"]["tools"] is None
    assert by_user["msg-3"]["temperature"] == 0.7


def test_stream_llm_concurrent_and_non_mutating():
    shared = _FakeAsyncModel(id="shared-stream", delay_s=0.01)

    def tool_x(q: str) -> str:
        """Tool X."""
        return q

    async def _collect(prompt: str, tools: Optional[list] = None) -> str:
        chunks = []
        async for chunk in stream_llm(shared, [prompt], system=f"sys-{prompt}", tools=tools):
            if chunk.content:
                chunks.append(chunk.content)
        return "".join(chunks)

    async def _run():
        return await asyncio.gather(
            _collect("alpha", tools=[tool_x]),
            _collect("beta", tools=None),
        )

    out_a, out_b = asyncio.run(_run())
    assert out_a == "part1:alpha:end"
    assert out_b == "part1:beta:end"
    assert shared.tools is None
    assert shared.functions is None
    assert len(shared.closed_count) == 2


def test_complete_sync_and_validation_errors():
    shared = _FakeAsyncModel(id="sync-model")
    resp = complete_sync(shared, ["ping"], system="be brief")
    assert resp.content == "echo:ping"
    assert shared.metrics == {}

    # Also works from inside an already-running event loop
    async def _inside_loop():
        return complete_sync(shared, ["nested"])

    assert asyncio.run(_inside_loop()).content == "echo:nested"

    # Bare string for messages fails loud instead of iterating characters
    with pytest.raises(TypeError, match="not a bare string"):
        complete_sync(shared, "oops")  # type: ignore[arg-type]

    # Unknown option on Model instance fails loud
    with pytest.raises(ValueError, match="Unknown option"):
        complete_sync(shared, ["hi"], totally_fake_option=123)

    # Read-only property on Model instance fails loud with ValueError (not AttributeError)
    with pytest.raises(ValueError, match="read-only property"):
        complete_sync(shared, ["hi"], request_kwargs={"x": 1})


# ── 5. Review regressions: Tool/Function immutability, CostTracker, http_client ─


def test_complete_and_stream_do_not_mutate_caller_owned_tools_or_functions():
    """Important #1: passing caller-owned Function / Tool must never wipe _agent or mutate parameters."""
    from agentica.tools.base import Function, Tool

    class _AgentSentinel:
        pass

    sentinel_agent = _AgentSentinel()

    def lookup(item: str) -> str:
        """Lookup item."""
        return item

    fn = Function.from_callable(lookup)
    fn._agent = sentinel_agent
    orig_fn_params = dict(fn.parameters)

    class _DummyToolset(Tool):
        def __init__(self):
            super().__init__(name="dummy_toolset")
            self.register(self.ping)

        def ping(self, target: str) -> str:
            """Ping target."""
            return f"pong:{target}"

    toolset = _DummyToolset()
    toolset.functions["ping"]._agent = sentinel_agent
    orig_tool_func = toolset.functions["ping"]
    orig_tool_params = dict(orig_tool_func.parameters)

    shared = _FakeAsyncModel(id="tool-immutability")

    async def _run():
        await complete(shared, ["check"], tools=[fn, toolset])
        async for _ in stream_llm(shared, ["check2"], tools=[fn, toolset]):
            pass

    asyncio.run(_run())

    # Caller's Function & Tool must keep their _agent, identity, and parameters untouched.
    assert fn._agent is sentinel_agent
    assert fn.parameters == orig_fn_params
    assert toolset.functions["ping"] is orig_tool_func
    assert toolset.functions["ping"]._agent is sentinel_agent
    assert toolset.functions["ping"].parameters == orig_tool_params


def test_complete_and_stream_detach_cost_tracker_and_usage():
    """Important #2: standalone complete()/stream_llm() must never bill caller's CostTracker."""
    shared = _FakeAsyncModel(id="gpt-4o")
    tracker = CostTracker()
    shared._cost_tracker = tracker

    async def _run():
        await complete(shared, ["one"])
        async for _ in stream_llm(shared, ["two"]):
            pass

    asyncio.run(_run())

    # Caller's CostTracker and Usage must remain completely untouched (0 turns / 0 tokens).
    assert tracker.turns == 0
    assert tracker.total_input_tokens == 0
    assert tracker.total_output_tokens == 0
    assert tracker.total_cost_usd == 0.0
    assert shared.usage.requests == 0
    assert shared.usage.total_tokens == 0
    assert shared._cost_tracker is tracker
    assert all(entry["cost_tracker"] is None for entry in shared.call_log)


def test_complete_and_stream_preserve_caller_http_client_without_closing_it():
    """Important #3: caller-configured http_client is preserved and never closed by complete/stream_llm."""

    class _FakeHttpClient:
        def __init__(self) -> None:
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    class _FakeSDKClient:
        def __init__(self, http_client: _FakeHttpClient) -> None:
            self._client = http_client

        async def close(self) -> None:
            await self._client.aclose()

    @dataclass
    class _HttpTrackingModel(_FakeAsyncModel):
        async def response(self, messages: List[Message]) -> ModelResponse:
            # Simulate AsyncOpenAI(http_client=self.http_client)
            if self.http_client is not None:
                self.client = _FakeSDKClient(self.http_client)
            return await super().response(messages)

        async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
            if self.http_client is not None:
                self.client = _FakeSDKClient(self.http_client)
            async for chunk in super().response_stream(messages):
                yield chunk

    caller_http = _FakeHttpClient()
    shared = _HttpTrackingModel(id="custom-http", http_client=caller_http)

    async def _run():
        await complete(shared, ["via-proxy"])
        async for _ in stream_llm(shared, ["via-proxy-stream"]):
            pass

    asyncio.run(_run())

    # Working copies received caller's http_client, and caller's http_client was NOT closed.
    assert len(shared.call_log) == 2
    assert shared.call_log[0]["http_client"] is caller_http
    assert shared.call_log[1]["http_client"] is caller_http
    assert caller_http.closed is False
    assert shared.http_client is caller_http

    # Explicit http_client= passed via kwargs is also preserved and not closed.
    kw_http = _FakeHttpClient()
    shared_no_http = _HttpTrackingModel(id="kw-http")
    asyncio.run(complete(shared_no_http, ["kw"], http_client=kw_http))
    assert shared_no_http.call_log[0]["http_client"] is kw_http
    assert kw_http.closed is False


def test_unregister_llm_provider_validates_name_and_deepseek_catalog_window():
    with pytest.raises(ValueError, match="non-empty string"):
        unregister_llm_provider("")
    with pytest.raises(ValueError, match="non-empty string"):
        unregister_llm_provider(123)  # type: ignore[arg-type]

    # DeepSeek preset resolves catalog context_window (1M) consistently via Model.__post_init__
    ds = create_model("deepseek:deepseek-chat", api_key="ds-test")
    assert ds.context_window == 1_000_000
