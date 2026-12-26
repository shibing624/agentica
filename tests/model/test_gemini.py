# -*- coding: utf-8 -*-
"""Unit tests for native Google Gemini REST API model adapter."""
from __future__ import annotations

import base64
import json
from typing import Any, Dict, List, Optional

import httpx
import pytest
from pydantic import BaseModel

from agentica import Agent, Message, create_model
from agentica.llm import GeminiModel, list_llm_providers
from agentica.model.cost import CostTracker
from agentica.model.defaults import provider_for_model
from agentica.model.google import Gemini
from agentica.model.google.gemini import (
    DEFAULT_GEMINI_BASE_URL,
    _FOREIGN_CALL_THOUGHT_SIGNATURE,
    _build_endpoint_url,
    _clean_gemini_schema,
    _format_messages_for_gemini,
)
from agentica.model.loop_state import LoopState
from agentica.model.message import VOLATILE_SYSTEM_MARKER
from agentica.model.providers import create_provider
from agentica.model.response import ContentFilterError


# ---------------------------------------------------------------------------
# URL & Header construction
# ---------------------------------------------------------------------------

def test_build_endpoint_url_variants():
    assert _build_endpoint_url(None, "v1beta", "gemini-2.5-flash", stream=False) == (
        f"{DEFAULT_GEMINI_BASE_URL}/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert _build_endpoint_url(None, "v1beta", "gemini-2.5-flash", stream=True) == (
        f"{DEFAULT_GEMINI_BASE_URL}/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    )
    assert _build_endpoint_url("https://api5.xhub.chat", "v1beta", "gemini-helium", stream=False) == (
        "https://api5.xhub.chat/v1beta/models/gemini-helium:generateContent"
    )
    assert _build_endpoint_url("https://api5.xhub.chat/v1beta/", "v1beta", "models/gemini-helium", stream=True) == (
        "https://api5.xhub.chat/v1beta/models/gemini-helium:streamGenerateContent?alt=sse"
    )
    assert _build_endpoint_url("https://proxy.example.com/v1", "v1beta", "gemini-2.5-pro", stream=False) == (
        "https://proxy.example.com/v1/models/gemini-2.5-pro:generateContent"
    )
    assert _build_endpoint_url("https://proxy.example.com/v1beta/models", "v1beta", "gemini-2.5-pro", stream=False) == (
        "https://proxy.example.com/v1beta/models/gemini-2.5-pro:generateContent"
    )


def test_headers_official_vs_proxy_and_overrides():
    official = Gemini(id="gemini-2.5-flash", api_key="test-google-key")
    h_official = official._build_headers()
    assert h_official["x-goog-api-key"] == "test-google-key"
    assert "Authorization" not in h_official

    proxy = Gemini(
        id="gemini-helium",
        api_key="sk-xhub-test",
        base_url="https://api5.xhub.chat",
        cache_control_session_header="X-Session-Id",
        session_id="s_abc123",
    )
    h_proxy = proxy._build_headers()
    assert h_proxy["x-goog-api-key"] == "sk-xhub-test"
    assert h_proxy["Authorization"] == "Bearer sk-xhub-test"
    assert h_proxy["X-Session-Id"] == "s_abc123"

    # Explicit case-insensitive header overrides win
    custom = Gemini(
        id="gemini-helium",
        api_key="sk-xhub-test",
        base_url="https://api5.xhub.chat",
        default_headers={"authorization": "Bearer custom-token"},
        extra_headers={"X-Custom": "1"},
    )
    h_custom = custom._build_headers()
    assert h_custom["authorization"] == "Bearer custom-token"
    assert "Authorization" not in h_custom
    assert h_custom["X-Custom"] == "1"


def test_env_api_key_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-env-key")
    model = Gemini(id="gemini-2.5-flash")
    assert model._resolve_api_key() == "google-env-key"

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-key")
    model2 = Gemini(id="gemini-2.5-flash")
    assert model2._resolve_api_key() == "gemini-env-key"


def test_supports_images_defaults_true_for_uncatalogued_gemini_and_respects_explicit_false():
    m_auto = Gemini(id="gemini-helium", api_key="k")
    assert m_auto.supports_images is True

    m_explicit = Gemini(id="gemini-helium", api_key="k", supports_images=False)
    assert m_explicit.supports_images is False


# ---------------------------------------------------------------------------
# Message & Multimodal & Tool Schema conversion
# ---------------------------------------------------------------------------

def test_format_messages_system_volatile_marker_and_multimodal(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    pdf_bytes = b"%PDF-1.4\nhello"
    pdf_path.write_bytes(pdf_bytes)

    messages = [
        Message(role="system", content=f"Static rules.\n{VOLATILE_SYSTEM_MARKER}\nToday is 2026-12-27."),
        Message(
            role="user",
            content=[
                {"type": "text", "text": "Inspect these media items:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}},
                {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
                {"type": "file", "file": {"file_uri": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}},
                {"type": "file", "file": {"file_data": base64.b64encode(pdf_bytes).decode(), "mime_type": "application/pdf"}},
                {"inlineData": {"mimeType": "video/mp4", "data": "AAAA"}},
                {"fileData": {"fileUri": "https://example.com/doc.pdf", "mimeType": "application/pdf"}},
            ],
        ),
    ]

    sys_inst, contents = _format_messages_for_gemini(messages)
    assert sys_inst == {"parts": [{"text": "Static rules.\n\nToday is 2026-12-27."}]}
    assert VOLATILE_SYSTEM_MARKER not in sys_inst["parts"][0]["text"]
    assert len(contents) == 1
    parts = contents[0]["parts"]
    assert contents[0]["role"] == "user"
    assert parts[0] == {"text": "Inspect these media items:"}
    assert parts[1] == {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}
    assert parts[2] == {"fileData": {"fileUri": "https://example.com/photo.jpg", "mimeType": "image/jpeg"}}
    assert parts[3] == {"inlineData": {"mimeType": "audio/wav", "data": "UklGRg=="}}
    assert parts[4] == {"fileData": {"fileUri": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "mimeType": "video/mp4"}}
    assert parts[5]["inlineData"]["mimeType"] == "application/pdf"
    assert parts[6] == {"inlineData": {"mimeType": "video/mp4", "data": "AAAA"}}
    assert parts[7] == {"fileData": {"fileUri": "https://example.com/doc.pdf", "mimeType": "application/pdf"}}


def test_format_messages_preserves_thought_signature_and_coalesces_tool_responses():
    # 1) Native Gemini turn with raw provider_data["gemini_parts"] replayed intact
    native_parts = [
        {"text": "thinking...", "thought": True},
        {
            "functionCall": {"name": "get_weather", "args": {"city": "Tokyo"}, "id": "call_1"},
            "thoughtSignature": "sig-native-1",
        },
        {
            "functionCall": {"name": "get_time", "args": {}, "id": "call_2"},
            "thoughtSignature": "sig-native-2",
        },
    ]
    messages = [
        Message(role="user", content="Weather and time?"),
        Message(
            role="assistant",
            tool_calls=[
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}},
                {"id": "call_2", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
            ],
            provider_data={"gemini_parts": native_parts},
        ),
        Message(role="tool", tool_call_id="call_1", tool_name="get_weather", content="Sunny 22C"),
        Message(role="tool", tool_call_id="call_2", tool_name="get_time", content="Error: timeout", tool_call_error=True),
    ]
    _, contents = _format_messages_for_gemini(messages)
    assert len(contents) == 3
    assert contents[1]["role"] == "model"
    assert contents[1]["parts"] == native_parts
    # Both tool results coalesced into a single user turn
    assert contents[2]["role"] == "user"
    assert contents[2]["parts"] == [
        {"functionResponse": {"name": "get_weather", "id": "call_1", "response": {"result": "Sunny 22C"}}},
        {"functionResponse": {"name": "get_time", "id": "call_2", "response": {"error": "Error: timeout"}}},
    ]


def test_format_messages_cross_provider_foreign_tool_call_injects_placeholder_signature():
    messages = [
        Message(role="user", content="Run ls"),
        # Claude-native tool_use + tool_result blocks (e.g. in-turn fallback from Claude)
        Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "hmm", "signature": "claude-sig"},
                {"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {"path": "."}},
            ],
        ),
        Message(
            role="user",
            content=[
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "README.md"},
            ],
        ),
    ]
    _, contents = _format_messages_for_gemini(messages)
    assert len(contents) == 3
    fc_part = contents[1]["parts"][0]
    assert fc_part["functionCall"] == {"name": "ls", "args": {"path": "."}, "id": "toolu_1"}
    assert fc_part["thoughtSignature"] == _FOREIGN_CALL_THOUGHT_SIGNATURE
    assert contents[2]["parts"][0] == {
        "functionResponse": {"name": "ls", "id": "toolu_1", "response": {"result": "README.md"}}
    }


def test_clean_gemini_schema_and_structured_outputs():
    class Item(BaseModel):
        name: str
        note: Optional[str] = None

    class Output(BaseModel):
        items: List[Item]
        count: int

    raw = Output.model_json_schema()
    cleaned = _clean_gemini_schema(raw)
    assert "$defs" not in cleaned
    assert "title" not in cleaned
    assert cleaned["type"] == "object"
    assert cleaned["properties"]["items"]["items"]["properties"]["note"]["nullable"] is True
    assert cleaned["properties"]["items"]["items"]["properties"]["note"]["type"] == "string"

    model = Gemini(id="gemini-2.5-flash", api_key="k", response_format=Output)
    req = model.request_kwargs
    assert req["generationConfig"]["responseMimeType"] == "application/json"
    assert req["generationConfig"]["responseSchema"]["type"] == "object"


def test_request_kwargs_tools_thinking_and_extra_body():
    def ping() -> str:
        """Ping with no args."""
        return "pong"

    def add(a: int, b: int) -> int:
        """Add two integers.

        Args:
            a: First number.
            b: Second number.
        """
        return a + b

    model = Gemini(
        id="gemini-helium",
        api_key="k",
        max_tokens=1024,
        temperature=0.2,
        reasoning_effort="low",
        extra_body={"generationConfig": {"candidateCount": 1}},
    )
    model.add_tool(ping)
    model.add_tool(add)
    model.add_tool({"googleSearch": {}})
    model.set_tool_choice("required")

    req = model.request_kwargs
    assert req["generationConfig"]["maxOutputTokens"] == 1024
    assert req["generationConfig"]["temperature"] == 0.2
    assert req["generationConfig"]["candidateCount"] == 1
    assert req["generationConfig"]["thinkingConfig"] == {"includeThoughts": True, "thinkingLevel": "low"}
    assert model.describe_thinking_mode() == "level=low"

    assert len(req["tools"]) == 2
    decls = {d["name"]: d for d in req["tools"][0]["functionDeclarations"]}
    assert "parameters" not in decls["ping"]  # empty properties omitted
    assert decls["add"]["parameters"]["properties"]["a"]["type"] == "number"
    assert req["tools"][1] == {"googleSearch": {}}
    assert req["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}

    # reasoning_effort="off" and numeric budget
    assert Gemini(id="gemini-2.5-flash", api_key="k", reasoning_effort="off")._resolve_thinking_config() == {
        "thinkingBudget": 0
    }
    assert Gemini(id="gemini-2.5-flash", api_key="k", reasoning_effort="2048")._resolve_thinking_config() == {
        "includeThoughts": True,
        "thinkingBudget": 2048,
    }


# ---------------------------------------------------------------------------
# End-to-end mocked HTTP: non-streaming, streaming SSE, tool loop, errors
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_non_streaming_response_usage_and_cost_tracking():
    captured: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Let me think.", "thought": True},
                                {"text": "Hello back!", "thoughtSignature": "sig-hello"},
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "cachedContentTokenCount": 40,
                    "candidatesTokenCount": 10,
                    "thoughtsTokenCount": 15,
                    "totalTokenCount": 125,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = Gemini(
            id="gemini-2.5-flash",
            api_key="sk-test",
            base_url="https://api5.xhub.chat",
            http_client=client,
        )
        model._cost_tracker = CostTracker()
        messages = [Message(role="system", content="Be brief."), Message(role="user", content="Hi")]
        resp = await model.response(messages)

    assert captured["url"] == "https://api5.xhub.chat/v1beta/models/gemini-2.5-flash:generateContent"
    assert captured["headers"]["authorization"] == "Bearer sk-test"
    assert captured["headers"]["x-goog-api-key"] == "sk-test"
    assert captured["body"]["systemInstruction"] == {"parts": [{"text": "Be brief."}]}

    assert resp.content == "Hello back!"
    assert resp.reasoning_content == "Let me think."
    assert resp.finish_reason == "stop"
    assert model.last_finish_reason == "stop"

    assistant_msg = messages[-1]
    assert assistant_msg.role == "assistant"
    assert assistant_msg.provider_data["gemini_parts"][1]["thoughtSignature"] == "sig-hello"
    assert assistant_msg.metrics["input_tokens"] == 100
    assert assistant_msg.metrics["output_tokens"] == 25
    assert assistant_msg.metrics["total_tokens"] == 125
    assert assistant_msg.metrics["context_tokens"] == 100
    assert assistant_msg.metrics["prompt_tokens_details"] == {"cached_tokens": 40}
    assert assistant_msg.metrics["completion_tokens_details"] == {"reasoning_tokens": 15}
    assert model._cost_tracker.total_input_tokens == 60
    assert model._cost_tracker.total_cache_read_tokens == 40
    assert model._cost_tracker.total_output_tokens == 25


@pytest.mark.asyncio
async def test_streaming_sse_tool_call_roundtrip_via_agent():
    request_bodies: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        request_bodies.append(body)
        if len(request_bodies) == 1:
            sse = (
                'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Checking ","thought":true}]}}]}\n\n'
                'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"weather.","thought":true}]}}]}\n\n'
                'data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"get_weather","args":{"city":"Tokyo"},"id":"call_tokyo"},"thoughtSignature":"sig-call-1"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":50,"candidatesTokenCount":12,"thoughtsTokenCount":8,"totalTokenCount":70}}\n\n'
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))

        sse = (
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Tokyo is "}]}}]}\n\n'
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"sunny (22C)."}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":90,"candidatesTokenCount":8,"totalTokenCount":98}}\n\n'
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))

    def get_weather(city: str) -> str:
        """Return the weather for a city."""
        return f"Sunny, 22C in {city}"

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = Gemini(
            id="gemini-helium",
            api_key="sk-test",
            base_url="https://api5.xhub.chat",
            http_client=client,
        )
        agent = Agent(model=model, tools=[get_weather], enable_session_log=False)
        text_deltas: List[str] = []
        reasoning_deltas: List[str] = []
        async for ev in agent.stream("What's the weather in Tokyo?"):
            if ev.type == "text.delta":
                text_deltas.append(ev.delta)
            elif ev.type == "reasoning.delta":
                reasoning_deltas.append(ev.delta)

    assert "".join(text_deltas) == "Tokyo is sunny (22C)."
    assert "".join(reasoning_deltas) == "Checking weather."
    assert len(request_bodies) == 2
    # Second request must replay thoughtSignature and functionResponse
    second_contents = request_bodies[1]["contents"]
    model_turn = next(c for c in second_contents if c["role"] == "model")
    fc_parts = [p for p in model_turn["parts"] if "functionCall" in p]
    assert len(fc_parts) == 1
    assert fc_parts[0]["thoughtSignature"] == "sig-call-1"
    tool_turn = second_contents[-1]
    assert tool_turn["role"] == "user"
    assert tool_turn["parts"][0]["functionResponse"]["name"] == "get_weather"
    assert tool_turn["parts"][0]["functionResponse"]["id"] == "call_tokyo"
    assert "Sunny, 22C in Tokyo" in tool_turn["parts"][0]["functionResponse"]["response"]["result"]


@pytest.mark.asyncio
async def test_http_errors_prompt_too_long_and_content_filter():
    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": "The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).",
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(err_handler)) as client:
        model = Gemini(id="gemini-helium", api_key="k", http_client=client)
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await model.response([Message(role="user", content="huge")])

    assert exc_info.value.response.status_code == 400
    assert "INVALID_ARGUMENT" in str(exc_info.value)
    assert LoopState().is_prompt_too_long(exc_info.value) is True

    # Prompt blocked -> ContentFilterError
    def blocked_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"promptFeedback": {"blockReason": "SAFETY"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(blocked_handler)) as client:
        model = Gemini(id="gemini-helium", api_key="k", http_client=client)
        with pytest.raises(ContentFilterError):
            await model.response([Message(role="user", content="blocked")])


@pytest.mark.asyncio
async def test_stream_retry_pre_yield_recovers_on_429():
    attempts = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "rate limit"}})
        sse = 'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"recovered"}]},"finishReason":"STOP"}]}\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(flaky_handler)) as client:
        model = Gemini(id="gemini-helium", api_key="k", http_client=client, max_retries=1)
        chunks: List[str] = []
        async for delta in model.response_stream([Message(role="user", content="hi")]):
            if delta.content:
                chunks.append(delta.content)

    assert attempts == 2
    assert "".join(chunks) == "recovered"


@pytest.mark.asyncio
async def test_client_lifecycle_close_and_detached_copy():
    model = Gemini(id="gemini-2.5-flash", api_key="k")
    c1 = model.get_client()
    assert model.get_client() is c1

    cloned = model.detached_copy()
    assert cloned.client is None
    assert cloned._client_loop is None

    side = model.side_call_copy(max_output_tokens=256)
    assert side.max_tokens == 256
    assert side.tools is None

    await model.close_client()
    assert model.client is None
    assert model._client_loop is None


# ---------------------------------------------------------------------------
# Factory / CLI / Gateway integration
# ---------------------------------------------------------------------------

def test_factory_registry_and_cli_integration():
    assert "gemini" in list_llm_providers()
    assert "google" in list_llm_providers()

    m1 = create_model("gemini:gemini-helium", api_key="k", base_url="https://api5.xhub.chat")
    assert isinstance(m1, Gemini)
    assert m1.id == "gemini-helium"
    assert m1.base_url == "https://api5.xhub.chat"
    assert provider_for_model(m1) == "gemini"

    m2 = create_model("google:gemini-2.5-flash", api_key="k")
    assert isinstance(m2, Gemini)

    m3 = GeminiModel("gemini-2.5-pro", api_key="k")
    assert isinstance(m3, Gemini)
    assert m3.id == "gemini-2.5-pro"

    m4 = create_provider("gemini", id="gemini-helium", api_key="k")
    assert isinstance(m4, Gemini)

    from agentica.cli.runtime import get_model
    from agentica.cli.setup import _validate_profile

    cli_model = get_model(
        model_provider="gemini",
        model_name="gemini-helium",
        base_url="https://api5.xhub.chat",
        api_key="k",
        reasoning_effort="low",
        default_headers={"X-Sticky": "1"},
    )
    assert isinstance(cli_model, Gemini)
    assert cli_model.reasoning_effort == "low"
    assert cli_model.default_headers == {"X-Sticky": "1"}

    cli_google_alias = get_model(model_provider="google", model_name="gemini-2.5-flash", api_key="k")
    assert isinstance(cli_google_alias, Gemini)

    errors = _validate_profile({
        "model_provider": "gemini",
        "model_name": "gemini-helium",
        "base_url": "https://api5.xhub.chat",
        "api_key": "k",
    })
    assert errors == []


def test_gateway_model_factory_supports_gemini():
    pytest.importorskip("agentica_gateway", reason="gateway model_factory requires agentica[gateway]")
    from agentica_gateway.services.model_factory import create_model as gw_create_model

    m = gw_create_model(
        "gemini",
        "gemini-helium",
        base_url="https://api5.xhub.chat",
        api_key="k",
        reasoning_effort="low",
        default_headers={"X-Test": "1"},
    )
    assert isinstance(m, Gemini)
    assert m.reasoning_effort == "low"
    assert m.default_headers == {"X-Test": "1"}
    assert m.extra_body is None

    m_disabled = gw_create_model(
        "gemini",
        "gemini-helium",
        base_url="https://api5.xhub.chat",
        api_key="k",
        thinking="disabled",
    )
    assert isinstance(m_disabled, Gemini)
    assert m_disabled.thinking_config == {"thinkingBudget": 0}

    # Explicit reasoning_effort takes precedence over thinking="enabled"
    m_effort = gw_create_model(
        "GEMINI",
        "gemini-helium",
        base_url="https://api5.xhub.chat",
        api_key="k",
        thinking="enabled",
        reasoning_effort="low",
    )
    assert isinstance(m_effort, Gemini)
    assert m_effort.thinking_config is None
    assert m_effort.reasoning_effort == "low"


def test_idless_function_call_replay_omits_function_response_id():
    """Official Gemini 2.0/2.5 often omits functionCall.id; functionResponse must match."""
    assistant = Message(
        role="assistant",
        tool_calls=[
            {
                "id": "call_synthetic_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"q": "a"}'},
            }
        ],
        provider_data={
            "gemini_parts": [
                {"functionCall": {"name": "lookup", "args": {"q": "a"}}, "thoughtSignature": "sig-1"}
            ],
            "gemini_model": "gemini-2.5-flash",
            "gemini_base_url": "https://generativelanguage.googleapis.com",
        },
    )
    tool = Message(role="tool", tool_call_id="call_synthetic_1", tool_name="lookup", content="ok")

    _, contents = _format_messages_for_gemini(
        [Message(role="user", content="go"), assistant, tool],
        model_id="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com",
    )
    assert "id" not in contents[1]["parts"][0]["functionCall"]
    assert "id" not in contents[2]["parts"][0]["functionResponse"]
    assert contents[2]["parts"][0]["functionResponse"]["name"] == "lookup"


def test_provider_data_origin_validation_and_history_filter():
    from agentica.agent.history_filter import carries_signed_thinking

    assistant = Message(
        role="assistant",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "ping", "arguments": "{}"},
            }
        ],
        provider_data={
            "gemini_parts": [
                {"functionCall": {"id": "call_1", "name": "ping", "args": {}}, "thoughtSignature": "sig-origin"}
            ],
            "gemini_model": "gemini-helium",
            "gemini_base_url": "https://api5.xhub.chat",
        },
    )
    assert carries_signed_thinking([assistant]) is True

    # Different model or endpoint must NOT replay foreign encrypted thoughtSignature
    _, contents_other_model = _format_messages_for_gemini(
        [Message(role="user", content="hi"), assistant],
        model_id="gemini-2.5-pro",
        base_url="https://api5.xhub.chat",
    )
    assert contents_other_model[1]["parts"][0]["thoughtSignature"] == _FOREIGN_CALL_THOUGHT_SIGNATURE

    _, contents_other_base = _format_messages_for_gemini(
        [Message(role="user", content="hi"), assistant],
        model_id="gemini-helium",
        base_url="https://generativelanguage.googleapis.com",
    )
    assert contents_other_base[1]["parts"][0]["thoughtSignature"] == _FOREIGN_CALL_THOUGHT_SIGNATURE


def test_thinking_config_gemini_2_5_vs_3_plus():
    m25 = Gemini(id="gemini-2.5-flash", api_key="k", reasoning_effort="low")
    assert m25._resolve_thinking_config() == {"includeThoughts": True, "thinkingBudget": 1024}
    assert m25.describe_thinking_mode() == "budget=1024"

    m25_off = Gemini(id="gemini-2.5-pro", api_key="k", reasoning_effort="off")
    assert m25_off._resolve_thinking_config() == {"thinkingBudget": 0}

    m_helium = Gemini(id="gemini-helium", api_key="k", reasoning_effort="low")
    assert m_helium._resolve_thinking_config() == {"includeThoughts": True, "thinkingLevel": "low"}
    assert m_helium.describe_thinking_mode() == "level=low"

    m_max = Gemini(id="gemini-3-pro", api_key="k", reasoning_effort="max")
    assert m_max._resolve_thinking_config() == {"includeThoughts": True, "thinkingLevel": "high"}


def test_schema_cleaning_oneof_allof_and_enum_key_order():
    schema = {
        "$defs": {"Inner": {"type": "object", "properties": {"x": {"type": "integer"}}}},
        "type": "object",
        "properties": {
            "choice": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
            "wrapped": {"allOf": [{"$ref": "#/$defs/Inner"}], "description": "wrapped inner"},
            "status": {"enum": [1, 2], "type": "string"},
        },
    }
    cleaned = _clean_gemini_schema(schema)
    assert "oneOf" not in cleaned["properties"]["choice"]
    assert len(cleaned["properties"]["choice"]["anyOf"]) == 2
    assert cleaned["properties"]["wrapped"]["type"] == "object"
    assert cleaned["properties"]["wrapped"]["description"] == "wrapped inner"
    assert "x" in cleaned["properties"]["wrapped"]["properties"]
    assert cleaned["properties"]["status"]["enum"] == ["1", "2"]


@pytest.mark.asyncio
async def test_http_200_embedded_4xx_error_raises_http_status_error():
    def err200_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": "The input token count (900000) exceeds the maximum number of tokens allowed (1048576).",
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(err200_handler)) as client:
        model = Gemini(id="gemini-helium", api_key="k", http_client=client)
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await model.response([Message(role="user", content="huge")])
    assert exc_info.value.response.status_code == 400
    assert LoopState().is_prompt_too_long(exc_info.value) is True


def test_multimodal_pil_local_url_and_text_list_with_images(tmp_path):
    from PIL import Image

    pil_img = Image.new("RGB", (10, 10), color=(0, 255, 0))
    local_file = tmp_path / "dot.png"
    pil_img.save(local_file, format="PNG")

    msg = Message(
        role="user",
        content=[{"type": "text", "text": "inspect both"}],
        images=[pil_img, {"url": str(local_file)}],
    )
    _, contents = _format_messages_for_gemini([msg])
    parts = contents[0]["parts"]
    assert parts[0] == {"text": "inspect both"}
    assert len(parts) == 3
    assert parts[1]["inlineData"]["mimeType"] == "image/png"
    assert parts[2]["inlineData"]["mimeType"] == "image/png"

