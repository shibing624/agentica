# -*- coding: utf-8 -*-
"""Tests for reactive and proactive multimodal fallback in Runner."""
import asyncio
import struct
from types import SimpleNamespace
from typing import Any, List

import httpx
import openai
import pytest

from agentica.agent import Agent
from agentica.model.base import Model
from agentica.model.message import Message
from agentica.model.openai import OpenAIChat
from agentica.model.response import ModelResponse
from agentica.runner.multimodal_fallback import (
    downgrade_multimodal_messages,
    is_multimodal_unsupported_error,
    messages_carry_images,
)
from agentica.tools.builtin.vision_tool import BuiltinVisionTool


def _png(width: int = 8, height: int = 8) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">LL", width, height)


def _bad_request(message: str) -> openai.BadRequestError:
    request = httpx.Request("POST", "http://mock-endpoint.local/v1/chat/completions")
    response = httpx.Response(400, json={"error": {"message": message}}, request=request)
    return openai.BadRequestError(message, response=response, body={"error": {"message": message}})


class _FakeEndpointModel(Model):
    """Fake model whose catalog says supports_images=True, but endpoint rejects images."""

    id: str = "deepseek-v4-flash"
    name: str = "FakeEndpointModel"
    provider: str = "openai"
    supports_images: bool = True

    def __init__(self, script: List[Any], supports_images: bool = True, **kwargs: Any):
        kwargs.setdefault("id", "deepseek-v4-flash")
        kwargs.setdefault("name", "FakeEndpointModel")
        kwargs.setdefault("provider", "openai")
        super().__init__(supports_images=supports_images, **kwargs)
        self._script = list(script)
        self.received_messages: List[List[Message]] = []

    @property
    def request_kwargs(self) -> dict:
        return {}

    async def invoke(self, messages: List[Message]) -> Any:
        return None

    async def invoke_stream(self, messages: List[Message]) -> Any:
        yield None

    async def response(self, messages: List[Message]) -> ModelResponse:
        self.received_messages.append([m.model_copy() for m in messages])
        if any(m.images for m in messages):
            raise _bad_request(
                "Preprocessing failed: Multimodal content (image_url/video_url/audio_url) "
                "is not supported for this model"
            )
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(messages)
        return step

    async def response_stream(self, messages: List[Message]):
        self.received_messages.append([m.model_copy() for m in messages])
        if any(m.images for m in messages):
            raise _bad_request(
                "Preprocessing failed: Multimodal content (image_url/video_url/audio_url) "
                "is not supported for this model"
            )
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        resp = step(messages) if callable(step) else step
        yield resp

    def parse_provider_response(self, response: Any) -> ModelResponse:
        return response

    def parse_provider_response_delta(self, response_delta: Any) -> ModelResponse:
        return response_delta


class _FakeVisionModel:
    def __init__(self, reply: str = "A chart showing Q4 revenue of $42M."):
        self.reply = reply
        self.calls: List[str] = []

    async def response(self, messages: List[Message]) -> ModelResponse:
        self.calls.append(str(messages[0].content))
        return ModelResponse(content=self.reply)


def test_error_classifier_recognizes_common_provider_rejections():
    samples = [
        "Preprocessing failed: Multimodal content (image_url/video_url/audio_url) is not supported",
        "unknown variant `image_url`, expected `text`",
        "Invalid content type. image_url is only supported by certain models.",
        "This model does not support image input.",
        "vision is not supported for this deployment",
        "this model has no Router image planner",
        "invalid type: sequence, expected a string",
    ]
    for msg in samples:
        assert is_multimodal_unsupported_error(_bad_request(msg)), msg

    unrelated = [
        "Invalid temperature: must be between 0 and 2",
        "maximum context length exceeded",
        "invalid tool_call_id",
    ]
    for msg in unrelated:
        assert not is_multimodal_unsupported_error(_bad_request(msg)), msg


def test_reactive_fallback_uses_vision_model_and_disables_supports_images(tmp_path):
    """First analyze_image triggers 400 -> vision_model describes it & retries;
    second analyze_image goes straight to vision_model with zero extra 400."""
    img1 = tmp_path / "chart1.png"
    img2 = tmp_path / "chart2.png"
    img1.write_bytes(_png())
    img2.write_bytes(_png())

    vision = _FakeVisionModel(reply="Revenue is $42M in Q4.")
    vision_tool = BuiltinVisionTool(vision_model=vision, work_dir=str(tmp_path))

    def _turn1(msgs):
        asst = Message(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "analyze_image",
                        "arguments": f'{{"images": ["{img1}"], "question": "Read revenue"}}',
                    },
                }
            ],
        )
        msgs.append(asst)
        return ModelResponse(content="")

    def _turn2(msgs):
        # Must see the fallback description from vision_model (no images left).
        assert not messages_carry_images(msgs)
        assert any("Revenue is $42M in Q4." in str(m.content) for m in msgs)
        asst = Message(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "analyze_image",
                        "arguments": f'{{"images": ["{img2}"], "question": "Read second chart"}}',
                    },
                }
            ],
        )
        msgs.append(asst)
        return ModelResponse(content="")

    def _turn3(msgs):
        assert not messages_carry_images(msgs)
        asst = Message(role="assistant", content="Q4 revenue is $42M.")
        msgs.append(asst)
        return ModelResponse(content="Q4 revenue is $42M.")

    model = _FakeEndpointModel(script=[_turn1, _turn2, _turn3])
    agent = Agent(
        model=model,
        tools=[vision_tool],
        enable_session_log=False,
    )

    resp = asyncio.run(agent.run("Analyze both charts"))

    assert resp.content == "Q4 revenue is $42M."
    # Model capability was permanently downgraded for this session.
    assert model.supports_images is False
    # Vision model called twice: once reactively for img1, once directly for img2.
    assert vision.calls == ["Read revenue", "Read second chart"]
    # Request count: turn1 (ok) + turn2 (400) + turn2 retry (ok) + turn3 (ok, no 400!) = 4
    assert len(model.received_messages) == 4


def test_reactive_fallback_degrades_to_ocr_without_vision_model(tmp_path, monkeypatch):
    img = tmp_path / "scan.png"
    img.write_bytes(_png())
    monkeypatch.setattr(
        "agentica.runner.multimodal_fallback.ocr_image_text",
        lambda path, max_chars=None: "INVOICE-9981",
    )

    vision_tool = BuiltinVisionTool(vision_model=None, work_dir=str(tmp_path))

    def _turn1(msgs):
        msgs.append(
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "analyze_image",
                            "arguments": f'{{"images": ["{img}"], "question": "Read invoice"}}',
                        },
                    }
                ],
            )
        )
        return ModelResponse(content="")

    def _turn2(msgs):
        assert not messages_carry_images(msgs)
        assert any("INVOICE-9981" in str(m.content) for m in msgs)
        msgs.append(Message(role="assistant", content="Invoice is INVOICE-9981."))
        return ModelResponse(content="Invoice is INVOICE-9981.")

    model = _FakeEndpointModel(script=[_turn1, _turn2])
    agent = Agent(model=model, tools=[vision_tool], enable_session_log=False)

    resp = asyncio.run(agent.run("Check scan"))

    assert resp.content == "Invoice is INVOICE-9981."
    assert model.supports_images is False


def test_reactive_fallback_omits_cleanly_when_no_vision_or_ocr(tmp_path, monkeypatch):
    img = tmp_path / "photo.png"
    img.write_bytes(_png())
    monkeypatch.setattr(
        "agentica.runner.multimodal_fallback.ocr_image_text",
        lambda path, max_chars=None: "",
    )

    def _turn1(msgs):
        assert not messages_carry_images(msgs)
        assert any("Image omitted" in str(m.content) for m in msgs)
        msgs.append(Message(role="assistant", content="Cannot inspect image, proceeding with text."))
        return ModelResponse(content="Cannot inspect image, proceeding with text.")

    model = _FakeEndpointModel(script=[_turn1])
    agent = Agent(model=model, enable_session_log=False)

    resp = asyncio.run(agent.run("What is in this photo?", images=[img]))

    assert "proceeding with text" in resp.content
    assert model.supports_images is False


def test_text_only_primary_with_vision_model_accepts_user_images(tmp_path):
    """When primary supports_images=False but a vision_model is configured,
    user-attached images are transcribed proactively rather than raising ValueError."""
    img = tmp_path / "ui.png"
    img.write_bytes(_png())
    vision = _FakeVisionModel(reply="Login button is green.")
    vision_tool = BuiltinVisionTool(vision_model=vision, work_dir=str(tmp_path))

    def _turn1(msgs):
        assert not messages_carry_images(msgs)
        assert any("Login button is green." in str(m.content) for m in msgs)
        msgs.append(Message(role="assistant", content="The login button is green."))
        return ModelResponse(content="The login button is green.")

    model = _FakeEndpointModel(script=[_turn1], supports_images=False)
    agent = Agent(model=model, tools=[vision_tool], enable_session_log=False)

    resp = asyncio.run(agent.run("What color is the button?", images=[img]))

    assert resp.content == "The login button is green."
    assert vision.calls == ["What color is the button?"]


def test_unrelated_400_with_images_is_not_swallowed(tmp_path):
    img = tmp_path / "shot.png"
    img.write_bytes(_png())

    class _Other400Model(_FakeEndpointModel):
        async def response(self, messages: List[Message]) -> ModelResponse:
            raise _bad_request("Invalid temperature parameter: 99")

    model = _Other400Model(script=[])
    agent = Agent(model=model, enable_session_log=False)

    with pytest.raises(openai.BadRequestError, match="Invalid temperature"):
        asyncio.run(agent.run("Hi", images=[img]))
    assert model.supports_images is True


def test_builtin_vision_tool_trusts_custom_vision_model_not_in_catalog():
    custom_vlm = OpenAIChat(id="my-internal-vlm-2026", api_key="fake_key")
    assert custom_vlm.supports_images is False

    tool = BuiltinVisionTool(vision_model=custom_vlm)

    assert tool.vision_model.supports_images is True


def test_streaming_reactive_fallback(tmp_path):
    img = tmp_path / "diagram.png"
    img.write_bytes(_png())
    vision = _FakeVisionModel(reply="Architecture has 3 microservices.")
    vision_tool = BuiltinVisionTool(vision_model=vision, work_dir=str(tmp_path))

    def _turn1(msgs):
        assert not messages_carry_images(msgs)
        assert any("3 microservices" in str(m.content) for m in msgs)
        msgs.append(Message(role="assistant", content="There are 3 microservices."))
        return ModelResponse(content="There are 3 microservices.")

    model = _FakeEndpointModel(script=[_turn1])
    agent = Agent(model=model, tools=[vision_tool], enable_session_log=False)

    async def _collect():
        chunks = []
        async for ev in agent.run_stream("Explain diagram", images=[img]):
            if ev.content:
                chunks.append(ev.content)
        return "".join(chunks)

    out = asyncio.run(_collect())
    assert "3 microservices" in out
    assert model.supports_images is False


def test_reactive_fallback_sends_multi_image_batch_in_one_vision_call(tmp_path):
    """Multi-image analyze_image falling back to vision_model passes all images in one request."""
    img1 = tmp_path / "before.png"
    img2 = tmp_path / "after.png"
    img1.write_bytes(_png())
    img2.write_bytes(_png())

    image_counts: List[int] = []

    class _CountingVision:
        async def response(self, messages):
            image_counts.append(len(messages[0].images or []))
            return ModelResponse(content="Button moved right in after.png.")

    vision_tool = BuiltinVisionTool(vision_model=_CountingVision(), work_dir=str(tmp_path))

    def _turn1(msgs):
        msgs.append(
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "call_multi",
                        "type": "function",
                        "function": {
                            "name": "analyze_image",
                            "arguments": f'{{"images": ["{img1}", "{img2}"], "question": "Compare UI"}}',
                        },
                    }
                ],
            )
        )
        return ModelResponse(content="")

    def _turn2(msgs):
        assert not messages_carry_images(msgs)
        assert any("Button moved right" in str(m.content) for m in msgs)
        msgs.append(Message(role="assistant", content="The button moved right."))
        return ModelResponse(content="The button moved right.")

    model = _FakeEndpointModel(script=[_turn1, _turn2])
    agent = Agent(model=model, tools=[vision_tool], enable_session_log=False)

    resp = asyncio.run(agent.run("Compare both screenshots"))
    assert resp.content == "The button moved right."
    assert image_counts == [2]
