# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Reactive and proactive multimodal fallback when a model endpoint
does not accept image inputs.

A model's catalog metadata (e.g. models.dev) can declare image support while a
specific deployment disables multimodal preprocessing — or a catalog entry can
be wrong. Rather than failing the run with HTTP 400, the runner disables
``supports_images`` on that model instance, transcribes attached images through
the agent's configured ``vision_model`` (falling back to local OCR, or an
honest omission placeholder when neither is available), and retries once.
"""

import asyncio
import base64
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from agentica.model.media import get_image_type
from agentica.model.message import Message
from agentica.tools.builtin.vision_tool import (
    BuiltinVisionTool,
    TOOL_MEDIA_QUESTION_PREFIX,
    _DEFAULT_QUESTION,
    _OCR_MAX_CHARS,
    _data_url,
)
from agentica.utils.log import logger
from agentica.utils.ocr import ocr_image_text

_IMAGE_BLOCK_TYPES = frozenset({"image_url", "input_image", "image"})
_VISION_FALLBACK_TIMEOUT_SECONDS = 120.0

# Explicit error phrases returned by providers / self-hosted gateways when an
# endpoint rejects image inputs. Always gated on HTTP 400 + images present in
# the request so unrelated 400s are never misclassified.
_MULTIMODAL_DIRECT_PHRASES = (
    "does not support image",
    "does not support vision",
    "does not support multimodal",
    "vision is not supported",
    "images are not supported",
    "image input is not supported",
    "image_url is only supported",
    "multimodal is not supported",
    "not a multimodal model",
    "model is not multimodal",
    "cannot process image",
    "image planner",
    "content must be a string",
    "expected a string",
)
_MULTIMODAL_SUBJECT_HINTS = (
    "image_url",
    "input_image",
    "multimodal",
    "image block",
    "image content",
)
_MULTIMODAL_REJECTION_HINTS = (
    "not supported",
    "unsupported",
    "unknown variant",
    "invalid",
    "not allowed",
    "only supported",
    "cannot",
    "does not support",
)


def _message_carries_images(message: Message) -> bool:
    if message.images:
        return True
    if isinstance(message.content, list):
        return any(
            isinstance(block, dict) and block.get("type") in _IMAGE_BLOCK_TYPES
            for block in message.content
        )
    return False


def messages_carry_images(messages: Sequence[Message]) -> bool:
    """True when at least one message in ``messages`` carries image payloads."""
    return any(_message_carries_images(m) for m in messages)


def is_multimodal_unsupported_error(exc: BaseException) -> bool:
    """True when a provider error indicates image/multimodal input is rejected."""
    err = str(exc).lower()
    if any(phrase in err for phrase in _MULTIMODAL_DIRECT_PHRASES):
        return True
    has_subject = any(token in err for token in _MULTIMODAL_SUBJECT_HINTS)
    has_rejection = any(token in err for token in _MULTIMODAL_REJECTION_HINTS)
    return has_subject and has_rejection


def find_vision_tool(agent: Any) -> Optional[BuiltinVisionTool]:
    """Return the agent's BuiltinVisionTool, preferring one with a vision_model."""
    tools = agent.tools if agent is not None else None
    if not tools:
        return None
    fallback: Optional[BuiltinVisionTool] = None
    for tool in tools:
        if isinstance(tool, BuiltinVisionTool):
            if tool.vision_model is not None:
                return tool
            if fallback is None:
                fallback = tool
    return fallback


def has_fallback_vision_model(agent: Any) -> bool:
    """True when the agent has a BuiltinVisionTool with an explicit vision_model."""
    vision_tool = find_vision_tool(agent)
    return vision_tool is not None and vision_tool.vision_model is not None


def _normalize_image_ref(
    image: Any, work_dir: Optional[str]
) -> Optional[Tuple[str, Optional[Path]]]:
    """Resolve an image entry to ``(url_or_data_url, local_path)``."""
    if isinstance(image, bytes):
        return (_data_url(image), None)
    if isinstance(image, Path):
        if image.exists():
            return (_data_url(image.read_bytes()), image)
        return (str(image), None)
    if isinstance(image, str):
        s = image.strip()
        if not s:
            return None
        if s.startswith(("http://", "https://", "data:")):
            return (s, None)
        path = Path(s).expanduser()
        if not path.is_absolute() and work_dir:
            path = Path(work_dir) / path
        if path.exists():
            return (_data_url(path.read_bytes()), path)
        return (s, None)
    if isinstance(image, dict):
        if "url" in image:
            return _normalize_image_ref(image["url"], work_dir)
        if "image_url" in image:
            inner = image["image_url"]
            if isinstance(inner, dict) and "url" in inner:
                return _normalize_image_ref(inner["url"], work_dir)
            return _normalize_image_ref(inner, work_dir)
        if "filepath" in image:
            return _normalize_image_ref(image["filepath"], work_dir)
        if image.get("type") == "image" and isinstance(image.get("source"), dict):
            src = image["source"]
            if src.get("type") == "base64" and src.get("data"):
                media_type = src.get("media_type") or "image/png"
                return (f"data:{media_type};base64,{src['data']}", None)
            if src.get("url"):
                return _normalize_image_ref(src["url"], work_dir)
    return None


def _extract_images_and_text(
    message: Message, work_dir: Optional[str]
) -> Tuple[List[Tuple[str, Optional[Path]]], str]:
    """Pull all image refs and text content out of a message."""
    refs: List[Tuple[str, Optional[Path]]] = []
    text_parts: List[str] = []

    if isinstance(message.content, str):
        if message.content.strip():
            text_parts.append(message.content.strip())
    elif isinstance(message.content, list):
        for block in message.content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype in _IMAGE_BLOCK_TYPES:
                ref = _normalize_image_ref(block, work_dir)
                if ref is not None:
                    refs.append(ref)
            elif btype in ("text", "input_text"):
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    text_parts.append(text.strip())

    if message.images:
        for img in message.images:
            ref = _normalize_image_ref(img, work_dir)
            if ref is not None:
                refs.append(ref)

    return refs, "\n".join(text_parts).strip()


def _extract_question(raw_text: str) -> str:
    """Strip the direct-vision wrapper so the fallback model gets the real question."""
    if raw_text.startswith(TOOL_MEDIA_QUESTION_PREFIX):
        stripped = raw_text[len(TOOL_MEDIA_QUESTION_PREFIX):].strip()
        return stripped or _DEFAULT_QUESTION
    return raw_text or _DEFAULT_QUESTION


async def _ocr_from_ref(url: str, local_path: Optional[Path]) -> str:
    loop = asyncio.get_running_loop()
    if local_path is not None and local_path.exists():
        return await loop.run_in_executor(None, ocr_image_text, str(local_path), _OCR_MAX_CHARS)

    if url.startswith("data:image/") and ";base64," in url:
        _, b64 = url.split(";base64,", 1)
        try:
            raw = base64.b64decode(b64)
        except Exception:
            return ""
        ext = get_image_type(raw) or "png"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_file = Path(tmpdir) / f"image.{ext}"
            tmp_file.write_bytes(raw)
            return await loop.run_in_executor(None, ocr_image_text, str(tmp_file), _OCR_MAX_CHARS)
    return ""


async def _describe_single_image(
    url: str,
    local_path: Optional[Path],
    question: str,
    vision_tool: Optional[BuiltinVisionTool],
) -> Tuple[str, str]:
    """Describe one image via vision_model -> OCR -> honest placeholder."""
    if vision_tool is not None and vision_tool.vision_model is not None:
        try:
            described = await asyncio.wait_for(
                vision_tool._describe_with_vision_model([url], question, sources=["attached image"]),
                timeout=_VISION_FALLBACK_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            logger.warning("Fallback vision_model timed out while describing image")
            described = None
        if described:
            return (described, "vision_model")

    ocr_text = await _ocr_from_ref(url, local_path)
    if ocr_text:
        return (
            f"[OCR text extracted from image — primary model does not accept images]\n{ocr_text}",
            "ocr",
        )

    return (
        "[Image omitted: the model endpoint does not support image inputs, and "
        "no fallback vision model or OCR text was available.]",
        "omitted",
    )


def _strip_images_placeholder(message: Message) -> None:
    """Replace raw image payloads on an archived history message with a text note."""
    refs, text = _extract_images_and_text(message, work_dir=None)
    if not refs and not message.images:
        return
    note = "[Image omitted: model endpoint does not support image inputs]"
    message.content = f"{text}\n\n{note}" if text else note
    message.images = None


def _strip_working_memory_images(agent: Any, handled_ids: set[int]) -> None:
    wm = agent.working_memory if agent is not None else None
    if wm is None:
        return
    for run in wm.runs:
        if run.response is None or not run.response.messages:
            continue
        for msg in run.response.messages:
            if id(msg) not in handled_ids and _message_carries_images(msg):
                _strip_images_placeholder(msg)
    for msg in wm.messages:
        if id(msg) not in handled_ids and _message_carries_images(msg):
            _strip_images_placeholder(msg)


async def downgrade_multimodal_messages(
    messages: List[Message],
    agent: Any,
    model: Any,
) -> int:
    """Disable ``supports_images`` on ``model`` and replace image payloads with text.

    Returns the number of image entries downgraded (0 when none were present).
    """
    model.supports_images = False
    if (
        agent is not None
        and agent.model is not None
        and agent.model is not model
        and agent.model.id == model.id
        and agent.model.base_url == model.base_url
    ):
        agent.model.supports_images = False

    vision_tool = find_vision_tool(agent)
    work_dir = vision_tool.work_dir if vision_tool is not None else None

    total_images = 0
    modes: set[str] = set()
    handled_ids: set[int] = set()

    for msg in messages:
        if not _message_carries_images(msg):
            continue
        refs, raw_text = _extract_images_and_text(msg, work_dir)
        handled_ids.add(id(msg))

        if not refs:
            # Message had an empty or unrecognizable images entry; clear it.
            msg.images = None
            if isinstance(msg.content, list):
                msg.content = raw_text
            continue

        question = _extract_question(raw_text)
        described_batch: Optional[str] = None
        if len(refs) > 1 and vision_tool is not None and vision_tool.vision_model is not None:
            try:
                described_batch = await asyncio.wait_for(
                    vision_tool._describe_with_vision_model(
                        [url for url, _ in refs],
                        question,
                        sources=[f"attached image {idx + 1}" for idx in range(len(refs))],
                    ),
                    timeout=_VISION_FALLBACK_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                logger.warning("Fallback vision_model timed out while describing images")
                described_batch = None

        if described_batch:
            total_images += len(refs)
            modes.add("vision_model")
            mode_label = "vision_model"
            body = described_batch
        else:
            if len(refs) == 1:
                results = [await _describe_single_image(refs[0][0], refs[0][1], question, vision_tool)]
            else:
                results = list(
                    await asyncio.gather(
                        *(
                            _describe_single_image(url, local_path, question, None)
                            for url, local_path in refs
                        )
                    )
                )

            total_images += len(results)
            msg_modes = sorted({mode for _, mode in results})
            modes.update(msg_modes)
            mode_label = ", ".join(msg_modes)

            if len(results) == 1:
                body = results[0][0]
            else:
                body = "\n\n".join(
                    f"Image {idx + 1}:\n{desc}" for idx, (desc, _) in enumerate(results)
                )

        if msg._tool_media:
            msg.content = f"[Image analysis via fallback ({mode_label})]\n{body}"
        elif raw_text:
            msg.content = (
                f"{raw_text}\n\n[Attached image content via fallback ({mode_label})]\n{body}"
            )
        else:
            msg.content = f"[Attached image content via fallback ({mode_label})]\n{body}"
        msg.images = None

    _strip_working_memory_images(agent, handled_ids)

    if total_images > 0:
        logger.warning(
            f"[multimodal_fallback] {model.id} does not accept image input; "
            f"disabled supports_images and downgraded {total_images} image(s) "
            f"(modes={sorted(modes)})"
        )
    return total_images
