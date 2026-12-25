# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Built-in image understanding tool (analyze_image)

One tool, three ways to answer, chosen by what this installation can actually
do — never by guessing from a filename or a model id:

1. **the agent's own eyes** — when the agent's model reads images, the pixels
   are handed straight to it (``multimodal_tool_result``). No extra LLM call,
   no transcription loss.
2. **a vision model** — a separately configured vision model describes the
   image and the agent reads that description.
3. **OCR** — ``imgocr`` extracts text locally, no network needed.

OCR is deliberately *not* a second tool. Which tier runs is decided by
capability, which is not something the model should have to reason about: it
asks one question about one image and gets the best answer available here.
"""

import asyncio
import base64
from pathlib import Path
from typing import Any, List, Optional, Tuple

from agentica.tools.base import Tool
from agentica.utils.log import logger
from agentica.utils.ocr import ocr_image_text

_MIME_BY_TYPE = {
    "png": "image/png",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "webp": "image/webp",
    "heic": "image/heic",
}

_DEFAULT_QUESTION = "详细描述图片内容"
_OCR_MAX_CHARS = 4000
MAX_IMAGES_PER_CALL = 8
TOOL_MEDIA_QUESTION_PREFIX = (
    "The image is attached below — look at it and answer using "
    "your own vision.\n\nQuestion: "
)


def _data_url(raw: bytes) -> str:
    """Encode bytes as a data URL typed by magic bytes, not by filename.

    A PNG saved as ``.jpg`` must not be announced as JPEG: providers decode by
    the declared type and reject the mismatch.
    """
    from agentica.model.media import get_image_type

    mime = _MIME_BY_TYPE.get(get_image_type(raw) or "", "image/png")
    return f"data:{mime};base64,{base64.b64encode(raw).decode('utf-8')}"


class BuiltinVisionTool(Tool):
    """Answer a question about an image, however this installation is able to."""

    def __init__(
        self,
        vision_model: Optional[Any] = None,
        work_dir: Optional[str] = None,
    ):
        super().__init__(name="builtin_vision_tool")
        if vision_model is not None:
            from agentica.model.base import Model

            if isinstance(vision_model, Model) and not vision_model.supports_images:
                # An explicitly configured vision_model is trusted to accept images
                # even when its id is absent from the models.dev catalog.
                vision_model.supports_images = True
        self.vision_model = vision_model
        self.work_dir = work_dir
        self._agent_model: Optional[Any] = None
        self.register(self.analyze_image, is_read_only=True, concurrency_safe=True)

    def set_agent_model(self, model: Optional[Any]) -> None:
        """Receive the agent's own model (called by Agent at build time)."""
        self._agent_model = model

    async def analyze_image(
        self,
        images: List[str],
        question: str = "",
    ) -> Any:
        """Look at one or more images and answer a question about them.

        Use this for any image — screenshot, diagram, photo, scan — whether the
        user pasted a path, a tool produced one, or you found one on disk. Pass
        each path exactly as you received it. Pass multiple images together when
        comparing them or answering one question across several figures (up to 8
        per call).

        Args:
            images: One or more local file paths or http(s):// image URLs.
            question: What you want to know about the image(s). Defaults to a full
                description.

        Returns:
            The answer, or the image(s) themselves when you can see them directly.
        """
        raw_items = [images] if isinstance(images, str) else list(images or [])
        sources = [str(item).strip() for item in raw_items if str(item or "").strip()]
        if not sources:
            raise ValueError("images must contain at least one file path or URL")
        if len(sources) > MAX_IMAGES_PER_CALL:
            raise ValueError(
                f"Too many images ({len(sources)}); pass at most {MAX_IMAGES_PER_CALL} per call."
            )

        question = (question or "").strip() or _DEFAULT_QUESTION
        resolved = await self._load_images(sources)
        urls = [url for url, _ in resolved]
        local_paths = [local_path for _, local_path in resolved if local_path is not None]

        # 1. The agent's own eyes. The model layer attaches all images to one
        #    follow-up user message, so this works on every wire that supports
        #    images at all — no per-provider special casing.
        if self._agent_model is not None and bool(self._agent_model.supports_images):
            from agentica.model.media import multimodal_tool_result

            summary = (
                f"[image attached for direct viewing: {sources[0]}]"
                if len(sources) == 1
                else f"[{len(sources)} images attached for direct viewing: {', '.join(sources)}]"
            )
            return multimodal_tool_result(
                text=f"{TOOL_MEDIA_QUESTION_PREFIX}{question}",
                images=[{"url": url} for url in urls],
                text_summary=summary,
            )

        # 2. A separately configured vision model describes all images together.
        described = await self._describe_with_vision_model(urls, question, sources)
        if described:
            return described

        # 3. OCR recovers the text, which for screenshots is often the point.
        if local_paths:
            per_image_cap = max(500, _OCR_MAX_CHARS // len(local_paths))
            texts = await asyncio.gather(
                *(self._ocr(str(p), per_image_cap) for p in local_paths)
            )
            non_empty = [(p, t) for p, t in zip(local_paths, texts) if t]
            if non_empty:
                if len(local_paths) == 1:
                    only_path, only_text = non_empty[0]
                    return (
                        f"[OCR text from {only_path.name} — no vision model available, so "
                        f"this is extracted text only, not a description of the image]\n{only_text}"
                    )
                body = "\n\n".join(
                    f"[Image {idx + 1}: {p.name}]\n{t}"
                    for idx, (p, t) in enumerate(non_empty)
                )
                return (
                    f"[OCR text from {len(non_empty)} images — no vision model available, so "
                    f"this is extracted text only, not a description of the images]\n{body}"
                )

        joined = ", ".join(sources)
        raise RuntimeError(
            f"Cannot analyze {joined}: this agent's model does not "
            "accept images, no vision model is configured, and OCR produced "
            "nothing. Use a vision-capable model, or `pip install imgocr`."
        )

    async def _load_images(self, sources: List[str]) -> List[Tuple[str, Optional[Path]]]:
        from agentica.model.media import get_image_type

        loop = asyncio.get_running_loop()

        async def _load_one(source: str) -> Tuple[str, Optional[Path]]:
            if source.startswith(("http://", "https://")):
                return source, None
            path = Path(source).expanduser()
            if not path.is_absolute() and self.work_dir:
                path = Path(self.work_dir) / path
            if not path.exists():
                raise FileNotFoundError(f"Image not found: {source}")
            raw = await loop.run_in_executor(None, path.read_bytes)
            if get_image_type(raw) is None:
                raise ValueError(
                    f"Not a recognizable image: {source}. "
                    "Supported: png, jpeg, gif, webp, heic."
                )
            return _data_url(raw), path

        return list(await asyncio.gather(*(_load_one(s) for s in sources)))

    async def _describe_with_vision_model(
        self, urls: List[str], question: str, sources: List[str]
    ) -> Optional[str]:
        """Ask a configured vision model to describe one or more images together.

        Goes through ``Model.response`` rather than a raw ``chat.completions``
        call, so the provider, wire protocol, base_url and auth in effect are
        the configured ones. A direct client call would hardcode one wire format
        and send this model's id to whatever endpoint happened to be set — which
        is how the old image tool ended up asking a private gateway for
        ``gpt-4o``.
        """
        model = self.vision_model
        if model is None or not urls:
            return None

        from agentica.model.message import Message

        try:
            response = await model.response(
                [Message(role="user", content=question, images=[{"url": u} for u in urls])]
            )
        except Exception as error:
            logger.warning(f"Vision model failed on {', '.join(sources)}: {error}")
            return None

        content = response.content
        return content.strip() if isinstance(content, str) and content.strip() else None

    @staticmethod
    async def _ocr(image_path: str, max_chars: int = _OCR_MAX_CHARS) -> str:
        """Local text extraction with imgocr, off the event loop."""
        return await asyncio.get_running_loop().run_in_executor(
            None, ocr_image_text, image_path, max_chars
        )
