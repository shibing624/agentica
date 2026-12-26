# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: Google Gemini native REST API adapter.

Speaks the native Gemini ``generateContent`` / ``streamGenerateContent?alt=sse``
protocol directly over ``httpx.AsyncClient`` (core dependency — no extra SDK
required):

* Endpoint paths:
  ``POST {base_url}/{api_version}/models/{model}:generateContent``
  ``POST {base_url}/{api_version}/models/{model}:streamGenerateContent?alt=sse``
* Authentication:
  Sends ``x-goog-api-key`` on every request (Google AI Studio standard), and
  additionally seeds ``Authorization: Bearer <api_key>`` for custom proxy /
  gateway endpoints (e.g. NewAPI / XHub) unless overridden via headers.
* Multimodal media:
  Supports images, PDFs, audio, and video via ``inlineData`` (base64) and
  ``fileData.fileUri`` (public HTTP(S) / GCS / YouTube URLs).
* Thinking & tool calling:
  Preserves ``thoughtSignature`` across multi-turn tool calls in both
  ``provider_data["gemini_parts"]`` and ``tool_call["extra_content"]``, and
  injects Google's documented ``skip_thought_signature_validator`` placeholder
  when replaying unsigned calls produced by another model.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import io
import json
import mimetypes
import sys
from dataclasses import dataclass, field
from os import getenv
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from uuid import uuid4

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

import httpx
from PIL.Image import Image as PILImage
from pydantic import BaseModel

from agentica.agent.history_filter import claude_blocks_to_shared_shape
from agentica.model.base import Model, _prepare_image_bytes
from agentica.model.cache_routing import resolve_cache_session_id
from agentica.model.media import Audio, Image as MediaImage, Video
from agentica.model.message import Message, strip_volatile_marker
from agentica.model.metrics import Metrics
from agentica.model.response import ContentFilterError, ModelResponse, StreamEndedError
from agentica.model.stream_retry import stream_with_retry
from agentica.utils.log import logger

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_GEMINI_API_VERSION = "v1beta"

# Documented placeholder for replaying a functionCall that has no Gemini
# thoughtSignature (e.g. after switching from Claude/OpenAI or resuming a
# portable transcript). See https://ai.google.dev/gemini-api/docs/thought-signatures
_FOREIGN_CALL_THOUGHT_SIGNATURE = "skip_thought_signature_validator"

_GEMINI_2_5_THINKING_BUDGETS: Dict[str, int] = {
    "minimal": 512,
    "low": 1024,
    "medium": 4096,
    "high": 8192,
    "max": 24576,
}


def _is_gemini_2_5(model_id: str) -> bool:
    """Gemini 2.5 models accept ``thinkingBudget`` (not ``thinkingLevel``)."""
    name = (model_id or "").rsplit("/", 1)[-1].lower()
    return name.startswith("gemini-2.5") or "gemini-2.5" in name

_CONTENT_FILTER_REASONS = frozenset({
    "SAFETY",
    "RECITATION",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
})

_UNSUPPORTED_SCHEMA_KEYS = frozenset({
    "$schema",
    "$defs",
    "$id",
    "$comment",
    "definitions",
    "additionalProperties",
    "default",
    "examples",
    "title",
    "const",
    "propertyNames",
    "patternProperties",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "strict",
})

_AUDIO_FORMAT_MIME = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
    "aac": "audio/aac",
    "aiff": "audio/aiff",
    "m4a": "audio/mp4",
    "webm": "audio/webm",
}

_VIDEO_FORMAT_MIME = {
    "mp4": "video/mp4",
    "mpeg": "video/mpeg",
    "mpg": "video/mpeg",
    "mov": "video/quicktime",
    "avi": "video/x-msvideo",
    "flv": "video/x-flv",
    "webm": "video/webm",
    "wmv": "video/x-ms-wmv",
    "3gp": "video/3gpp",
    "three_gp": "video/3gpp",
    "mkv": "video/x-matroska",
}


def _is_official_google_endpoint(base_url: str) -> bool:
    """Return True when ``base_url`` points at Google's official Generative Language API."""
    host = (urlparse(base_url).hostname or "").lower()
    return host == "generativelanguage.googleapis.com" or host.endswith(".googleapis.com")


def _build_endpoint_url(
    base_url: Optional[str],
    api_version: str,
    model_id: str,
    *,
    stream: bool,
) -> str:
    """Build the native Gemini REST endpoint URL without duplicating version/models segments."""
    raw_base = (base_url or DEFAULT_GEMINI_BASE_URL).strip().rstrip("/")
    clean_model = model_id.strip()
    if clean_model.startswith("models/"):
        clean_model = clean_model[len("models/"):]

    action = "streamGenerateContent" if stream else "generateContent"
    version = (api_version or DEFAULT_GEMINI_API_VERSION).strip().strip("/")

    path = urlparse(raw_base).path.rstrip("/")
    if path.endswith("/models"):
        prefix = raw_base
    elif path.endswith(f"/{version}") or path.endswith("/v1beta") or path.endswith("/v1"):
        prefix = f"{raw_base}/models"
    else:
        prefix = f"{raw_base}/{version}/models"

    url = f"{prefix}/{clean_model}:{action}"
    if stream:
        url = f"{url}?alt=sse"
    return url


def _deep_merge_dict(base: Dict[str, Any], override_map: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override_map`` into a shallow copy of ``base``."""
    merged = dict(base)
    for k, v in override_map.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dict(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _resolve_ref(ref: str, defs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(ref, str):
        return None
    for prefix in ("#/$defs/", "#/definitions/"):
        if ref.startswith(prefix):
            target = defs.get(ref[len(prefix):])
            if isinstance(target, dict):
                return target
    return None


def _clean_gemini_schema(
    schema: Any,
    defs: Optional[Dict[str, Any]] = None,
    _seen_refs: Optional[frozenset[str]] = None,
) -> Any:
    """Sanitize a JSON Schema into the OpenAPI 3.0 subset accepted by Gemini."""
    if not isinstance(schema, dict):
        return schema

    if defs is None:
        collected: Dict[str, Any] = {}
        for key in ("$defs", "definitions"):
            block = schema.get(key)
            if isinstance(block, dict):
                collected.update(block)
        defs = collected
    seen = _seen_refs or frozenset()

    if "$ref" in schema:
        ref = schema["$ref"]
        if isinstance(ref, str) and ref not in seen:
            target = _resolve_ref(ref, defs)
            if target is not None:
                merged = {k: v for k, v in schema.items() if k != "$ref"}
                resolved = dict(target)
                resolved.update(merged)
                return _clean_gemini_schema(resolved, defs, seen | {ref})

    # Flatten allOf (common for Pydantic/MCP schemas wrapping $ref + description)
    all_of = schema.get("allOf")
    if isinstance(all_of, list) and all_of:
        merged_all: Dict[str, Any] = {}
        for sub in all_of:
            cleaned_sub = _clean_gemini_schema(sub, defs, seen)
            if isinstance(cleaned_sub, dict):
                if "properties" in cleaned_sub and isinstance(merged_all.get("properties"), dict):
                    merged_props = dict(merged_all["properties"])
                    merged_props.update(cleaned_sub["properties"])
                    merged_all.update(cleaned_sub)
                    merged_all["properties"] = merged_props
                else:
                    merged_all.update(cleaned_sub)
        for k, v in schema.items():
            if k != "allOf" and k not in merged_all:
                merged_all[k] = v
        return _clean_gemini_schema(merged_all, defs, seen)

    out: Dict[str, Any] = {}

    # Handle anyOf / oneOf with null (Pydantic Optional[T]); normalize multi-branch oneOf to anyOf
    for union_key in ("anyOf", "oneOf"):
        variants = schema.get(union_key)
        if isinstance(variants, list):
            non_null = [v for v in variants if not (isinstance(v, dict) and v.get("type") == "null")]
            has_null = len(non_null) < len(variants)
            if len(non_null) == 1:
                cleaned_inner = _clean_gemini_schema(non_null[0], defs, seen)
                if isinstance(cleaned_inner, dict):
                    out.update(cleaned_inner)
                    if has_null:
                        out["nullable"] = True
                    for meta_key in ("description",):
                        if meta_key in schema and meta_key not in out:
                            out[meta_key] = schema[meta_key]
                    return out
            elif len(non_null) > 1:
                out["anyOf"] = [_clean_gemini_schema(v, defs, seen) for v in non_null]
                if has_null:
                    out["nullable"] = True

    raw_enum: Optional[List[Any]] = None
    for key, val in schema.items():
        if key in _UNSUPPORTED_SCHEMA_KEYS or key in ("$ref", "anyOf", "oneOf", "allOf"):
            continue
        if key == "type":
            if isinstance(val, list):
                non_null_types = [t for t in val if t != "null"]
                if non_null_types:
                    out["type"] = non_null_types[0]
                if "null" in val:
                    out["nullable"] = True
            else:
                out["type"] = val
        elif key == "properties" and isinstance(val, dict):
            out["properties"] = {
                prop_name: _clean_gemini_schema(prop_schema, defs, seen)
                for prop_name, prop_schema in val.items()
            }
        elif key == "items":
            out["items"] = _clean_gemini_schema(val, defs, seen)
        elif key == "enum" and isinstance(val, list):
            raw_enum = val
        else:
            out[key] = val

    if raw_enum is not None:
        out["enum"] = [str(item) if out.get("type") == "string" else item for item in raw_enum]

    if "required" in out and isinstance(out["required"], list):
        props = out.get("properties")
        if isinstance(props, dict):
            filtered = [r for r in out["required"] if r in props]
            if filtered:
                out["required"] = filtered
            else:
                out.pop("required", None)
        else:
            out.pop("required", None)

    return out


def _guess_mime_type(uri: str, default: Optional[str] = None) -> Optional[str]:
    """Infer a MIME type from a URL or file path."""
    lower = uri.lower()
    if "youtube.com/" in lower or "youtu.be/" in lower:
        return "video/mp4"
    parsed_path = urlparse(uri).path if "://" in uri else uri
    guessed, _ = mimetypes.guess_type(parsed_path)
    return guessed or default


def _data_uri_to_inline_data(data_uri: str) -> Optional[Dict[str, Any]]:
    """Convert ``data:<mime>;base64,<payload>`` into a Gemini ``inlineData`` part."""
    if not data_uri.startswith("data:") or "," not in data_uri:
        return None
    header, payload = data_uri.split(",", 1)
    mime = header[5:].split(";", 1)[0].strip() or "application/octet-stream"
    cleaned = payload.strip()
    if mime.startswith("image/") and ";base64" in header.lower():
        try:
            raw, out_mime = _prepare_image_bytes(base64.b64decode(cleaned), mime)
            return {
                "inlineData": {
                    "mimeType": out_mime,
                    "data": base64.b64encode(raw).decode("utf-8"),
                }
            }
        except (ValueError, OSError):
            pass
    return {"inlineData": {"mimeType": mime, "data": cleaned}}


def _file_to_inline_data(path_str: str, *, default_mime: str = "application/octet-stream") -> Dict[str, Any]:
    """Read a local file into a Gemini ``inlineData`` part (downscaling images)."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path_str}")
    mime = _guess_mime_type(path_str, default=default_mime) or default_mime
    raw = path.read_bytes()
    if mime.startswith("image/"):
        raw, mime = _prepare_image_bytes(raw, mime, source=path_str)
    encoded = base64.b64encode(raw).decode("utf-8")
    return {"inlineData": {"mimeType": mime, "data": encoded}}


def _url_to_file_data(url: str, *, mime_type: Optional[str] = None) -> Dict[str, Any]:
    """Build a Gemini ``fileData`` part for a public URL / GCS URI / YouTube URL."""
    resolved_mime = mime_type or _guess_mime_type(url)
    payload: Dict[str, Any] = {"fileUri": url}
    if resolved_mime:
        payload["mimeType"] = resolved_mime
    return {"fileData": payload}


def _convert_content_item_to_part(item: Any) -> Optional[Dict[str, Any]]:
    """Convert one Agentica/OpenAI/Anthropic/Gemini content block into a Gemini part."""
    if isinstance(item, str):
        return {"text": item} if item else None
    if not isinstance(item, dict):
        return None

    # Native Gemini parts pass straight through (normalizing snake_case if used).
    if "inlineData" in item:
        return {"inlineData": dict(item["inlineData"])}
    if "inline_data" in item and isinstance(item["inline_data"], dict):
        src = item["inline_data"]
        return {
            "inlineData": {
                "mimeType": src.get("mimeType") or src.get("mime_type") or "application/octet-stream",
                "data": src.get("data", ""),
            }
        }
    if "fileData" in item:
        return {"fileData": dict(item["fileData"])}
    if "file_data" in item and isinstance(item["file_data"], dict):
        src = item["file_data"]
        fd: Dict[str, Any] = {"fileUri": src.get("fileUri") or src.get("file_uri") or ""}
        mime = src.get("mimeType") or src.get("mime_type")
        if mime:
            fd["mimeType"] = mime
        return {"fileData": fd}
    if "text" in item and "type" not in item:
        text = item["text"]
        return dict(item) if text else None

    block_type = item.get("type")
    if block_type == "text":
        text = item.get("text", "")
        return {"text": text} if text else None

    if block_type == "image_url":
        img_obj = item.get("image_url")
        url = img_obj.get("url") if isinstance(img_obj, dict) else img_obj
        if isinstance(url, str):
            if url.startswith("data:"):
                return _data_uri_to_inline_data(url)
            if url.startswith(("http://", "https://", "gs://")):
                mime = img_obj.get("mime_type") if isinstance(img_obj, dict) else None
                return _url_to_file_data(url, mime_type=mime)
            return _file_to_inline_data(url, default_mime="image/jpeg")
        return None

    if block_type == "input_audio":
        audio_obj = item.get("input_audio")
        if isinstance(audio_obj, dict) and audio_obj.get("data"):
            fmt = str(audio_obj.get("format") or "wav").lower()
            mime = _AUDIO_FORMAT_MIME.get(fmt, f"audio/{fmt}")
            return {"inlineData": {"mimeType": mime, "data": audio_obj["data"]}}
        return None

    if block_type in ("video_url", "audio_url", "file_url"):
        media_obj = item.get(block_type)
        url = media_obj.get("url") if isinstance(media_obj, dict) else media_obj
        mime = media_obj.get("mime_type") if isinstance(media_obj, dict) else item.get("mime_type")
        if isinstance(url, str):
            if url.startswith("data:"):
                return _data_uri_to_inline_data(url)
            if url.startswith(("http://", "https://", "gs://")):
                return _url_to_file_data(url, mime_type=mime)
            default_mime = (
                "video/mp4" if block_type == "video_url"
                else "audio/mpeg" if block_type == "audio_url"
                else "application/octet-stream"
            )
            return _file_to_inline_data(url, default_mime=mime or default_mime)
        return None

    if block_type == "file":
        file_obj = item.get("file") if isinstance(item.get("file"), dict) else item
        file_data = file_obj.get("file_data") or file_obj.get("data")
        file_uri = file_obj.get("file_uri") or file_obj.get("url")
        mime = file_obj.get("mime_type") or file_obj.get("media_type")
        if isinstance(file_data, str):
            if file_data.startswith("data:"):
                return _data_uri_to_inline_data(file_data)
            return {"inlineData": {"mimeType": mime or "application/pdf", "data": file_data}}
        if isinstance(file_uri, str):
            return _url_to_file_data(file_uri, mime_type=mime)
        return None

    # Anthropic-style image / document blocks (survive cross-provider switches)
    if block_type in ("image", "document"):
        source = item.get("source")
        if isinstance(source, dict):
            src_type = source.get("type")
            if src_type == "base64" and source.get("data"):
                mime = source.get("media_type") or ("application/pdf" if block_type == "document" else "image/png")
                return {"inlineData": {"mimeType": mime, "data": source["data"]}}
            if src_type == "url" and source.get("url"):
                return _url_to_file_data(source["url"], mime_type=source.get("media_type"))
        return None

    return None


def _media_item_to_part(item: Any, *, kind: str) -> Optional[Dict[str, Any]]:
    """Convert an item from ``Message.images`` / ``Message.videos`` / ``Message.audio``."""
    if item is None:
        return None
    if isinstance(item, dict):
        if "inlineData" in item or "fileData" in item or "type" in item:
            return _convert_content_item_to_part(item)
        if "data" in item and isinstance(item["data"], str):
            fmt = str(item.get("format") or "").lower()
            if kind == "audio":
                mime = item.get("mime_type") or _AUDIO_FORMAT_MIME.get(fmt, "audio/wav")
            elif kind == "video":
                mime = item.get("mime_type") or _VIDEO_FORMAT_MIME.get(fmt, "video/mp4")
            else:
                mime = item.get("mime_type") or "image/png"
            return {"inlineData": {"mimeType": mime, "data": item["data"]}}
        if "url" in item and isinstance(item["url"], str):
            url = item["url"]
            if url.startswith("data:"):
                return _data_uri_to_inline_data(url)
            if url.startswith(("http://", "https://", "gs://")):
                return _url_to_file_data(url, mime_type=item.get("mime_type"))
            default_mime = (
                "video/mp4" if kind == "video"
                else "audio/wav" if kind == "audio"
                else "image/jpeg"
            )
            return _file_to_inline_data(url, default_mime=item.get("mime_type") or default_mime)
        return None

    if isinstance(item, PILImage):
        buf = io.BytesIO()
        item.save(buf, format="PNG")
        raw, mime = _prepare_image_bytes(buf.getvalue(), "image/png")
        return {"inlineData": {"mimeType": mime, "data": base64.b64encode(raw).decode("utf-8")}}

    if isinstance(item, Video):
        fmt = (item.format or "").lower()
        mime = _VIDEO_FORMAT_MIME.get(fmt, "video/mp4")
        if item.filepath:
            return _file_to_inline_data(str(item.filepath), default_mime=mime)
        if isinstance(item.content, bytes):
            return {"inlineData": {"mimeType": mime, "data": base64.b64encode(item.content).decode("utf-8")}}
        return None

    if isinstance(item, Audio):
        fmt = (item.format or "").lower()
        mime = _AUDIO_FORMAT_MIME.get(fmt, "audio/wav")
        if item.url:
            return _url_to_file_data(item.url, mime_type=mime)
        if item.filepath:
            return _file_to_inline_data(str(item.filepath), default_mime=mime)
        if isinstance(item.content, bytes):
            return {"inlineData": {"mimeType": mime, "data": base64.b64encode(item.content).decode("utf-8")}}
        return None

    if isinstance(item, MediaImage):
        if item.url:
            if item.url.startswith("data:"):
                return _data_uri_to_inline_data(item.url)
            return _url_to_file_data(item.url)
        if item.filepath:
            return _file_to_inline_data(str(item.filepath), default_mime="image/png")
        if isinstance(item.content, bytes):
            raw, mime = _prepare_image_bytes(item.content, f"image/{item.format or 'png'}")
            return {"inlineData": {"mimeType": mime, "data": base64.b64encode(raw).decode("utf-8")}}
        return None

    if isinstance(item, bytes):
        if kind == "image":
            raw, mime = _prepare_image_bytes(item, "image/jpeg")
        elif kind == "audio":
            raw, mime = item, "audio/wav"
        else:
            raw, mime = item, "video/mp4"
        return {"inlineData": {"mimeType": mime, "data": base64.b64encode(raw).decode("utf-8")}}

    if isinstance(item, str):
        if item.startswith("data:"):
            return _data_uri_to_inline_data(item)
        if item.startswith(("http://", "https://", "gs://")):
            return _url_to_file_data(item)
        default_mime = (
            "video/mp4" if kind == "video"
            else "audio/wav" if kind == "audio"
            else "image/jpeg"
        )
        return _file_to_inline_data(item, default_mime=default_mime)

    return None


def _extract_thought_signature(tool_call: Dict[str, Any]) -> Optional[str]:
    """Read Gemini's ``thoughtSignature`` from an OpenAI-shape tool_call dict."""
    extra = tool_call.get("extra_content")
    if isinstance(extra, dict):
        google = extra.get("google")
        if isinstance(google, dict):
            sig = google.get("thought_signature") or google.get("thoughtSignature")
            if isinstance(sig, str) and sig:
                return sig
    sig = tool_call.get("thought_signature") or tool_call.get("thoughtSignature")
    return sig if isinstance(sig, str) and sig else None


def _can_replay_raw_gemini_parts(
    msg: Message,
    *,
    model_id: Optional[str] = None,
    base_url: Optional[str] = None,
) -> bool:
    """True when ``msg.provider_data['gemini_parts']`` belongs to this model/endpoint and matches ``msg.tool_calls``."""
    if not isinstance(msg.provider_data, dict):
        return False
    raw_parts = msg.provider_data.get("gemini_parts")
    if not isinstance(raw_parts, list) or not raw_parts:
        return False

    origin_model = msg.provider_data.get("gemini_model")
    if origin_model and model_id and origin_model != model_id:
        return False
    origin_base = msg.provider_data.get("gemini_base_url")
    if origin_base and base_url is not None:
        effective_base = (base_url or DEFAULT_GEMINI_BASE_URL).strip().rstrip("/")
        if origin_base.strip().rstrip("/") != effective_base:
            return False

    raw_fc_ids = [
        p["functionCall"].get("id")
        for p in raw_parts
        if isinstance(p, dict) and isinstance(p.get("functionCall"), dict)
    ]
    msg_tc_ids = [
        tc.get("id")
        for tc in (msg.tool_calls or [])
        if isinstance(tc, dict)
    ]
    if len(raw_fc_ids) != len(msg_tc_ids):
        return False
    if any(r_id and m_id and r_id != m_id for r_id, m_id in zip(raw_fc_ids, msg_tc_ids)):
        return False
    return True


def _tool_result_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        ]
        if texts:
            return "\n".join(texts)
    return json.dumps(content, ensure_ascii=False)


def _append_content(contents: List[Dict[str, Any]], role: str, parts: List[Dict[str, Any]]) -> None:
    """Append ``parts`` to ``contents``, coalescing adjacent turns with the same role."""
    if not parts:
        return
    if contents and contents[-1]["role"] == role:
        contents[-1]["parts"].extend(parts)
    else:
        contents.append({"role": role, "parts": list(parts)})


def _content_list_has_media(content: Any, *, kind: str) -> bool:
    """Return True when a content-block list already embeds media of ``kind``."""
    if not isinstance(content, list):
        return False
    for item in content:
        if not isinstance(item, dict):
            continue
        btype = item.get("type")
        if kind == "image" and btype in ("image_url", "image"):
            return True
        if kind == "audio" and btype in ("input_audio", "audio_url"):
            return True
        inline = item.get("inlineData") or item.get("inline_data")
        if isinstance(inline, dict):
            mime = str(inline.get("mimeType") or inline.get("mime_type") or "")
            if mime.startswith(f"{kind}/"):
                return True
        file_data = item.get("fileData") or item.get("file_data")
        if isinstance(file_data, dict):
            mime = str(file_data.get("mimeType") or file_data.get("mime_type") or "")
            if mime.startswith(f"{kind}/"):
                return True
    return False


def _format_messages_for_gemini(
    messages: List[Message],
    *,
    model_id: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Convert Agentica ``Message`` history into ``(systemInstruction, contents)``."""
    normalized = claude_blocks_to_shared_shape(messages)

    system_texts: List[str] = []
    contents: List[Dict[str, Any]] = []
    call_id_to_name: Dict[str, str] = {}
    # Maps local tool_call_id -> actual wire functionCall.id emitted in `contents`
    # (None when the native Gemini response omitted `functionCall.id`, so the
    # paired `functionResponse` also omits `id` instead of sending a mismatch).
    wire_call_ids: Dict[str, Optional[str]] = {}

    for msg in normalized:
        if msg.role == "system":
            raw = strip_volatile_marker("system", msg.content)
            if isinstance(raw, str) and raw.strip():
                system_texts.append(raw)
            elif isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                        system_texts.append(str(item["text"]))
            continue

        if msg.role == "assistant":
            tcs = [tc for tc in (msg.tool_calls or []) if isinstance(tc, dict)]
            for tc in tcs:
                tc_id = tc.get("id")
                fn = tc.get("function")
                if tc_id and isinstance(fn, dict) and fn.get("name"):
                    call_id_to_name[tc_id] = str(fn["name"])

            if _can_replay_raw_gemini_parts(msg, model_id=model_id, base_url=base_url):
                raw_parts = copy.deepcopy(msg.provider_data["gemini_parts"])
                fc_parts = [p for p in raw_parts if isinstance(p, dict) and isinstance(p.get("functionCall"), dict)]
                for tc, fc_part in zip(tcs, fc_parts):
                    tc_id = tc.get("id")
                    if tc_id:
                        wire_id = fc_part["functionCall"].get("id")
                        wire_call_ids[tc_id] = str(wire_id) if wire_id else None
                _append_content(contents, "model", raw_parts)
                continue

            parts: List[Dict[str, Any]] = []
            if isinstance(msg.content, str) and msg.content:
                parts.append({"text": msg.content})
            elif isinstance(msg.content, list):
                for item in msg.content:
                    part = _convert_content_item_to_part(item)
                    if part is not None:
                        parts.append(part)

            for tc in tcs:
                fn = tc.get("function") or {}
                fn_name = fn.get("name") or ""
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    parsed_args = raw_args
                elif isinstance(raw_args, str) and raw_args.strip():
                    try:
                        decoded = json.loads(raw_args)
                        parsed_args = decoded if isinstance(decoded, dict) else {"value": decoded}
                    except json.JSONDecodeError:
                        parsed_args = {}
                else:
                    parsed_args = {}

                fc: Dict[str, Any] = {"name": fn_name, "args": parsed_args}
                tc_id = tc.get("id")
                if tc_id:
                    fc["id"] = tc_id
                    wire_call_ids[tc_id] = str(tc_id)

                sig = _extract_thought_signature(tc) or _FOREIGN_CALL_THOUGHT_SIGNATURE
                parts.append({"functionCall": fc, "thoughtSignature": sig})

            _append_content(contents, "model", parts)
            continue

        if msg.role == "tool":
            fn_name = msg.tool_name or (call_id_to_name.get(msg.tool_call_id or "") if msg.tool_call_id else None) or "tool"
            text = _tool_result_text(msg.get_content(use_compressed_content=True))
            resp_payload = {"error": text} if msg.tool_call_error else {"result": text}
            fr: Dict[str, Any] = {"name": fn_name, "response": resp_payload}
            if msg.tool_call_id:
                wire_id = wire_call_ids.get(msg.tool_call_id, msg.tool_call_id)
                if wire_id:
                    fr["id"] = wire_id
            _append_content(contents, "user", [{"functionResponse": fr}])
            continue

        # role == "user"
        parts = []
        if isinstance(msg.content, str) and msg.content:
            parts.append({"text": msg.content})
        elif isinstance(msg.content, list):
            for item in msg.content:
                part = _convert_content_item_to_part(item)
                if part is not None:
                    parts.append(part)

        # Attach structured media fields when content did not already embed them.
        if msg.images and not _content_list_has_media(msg.content, kind="image"):
            for img in msg.images:
                part = _media_item_to_part(img, kind="image")
                if part is not None:
                    parts.append(part)
        if msg.videos:
            for vid in msg.videos:
                part = _media_item_to_part(vid, kind="video")
                if part is not None:
                    parts.append(part)
        if msg.audio and not _content_list_has_media(msg.content, kind="audio"):
            part = _media_item_to_part(msg.audio, kind="audio")
            if part is not None:
                parts.append(part)

        if not parts:
            parts.append({"text": ""})
        _append_content(contents, "user", parts)

    system_instruction: Optional[Dict[str, Any]] = None
    if system_texts:
        system_instruction = {"parts": [{"text": "\n\n".join(system_texts)}]}
    return system_instruction, contents


def _normalize_finish_reason(raw_reason: Optional[str], *, has_tool_calls: bool) -> Optional[str]:
    """Map Gemini ``finishReason`` to Agentica/OpenAI canonical finish_reason strings."""
    if has_tool_calls:
        return "tool_calls"
    if not raw_reason:
        return None
    upper = raw_reason.upper()
    if upper == "STOP":
        return "stop"
    if upper == "MAX_TOKENS":
        return "length"
    if upper in _CONTENT_FILTER_REASONS:
        return "content_filter"
    return upper.lower()


def _parse_usage_metadata(usage: Dict[str, Any], metrics: Metrics) -> None:
    """Populate ``metrics`` from a Gemini ``usageMetadata`` object."""
    prompt_tokens = int(usage.get("promptTokenCount") or 0)
    candidates_tokens = int(usage.get("candidatesTokenCount") or 0)
    thoughts_tokens = int(usage.get("thoughtsTokenCount") or 0)
    cached_tokens = int(usage.get("cachedContentTokenCount") or 0)
    output_tokens = candidates_tokens + thoughts_tokens
    total_tokens = int(usage.get("totalTokenCount") or (prompt_tokens + output_tokens))

    if prompt_tokens:
        metrics.input_tokens = prompt_tokens
        metrics.prompt_tokens = prompt_tokens
    if output_tokens:
        metrics.output_tokens = output_tokens
        metrics.completion_tokens = output_tokens
    if total_tokens:
        metrics.total_tokens = total_tokens
    if cached_tokens:
        metrics.prompt_tokens_details = {"cached_tokens": cached_tokens}
    if thoughts_tokens:
        metrics.completion_tokens_details = {"reasoning_tokens": thoughts_tokens}


def _merge_stream_part(raw_parts: List[Dict[str, Any]], part: Dict[str, Any]) -> None:
    """Append a streamed part to ``raw_parts``, coalescing adjacent plain text/thought chunks."""
    if not isinstance(part, dict):
        return
    is_text_like = "text" in part and "functionCall" not in part and "inlineData" not in part
    if is_text_like and raw_parts:
        prev = raw_parts[-1]
        prev_is_text_like = "text" in prev and "functionCall" not in prev and "inlineData" not in prev
        same_thought = bool(prev.get("thought")) == bool(part.get("thought"))
        prev_has_sig = bool(prev.get("thoughtSignature"))
        curr_has_sig = bool(part.get("thoughtSignature"))
        # Merge consecutive deltas into one part; attach trailing signature when
        # Gemini sends it on the final delta of the block.
        if prev_is_text_like and same_thought and not prev_has_sig:
            prev["text"] = f"{prev.get('text', '')}{part.get('text', '')}"
            if curr_has_sig:
                prev["thoughtSignature"] = part["thoughtSignature"]
            return
    raw_parts.append(copy.deepcopy(part))


def _build_http_status_error(response: httpx.Response, body_bytes: bytes) -> httpx.HTTPStatusError:
    """Construct an ``httpx.HTTPStatusError`` with the parsed Gemini error message."""
    body_text = body_bytes.decode("utf-8", errors="replace").strip()
    detail = body_text
    try:
        parsed = json.loads(body_text)
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
            err = parsed["error"]
            code = err.get("code", response.status_code)
            status = err.get("status", "")
            msg = err.get("message", body_text)
            detail = f"[{code} {status}] {msg}".strip()
    except json.JSONDecodeError:
        pass
    message = f"Gemini API error ({response.status_code}): {detail or response.reason_phrase}"
    return httpx.HTTPStatusError(message, request=response.request, response=response)


def _part_to_tool_call(part: Dict[str, Any]) -> Dict[str, Any]:
    """Convert one Gemini ``functionCall`` part to an OpenAI-shape tool_call dict."""
    fc = part["functionCall"]
    name = str(fc.get("name") or "")
    args = fc.get("args")
    args_dict = args if isinstance(args, dict) else {}
    call_id = fc.get("id") or f"call_{uuid4().hex[:16]}"
    entry: Dict[str, Any] = {
        "id": str(call_id),
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args_dict, ensure_ascii=False),
        },
    }
    sig = part.get("thoughtSignature")
    if isinstance(sig, str) and sig:
        entry["extra_content"] = {"google": {"thought_signature": sig}}
    return entry


@dataclass
class Gemini(Model):
    """Native Google Gemini REST API model (``generateContent`` / ``streamGenerateContent``).

    Works against both official Google AI Studio
    (``https://generativelanguage.googleapis.com``) and Gemini-protocol relays
    such as NewAPI / XHub (``https://api5.xhub.chat``).
    """

    id: str = "gemini-2.5-flash"
    name: str = "Gemini"
    provider: str = "Google"

    # Request / generation parameters
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: Optional[List[str]] = None
    # Unified reasoning/thinking intensity knob: "off"|"none"|"minimal"|"low"|
    # "medium"|"high"|"max", or an integer budget string like "4096".
    reasoning_effort: Optional[str] = None
    # Explicit Gemini ``generationConfig.thinkingConfig`` dict (wins over
    # ``reasoning_effort`` when set).
    thinking_config: Optional[Dict[str, Any]] = None
    safety_settings: Optional[List[Dict[str, Any]]] = None
    cached_content: Optional[str] = None
    extra_body: Optional[Dict[str, Any]] = None
    extra_headers: Optional[Dict[str, str]] = None
    request_params: Optional[Dict[str, Any]] = None

    # Client parameters
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    api_version: str = DEFAULT_GEMINI_API_VERSION
    timeout: Optional[float] = 300.0
    default_headers: Optional[Dict[str, str]] = None
    client_params: Optional[Dict[str, Any]] = None
    http_client: Optional[httpx.AsyncClient] = None
    cache_control_session_header: Optional[str] = None
    max_retries: int = 2

    # Structured output support
    use_structured_outputs: bool = False
    supports_structured_outputs: bool = True

    # Cached async HTTP client bound to its creation event loop
    client: Optional[httpx.AsyncClient] = None
    _client_loop: Optional[Any] = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        explicit_supports_images = self.supports_images is not None
        super().__post_init__()
        # Uncatalogued Gemini models (e.g. gemini-helium, gemini-4-neon) are
        # natively multimodal; preserve an explicit caller override.
        if not explicit_supports_images and not self.supports_images and "gemini" in (self.id or "").lower():
            self.supports_images = True

    @override
    def detached_copy(self) -> "Gemini":
        cloned = super().detached_copy()
        cloned._client_loop = None
        return cloned  # type: ignore[return-value]

    @override
    def set_output_cap(self, max_output_tokens: int) -> None:
        self.max_tokens = max_output_tokens

    def _resolve_thinking_config(self) -> Optional[Dict[str, Any]]:
        """Build ``generationConfig.thinkingConfig`` from explicit config or ``reasoning_effort``."""
        if self.thinking_config is not None:
            return dict(self.thinking_config)
        if not self.reasoning_effort:
            return None
        effort = self.reasoning_effort.strip().lower()
        if effort in ("off", "none", "0"):
            return {"thinkingBudget": 0}
        if effort.isdigit():
            return {"includeThoughts": True, "thinkingBudget": int(effort)}
        if _is_gemini_2_5(self.id):
            budget = _GEMINI_2_5_THINKING_BUDGETS.get(effort, 4096)
            return {"includeThoughts": True, "thinkingBudget": budget}
        level = "high" if effort == "max" else effort
        return {"includeThoughts": True, "thinkingLevel": level}

    @override
    def describe_thinking_mode(self) -> str:
        cfg = self._resolve_thinking_config()
        if cfg is None:
            return "default"
        if cfg.get("thinkingBudget") == 0:
            return "off"
        if "thinkingLevel" in cfg:
            return f"level={cfg['thinkingLevel']}"
        if "thinkingBudget" in cfg:
            return f"budget={cfg['thinkingBudget']}"
        return "enabled"

    def _resolve_api_key(self) -> Optional[str]:
        if not self.api_key:
            self.api_key = getenv("GEMINI_API_KEY") or getenv("GOOGLE_API_KEY")
        return self.api_key

    def _build_headers(self) -> Dict[str, str]:
        api_key = self._resolve_api_key()
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.default_headers:
            headers.update(self.default_headers)
        if self.extra_headers:
            headers.update(self.extra_headers)

        lower_keys = {k.lower() for k in headers}
        if api_key:
            if "x-goog-api-key" not in lower_keys:
                headers["x-goog-api-key"] = api_key
                lower_keys.add("x-goog-api-key")
            effective_base = self.base_url or DEFAULT_GEMINI_BASE_URL
            if not _is_official_google_endpoint(effective_base) and "authorization" not in lower_keys:
                headers["Authorization"] = f"Bearer {api_key}"
                lower_keys.add("authorization")

        if self.cache_control_session_header:
            if self.cache_control_session_header.lower() not in lower_keys:
                headers[self.cache_control_session_header] = resolve_cache_session_id(
                    session_id=self.session_id,
                    base_url=self.base_url,
                )
        return headers

    def get_client(self) -> httpx.AsyncClient:
        """Return an ``httpx.AsyncClient`` bound to the current running event loop."""
        if self.http_client is not None:
            return self.http_client
        if self.client is not None and self._client_loop is None:
            return self.client
        try:
            loop: Optional[Any] = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self.client is not None and loop is not None and self._client_loop is loop and not loop.is_closed():
            return self.client

        timeout = httpx.Timeout(self.timeout, connect=min(30.0, float(self.timeout))) if self.timeout else None
        params: Dict[str, Any] = {}
        if timeout is not None:
            params["timeout"] = timeout
        if self.client_params:
            params.update(self.client_params)
        self.client = httpx.AsyncClient(**params)
        self._client_loop = loop
        return self.client

    def _build_gemini_tools(self) -> Optional[List[Dict[str, Any]]]:
        """Convert Agentica tool definitions into Gemini ``tools`` array."""
        tools_for_api = self.get_tools_for_api()
        if not tools_for_api:
            return None

        function_declarations: List[Dict[str, Any]] = []
        native_tools: List[Dict[str, Any]] = []

        for tool in tools_for_api:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
                fn = tool["function"]
                decl: Dict[str, Any] = {"name": fn["name"]}
                if fn.get("description"):
                    decl["description"] = fn["description"]
                params = fn.get("parameters")
                if isinstance(params, dict):
                    cleaned = _clean_gemini_schema(params)
                    # Omit empty-properties object schema for strict Gemini validators.
                    if isinstance(cleaned, dict) and cleaned.get("properties"):
                        decl["parameters"] = cleaned
                function_declarations.append(decl)
            else:
                # Passthrough for native Gemini hosted tools (e.g. googleSearch, codeExecution).
                native_tools.append(tool)

        result: List[Dict[str, Any]] = []
        if function_declarations:
            result.append({"functionDeclarations": function_declarations})
        result.extend(native_tools)
        return result or None

    def _build_tool_config(self) -> Optional[Dict[str, Any]]:
        choice = self.get_tool_choice()
        if choice is None:
            return None
        if isinstance(choice, dict):
            if "functionCallingConfig" in choice:
                return choice
            if choice.get("type") == "function" and isinstance(choice.get("function"), dict):
                fn_name = choice["function"].get("name")
                if fn_name:
                    return {
                        "functionCallingConfig": {
                            "mode": "ANY",
                            "allowedFunctionNames": [fn_name],
                        }
                    }
            return None
        if isinstance(choice, str):
            norm = choice.strip().lower()
            if norm == "auto":
                return {"functionCallingConfig": {"mode": "AUTO"}}
            if norm == "none":
                return {"functionCallingConfig": {"mode": "NONE"}}
            if norm in ("required", "any"):
                return {"functionCallingConfig": {"mode": "ANY"}}
        return None

    @property
    @override
    def request_kwargs(self) -> Dict[str, Any]:
        """Build the non-message Gemini request payload sections."""
        body: Dict[str, Any] = {}
        gen_config: Dict[str, Any] = {}

        if self.max_tokens is not None:
            gen_config["maxOutputTokens"] = self.max_tokens
        if self.temperature is not None:
            gen_config["temperature"] = self.temperature
        if self.top_p is not None:
            gen_config["topP"] = self.top_p
        if self.top_k is not None:
            gen_config["topK"] = self.top_k
        if self.stop_sequences:
            gen_config["stopSequences"] = list(self.stop_sequences)

        thinking_cfg = self._resolve_thinking_config()
        if thinking_cfg is not None:
            gen_config["thinkingConfig"] = thinking_cfg

        if self.response_format is not None:
            if isinstance(self.response_format, type) and issubclass(self.response_format, BaseModel):
                gen_config["responseMimeType"] = "application/json"
                gen_config["responseSchema"] = _clean_gemini_schema(self.response_format.model_json_schema())
            elif isinstance(self.response_format, dict):
                fmt_type = self.response_format.get("type")
                if fmt_type == "json_object":
                    gen_config["responseMimeType"] = "application/json"
                elif fmt_type == "json_schema" and isinstance(self.response_format.get("json_schema"), dict):
                    gen_config["responseMimeType"] = "application/json"
                    schema = self.response_format["json_schema"].get("schema")
                    if isinstance(schema, dict):
                        gen_config["responseSchema"] = _clean_gemini_schema(schema)

        if gen_config:
            body["generationConfig"] = gen_config

        gemini_tools = self._build_gemini_tools()
        if gemini_tools:
            body["tools"] = gemini_tools
            tool_config = self._build_tool_config()
            if tool_config:
                body["toolConfig"] = tool_config

        if self.safety_settings:
            body["safetySettings"] = self.safety_settings
        if self.cached_content:
            body["cachedContent"] = self.cached_content

        if self.request_params:
            body = _deep_merge_dict(body, self.request_params)
        if self.extra_body:
            body = _deep_merge_dict(body, self.extra_body)
        return body

    def _build_request_body(self, messages: List[Message]) -> Dict[str, Any]:
        system_instruction, contents = _format_messages_for_gemini(
            messages,
            model_id=self.id,
            base_url=self.base_url or DEFAULT_GEMINI_BASE_URL,
        )
        body: Dict[str, Any] = {"contents": contents}
        if system_instruction is not None:
            body["systemInstruction"] = system_instruction
        extra = self.request_kwargs
        if extra:
            body = _deep_merge_dict(body, extra)
        return body

    @override
    async def invoke(self, messages: List[Message]) -> Dict[str, Any]:
        """Send a non-streaming ``generateContent`` request and return the parsed JSON body."""
        url = _build_endpoint_url(self.base_url, self.api_version, self.id, stream=False)
        headers = self._build_headers()
        payload = self._build_request_body(messages)
        client = self.get_client()

        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            err = _build_http_status_error(resp, resp.content)
            self._learn_context_limit_from_error(str(err))
            raise err
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError(f"Gemini API returned unexpected JSON root: {type(data).__name__}")
        return data

    async def _open_sse_stream(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
    ) -> AsyncIterator[Dict[str, Any]]:
        """Open a single SSE stream to ``streamGenerateContent?alt=sse`` and yield parsed JSON chunks."""
        client = self.get_client()

        async def _iter() -> AsyncIterator[Dict[str, Any]]:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    err = _build_http_status_error(resp, body)
                    self._learn_context_limit_from_error(str(err))
                    raise err

                data_lines: List[str] = []
                async for raw_line in resp.aiter_lines():
                    line = raw_line.rstrip("\r")
                    if not line:
                        if data_lines:
                            blob = "\n".join(data_lines).strip()
                            data_lines.clear()
                            if blob and blob != "[DONE]":
                                chunk = json.loads(blob)
                                if isinstance(chunk, dict):
                                    yield chunk
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                    elif line.startswith("{"):
                        # Some gateways emit raw NDJSON lines without a `data:` prefix.
                        chunk = json.loads(line)
                        if isinstance(chunk, dict):
                            yield chunk

                if data_lines:
                    blob = "\n".join(data_lines).strip()
                    data_lines.clear()
                    if blob and blob != "[DONE]":
                        chunk = json.loads(blob)
                        if isinstance(chunk, dict):
                            yield chunk

        return _iter()

    @override
    async def invoke_stream(self, messages: List[Message]) -> AsyncIterator[Dict[str, Any]]:
        """Stream chunks from ``streamGenerateContent?alt=sse`` with pre-yield retry."""
        url = _build_endpoint_url(self.base_url, self.api_version, self.id, stream=True)
        headers = self._build_headers()
        payload = self._build_request_body(messages)

        async def _open() -> AsyncIterator[Dict[str, Any]]:
            return await self._open_sse_stream(url, headers, payload)

        async for chunk in stream_with_retry(
            _open,
            extra_substrings=self.extra_retryable_substrings,
            max_retries=self.max_retries,
            provider_label=f"gemini/{self.id}",
        ):
            yield chunk

    def _raise_if_blocked(self, payload: Dict[str, Any]) -> None:
        feedback = payload.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            reason = feedback["blockReason"]
            raise ContentFilterError(self.id, f"promptFeedback.blockReason={reason}")

    def _raise_payload_error(self, err_info: Dict[str, Any], *, stream: bool) -> None:
        """Raise an appropriate exception for an ``{"error": ...}`` payload wrapped inside HTTP 200."""
        code = err_info.get("code")
        status = err_info.get("status", "")
        msg = str(err_info.get("message") or err_info)
        detail = f"[{code} {status}] {msg}".strip() if code or status else msg
        self._learn_context_limit_from_error(detail)
        if isinstance(code, int) and 400 <= code < 500:
            url = _build_endpoint_url(self.base_url, self.api_version, self.id, stream=stream)
            req = httpx.Request("POST", url)
            resp = httpx.Response(code, request=req, json={"error": err_info})
            raise httpx.HTTPStatusError(
                f"Gemini API error ({code}): {detail}",
                request=req,
                response=resp,
            )
        label = "stream chunk error" if stream else "returned error payload"
        raise StreamEndedError(f"Gemini '{self.id}' {label}: {detail}")

    def _provider_data_for_parts(self, raw_parts: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "gemini_parts": raw_parts,
            "gemini_model": self.id,
            "gemini_base_url": (self.base_url or DEFAULT_GEMINI_BASE_URL).strip().rstrip("/"),
        }

    @override
    async def response(self, messages: List[Message]) -> ModelResponse:
        """Send a non-streaming request, record metrics, and execute any tool calls."""
        self.sanitize_messages(messages)
        self._log_messages(messages)
        model_response = ModelResponse()
        metrics = Metrics()

        metrics.response_timer.start()
        raw_response = await self.invoke(messages=messages)
        metrics.response_timer.stop()

        if "error" in raw_response and isinstance(raw_response["error"], dict):
            self._raise_payload_error(raw_response["error"], stream=False)

        candidates = raw_response.get("candidates")
        if not candidates:
            self._raise_if_blocked(raw_response)
            raise ValueError(
                f"Gemini '{self.id}' returned empty candidates. "
                "This may indicate a content filter, a quota issue, or a transient API error."
            )

        first_candidate = candidates[0]
        content_obj = first_candidate.get("content") or {}
        parts = content_obj.get("parts") or []

        text_chunks: List[str] = []
        reasoning_chunks: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        raw_parts: List[Dict[str, Any]] = []

        for part in parts:
            if not isinstance(part, dict):
                continue
            raw_parts.append(copy.deepcopy(part))
            if part.get("thought") is True:
                t = part.get("text")
                if isinstance(t, str) and t:
                    reasoning_chunks.append(t)
            elif "text" in part and isinstance(part["text"], str):
                text_chunks.append(part["text"])
            if isinstance(part.get("functionCall"), dict):
                tool_calls.append(_part_to_tool_call(part))

        assistant_message = Message(role="assistant")
        full_text = "".join(text_chunks)
        full_reasoning = "".join(reasoning_chunks)
        if full_text:
            assistant_message.content = full_text
        if full_reasoning:
            assistant_message.reasoning_content = full_reasoning
        if tool_calls:
            assistant_message.tool_calls = tool_calls
        if raw_parts:
            assistant_message.provider_data = self._provider_data_for_parts(raw_parts)

        usage = raw_response.get("usageMetadata")
        assistant_message.metrics["time"] = metrics.response_timer.elapsed
        self.metrics.setdefault("response_times", []).append(metrics.response_timer.elapsed)
        if isinstance(usage, dict):
            _parse_usage_metadata(usage, metrics)
            self._record_usage_entry(assistant_message, metrics)

        finish_reason = _normalize_finish_reason(
            first_candidate.get("finishReason"),
            has_tool_calls=bool(tool_calls),
        )
        model_response.finish_reason = finish_reason
        self.last_finish_reason = finish_reason
        assistant_message.finish_reason = finish_reason

        if assistant_message.content is not None:
            model_response.content = assistant_message.get_content_string()
        if assistant_message.reasoning_content is not None:
            model_response.reasoning_content = assistant_message.reasoning_content

        messages.append(assistant_message)
        assistant_message.log()
        metrics.log()

        if (
            await self.handle_tool_calls(
                assistant_message=assistant_message,
                messages=messages,
                model_response=model_response,
                tool_role="tool",
            )
            is not None
        ):
            return model_response
        return model_response

    @override
    async def response_stream(self, messages: List[Message]) -> AsyncIterator[ModelResponse]:
        """Send a streaming request, yield incremental deltas, and execute any tool calls."""
        self.sanitize_messages(messages)
        self._log_messages(messages)
        metrics = Metrics()

        text_chunks: List[str] = []
        reasoning_chunks: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        raw_parts: List[Dict[str, Any]] = []
        raw_finish_reason: Optional[str] = None
        saw_first_token = False
        saw_any_candidate = False

        metrics.response_timer.start()
        async for chunk in self.invoke_stream(messages=messages):
            if "error" in chunk and isinstance(chunk["error"], dict):
                self._raise_payload_error(chunk["error"], stream=True)

            usage = chunk.get("usageMetadata")
            if isinstance(usage, dict):
                _parse_usage_metadata(usage, metrics)

            candidates = chunk.get("candidates")
            if not candidates:
                self._raise_if_blocked(chunk)
                continue

            saw_any_candidate = True
            first = candidates[0]
            if first.get("finishReason"):
                raw_finish_reason = first["finishReason"]

            content_obj = first.get("content") or {}
            parts = content_obj.get("parts") or []
            for part in parts:
                if not isinstance(part, dict):
                    continue
                _merge_stream_part(raw_parts, part)

                if part.get("thought") is True:
                    t = part.get("text")
                    if isinstance(t, str) and t:
                        if not saw_first_token:
                            saw_first_token = True
                            metrics.time_to_first_token = metrics.response_timer.elapsed
                        reasoning_chunks.append(t)
                        yield ModelResponse(reasoning_content=t)
                elif "text" in part and isinstance(part["text"], str) and part["text"]:
                    if not saw_first_token:
                        saw_first_token = True
                        metrics.time_to_first_token = metrics.response_timer.elapsed
                    text_chunks.append(part["text"])
                    yield ModelResponse(content=part["text"])

                if isinstance(part.get("functionCall"), dict):
                    if not saw_first_token:
                        saw_first_token = True
                        metrics.time_to_first_token = metrics.response_timer.elapsed
                    tool_calls.append(_part_to_tool_call(part))

        metrics.response_timer.stop()

        assistant_message = Message(role="assistant")
        full_text = "".join(text_chunks)
        full_reasoning = "".join(reasoning_chunks)
        if full_text:
            assistant_message.content = full_text
        if full_reasoning:
            assistant_message.reasoning_content = full_reasoning
        if tool_calls:
            assistant_message.tool_calls = tool_calls
        if raw_parts:
            assistant_message.provider_data = self._provider_data_for_parts(raw_parts)

        self.update_stream_metrics(assistant_message=assistant_message, metrics=metrics)

        finish_reason = _normalize_finish_reason(
            raw_finish_reason,
            has_tool_calls=bool(tool_calls),
        )
        self.last_finish_reason = finish_reason
        assistant_message.finish_reason = finish_reason

        if not saw_any_candidate and not full_text and not full_reasoning and not tool_calls:
            logger.warning(
                f"[gemini] {self.id} returned empty HTTP 200 stream "
                f"(0 candidates, finish_reason=None, elapsed={metrics.response_timer.elapsed:.2f}s)"
            )

        messages.append(assistant_message)
        assistant_message.log()
        metrics.log()

        if assistant_message.tool_calls and self.run_tools:
            async for tool_call_response in self.handle_stream_tool_calls(
                assistant_message=assistant_message,
                messages=messages,
                tool_role="tool",
            ):
                yield tool_call_response
