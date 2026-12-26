# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Media classes 
"""

import base64
import binascii
import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
from urllib.parse import quote
from uuid import uuid4

from pydantic import BaseModel, model_validator


# ---------------------------------------------------------------------------
# Multimodal tool results
#
# A tool that needs the agent's model to *see* something cannot put the image
# in its own ``role="tool"`` result: measured across three live gateways, one
# rejected the request outright ("each tool_use must have a single result"),
# and one returned 200 while the model confidently described an image it had
# never received. The image rides a follow-up ``role="user"`` message instead —
# the shape every vision API treats as first-class, and the one
# ``add_images_to_message`` already implements on all three wires.
#
# So a tool returns this envelope; the model layer splits it into the text the
# tool result carries and the user message the pixels travel in.
# ---------------------------------------------------------------------------

MULTIMODAL_KEY = "_multimodal"

# Shared bounded disk store for session preview frames (CUA screenshots and
# multimodal / analyze_image tool images). Both core tool execution and the
# gateway's ``cua_activity`` side-channel write here using content-addressed
# frame ids so the URL the model sees in a tool result matches the exact file
# the gateway serves at ``/api/sessions/{session_id}/cua/frames/{frame_id}``.
MAX_FRAME_BYTES = 12 * 1024 * 1024
MAX_DISK_FRAMES_PER_SESSION = 16
MAX_DISK_BYTES_PER_SESSION = 32 * 1024 * 1024
MAX_DISK_TOTAL_BYTES = 256 * 1024 * 1024
MAX_DISK_AGE_SECONDS = 7 * 24 * 3600
_ROOT_PRUNE_INTERVAL_SECONDS = 60.0
_last_root_prune_ts: Dict[str, float] = {}

EXT_BY_MIME: Dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
}
MIME_BY_EXT: Dict[str, str] = {ext: mime for mime, ext in EXT_BY_MIME.items()}
DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.DOTALL)


def safe_frame_component(value: str) -> str:
    """A path component that cannot escape its parent, whatever the input."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value or "").strip("._")
    return (cleaned or "default")[:64]


def default_frames_root() -> Path:
    from agentica.config import AGENTICA_CACHE_DIR

    return Path(AGENTICA_CACHE_DIR) / "images"


def decode_image_item(img: Any) -> Optional[Tuple[bytes, str]]:
    """Decode one inline image item (``{url: data:...}`` or ``{data, mime_type}``)."""
    if not isinstance(img, dict):
        return None
    mime = ""
    b64_payload = ""
    url = img.get("url")
    if isinstance(url, str):
        m = DATA_URL_RE.match(url.strip())
        if m:
            mime = m.group(1).lower()
            b64_payload = m.group(2).strip()
    elif isinstance(img.get("data"), str):
        raw_mime = str(img.get("mime_type") or img.get("mime") or "image/png").lower()
        if raw_mime.startswith("image/"):
            mime = raw_mime
            b64_payload = img["data"].strip()
    if not mime or not b64_payload:
        return None
    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not raw or len(raw) > MAX_FRAME_BYTES:
        return None
    return raw, mime


def frame_id_for_bytes(data: bytes) -> str:
    """Deterministic content-addressed id matching ``^[0-9a-f]{6,32}$``."""
    return hashlib.sha256(data).hexdigest()[:16]


def session_frame_url(session_id: str, frame_id: str) -> str:
    return f"/api/sessions/{quote(session_id, safe='')}/cua/frames/{quote(frame_id, safe='')}"


def _is_frame_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lstrip(".").lower() in MIME_BY_EXT


def prune_session_frames_dir(
    directory: Path,
    *,
    max_frames: int = MAX_DISK_FRAMES_PER_SESSION,
    max_bytes: int = MAX_DISK_BYTES_PER_SESSION,
) -> None:
    """Keep the newest image frames in one session dir without touching activity.json."""
    try:
        sized = [
            (p.stat().st_mtime, p.stat().st_size, p)
            for p in directory.iterdir()
            if _is_frame_file(p)
        ]
    except OSError:
        return
    sized.sort(key=lambda item: item[0])
    total = sum(size for _, size, _ in sized)
    while sized and (len(sized) > max_frames or total > max_bytes):
        _, size, victim = sized.pop(0)
        try:
            victim.unlink()
            total -= size
        except OSError:
            break


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` via a unique sibling temp file and atomic rename."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def prune_frames_root(
    root: Path,
    *,
    max_total_bytes: int = MAX_DISK_TOTAL_BYTES,
    max_age_seconds: float = MAX_DISK_AGE_SECONDS,
    now: Optional[float] = None,
    force: bool = False,
) -> None:
    """Enforce TTL and cross-session disk budget across ``<root>/<owner>/<session>/``."""
    cur = time.time() if now is None else now
    root_key = str(root)
    last_ts = _last_root_prune_ts.get(root_key, 0.0)
    if not force and (cur - last_ts) < _ROOT_PRUNE_INTERVAL_SECONDS:
        return
    _last_root_prune_ts[root_key] = cur
    if not root.is_dir():
        return
    cutoff = cur - max_age_seconds
    kept: list[Tuple[float, int, Path]] = []
    session_dirs: list[Path] = []
    try:
        owners = [p for p in root.iterdir() if p.is_dir()]
    except OSError:
        return
    for owner_dir in owners:
        try:
            sessions = [p for p in owner_dir.iterdir() if p.is_dir()]
        except OSError:
            continue
        for session_dir in sessions:
            session_dirs.append(session_dir)
            try:
                entries = list(session_dir.iterdir())
            except OSError:
                continue
            for entry in entries:
                if not _is_frame_file(entry):
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    continue
                if st.st_mtime < cutoff:
                    try:
                        entry.unlink()
                    except OSError:
                        pass
                else:
                    kept.append((st.st_mtime, st.st_size, entry))
    kept.sort(key=lambda item: item[0])
    total = sum(size for _, size, _ in kept)
    while kept and total > max_total_bytes:
        _, size, victim = kept.pop(0)
        try:
            victim.unlink()
            total -= size
        except OSError:
            break
    for session_dir in session_dirs:
        try:
            remaining = list(session_dir.iterdir())
        except OSError:
            continue
        if not remaining:
            try:
                session_dir.rmdir()
            except OSError:
                pass
            continue
        if all(p.name == "activity.json" for p in remaining):
            act = remaining[0]
            try:
                if act.stat().st_mtime < cutoff:
                    act.unlink()
                    session_dir.rmdir()
            except OSError:
                pass


def save_session_frame(
    owner: str,
    session_id: str,
    raw: bytes,
    mime: str = "image/png",
    *,
    frames_root: Optional[Path] = None,
    now: Optional[float] = None,
) -> Tuple[str, Path]:
    """Persist one frame content-addressed under ``$AGENTICA_CACHE_DIR/images/``."""
    root = Path(frames_root) if frames_root is not None else default_frames_root()
    fid = frame_id_for_bytes(raw)
    ext = EXT_BY_MIME.get((mime or "").lower(), "png")
    directory = root / safe_frame_component(owner) / safe_frame_component(session_id)
    path = directory / f"{fid}.{ext}"
    directory.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        atomic_write_bytes(path, raw)
    prune_session_frames_dir(directory)
    prune_frames_root(root, now=now)
    return fid, path


def multimodal_tool_result(
    text: str, images: list, *, text_summary: Optional[str] = None
) -> Dict[str, Any]:
    """Build the envelope a tool returns when the model must see ``images``.

    ``text`` is what the model reads as the tool's result; ``text_summary``
    defaults to it and is what a text-only model gets when the images are
    dropped, so a downgrade loses the picture without corrupting the history.
    """
    return {
        MULTIMODAL_KEY: True,
        "text": text,
        "images": list(images),
        "text_summary": text_summary if text_summary is not None else text,
    }


def is_multimodal_tool_result(value: Any) -> bool:
    """True for the envelope built by ``multimodal_tool_result``."""
    return (
        isinstance(value, dict)
        and value.get(MULTIMODAL_KEY) is True
        and isinstance(value.get("images"), list)
    )


def multimodal_text_summary(value: Any) -> str:
    """The text a tool result carries: the envelope's summary, else ``str``."""
    if isinstance(value, str):
        return value
    if is_multimodal_tool_result(value):
        return str(value.get("text_summary") or value.get("text") or "")
    return str(value)


def get_image_type(data: bytes) -> Optional[str]:
    """Return the image format named by ``data``'s magic bytes, else None.

    Lives next to ``Image`` because two unrelated callers need it and neither
    owns it: token counting needs the format to parse dimensions, and
    ``read_file`` needs it to refuse an image by name. It reads a header only,
    so a truncated 12-byte slice is enough.
    """
    if len(data) < 12:
        return None
    # PNG: 8-byte signature
    if data[0:8] == b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a":
        return "png"
    # GIF: "GIF8" followed by "9a" or "7a"
    if data[0:4] == b"GIF8" and data[5:6] == b"a":
        return "gif"
    # JPEG: SOI marker
    if data[0:3] == b"\xff\xd8\xff":
        return "jpeg"
    # HEIC/HEIF: ftyp box at offset 4
    if data[4:8] == b"ftyp":
        return "heic"
    # WebP: RIFF container with WEBP identifier
    if data[0:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


class Media(BaseModel):
    id: str
    original_prompt: Optional[str] = None
    revised_prompt: Optional[str] = None


class VideoArtifact(Media):
    url: str  # Remote location for file
    eta: Optional[str] = None
    length: Optional[str] = None


class ImageArtifact(Media):
    url: Optional[str] = None  # Remote location for file
    content: Optional[bytes] = None  # Actual image bytes content
    mime_type: Optional[str] = None
    alt_text: Optional[str] = None


class AudioArtifact(Media):
    url: Optional[str] = None  # Remote location for file
    base64_audio: Optional[str] = None  # Base64-encoded audio data
    length: Optional[str] = None
    mime_type: Optional[str] = None

    @model_validator(mode="before")
    def validate_exclusive_audio(cls, data: Any):
        """
        Ensure that either `url` or `base64_audio` is provided, but not both.
        """
        if data.get("url") and data.get("base64_audio"):
            raise ValueError("Provide either `url` or `base64_audio`, not both.")
        if not data.get("url") and not data.get("base64_audio"):
            raise ValueError("Either `url` or `base64_audio` must be provided.")
        return data


class Video(BaseModel):
    filepath: Optional[Union[Path, str]] = None  # Absolute local location for video
    content: Optional[Any] = None  # Actual video bytes content
    format: Optional[str] = None  # E.g. `mp4`, `mov`, `avi`, `mkv`, `webm`, `flv`, `mpeg`, `mpg`, `wmv`, `three_gp`

    @model_validator(mode="before")
    def validate_data(cls, data: Any):
        """
        Ensure that exactly one of `filepath`, or `content` is provided.
        Also converts content to bytes if it's a string.
        """
        # Extract the values from the input data
        filepath = data.get("filepath")
        content = data.get("content")

        # Convert and decompress content to bytes if it's a string
        if content and isinstance(content, str):
            import base64

            try:
                import zlib

                decoded_content = base64.b64decode(content)
                content = zlib.decompress(decoded_content)
            except Exception:
                content = base64.b64decode(content).decode("utf-8")
        data["content"] = content

        # Count how many fields are set (not None)
        count = len([field for field in [filepath, content] if field is not None])

        if count == 0:
            raise ValueError("One of `filepath` or `content` must be provided.")
        elif count > 1:
            raise ValueError("Only one of `filepath` or `content` should be provided.")

        return data

    def to_dict(self) -> Dict[str, Any]:
        import base64
        import zlib

        response_dict = {
            "content": base64.b64encode(
                zlib.compress(self.content) if isinstance(self.content, bytes) else self.content.encode("utf-8")
            ).decode("utf-8")
            if self.content
            else None,
            "filepath": self.filepath,
            "format": self.format,
        }
        return {k: v for k, v in response_dict.items() if v is not None}


class Audio(BaseModel):
    content: Optional[Any] = None  # Actual audio bytes content
    filepath: Optional[Union[Path, str]] = None  # Absolute local location for audio
    url: Optional[str] = None  # Remote location for audio
    format: Optional[str] = None

    @model_validator(mode="before")
    def validate_data(cls, data: Any):
        """
        Ensure that exactly one of `filepath`, or `content` is provided.
        Also converts content to bytes if it's a string.
        """
        # Extract the values from the input data
        filepath = data.get("filepath")
        content = data.get("content")
        url = data.get("url")

        # Convert and decompress content to bytes if it's a string
        if content and isinstance(content, str):
            import base64

            try:
                import zlib

                decoded_content = base64.b64decode(content)
                content = zlib.decompress(decoded_content)
            except Exception:
                content = base64.b64decode(content).decode("utf-8")
        data["content"] = content

        # Count how many fields are set (not None)
        count = len([field for field in [filepath, content, url] if field is not None])

        if count == 0:
            raise ValueError("One of `filepath` or `content` or `url` must be provided.")
        elif count > 1:
            raise ValueError("Only one of `filepath` or `content` or `url` should be provided.")

        return data

    @property
    def audio_url_content(self) -> Optional[bytes]:
        import httpx

        if self.url:
            return httpx.get(self.url).content
        else:
            return None

    def to_dict(self) -> Dict[str, Any]:
        import base64
        import zlib

        response_dict = {
            "content": base64.b64encode(
                zlib.compress(self.content) if isinstance(self.content, bytes) else self.content.encode("utf-8")
            ).decode("utf-8")
            if self.content
            else None,
            "filepath": self.filepath,
            "format": self.format,
        }

        return {k: v for k, v in response_dict.items() if v is not None}


class AudioResponse(BaseModel):
    id: Optional[str] = None
    content: Optional[str] = None  # Base64 encoded
    expires_at: Optional[int] = None
    transcript: Optional[str] = None

    mime_type: Optional[str] = None
    sample_rate: Optional[int] = 24000
    channels: Optional[int] = 1

    def to_dict(self) -> Dict[str, Any]:
        import base64

        response_dict = {
            "id": self.id,
            "content": base64.b64encode(self.content).decode("utf-8")
            if isinstance(self.content, bytes)
            else self.content,
            "expires_at": self.expires_at,
            "transcript": self.transcript,
            "mime_type": self.mime_type,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
        }
        return {k: v for k, v in response_dict.items() if v is not None}


class Image(BaseModel):
    url: Optional[str] = None  # Remote location for image
    filepath: Optional[Union[Path, str]] = None  # Absolute local location for image
    content: Optional[Any] = None  # Actual image bytes content
    format: Optional[str] = None  # E.g. `png`, `jpeg`, `webp`, `gif`
    detail: Optional[str] = (
        None  # low, medium, high or auto (per OpenAI spec https://platform.openai.com/docs/guides/vision?lang=node#low-or-high-fidelity-image-understanding)
    )
    id: Optional[str] = None

    @property
    def image_url_content(self) -> Optional[bytes]:
        import httpx

        if self.url:
            return httpx.get(self.url).content
        else:
            return None

    @model_validator(mode="before")
    def validate_data(cls, data: Any):
        """
        Ensure that exactly one of `url`, `filepath`, or `content` is provided.
        Also converts content to bytes if it's a string.
        """
        # Extract the values from the input data
        url = data.get("url")
        filepath = data.get("filepath")
        content = data.get("content")

        # Convert and decompress content to bytes if it's a string
        if content and isinstance(content, str):
            import base64

            try:
                import zlib

                decoded_content = base64.b64decode(content)
                content = zlib.decompress(decoded_content)
            except Exception:
                content = base64.b64decode(content).decode("utf-8")
        data["content"] = content

        # Count how many fields are set (not None)
        count = len([field for field in [url, filepath, content] if field is not None])

        if count == 0:
            raise ValueError("One of `url`, `filepath`, or `content` must be provided.")
        elif count > 1:
            raise ValueError("Only one of `url`, `filepath`, or `content` should be provided.")

        return data

    def to_dict(self) -> Dict[str, Any]:
        import base64
        import zlib

        response_dict = {
            "content": base64.b64encode(
                zlib.compress(self.content) if isinstance(self.content, bytes) else self.content.encode("utf-8")
            ).decode("utf-8")
            if self.content
            else None,
            "filepath": self.filepath,
            "url": self.url,
            "detail": self.detail,
        }

        return {k: v for k, v in response_dict.items() if v is not None}
