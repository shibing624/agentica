# -*- coding: utf-8 -*-
"""Voice recordings received on IM/web turns, kept so Desktop/Web can replay them.

Voice messages from WeChat arrive silk-encoded and are decoded to wav (or passed
through as wav/mp3) during media preparation. Storing each decoded audio once
under ``$AGENTICA_HOME/gateway/chat-audio/<sha256>.<ext>`` and naming it with
``agentica.session.rows.audio_marker`` lets every client replay the original
voice alongside its transcript.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional

from agentica.config import AGENTICA_HOME

_EXT_BY_FMT = {
    "wav": "wav",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "mp3": "mp3",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "ogg": "ogg",
    "audio/ogg": "ogg",
    "m4a": "m4a",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
}
MEDIA_TYPE_BY_EXT = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "m4a": "audio/mp4",
}

_NAME_RE = re.compile(r"^[0-9a-f]{64}\.(wav|mp3|ogg|m4a)$")


def audios_dir() -> Path:
    return Path(AGENTICA_HOME).expanduser() / "gateway" / "chat-audio"


def save(data: bytes, fmt: str = "wav") -> str:
    """Store decoded audio ``data`` content-addressed; returns its file name."""
    ext = _EXT_BY_FMT.get((fmt or "").lower(), "wav")
    name = f"{hashlib.sha256(data).hexdigest()}.{ext}"
    path = audios_dir() / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return name


def resolve(name: str) -> Optional[Path]:
    """The stored audio file for ``name``, or None. Only well-formed names are looked up."""
    if not _NAME_RE.match(name or ""):
        return None
    path = audios_dir() / name
    return path if path.is_file() else None
