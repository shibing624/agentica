# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Canonical session id format shared by CLI, Gateway, IM and Web.

Every new session mints ``s_<8 base36 random><base36 ms timestamp>`` — the same
shape Web's ``uid()`` (``web/src/lib/format.ts``) already produced — so a
session id looks the same wherever it appears (CLI header, Web trace page,
``agentica resume <id>``) instead of mixing ``s_...`` with raw uuid4 strings.

Legacy ids (uuid4, IM ``agent:...``, ``scheduled_...``) keep working: resume
and lookup resolve by filename prefix, not by a format check, so nothing on
disk needs to be renamed.
"""

from __future__ import annotations

import secrets
import time
from typing import Optional

SESSION_ID_PREFIX = "s_"
_RANDOM_CHARS = 8
_BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def _to_base36(value: int) -> str:
    if value <= 0:
        return "0"
    digits = []
    while value:
        value, rem = divmod(value, 36)
        digits.append(_BASE36[rem])
    return "".join(reversed(digits))


def new_session_id(now_ms: Optional[int] = None) -> str:
    """Mint a new canonical session id: ``s_<rand8><ts36>``.

    ``now_ms`` is injectable for tests; production always reads the clock.
    """
    ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    rand = "".join(secrets.choice(_BASE36) for _ in range(_RANDOM_CHARS))
    return f"{SESSION_ID_PREFIX}{rand}{_to_base36(ms)}"
