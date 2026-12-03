# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Optional fast JSON wrapper (orjson when available, stdlib json fallback).
"""
from __future__ import annotations

import json
from typing import Any, Callable, Optional, Union

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def loads(data: Union[str, bytes, bytearray, memoryview]) -> Any:
    """Decode JSON string/bytes using orjson when available."""
    if _orjson is not None:
        return _orjson.loads(data)
    if isinstance(data, (bytes, bytearray, memoryview)):
        data = bytes(data).decode("utf-8", errors="replace")
    return json.loads(data)


def dumps(
    obj: Any,
    *,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    default: Optional[Callable[[Any], Any]] = None,
) -> str:
    """Encode Python object to JSON str using orjson when available."""
    if _orjson is not None and not ensure_ascii:
        option = _orjson.OPT_SORT_KEYS if sort_keys else 0
        try:
            return _orjson.dumps(obj, option=option, default=default).decode("utf-8")
        except TypeError:
            # orjson rejects non-str dict keys and >64-bit ints; fall back cleanly.
            pass
    return json.dumps(obj, ensure_ascii=ensure_ascii, sort_keys=sort_keys, default=default)
