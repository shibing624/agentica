# -*- coding: utf-8 -*-
"""Tests for agentica.utils.fast_json (orjson + stdlib fallback)."""

import json
import pytest

from agentica.utils import fast_json


def test_loads_str_and_bytes():
    payload = {"msg": "你好世界", "nums": [1, 2, 3], "ok": True}
    raw_str = json.dumps(payload, ensure_ascii=False)
    assert fast_json.loads(raw_str) == payload
    assert fast_json.loads(raw_str.encode("utf-8")) == payload


def test_loads_invalid_raises_json_decode_error():
    with pytest.raises((json.JSONDecodeError, ValueError)):
        fast_json.loads("{bad json")


def test_dumps_unicode_sort_keys_and_fallbacks():
    obj = {"b": "中文", "a": 1}
    dumped = fast_json.dumps(obj, ensure_ascii=False, sort_keys=True)
    assert dumped.index('"a"') < dumped.index('"b"')
    assert "中文" in dumped

    # ensure_ascii=True escapes non-ASCII via stdlib json
    ascii_dumped = fast_json.dumps(obj, ensure_ascii=True)
    assert "\\u4e2d\\u6587" in ascii_dumped

    # >64-bit integer and non-str dict keys fall back cleanly to stdlib json
    huge = {"big": 10**30}
    assert json.loads(fast_json.dumps(huge)) == huge

    non_str_key = {1: "one"}
    assert fast_json.dumps(non_str_key) == '{"1": "one"}'
