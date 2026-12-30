# -*- coding: utf-8 -*-
"""Output path confinement tests for VolcTtsTool."""
from __future__ import annotations

import base64
from unittest.mock import AsyncMock

import pytest

from agentica_contrib_tools.volc_tts_tool import VolcTtsTool


@pytest.mark.asyncio
async def test_volc_tts_confines_to_output_dir_when_configured(tmp_path):
    out_dir = tmp_path / "audio"
    tool = VolcTtsTool(appid="id", access_token="tok", output_dir=out_dir)
    tool.text_to_speech = AsyncMock(
        return_value={
            "success": True,
            "audio_data": base64.b64encode(b"mp3data").decode("ascii"),
        }
    )

    ok = await tool.text_to_speech_file("hello", "sub/out.mp3")
    assert ok["success"] is True
    expected = (out_dir / "sub" / "out.mp3").resolve()
    assert ok["file_path"] == str(expected)
    assert expected.read_bytes() == b"mp3data"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["../escape.mp3", "sub/../../escape.mp3", "", "   "])
async def test_volc_tts_rejects_traversal_and_empty_when_output_dir_set(tmp_path, bad):
    out_dir = tmp_path / "audio"
    tool = VolcTtsTool(appid="id", access_token="tok", output_dir=out_dir)
    tool.text_to_speech = AsyncMock()

    res = await tool.text_to_speech_file("hello", bad)
    assert res["success"] is False
    assert res["file_path"] is None
    tool.text_to_speech.assert_not_awaited()
    assert not (tmp_path / "escape.mp3").exists()


@pytest.mark.asyncio
async def test_volc_tts_rejects_absolute_and_symlink_escape_when_output_dir_set(tmp_path):
    out_dir = tmp_path / "audio"
    out_dir.mkdir()
    outside = tmp_path / "outside.mp3"
    link = out_dir / "link.mp3"
    link.symlink_to(outside)

    tool = VolcTtsTool(appid="id", access_token="tok", output_dir=out_dir)
    tool.text_to_speech = AsyncMock()

    res_abs = await tool.text_to_speech_file("hello", str(outside))
    assert res_abs["success"] is False
    res_link = await tool.text_to_speech_file("hello", "link.mp3")
    assert res_link["success"] is False
    tool.text_to_speech.assert_not_awaited()
    assert not outside.exists()
