# -*- coding: utf-8 -*-
"""Voice recordings survive a reload: stored by hash, named by a message marker."""
import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")

from agentica_gateway.services import chat_audio

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(chat_audio, "AGENTICA_HOME", str(tmp_path))


def test_save_is_content_addressed_and_resolvable():
    name = chat_audio.save(WAV, "wav")
    assert name == chat_audio.save(WAV, "wav")
    assert name.endswith(".wav")
    assert chat_audio.resolve(name).read_bytes() == WAV
    assert chat_audio.save(WAV, "mp3").endswith(".mp3")


@pytest.mark.parametrize("name", ["../x.wav", "a" * 64 + ".exe", "a" * 63 + ".wav", "", "a" * 64 + ".wav"])
def test_resolve_rejects_malformed_or_missing_names(name):
    assert chat_audio.resolve(name) is None
