"""One context window for both surfaces.

The CLI and the gateway used to read different environment variables and apply
different precedence, so one session could run with two windows — and both the
skills catalog (a cached system-prompt prefix) and the compression threshold
follow that number.
"""
import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")

from agentica.cli.setup import resolve_named_profile_config
from agentica.config.context_window import resolve_context_window
from agentica_gateway.services.agent_service.types import _profile_model_config

_PROFILE = {
    "model_provider": "openai",
    "model_name": "gpt-4o-mini",
    "base_url": "https://api.example.com/v1",
    "api_key": "sk-test",
}
_ENVS = ("AGENTICA_MODEL_NAME", "AGENTICA_MODEL_MAX_CONTEXT_SIZE", "AGENTICA_CONTEXT_WINDOW")


@pytest.mark.parametrize(
    "env, profile_window, expected",
    [
        ({}, None, None),
        ({}, 300_000, 300_000),
        ({"AGENTICA_CONTEXT_WINDOW": "64000"}, None, 64_000),
        # The profile wins over the shared fallback, as it always did.
        ({"AGENTICA_CONTEXT_WINDOW": "64000"}, 300_000, 300_000),
        # A one-off model for this run: the profile's tuning was written for
        # another model and must not carry over.
        ({"AGENTICA_MODEL_NAME": "other-model"}, 300_000, None),
        (
            {"AGENTICA_MODEL_NAME": "other-model", "AGENTICA_MODEL_MAX_CONTEXT_SIZE": "200000"},
            300_000,
            200_000,
        ),
        (
            {"AGENTICA_MODEL_NAME": "other-model", "AGENTICA_MODEL_MAX_CONTEXT_SIZE": "nope"},
            300_000,
            None,
        ),
    ],
)
def test_cli_and_gateway_resolve_the_same_window(monkeypatch, env, profile_window, expected):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    profile = dict(_PROFILE)
    if profile_window is not None:
        profile["context_window"] = profile_window
    monkeypatch.setattr("agentica.cli.setup.get_profile", lambda name: profile)

    assert resolve_context_window(profile) == expected
    assert resolve_named_profile_config("default")["context_window"] == expected
    # The gateway's flat config keeps an int; 0 means "let the model use its
    # own catalog value", the same thing ``None`` means on the CLI.
    assert _profile_model_config("default", profile)["context_window"] == (expected or 0)