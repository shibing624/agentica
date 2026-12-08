# -*- coding: utf-8 -*-
"""Tests for shared CLI/Gateway runtime_spec builders and lightweight CLI arg parsing."""

import subprocess
import sys

from agentica.agent.runtime_spec import (
    build_fallback_models,
    build_product_agent_configs,
    build_sibling_model,
    resolve_builtin_memory,
    resolve_compact_token_limit,
    resolve_compression_flags,
    resolve_sandbox_settings,
)


def test_resolve_compression_and_compact_limit_precedence():
    settings = {"enable_evict": False, "enable_auto_compact": False, "compact_token_limit": 50000}
    getter = lambda k, d=None: settings.get(k, d)

    assert resolve_compression_flags({}, get_setting_fn=getter) == (False, False)
    assert resolve_compression_flags({"enable_evict": True}, get_setting_fn=getter) == (True, False)
    assert resolve_compact_token_limit({}, profile={"compact_token_limit": 80000}, get_setting_fn=getter) == 80000
    assert resolve_compact_token_limit({"compact_token_limit": 30000}, profile={"compact_token_limit": 80000}, get_setting_fn=getter) == 30000


def test_resolve_sandbox_settings_degrades_invalid_when_checked():
    bad_getter = lambda k, d=None: {"sandbox": "bogus-mode", "sandbox_network_access": True}.get(k, d)
    assert resolve_sandbox_settings({}, get_setting_fn=bad_getter, check_os_support=True) == ("off", False)
    assert resolve_sandbox_settings({"sandbox": "workspace-write"}, get_setting_fn=bad_getter, check_os_support=False) == ("workspace-write", True)


def test_build_product_agent_configs_matches_shared_defaults():
    tcfg, mcfg, ecfg = build_product_agent_configs(
        permission_mode="auto",
        enable_evict=True,
        enable_auto_compact=False,
        compact_token_limit=64000,
        auto_extract_memory=False,
        enable_skill_upgrade=True,
        skill_upgrade_mode="draft",
    )
    assert tcfg.permission_mode == "auto"
    assert tcfg.enable_evict is True
    assert tcfg.enable_auto_compact is False
    assert tcfg.compact_token_limit == 64000
    assert mcfg.auto_extract_memory is False
    assert mcfg.extract_every_n_turns == 10
    assert ecfg.judge_every_n_turns == 10
    assert ecfg.skill_upgrade is not None
    assert ecfg.skill_upgrade.mode == "draft"


def test_resolve_builtin_memory_defaults_and_string_coercion():
    assert resolve_builtin_memory(get_setting_fn=lambda k, d=None: d) is True
    assert resolve_builtin_memory(get_setting_fn=lambda k, d=None: None) is True
    assert resolve_builtin_memory(get_setting_fn=lambda k, d=None: False) is False
    for raw in ("false", "FALSE", "0", "no", "off", "  Off ", ""):
        assert resolve_builtin_memory(get_setting_fn=lambda k, d=None, v=raw: v) is False
    for raw in ("true", "TRUE", "1", "yes", "on"):
        assert resolve_builtin_memory(get_setting_fn=lambda k, d=None, v=raw: v) is True
    assert resolve_builtin_memory(get_setting_fn=lambda k, d=None: "bogus") is True


def test_build_product_agent_configs_disables_builtin_memory_without_dropping_session_recall():
    _tcfg, mcfg, _ecfg = build_product_agent_configs(
        permission_mode="auto",
        enable_evict=True,
        enable_auto_compact=True,
        compact_token_limit=None,
        auto_extract_memory=True,
        builtin_memory=False,
    )
    assert mcfg.auto_archive is False
    assert mcfg.auto_extract_memory is False
    assert mcfg.load_workspace_memory is False
    assert mcfg.recall_memories is False
    assert mcfg.load_workspace_context is True
    assert mcfg.recall_sessions is True
    assert mcfg.track_intents is True


def test_build_sibling_and_fallback_models():
    calls = []

    def fake_factory(*args, **kw):
        if args:
            item = {"model_provider": args[0], "model_name": args[1], **kw}
        else:
            item = dict(kw)
        calls.append(item)
        return item

    cfg = {
        "model_provider": "openai",
        "base_url": "https://main.example/v1",
        "api_key": "sk-main",
        "auxiliary_model_name": "gpt-4o-mini",
        "fallback_models": [
            {"model_provider": "deepseek", "model_name": "deepseek-chat", "extra_body": {"k": 1}},
            {"model_provider": "", "model_name": "skip-when-required"},
        ],
    }

    sib_inherit = build_sibling_model(
        cfg, "auxiliary", model_factory=fake_factory, inherit_endpoint_when_same_provider=True
    )
    assert sib_inherit["base_url"] == "https://main.example/v1"
    assert sib_inherit["api_key"] == "sk-main"

    sib_no_inherit = build_sibling_model(
        cfg, "auxiliary", model_factory=fake_factory, inherit_endpoint_when_same_provider=False
    )
    assert sib_no_inherit["base_url"] is None
    assert sib_no_inherit["api_key"] is None

    fbs = build_fallback_models(
        cfg,
        model_factory=fake_factory,
        require_provider=True,
        coerce_dicts=True,
        positional_provider_name=True,
    )
    assert len(fbs) == 1
    assert fbs[0]["model_provider"] == "deepseek"
    assert fbs[0]["extra_body"] == {"k": 1}


def test_cli_args_parse_stays_lightweight_without_rich_or_compression():
    script = """
import sys
from agentica.cli.args import parse_args
sys.argv = ['agentica', '--query', 'hi']
args = parse_args()
assert args.query == 'hi'
heavy = [m for m in ('rich.console', 'tiktoken', 'agentica.compression.manager', 'agentica.experience') if m in sys.modules]
assert not heavy, f"Unexpected heavy imports: {heavy}"
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        text=True, capture_output=True, check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
