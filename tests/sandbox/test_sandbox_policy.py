# -*- coding: utf-8 -*-
"""Tests for consolidated agentica.sandbox package (SandboxPolicy, safety, redaction, os_sandbox)."""

from __future__ import annotations

import pytest

from agentica.agent.config import SandboxConfig
from agentica.sandbox import (
    OSSandboxPolicy,
    SandboxPolicy,
    check_command_safety,
    is_catastrophic,
    is_os_sandbox_available,
    is_read_only_command,
    redact_sensitive_text,
    sandbox_command,
    unsupported_reason,
)


def test_sandbox_policy_defaults_and_validation():
    policy = SandboxPolicy()
    assert policy.enabled is False
    assert policy.writable_dirs == []
    assert ".ssh" in policy.blocked_paths
    assert "rm -rf /" in policy.blocked_commands
    assert policy.allowed_commands is None
    assert policy.max_execution_time == 300
    assert policy.os_sandbox is False
    assert policy.network_access is False

    with pytest.raises(ValueError, match="max_execution_time"):
        SandboxPolicy(max_execution_time=0)

    with pytest.raises(ValueError, match="max_execution_time"):
        SandboxPolicy(max_execution_time=-5)


def test_sandbox_policy_round_trip_and_defensive_copies(tmp_path):
    original = SandboxPolicy(
        enabled=True,
        writable_dirs=[str(tmp_path)],
        blocked_paths=[".ssh", ".env"],
        blocked_commands=["rm -rf /", "mkfs"],
        allowed_commands=["pytest", "git"],
        max_execution_time=90,
        os_sandbox=True,
        network_access=True,
    )

    cfg = original.to_sandbox_config()
    assert isinstance(cfg, SandboxConfig)
    assert cfg.enabled is True
    assert cfg.writable_dirs == [str(tmp_path)]
    assert cfg.blocked_paths == [".ssh", ".env"]
    assert cfg.blocked_commands == ["rm -rf /", "mkfs"]
    assert cfg.allowed_commands == ["pytest", "git"]
    assert cfg.max_execution_time == 90
    assert cfg.os_sandbox is True
    assert cfg.network_access is True

    # Defensive copy check: mutating cfg must not mutate original
    cfg.writable_dirs.append("/other")
    assert original.writable_dirs == [str(tmp_path)]

    restored = SandboxPolicy.from_sandbox_config(cfg)
    assert restored.enabled is True
    assert restored.writable_dirs == [str(tmp_path), "/other"]
    assert restored.allowed_commands == ["pytest", "git"]
    assert restored.max_execution_time == 90
    assert restored.os_sandbox is True
    assert restored.network_access is True

    # Mutating restored must not mutate cfg
    restored.blocked_paths.append(".aws")
    assert ".aws" not in cfg.blocked_paths

    with pytest.raises(TypeError, match="SandboxConfig"):
        SandboxPolicy.from_sandbox_config({"enabled": True})  # type: ignore[arg-type]


def test_sandbox_policy_convenience_constructors(tmp_path):
    ws = SandboxPolicy.workspace_write([str(tmp_path)], os_sandbox=True, network_access=False)
    assert ws.enabled is True
    assert ws.writable_dirs == [str(tmp_path)]
    assert ws.os_sandbox is True
    assert ws.network_access is False

    ro = SandboxPolicy.read_only(os_sandbox=False)
    assert ro.enabled is True
    assert ro.writable_dirs == []
    assert ro.os_sandbox is False


def test_sandbox_command_wrapping_darwin_and_linux(tmp_path):
    policy = SandboxPolicy.workspace_write([str(tmp_path)], network_access=False)

    darwin_argv = sandbox_command("echo hi", policy, platform="darwin")
    assert darwin_argv[0] == "sandbox-exec"
    assert darwin_argv[-2:] == ["-c", "echo hi"]

    linux_argv = sandbox_command("echo hi", policy, platform="linux")
    assert linux_argv[0] == "bwrap"
    assert "--unshare-net" in linux_argv
    assert linux_argv[-2:] == ["-c", "echo hi"]

    # Also accepts SandboxConfig and low-level OSSandboxPolicy
    cfg_argv = sandbox_command("ls", policy.to_sandbox_config(), platform="darwin")
    assert cfg_argv[0] == "sandbox-exec"

    os_pol = OSSandboxPolicy(
        writable_roots=(str(tmp_path),),
        read_only_paths=(),
        blocked_components=(".ssh",),
        network_access=True,
    )
    os_argv = sandbox_command("ls", os_pol, platform="linux")
    assert os_argv[0] == "bwrap"
    assert "--unshare-net" not in os_argv

    with pytest.raises(TypeError):
        sandbox_command("ls", "invalid")  # type: ignore[arg-type]


def test_is_os_sandbox_available_matches_unsupported_reason():
    assert is_os_sandbox_available() == (unsupported_reason() is None)


def test_check_command_safety_and_is_read_only():
    safe = check_command_safety("git status")
    assert safe["action"] == "allow"

    dangerous = check_command_safety("rm -rf /")
    assert dangerous["action"] == "block"
    assert is_catastrophic(dangerous) is True

    compound = check_command_safety("echo ok && rm -rf /")
    assert compound["action"] == "block"

    ro_ok, reason = is_read_only_command("git diff HEAD")
    assert ro_ok is True
    assert reason == ""

    ro_no, reason = is_read_only_command("git commit -m 'test'")
    assert ro_no is False
    assert reason


def test_redact_sensitive_text():
    fake_key = "sk-" + "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6"
    raw = f"Authorization: Bearer {fake_key}"
    redacted = redact_sensitive_text(raw)
    assert fake_key not in redacted
    assert "REDACTED" in redacted or "***" in redacted
