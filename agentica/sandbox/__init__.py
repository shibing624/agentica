# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Consolidated agentica.sandbox package (SDK v2 Phase 3B).

Single semantic home for:
- ``SandboxPolicy`` (consolidating ``SandboxConfig``)
- Command safety classification (``check_command_safety``, ``is_read_only_command``, ...)
- Secret redaction (``redact_sensitive_text``)
- OS-level sandbox helpers (``sandbox_command``, ``is_os_sandbox_available``, ...)
"""

from agentica.sandbox.policy import (
    DEFAULT_BLOCKED_COMMANDS,
    DEFAULT_BLOCKED_PATHS,
    OSSandboxPolicy,
    SandboxConfig,
    SandboxPolicy,
    describe_policy,
    is_os_sandbox_available,
    protected_repo_roots,
    repository_paths,
    reset_availability_probe,
    resolve_policy_paths,
    resolve_shell_executable,
    sandbox_command,
    seatbelt_profile,
    unsupported_reason,
    wrap_command,
    writable_temp_roots,
)
from agentica.security.redact import redact_sensitive_text
from agentica.tools.safety import (
    check_command_safety,
    command_controls_desktop,
    command_matches_blocked,
    is_catastrophic,
    is_read_only_command,
    split_compound_command,
)

__all__ = [
    # Policy & config
    "SandboxPolicy",
    "SandboxConfig",
    "OSSandboxPolicy",
    "DEFAULT_BLOCKED_PATHS",
    "DEFAULT_BLOCKED_COMMANDS",
    # Command safety
    "check_command_safety",
    "is_read_only_command",
    "is_catastrophic",
    "command_matches_blocked",
    "split_compound_command",
    "command_controls_desktop",
    # Redaction
    "redact_sensitive_text",
    # OS sandbox helpers
    "sandbox_command",
    "is_os_sandbox_available",
    "unsupported_reason",
    "reset_availability_probe",
    "wrap_command",
    "resolve_policy_paths",
    "protected_repo_roots",
    "seatbelt_profile",
    "describe_policy",
    "writable_temp_roots",
    "repository_paths",
    "resolve_shell_executable",
]
