# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Consolidated SandboxPolicy and OS-sandbox helpers (SDK v2 Phase 3B).

``SandboxPolicy`` is the canonical high-level configuration for filesystem and
command-execution boundaries, cleanly consolidating ``SandboxConfig`` with
round-trip conversion (``to_sandbox_config()`` / ``from_sandbox_config()``) and
direct OS-sandbox command wrapping (``sandbox_command()`` / ``is_os_sandbox_available()``).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple, Union

from agentica.agent.config import SandboxConfig
from agentica.tools.os_sandbox import (
    SandboxPolicy as OSSandboxPolicy,
    describe_policy,
    protected_repo_roots,
    repository_paths,
    reset_availability_probe,
    resolve_policy_paths,
    resolve_shell_executable,
    seatbelt_profile,
    unsupported_reason,
    wrap_command,
    writable_temp_roots,
)

DEFAULT_BLOCKED_PATHS: Tuple[str, ...] = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".config/gcloud",
    ".env",
    ".netrc",
    "id_rsa",
    "id_ed25519",
)

DEFAULT_BLOCKED_COMMANDS: Tuple[str, ...] = (
    "rm -rf /",
    "rm -rf /*",
    "mkfs",
    "dd if=",
    ":(){ :|:& };:",
    "chmod -R 777 /",
    "> /dev/sda",
    "curl|sh",
    "curl |sh",
    "wget|sh",
    "wget |sh",
)


@dataclass
class SandboxPolicy:
    """High-level filesystem and command-execution sandbox policy.

    Consolidates ``SandboxConfig`` under the semantic ``agentica.sandbox``
    package while maintaining lossless conversion to/from ``SandboxConfig``.
    """

    enabled: bool = False
    writable_dirs: List[str] = field(default_factory=list)
    blocked_paths: List[str] = field(default_factory=lambda: list(DEFAULT_BLOCKED_PATHS))
    blocked_commands: List[str] = field(default_factory=lambda: list(DEFAULT_BLOCKED_COMMANDS))
    allowed_commands: Optional[List[str]] = None
    max_execution_time: int = 300
    os_sandbox: bool = False
    network_access: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.max_execution_time, int) or self.max_execution_time <= 0:
            raise ValueError(
                f"max_execution_time must be a positive integer, got {self.max_execution_time!r}"
            )

    def to_sandbox_config(self) -> SandboxConfig:
        """Convert to a legacy ``SandboxConfig`` instance (defensive list copies)."""
        return SandboxConfig(
            enabled=self.enabled,
            writable_dirs=list(self.writable_dirs),
            blocked_paths=list(self.blocked_paths),
            blocked_commands=list(self.blocked_commands),
            allowed_commands=(
                list(self.allowed_commands) if self.allowed_commands is not None else None
            ),
            max_execution_time=self.max_execution_time,
            os_sandbox=self.os_sandbox,
            network_access=self.network_access,
        )

    @classmethod
    def from_sandbox_config(cls, cfg: SandboxConfig) -> "SandboxPolicy":
        """Construct a ``SandboxPolicy`` from an existing ``SandboxConfig``."""
        if isinstance(cfg, cls):
            return cls(
                enabled=cfg.enabled,
                writable_dirs=list(cfg.writable_dirs),
                blocked_paths=list(cfg.blocked_paths),
                blocked_commands=list(cfg.blocked_commands),
                allowed_commands=(
                    list(cfg.allowed_commands) if cfg.allowed_commands is not None else None
                ),
                max_execution_time=cfg.max_execution_time,
                os_sandbox=cfg.os_sandbox,
                network_access=cfg.network_access,
            )
        if not isinstance(cfg, SandboxConfig):
            raise TypeError(f"Expected SandboxConfig, got {type(cfg).__name__}")
        return cls(
            enabled=cfg.enabled,
            writable_dirs=list(cfg.writable_dirs),
            blocked_paths=list(cfg.blocked_paths),
            blocked_commands=list(cfg.blocked_commands),
            allowed_commands=(
                list(cfg.allowed_commands) if cfg.allowed_commands is not None else None
            ),
            max_execution_time=cfg.max_execution_time,
            os_sandbox=cfg.os_sandbox,
            network_access=cfg.network_access,
        )

    @classmethod
    def workspace_write(
        cls,
        writable_dirs: Optional[Iterable[str]] = None,
        *,
        os_sandbox: bool = False,
        network_access: bool = False,
        max_execution_time: int = 300,
    ) -> "SandboxPolicy":
        """Create an enabled policy restricting writes to ``writable_dirs``."""
        return cls(
            enabled=True,
            writable_dirs=list(writable_dirs or ()),
            os_sandbox=os_sandbox,
            network_access=network_access,
            max_execution_time=max_execution_time,
        )

    @classmethod
    def read_only(
        cls,
        *,
        os_sandbox: bool = False,
        network_access: bool = False,
        max_execution_time: int = 300,
    ) -> "SandboxPolicy":
        """Create an enabled read-only policy with no writable directories."""
        return cls(
            enabled=True,
            writable_dirs=[],
            os_sandbox=os_sandbox,
            network_access=network_access,
            max_execution_time=max_execution_time,
        )

    def to_os_policy(
        self,
        *,
        extra_writable_dirs: Iterable[str] = (),
        read_only_paths: Iterable[str] = (),
        repo_roots: Iterable[str] = (),
    ) -> OSSandboxPolicy:
        """Build a kernel-level ``OSSandboxPolicy`` suitable for ``wrap_command()``."""
        roots: List[str] = []
        for raw in (*self.writable_dirs, *extra_writable_dirs):
            if not raw:
                continue
            real = os.path.realpath(os.path.expanduser(raw))
            if real not in roots:
                roots.append(real)
        ro = tuple(
            os.path.realpath(os.path.expanduser(p)) for p in read_only_paths if p
        )
        protected = tuple(
            os.path.realpath(os.path.expanduser(p)) for p in repo_roots if p
        )
        return OSSandboxPolicy(
            writable_roots=tuple(roots),
            read_only_paths=ro,
            blocked_components=tuple(self.blocked_paths),
            network_access=self.network_access,
            protected_repo_roots=protected,
        )


def is_os_sandbox_available() -> bool:
    """Return True if the host supports OS-level sandboxing (Seatbelt / bwrap)."""
    return unsupported_reason() is None


def sandbox_command(
    command: str,
    policy: Union[SandboxPolicy, OSSandboxPolicy, SandboxConfig],
    *,
    platform: str = sys.platform,
) -> List[str]:
    """Return the argv list to execute ``command`` inside the OS sandbox.

    Accepts a high-level :class:`SandboxPolicy`, legacy :class:`SandboxConfig`,
    or low-level :class:`OSSandboxPolicy`.
    """
    if isinstance(policy, OSSandboxPolicy):
        os_policy = policy
    elif isinstance(policy, SandboxPolicy):
        os_policy = policy.to_os_policy()
    elif isinstance(policy, SandboxConfig):
        os_policy = SandboxPolicy.from_sandbox_config(policy).to_os_policy()
    else:
        raise TypeError(
            f"Expected SandboxPolicy, SandboxConfig, or OSSandboxPolicy, got {type(policy).__name__}"
        )
    return wrap_command(command, os_policy, platform=platform)


__all__ = [
    "DEFAULT_BLOCKED_PATHS",
    "DEFAULT_BLOCKED_COMMANDS",
    "SandboxPolicy",
    "SandboxConfig",
    "OSSandboxPolicy",
    "is_os_sandbox_available",
    "sandbox_command",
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
