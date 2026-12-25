# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: Verification suite for SDK v2 examples under ``examples/``.

Checks every formal ``.py`` example (excluding ``examples/tmp/``) for:
1. Valid Python syntax (``ast.parse``).
2. Only Tier-1 public symbols imported via ``from agentica import ...``.
3. Zero calls to deleted v1 APIs (``print_response*``, ``cli_app``).
4. Zero legacy v1 imports (``OpenAIChat``, ``DeepAgent``, ``agentica.tools.builtin``,
   ``RunConfig``, ``agentica.agent.config.SandboxConfig``).
5. Offline import & construction smoke tests for the canonical SDK v2 examples.
"""
import ast
import asyncio
import importlib.util
from pathlib import Path
from typing import List

import pytest

from agentica.api_registry import PUBLIC_API_ALL


REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples"

ALLOWED_TOP_LEVEL_EXPORTS = set(PUBLIC_API_ALL)

DELETED_CALL_NAMES = {
    "print_response",
    "print_response_stream",
    "print_response_sync",
    "cli_app",
}

FORBIDDEN_IMPORT_MODULES = {
    "agentica.model.openai",
    "agentica.model.openai.chat",
    "agentica.agent.deep",
    "agentica.tools.builtin",
    "agentica.tools.builtin.file_tool",
    "agentica.tools.builtin.execute_tool",
    "agentica.tools.builtin.web_tool",
    "agentica.tools.builtin.todo_tool",
    "agentica.tools.builtin.memory_tool",
    "agentica.tools.builtin.task_tool",
    "agentica.run.config",
}


def _collect_formal_examples() -> List[Path]:
    """Return all formal ``.py`` example files excluding scratch ``tmp/`` directories."""
    files: List[Path] = []
    for path in sorted(EXAMPLES_DIR.rglob("*.py")):
        rel_parts = path.relative_to(EXAMPLES_DIR).parts
        if "tmp" in rel_parts or "__pycache__" in rel_parts:
            continue
        files.append(path)
    return files


FORMAL_EXAMPLES = _collect_formal_examples()


def _example_id(path: Path) -> str:
    return str(path.relative_to(EXAMPLES_DIR))


def _load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_formal_examples_discovered():
    """Sanity check: formal examples list is non-empty and includes the new v2 files."""
    rel_paths = {str(p.relative_to(EXAMPLES_DIR)) for p in FORMAL_EXAMPLES}
    assert len(rel_paths) >= 60
    assert "basic/09_agent_loop_and_iter_run.py" in rel_paths
    assert "agent_patterns/15_middleware_and_di.py" in rel_paths
    assert "agent_patterns/16_presets.py" in rel_paths
    assert "builtin_tools/tmp_demo.py" not in rel_paths


@pytest.mark.parametrize("example_path", FORMAL_EXAMPLES, ids=_example_id)
def test_example_ast_and_v2_hygiene(example_path: Path):
    """Every formal example parses cleanly and uses only valid SDK v2 imports & APIs."""
    source = example_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(example_path))

    bad_top_level: List[str] = []
    bad_legacy_imports: List[str] = []
    bad_calls: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            # 1. Top-level ``from agentica import ...`` must only import Tier-1 symbols
            if mod == "agentica" and node.level == 0:
                for alias in node.names:
                    if alias.name == "*" or alias.name not in ALLOWED_TOP_LEVEL_EXPORTS:
                        bad_top_level.append(f"line {node.lineno}: from agentica import {alias.name}")

            # 2. Legacy v1 module imports are forbidden
            if mod in FORBIDDEN_IMPORT_MODULES or mod.startswith("agentica.tools.builtin."):
                names = ", ".join(a.name for a in node.names)
                bad_legacy_imports.append(f"line {node.lineno}: from {mod} import {names}")

            # 3. SandboxConfig must come from agentica.sandbox, not agentica.agent.config
            if mod == "agentica.agent.config":
                for alias in node.names:
                    if alias.name == "SandboxConfig":
                        bad_legacy_imports.append(
                            f"line {node.lineno}: from agentica.agent.config import SandboxConfig"
                        )

        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in DELETED_CALL_NAMES:
                bad_calls.append(f"line {node.lineno}: .{func.attr}()")
            elif isinstance(func, ast.Name) and func.id in DELETED_CALL_NAMES:
                bad_calls.append(f"line {node.lineno}: {func.id}()")

    assert not bad_top_level, f"Non-Tier-1 top-level imports in {example_path}: {bad_top_level}"
    assert not bad_legacy_imports, f"Legacy v1 imports in {example_path}: {bad_legacy_imports}"
    assert not bad_calls, f"Deleted v1 API calls in {example_path}: {bad_calls}"


def test_smoke_v2_examples_construct_offline(monkeypatch, tmp_path):
    """Canonical SDK v2 examples import and construct Agents cleanly without network calls."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENTICA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AGENTICA_PROJECTS_DIR", str(tmp_path / "projects"))

    # 1. basic/09_agent_loop_and_iter_run.py
    mod_loop = _load_module_from_path(
        "example_09_agent_loop_and_iter_run",
        EXAMPLES_DIR / "basic" / "09_agent_loop_and_iter_run.py",
    )
    step_agent = mod_loop.build_step_agent()
    assert step_agent.name == "StepAgent"
    assert step_agent.model is not None

    # 2. agent_patterns/15_middleware_and_di.py
    mod_mw = _load_module_from_path(
        "example_15_middleware_and_di",
        EXAMPLES_DIR / "agent_patterns" / "15_middleware_and_di.py",
    )
    di_agent, audit = mod_mw.build_agent()
    assert di_agent.name == "TenantQuotaAgent"
    assert audit in di_agent.middleware

    # 3. agent_patterns/16_presets.py
    mod_presets = _load_module_from_path(
        "example_16_presets",
        EXAMPLES_DIR / "agent_patterns" / "16_presets.py",
    )
    work_dir = tmp_path / "work"
    workspace_dir = tmp_path / "workspace"
    work_dir.mkdir()
    workspace_dir.mkdir()
    presets = mod_presets.build_presets(str(work_dir), str(workspace_dir))
    assert set(presets.keys()) == {"coding_agent", "workspace_agent", "deep_agent"}
    for preset_agent in presets.values():
        assert preset_agent.model is not None
        assert preset_agent.tools

    # 4. agent_patterns/12_session_resume.py (offline session demos)
    mod_session = _load_module_from_path(
        "example_12_session_resume",
        EXAMPLES_DIR / "agent_patterns" / "12_session_resume.py",
    )
    asyncio.run(mod_session.demo_in_memory_session())
    asyncio.run(mod_session.demo_jsonl_compact_boundary(str(tmp_path / "sessions")))
