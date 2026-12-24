# -*- coding: utf-8 -*-
"""Tests for the agentica-contrib-tools package surface, lazy imports, and concurrency flags."""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import agentica_contrib_tools


def test_all_matches_lazy_attrs():
    expected = {"__version__", *agentica_contrib_tools._LAZY_ATTRS.keys()}
    assert set(agentica_contrib_tools.__all__) == expected
    assert set(dir(agentica_contrib_tools)) == expected


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError):
        getattr(agentica_contrib_tools, "DefinitelyNotATool")


def test_top_level_import_is_lazy():
    """Importing agentica_contrib_tools must not eagerly load any tool submodule."""
    contrib_src = str(Path(__file__).resolve().parents[1] / "src")
    repo_root = str(Path(__file__).resolve().parents[2])
    pythonpath = os.pathsep.join([contrib_src, repo_root])
    code = (
        "import sys, agentica_contrib_tools; "
        "loaded = [m for m in sys.modules if m.startswith('agentica_contrib_tools.')]; "
        "assert loaded == [], f'Eagerly loaded submodules: {loaded}'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": pythonpath},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    "symbol",
    [
        "AirflowTool",
        "CodeTool",
        "DalleTool",
        "DblpTool",
        "E2BExecuteTool",
        "HackerNewsTool",
        "JinaTool",
        "VolcTtsTool",
        "WeatherTool",
    ],
)
def test_lazy_export_resolves_for_core_dep_tools(symbol: str):
    cls = getattr(agentica_contrib_tools, symbol)
    assert cls.__name__ == symbol


def test_contrib_pyproject_is_valid_toml():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["name"] == "agentica-contrib-tools"
    extras = data["project"]["optional-dependencies"]
    for group in ("search", "research", "finance", "crawl", "media", "sandbox", "sql", "all"):
        assert group in extras


def test_py_typed_marker_exists():
    marker = Path(__file__).resolve().parents[1] / "src" / "agentica_contrib_tools" / "py.typed"
    assert marker.is_file()


def _build(module_name: str, class_name: str, kwargs: dict):
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        pytest.skip(f"{module_name} unavailable: {exc}")
    return getattr(module, class_name)(**kwargs)


READ_ONLY_CONTRIB_TOOLS = [
    ("agentica_contrib_tools.wikipedia_tool", "WikipediaTool", {}, ["search_wikipedia"]),
    ("agentica_contrib_tools.dblp_tool", "DblpTool", {}, ["search_dblp_and_return_articles"]),
    ("agentica_contrib_tools.hackernews_tool", "HackerNewsTool", {}, ["get_top_hackernews_stories", "get_user_details"]),
    ("agentica_contrib_tools.weather_tool", "WeatherTool", {}, ["get_weather"]),
    ("agentica_contrib_tools.arxiv_tool", "ArxivTool", {}, ["search_arxiv_and_return_articles"]),
    ("agentica_contrib_tools.yfinance_tool", "YFinanceTool", {}, ["get_current_stock_price"]),
    ("agentica_contrib_tools.code_tool", "CodeTool", {}, ["analyze_code", "lint_code", "find_symbols", "get_code_outline"]),
]


@pytest.mark.parametrize(
    "module_name,class_name,kwargs,function_names",
    READ_ONLY_CONTRIB_TOOLS,
    ids=[entry[1] for entry in READ_ONLY_CONTRIB_TOOLS],
)
def test_contrib_read_only_tools_can_run_in_parallel(module_name, class_name, kwargs, function_names):
    tool = _build(module_name, class_name, kwargs)
    for name in function_names:
        function = tool.functions[name]
        assert function.concurrency_safe is True, f"{class_name}.{name} would serialize"
        assert function.is_read_only is True, f"{class_name}.{name} is not marked read-only"


def test_contrib_side_effecting_siblings_stay_serial():
    code = _build("agentica_contrib_tools.code_tool", "CodeTool", {})
    assert code.functions["format_code"].concurrency_safe is False

    arxiv = _build("agentica_contrib_tools.arxiv_tool", "ArxivTool", {})
    assert arxiv.functions["read_arxiv_papers"].concurrency_safe is False


def test_contrib_sql_schema_reads_are_parallel_but_queries_are_not():
    sql = _build("agentica_contrib_tools.sql_tool", "SQLTool", {"db_url": "sqlite:///:memory:"})
    assert sql.functions["list_tables"].concurrency_safe is True
    assert sql.functions["describe_table"].concurrency_safe is True
    assert sql.functions["run_sql_query"].concurrency_safe is False
