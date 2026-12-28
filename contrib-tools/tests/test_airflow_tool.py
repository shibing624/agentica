# -*- coding: utf-8 -*-
"""Path traversal regression tests for AirflowTool."""
from __future__ import annotations

import pytest

from agentica_contrib_tools.airflow_tool import AirflowTool


def test_save_and_read_roundtrip_including_subdirectory(tmp_path):
    dags_dir = tmp_path / "dags"
    tool = AirflowTool(dags_dir=dags_dir)

    saved = tool.save_dag_file("print('hi')", "etl/demo.py")

    expected = (dags_dir / "etl" / "demo.py").resolve()
    assert saved == str(expected)
    assert expected.read_text() == "print('hi')"
    assert tool.read_dag_file("etl/demo.py") == "print('hi')"


def test_str_dags_dir_works(tmp_path):
    dags_dir = tmp_path / "dags"
    tool = AirflowTool(dags_dir=str(dags_dir))

    tool.save_dag_file("x = 1", "dag.py")

    assert (dags_dir / "dag.py").read_text() == "x = 1"
    assert tool.read_dag_file("dag.py") == "x = 1"


@pytest.mark.parametrize(
    "bad",
    [
        "../outside.py",
        "sub/../../outside.py",
        "..",
        "",
    ],
)
def test_relative_traversal_rejected(tmp_path, bad):
    dags_dir = tmp_path / "dags"
    tool = AirflowTool(dags_dir=dags_dir)

    with pytest.raises(ValueError):
        tool.save_dag_file("payload", bad)
    with pytest.raises(ValueError):
        tool.read_dag_file(bad)

    assert not (tmp_path / "outside.py").exists()


def test_absolute_path_rejected(tmp_path):
    dags_dir = tmp_path / "dags"
    tool = AirflowTool(dags_dir=dags_dir)
    target = tmp_path / "outside.py"

    with pytest.raises(ValueError):
        tool.save_dag_file("payload", str(target))
    with pytest.raises(ValueError):
        tool.read_dag_file(str(target))

    assert not target.exists()


def test_symlink_escape_rejected(tmp_path):
    dags_dir = tmp_path / "dags"
    dags_dir.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("secret")
    link = dags_dir / "link.py"
    link.symlink_to(outside)

    tool = AirflowTool(dags_dir=dags_dir)

    with pytest.raises(ValueError):
        tool.read_dag_file("link.py")
    with pytest.raises(ValueError):
        tool.save_dag_file("payload", "link.py")

    assert outside.read_text() == "secret"
