import json
from pathlib import Path

import pytest

from lineguard.reporting import markdown_table, percentiles, write_report


def test_report_has_provenance(tmp_path: Path) -> None:
    path = write_report(
        tmp_path,
        "demo",
        title="Demo",
        data_source="synthetic",
        command="lineguard demo",
        seed=3,
        results={"x": 1.0},
        body="| a |\n|---|\n| 1 |",
    )
    stored = json.loads(path.read_text())
    assert stored["data_source"] == "synthetic"
    assert stored["command"] == "lineguard demo"
    assert stored["seed"] == 3
    assert stored["results"] == {"x": 1.0}
    assert {"python", "numpy", "opencv-python-headless"} <= set(stored["versions"])
    assert {"machine", "system"} <= set(stored["hardware"])
    text = (tmp_path / "demo.md").read_text()
    assert "# Demo" in text
    assert "lineguard demo" in text
    assert "synthetic" in text


def test_unknown_data_source_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="data_source"):
        write_report(
            tmp_path,
            "demo",
            title="Demo",
            data_source="real",
            command="x",  # type: ignore[arg-type]
            seed=0,
            results={},
            body="",
        )


def test_markdown_table() -> None:
    table = markdown_table(["name", "value"], [["a", 1.23456], ["b", None]])
    assert table.splitlines() == ["| name | value |", "|---|---|", "| a | 1.235 |", "| b | n/a |"]


def test_percentiles() -> None:
    assert percentiles([1.0, 2.0, 3.0]) == {"p50": 2.0, "p95": 2.9, "p99": 2.98}
