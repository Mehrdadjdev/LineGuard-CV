"""The documentation must not point to files that do not exist."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
MEDIA = ROOT / "docs" / "media"
PAGES = ["README.md", "docs/DECISIONS.md", "docs/plans/lineguard-cv/overview.md"]


@pytest.mark.parametrize("page", PAGES)
def test_links_resolve(page: str) -> None:
    path = ROOT / page
    text = path.read_text(encoding="utf-8")
    targets = re.findall(r"\]\((?!https?://|#)([^)#\s]+)", text)
    targets += re.findall(r'src="(?!https?://)([^"]+)"', text)
    assert targets
    missing = [t for t in targets if not (path.parent / t).exists()]
    assert missing == []


def test_every_report_has_its_data_and_command() -> None:
    reports = sorted((ROOT / "docs" / "reports").glob("*.json"))
    assert reports
    for report in reports:
        record = json.loads(report.read_text(encoding="utf-8"))
        assert record["data_source"] in ("synthetic", "mvtec"), report.name
        assert record["command"].startswith("lineguard "), report.name
        page = report.with_suffix(".md").read_text(encoding="utf-8")
        assert f"Data source: **{record['data_source']}**" in page


def test_media_are_listed_and_synthetic() -> None:
    entries = json.loads((MEDIA / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    files = {p.name for p in MEDIA.iterdir() if p.name != "MANIFEST.json"}
    assert {e["file"] for e in entries} == files
    assert all(e["data_source"] == "synthetic" and e["command"] for e in entries)


def test_readme_numbers_come_from_the_reports() -> None:
    """Fails after a report or the template has changed until ``make readme`` has run."""
    command = [sys.executable, str(ROOT / "tools" / "readme.py"), "--check"]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
