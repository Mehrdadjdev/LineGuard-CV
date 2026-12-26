import json
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from lineguard.audit import AuditLog, AuditRecord, read_records, rebuild_index
from lineguard.config import AuditConfig
from lineguard.pipeline import InspectionResult, PartRecord, Reason, Verdict
from lineguard.runtime import Inference
from lineguard.tracking import ImageQuality, PartCrop

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def part(
    part_id: int, verdict: Verdict, *, delivered: bool = True, inferred: bool = True
) -> PartRecord:
    image = np.full((256, 256, 3), 90, np.uint8)
    quad = np.zeros((4, 2))
    crop = PartCrop(part_id, part_id, 1.0, image, ImageQuality(90.0, 12.0), quad)
    missed = verdict is Verdict.UNINSPECTED
    result = InspectionResult(
        part_id, verdict, None if missed else 3.0, 2.0, 1.0, 1.1, "bundle", "config",
        Reason.DEADLINE if missed else None,
    )  # fmt: skip
    inference = Inference(3.0, np.ones((224, 224), np.float32), 1.0, 1.0) if inferred else None
    return PartRecord(result, crop, inference, delivered)


def log(root: Path, *, threaded: bool = False, **config: float) -> AuditLog:
    return AuditLog(AuditConfig(root=root, **config), "run", threaded=threaded, now=lambda: NOW)


def test_only_parts_that_matter_are_recorded(tmp_path: Path) -> None:
    audit = log(tmp_path)
    audit.on_part_closed(part(0, Verdict.OK))
    audit.on_part_closed(part(1, Verdict.NOK))
    audit.on_part_closed(part(2, Verdict.UNINSPECTED, inferred=False))
    audit.on_part_closed(part(3, Verdict.OK, delivered=False))
    audit.on_part_closed(part(4, Verdict.UNINSPECTED))  # inference finished too late
    audit.close()
    records = {r.part_id: r for r in read_records(audit.run_dir)}
    assert sorted(records) == [1, 2, 3, 4]
    assert records[1].bundle_hash == "bundle"
    assert records[1].config_hash == "config"
    assert records[2].reason == "deadline"
    assert records[2].late_score is None
    assert not records[3].delivered
    assert records[4].score is None
    assert records[4].late_score == 3.0
    for part_id, record in records.items():
        folder = audit.run_dir / f"{part_id:06d}"
        assert cv2.imread(str(folder / "crop.png")).shape == (256, 256, 3)
        assert (folder / "heatmap.png").exists() == (record.heatmap is not None)
    assert records[2].heatmap is None
    assert audit.counters == {"written": 4, "errors": 0}
    assert audit.latest_nok == records[1]


def test_index_can_be_rebuilt(tmp_path: Path) -> None:
    audit = log(tmp_path)
    for part_id in (5, 3, 4):  # parts do not always close in order
        audit.on_part_closed(part(part_id, Verdict.NOK))
    index = audit.run_dir / "index.jsonl"
    original = index.read_bytes()
    assert [json.loads(line)["part_id"] for line in original.splitlines()] == [5, 3, 4]
    index.unlink()
    (audit.run_dir / ".writing-000009").mkdir()  # left behind by a crash
    (audit.run_dir / ".writing-000009" / "record.json").write_text("{")
    assert rebuild_index(audit.run_dir).read_bytes() == original


def test_ok_sampling_is_seeded(tmp_path: Path) -> None:
    kept = []
    for run in ("a", "b"):
        audit = log(tmp_path / run, ok_sample_rate=0.3)
        for part_id in range(40):
            audit.on_part_closed(part(part_id, Verdict.OK))
        kept.append([r.part_id for r in read_records(audit.run_dir)])
        assert all(r.sampled for r in read_records(audit.run_dir))
    assert kept[0] == kept[1]
    assert 4 <= len(kept[0]) <= 20


def test_writer_thread_drains_on_close(tmp_path: Path) -> None:
    audit = log(tmp_path, threaded=True)
    for part_id in range(20):
        audit.on_part_closed(part(part_id, Verdict.NOK))
    audit.close()
    assert audit.counters["written"] == 20


def test_disk_error_is_counted_not_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audit = log(tmp_path)
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    audit.on_part_closed(part(0, Verdict.NOK))
    assert audit.counters == {"written": 0, "errors": 1}
    assert read_records(audit.run_dir) == []


def test_writer_survives_an_unexpected_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> None:
        raise cv2.error("bad image")

    audit = log(tmp_path, threaded=True)
    monkeypatch.setattr("lineguard.audit.writer.overlay", fail)
    for part_id in range(3):
        audit.on_part_closed(part(part_id, Verdict.NOK))
    audit.close()
    assert audit.counters == {"written": 0, "errors": 3}


def test_run_name_cannot_be_reused(tmp_path: Path) -> None:
    log(tmp_path)
    with pytest.raises(FileExistsError):
        log(tmp_path)


def test_schema_refuses_unknown_fields(tmp_path: Path) -> None:
    audit = log(tmp_path)
    audit.on_part_closed(part(1, Verdict.NOK))
    data = json.loads((audit.run_dir / "000001" / "record.json").read_text())
    with pytest.raises(ValueError, match="extra"):
        AuditRecord.model_validate(data | {"operator": "x"})
