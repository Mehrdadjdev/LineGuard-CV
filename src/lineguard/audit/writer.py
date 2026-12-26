"""File-based audit log. Record directories are the source of truth, the index is derived."""

import logging
import os
import queue
import threading
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.audit.schema import AuditRecord
from lineguard.config import AuditConfig
from lineguard.pipeline.contracts import PartRecord, Verdict
from lineguard.runtime.heatmap import overlay

logger = logging.getLogger(__name__)
RECORD_FILE, INDEX_FILE = "record.json", "index.jsonl"
_TEMPORARY = ".writing-"
_QUEUE_SIZE = 256


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _write_png(path: Path, image: NDArray[np.uint8]) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"cannot write {path}")


class AuditLog:
    """Pipeline observer that records NOK, UNINSPECTED, undelivered and sampled OK parts.

    Disk work happens in a writer thread, so a slow disk cannot delay a decision. With
    ``threaded=False`` everything is written before ``on_part_closed`` returns.
    """

    def __init__(
        self,
        config: AuditConfig,
        run_id: str,
        *,
        threaded: bool = True,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        self.run_dir = config.root / run_id
        # A second run with the same name would mix two histories.
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self._config = config
        self._run_id = run_id
        self._now = now
        self._rng = np.random.default_rng(config.seed)
        self._lock = threading.Lock()
        self._counts: Counter[str] = Counter()
        self._record_no = 0
        self._latest_nok: AuditRecord | None = None
        self._queue: queue.Queue[tuple[PartRecord, int, bool] | None] = queue.Queue(_QUEUE_SIZE)
        self._thread: threading.Thread | None = None
        if threaded:
            self._thread = threading.Thread(target=self._work, name="audit", daemon=True)
            self._thread.start()

    def on_part_closed(self, record: PartRecord) -> None:
        with self._lock:
            must = record.result.verdict is not Verdict.OK or not record.delivered
            sampled = not must and self._rng.random() < self._config.ok_sample_rate
            if not (must or sampled):
                return
            number = self._record_no
            self._record_no += 1
        if self._thread is None:
            self._write(record, number, sampled)
            return
        try:
            self._queue.put_nowait((record, number, sampled))
        except queue.Full:
            self._failed(record, "the writer cannot keep up")

    def close(self) -> None:
        """Write everything that is still queued."""
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=30.0)

    @property
    def counters(self) -> dict[str, int]:
        with self._lock:
            return {"written": self._counts["written"], "errors": self._counts["errors"]}

    @property
    def latest_nok(self) -> AuditRecord | None:
        with self._lock:
            return self._latest_nok

    def _work(self) -> None:
        while (item := self._queue.get()) is not None:
            self._write(*item)

    def _failed(self, record: PartRecord, why: object) -> None:
        logger.error("no audit record for part %d: %s", record.result.part_id, why)
        with self._lock:
            self._counts["errors"] += 1

    def _write(self, part: PartRecord, number: int, sampled: bool) -> None:
        try:
            record = self._store(part, number, sampled)
        except Exception as error:  # the writer must outlive any single bad record
            self._failed(part, error)
            return
        with self._lock:
            self._counts["written"] += 1
            if record.verdict == "NOK":
                self._latest_nok = record

    def _store(self, part: PartRecord, number: int, sampled: bool) -> AuditRecord:
        result, inference = part.result, part.inference
        record = AuditRecord(
            run_id=self._run_id,
            record_no=number,
            part_id=result.part_id,
            written_at=self._now(),
            verdict=result.verdict.value,
            reason=result.reason.value if result.reason else None,
            score=result.score,
            late_score=inference.score if inference and result.score is None else None,
            threshold=result.threshold,
            delivered=part.delivered,
            sampled=sampled,
            t_trigger_s=result.t_trigger_s,
            t_decision_s=result.t_decision_s,
            brightness=part.crop.quality.brightness,
            sharpness=part.crop.quality.sharpness,
            bundle_hash=result.bundle_hash,
            config_hash=result.config_hash,
            heatmap="heatmap.png" if inference else None,
        )
        name = f"{result.part_id:06d}"
        work = self.run_dir / f"{_TEMPORARY}{name}"
        work.mkdir()
        _write_png(work / record.crop, part.crop.image)
        if inference is not None and record.heatmap:
            view = overlay(part.crop.image, inference.anomaly_map, result.threshold)
            _write_png(work / record.heatmap, view)
        (work / RECORD_FILE).write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.rename(work, self.run_dir / name)  # complete or absent, never half a record
        with (self.run_dir / INDEX_FILE).open("a", encoding="utf-8") as index:
            index.write(record.model_dump_json() + "\n")
        return record


def read_records(run_dir: Path) -> list[AuditRecord]:
    """All complete records of a run, in the order in which the parts were closed."""
    records = [
        AuditRecord.model_validate_json(path.read_text(encoding="utf-8"))
        for path in run_dir.glob(f"*/{RECORD_FILE}")
        if not path.parent.name.startswith(_TEMPORARY)
    ]
    return sorted(records, key=lambda r: r.record_no)


def rebuild_index(run_dir: Path) -> Path:
    """Recreate ``index.jsonl`` from the record directories."""
    index = run_dir / INDEX_FILE
    work = run_dir / f"{INDEX_FILE}.tmp"
    lines = [record.model_dump_json() + "\n" for record in read_records(run_dir)]
    work.write_text("".join(lines), encoding="utf-8")
    os.replace(work, index)
    return index
