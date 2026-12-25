"""What is written to disk about an audited part."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class AuditRecord(BaseModel):
    """``record.json``. Enough to say which model decided what, when and on which image."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    run_id: str
    record_no: int  # order in which parts were closed in this run
    part_id: int
    written_at: datetime
    verdict: Literal["OK", "NOK", "UNINSPECTED"]
    reason: str | None  # why the part was not inspected
    score: float | None  # as published
    late_score: float | None  # inference that finished after the deadline, never published
    threshold: float
    delivered: bool  # acknowledged by the PLC
    sampled: bool  # an OK part kept as image evidence
    t_trigger_s: float
    t_decision_s: float
    brightness: float
    sharpness: float
    bundle_hash: str
    config_hash: str
    crop: Literal["crop.png"] = "crop.png"
    heatmap: Literal["heatmap.png"] | None
