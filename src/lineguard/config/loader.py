"""Load configuration from YAML and fingerprint it for traceability."""

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel

from lineguard.config.schema import LineConfig


def load_config(path: Path) -> LineConfig:
    """Read a YAML file; missing keys take their schema defaults."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return LineConfig.model_validate({} if data is None else data)


def config_hash(config: BaseModel) -> str:
    """Return the first 12 hex characters of the SHA-256 of the canonical JSON."""
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
