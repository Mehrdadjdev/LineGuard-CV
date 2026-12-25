from pathlib import Path

import pytest
from pydantic import ValidationError

from lineguard.config import LineConfig, SimulatorConfig, config_hash, load_config


def test_load_config_reads_yaml(tmp_path: Path) -> None:
    path = tmp_path / "line.yaml"
    path.write_text("simulator:\n  seed: 7\n  belt:\n    speed_px_s: 240.0\n")
    config = load_config(path)
    assert config.simulator.seed == 7
    assert config.simulator.belt.speed_px_s == 240.0
    assert config.simulator.camera.width == 1280


def test_load_config_empty_file_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("")
    assert load_config(path) == LineConfig()


def test_load_config_rejects_unknown_key(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("simulator:\n  camera:\n    widht: 10\n")
    with pytest.raises(ValidationError):
        load_config(path)


def test_load_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_default_yaml_equals_schema_defaults() -> None:
    assert load_config(Path("configs/line.default.yaml")) == LineConfig()


def test_config_hash_is_stable_and_sensitive() -> None:
    first = config_hash(LineConfig())
    assert first == config_hash(LineConfig())
    assert len(first) == 12
    assert int(first, 16) >= 0
    changed = LineConfig(simulator=SimulatorConfig(seed=1))
    assert config_hash(changed) != first
