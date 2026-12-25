import cv2
import numpy as np
import pytest

import lineguard
from lineguard.cli import main


def test_package_version() -> None:
    assert lineguard.__version__ == "0.1.0"


def test_cli_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "0.1.0" in capsys.readouterr().out


def test_cli_without_command_returns_usage_error() -> None:
    assert main([]) == 2


def test_opencv_and_numpy_work_together() -> None:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    assert cv2.GaussianBlur(image, (3, 3), 0).shape == (8, 8, 3)
