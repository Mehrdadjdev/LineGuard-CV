import cv2
import numpy as np
import pytest

from lineguard.simulator import render_part
from lineguard.tracking import image_quality


def test_sharpness_sees_blur_but_not_lighting() -> None:
    image = render_part(7, 256).image
    nominal = image_quality(image)
    dim = image_quality(cv2.convertScaleAbs(image, alpha=0.6).astype(np.uint8))
    blurred = image_quality(cv2.GaussianBlur(image, (0, 0), 1.0).astype(np.uint8))
    assert dim.brightness / nominal.brightness == pytest.approx(0.6, abs=0.01)
    assert dim.sharpness / nominal.sharpness == pytest.approx(1.0, abs=0.05)
    assert blurred.brightness / nominal.brightness == pytest.approx(1.0, abs=0.01)
    assert blurred.sharpness / nominal.sharpness < 0.3
