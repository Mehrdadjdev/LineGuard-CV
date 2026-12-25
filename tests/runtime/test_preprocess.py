import numpy as np
import pytest

from lineguard.runtime.preprocess import PreprocessSpec, crop_mask, preprocess


def test_shape_dtype_and_batching() -> None:
    images = [np.zeros((300, 300, 3), np.uint8), np.zeros((64, 64, 3), np.uint8)]
    out = preprocess(images, PreprocessSpec())
    assert out.shape == (2, 3, 224, 224)
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"]


def test_channel_order_is_rgb_and_values_are_normalised() -> None:
    spec = PreprocessSpec()
    image = np.zeros((256, 256, 3), np.uint8)
    image[:, :, 2] = 255  # red in BGR
    out = preprocess([image], spec)[0]
    assert out[0].mean() == pytest.approx((1 - spec.mean[0]) / spec.std[0], abs=1e-4)
    assert out[2].mean() == pytest.approx((0 - spec.mean[2]) / spec.std[2], abs=1e-4)


def test_mask_and_image_crops_stay_aligned() -> None:
    image = np.zeros((512, 512, 3), np.uint8)
    mask = np.zeros((512, 512), np.uint8)
    image[200:260, 300:360] = 255
    mask[200:260, 300:360] = 255
    bright = preprocess([image], PreprocessSpec())[0, 0] > 0
    assert (bright == (crop_mask(mask, PreprocessSpec()) > 0)).mean() > 0.999


def test_empty_batch_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        preprocess([], PreprocessSpec())
