"""Image preprocessing shared by model building and the edge runtime.

Both sides call this one implementation, so the model never sees differently resized or
normalised images in production than the ones it was built on.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

_STRIDE = 32  # total stride of the supported backbones


@dataclass(frozen=True)
class PreprocessSpec:
    """Resize, centre crop and ImageNet normalisation (RGB order)."""

    resize: int = 256
    crop: int = 224
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    @classmethod
    def for_input(cls, size: int) -> "PreprocessSpec":
        """Same share of the image as in the PatchCore paper (256 / 224) at another size."""
        if size <= 0 or size % _STRIDE:
            raise ValueError(f"the input size must be a positive multiple of {_STRIDE}, got {size}")
        return cls(resize=round(size * cls.resize / cls.crop), crop=size)

    @property
    def offset(self) -> int:
        return (self.resize - self.crop) // 2


def crop_image(image: NDArray[np.uint8], spec: PreprocessSpec) -> NDArray[np.uint8]:
    """The part of the image the model looks at, as BGR uint8."""
    if image.shape[:2] != (spec.resize, spec.resize):
        size = (spec.resize, spec.resize)
        # Area averaging is right for reduction; for enlargement it repeats pixels in blocks.
        method = cv2.INTER_LINEAR if max(image.shape[:2]) < spec.resize else cv2.INTER_AREA
        image = cv2.resize(image, size, interpolation=method).astype(np.uint8)
    o = spec.offset
    return image[o : o + spec.crop, o : o + spec.crop]


def crop_mask(mask: NDArray[np.uint8], spec: PreprocessSpec) -> NDArray[np.uint8]:
    """Apply the image geometry to a ground-truth mask."""
    size = (spec.resize, spec.resize)
    resized = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST).astype(np.uint8)
    o = spec.offset
    return resized[o : o + spec.crop, o : o + spec.crop]


def preprocess(images: Sequence[NDArray[np.uint8]], spec: PreprocessSpec) -> NDArray[np.float32]:
    """Turn BGR uint8 images of any size into one float32 NCHW batch."""
    if not images:
        raise ValueError("preprocess needs at least one image")
    batch = np.stack([crop_image(image, spec) for image in images])[..., ::-1]  # BGR to RGB
    scaled = batch.astype(np.float32) / np.float32(255.0)
    normalised = (scaled - np.array(spec.mean, np.float32)) / np.array(spec.std, np.float32)
    return np.ascontiguousarray(normalised.transpose(0, 3, 1, 2), dtype=np.float32)
