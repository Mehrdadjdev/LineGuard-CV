"""Decide which part sits on carrier number ``part_id`` and supply its image."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.data import Sample, load_image
from lineguard.simulator.parts import DEFECT_TYPES, PartSample, render_part

# Keeps parts on the belt disjoint from the images written by write_synthetic_category.
_STREAM_OFFSET = 500_000_000
_SEED_STRIDE = 1_000_000


def _resize(image: NDArray[np.uint8], size: int, interpolation: int) -> NDArray[np.uint8]:
    return cv2.resize(image, (size, size), interpolation=interpolation).astype(np.uint8)


class PartProvider(Protocol):
    """Source of parts. Results depend only on ``part_id``, never on call order."""

    def defect_type_of(self, part_id: int) -> str: ...

    def get(self, part_id: int) -> PartSample: ...


class SyntheticPartProvider:
    """Procedurally rendered parts.

    They are rendered at the size of the saved dataset images and then resampled in the same
    way. Rendering at the belt size directly gives sharper parts than the model learned from.
    """

    def __init__(self, seed: int, defect_rate: float, size: int) -> None:
        self._seed = seed
        self._defect_rate = defect_rate
        self._size = size

    def defect_type_of(self, part_id: int) -> str:
        rng = np.random.default_rng([self._seed, part_id])
        if rng.random() >= self._defect_rate:
            return "good"
        return DEFECT_TYPES[int(rng.integers(len(DEFECT_TYPES)))]

    def get(self, part_id: int) -> PartSample:
        defect_type = self.defect_type_of(part_id)
        part = render_part(
            seed=_STREAM_OFFSET + self._seed * _SEED_STRIDE + part_id,
            defect=None if defect_type == "good" else defect_type,
        )
        return replace(
            part,
            image=_resize(part.image, self._size, cv2.INTER_AREA),
            mask=_resize(part.mask, self._size, cv2.INTER_NEAREST),
        )


class DatasetPartProvider:
    """Parts drawn with replacement from dataset images."""

    def __init__(
        self,
        good: Sequence[Sample],
        defective: Sequence[Sample],
        defect_rate: float,
        seed: int,
        size: int,
    ) -> None:
        if not good:
            raise ValueError("DatasetPartProvider needs at least one good sample")
        if defect_rate > 0 and not defective:
            raise ValueError("defect_rate > 0 needs at least one defective sample")
        self._good = tuple(good)
        self._defective = tuple(defective)
        self._defect_rate = defect_rate
        self._seed = seed
        self._size = size

    def sample_of(self, part_id: int) -> Sample:
        """The dataset sample that rides on carrier ``part_id``."""
        rng = np.random.default_rng([self._seed, part_id])
        pool = self._defective if rng.random() < self._defect_rate else self._good
        return pool[int(rng.integers(len(pool)))]

    def defect_type_of(self, part_id: int) -> str:
        return self.sample_of(part_id).defect_type

    def get(self, part_id: int) -> PartSample:
        sample = self.sample_of(part_id)
        image = load_image(sample.image_path, size=self._size)
        mask = np.zeros((self._size, self._size), np.uint8)
        if sample.mask_path is not None:
            raw = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError(f"cannot read mask: {sample.mask_path}")
            resized = _resize(raw.astype(np.uint8), self._size, cv2.INTER_NEAREST)
            mask = np.where(resized > 0, 255, 0).astype(np.uint8)
        return PartSample(image, mask, sample.defect_type, str(sample.image_path))
