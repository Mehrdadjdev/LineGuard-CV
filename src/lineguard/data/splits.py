"""Data splits. Thresholds are never chosen and judged on the same images."""

from collections.abc import Sequence

import numpy as np

Indices = list[int]


def bank_validation_split(
    n_train: int, seed: int, validation_fraction: float = 0.2
) -> tuple[Indices, Indices]:
    """Split the defect-free training images into memory-bank and validation images."""
    order = np.random.default_rng(seed).permutation(n_train)
    n_validation = max(1, round(n_train * validation_fraction))
    return sorted(order[n_validation:].tolist()), sorted(order[:n_validation].tolist())


def calibration_evaluation_splits(
    defect_types: Sequence[str], repeats: int, seed: int
) -> list[tuple[Indices, Indices]]:
    """Split the test images in half, separately for every defect type, ``repeats`` times."""
    splits = []
    for repeat in range(repeats):
        rng = np.random.default_rng([seed, repeat])
        calibration: Indices = []
        evaluation: Indices = []
        for k, name in enumerate(sorted(set(defect_types))):
            members = rng.permutation([i for i, t in enumerate(defect_types) if t == name])
            # Alternate which side gets the extra image, so odd groups balance out.
            half = (len(members) + k % 2) // 2
            calibration += members[:half].tolist()
            evaluation += members[half:].tolist()
        splits.append((sorted(calibration), sorted(evaluation)))
    return splits
