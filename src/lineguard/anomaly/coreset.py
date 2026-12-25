"""Greedy k-centre selection: a small subset that still covers the whole feature space.

Each step adds the point that is farthest from everything picked so far, so rare normal
appearances stay in the memory bank. Random subsampling would drop exactly those.
"""

import numpy as np
from numpy.typing import NDArray


def greedy_coreset(
    features: NDArray[np.float32],
    n_select: int,
    projection_dim: int | None = 128,
    seed: int = 0,
) -> NDArray[np.int64]:
    """Return ``n_select`` indices in selection order.

    The order is nested: the first ``k`` indices are the selection of size ``k``.
    Distances are computed after a seeded random projection, which keeps them within a few
    percent (Johnson-Lindenstrauss) at a fraction of the cost. Runs on the CPU only, so
    the selection does not depend on the accelerator that extracted the features.
    """
    n, dim = features.shape
    if not 0 < n_select <= n:
        raise ValueError(f"n_select must be in 1..{n}, got {n_select}")
    points = features
    if projection_dim is not None and projection_dim < dim:
        rng = np.random.default_rng(seed)
        projection = rng.standard_normal((dim, projection_dim), dtype=np.float32)
        points = features @ (projection / np.float32(np.sqrt(projection_dim)))
    points = points - points.mean(axis=0)  # smaller norms, less float32 cancellation
    norms = np.einsum("ij,ij->i", points, points)

    selected = np.empty(n_select, dtype=np.int64)
    selected[0] = int(np.argmin(norms))  # the point nearest the mean
    nearest = np.full(n, np.inf, dtype=np.float32)
    for step in range(n_select):
        if step > 0:
            selected[step] = int(np.argmax(nearest))
        pick = selected[step]
        distance = norms + norms[pick] - 2.0 * (points @ points[pick])
        np.minimum(nearest, distance, out=nearest)
        nearest[pick] = -np.inf  # never picked twice, even among duplicates
    return selected
