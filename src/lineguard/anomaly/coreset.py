"""Greedy k-centre selection: a small subset that still covers the whole feature space.

Each step adds the point that is farthest from everything picked so far, so rare normal
appearances stay in the memory bank. Random subsampling would drop exactly those.
"""

import numpy as np
from numpy.typing import NDArray

_BLOCK = 256  # picks per matrix product, bounds memory


def _update_nearest(
    nearest: NDArray[np.float32],
    points: NDArray[np.float32],
    norms: NDArray[np.float32],
    picks: NDArray[np.int64],
) -> None:
    """Lower ``nearest`` (squared distances) to account for ``picks``, in place."""
    for start in range(0, len(picks), _BLOCK):
        block = picks[start : start + _BLOCK]
        distance = norms[:, None] + norms[block] - 2.0 * (points @ points[block].T)
        np.minimum(nearest, distance.min(axis=1), out=nearest)


def greedy_coreset(
    features: NDArray[np.float32],
    n_select: int,
    projection_dim: int | None = 128,
    seed: int = 0,
    pool_size: int = 8192,
) -> NDArray[np.int64]:
    """Return ``n_select`` indices in selection order.

    The order is nested: the first ``k`` indices are the selection of size ``k``.
    Distances are computed after a seeded random projection, which keeps them within a few
    percent (Johnson-Lindenstrauss) at a fraction of the cost. Runs on the CPU only, so
    the selection does not depend on the accelerator that extracted the features.

    The textbook loop updates all points after every pick. Here only a pool of the
    currently farthest points is kept up to date. Distances of the others can only shrink,
    so their last known values are upper bounds, and a pool maximum above all of them is
    the true maximum. When it no longer is, all points are brought up to date with one
    matrix product. The result is the same; it is an order of magnitude faster.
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
    count, synced = 1, 0  # picks made; picks already applied to every point
    while count < n_select:
        _update_nearest(nearest, points, norms, selected[synced:count])
        nearest[selected[:count]] = -np.inf  # never picked twice, even among duplicates
        synced = count
        if n > pool_size:
            pool = np.sort(np.argpartition(-nearest, pool_size)[:pool_size])
            outside = nearest.copy()
            outside[pool] = -np.inf
            bound = outside.max()
        else:
            pool, bound = np.arange(n), np.float32(-np.inf)
        pool_nearest, pool_points, pool_norms = nearest[pool], points[pool], norms[pool]
        while count < n_select:
            best = int(np.argmax(pool_nearest))
            # The first pick after a sync is always exact; later ones must beat the bound.
            if count > synced and pool_nearest[best] <= bound:
                break
            pick = pool[best]
            selected[count] = pick
            count += 1
            distance = pool_norms + norms[pick] - 2.0 * (pool_points @ points[pick])
            np.minimum(pool_nearest, distance, out=pool_nearest)
            pool_nearest[best] = -np.inf
    return selected
