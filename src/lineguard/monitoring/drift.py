"""Comparison of a window of anomaly scores with the reference scores of the bundle."""

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import ks_2samp

_MAX_BINS = 10
_MIN_PER_BIN = 10


def psi(reference: ArrayLike, sample: ArrayLike) -> float:
    """Population stability index over quantile bins of the reference.

    The number of bins follows the size of the reference: with few reference scores, ten
    bins would report sampling noise as a shift.
    """
    ref, new = np.asarray(reference, np.float64), np.asarray(sample, np.float64)
    bins = int(np.clip(len(ref) // _MIN_PER_BIN, 2, _MAX_BINS))
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    expected, actual = (
        # Half a count per bin keeps empty bins finite.
        (np.bincount(np.searchsorted(edges, x, side="right"), minlength=bins) + 0.5)
        / (len(x) + 0.5 * bins)
        for x in (ref, new)
    )
    return float(np.sum((actual - expected) * np.log(actual / expected)))


@lru_cache(maxsize=16)
def psi_noise_limit(n_reference: int, n_sample: int, quantile: float = 0.99) -> float:
    """PSI that two samples of one distribution exceed with probability ``1 - quantile``.

    PSI depends on ranks only, so uniform numbers stand for any continuous distribution.
    """
    rng = np.random.default_rng([n_reference, n_sample])
    values = [psi(rng.random(n_reference), rng.random(n_sample)) for _ in range(1000)]
    return float(np.quantile(values, quantile))


def ks_p_value(reference: ArrayLike, sample: ArrayLike) -> float:
    """Two-sample Kolmogorov-Smirnov test; small values mean different distributions."""
    return float(ks_2samp(np.asarray(reference), np.asarray(sample)).pvalue)
