"""Small numeric helpers shared across the package."""

from __future__ import annotations

import numpy as np

from voxmorph.arrays import FeatureMatrix


def safe_log(x: FeatureMatrix, floor: float = 1e-10) -> FeatureMatrix:
    """Natural log with a floor, avoiding ``-inf`` on silent frames/bins.

    ``exp(safe_log(x)) == max(x, floor)``, so the transform is invertible for
    ``x >= floor``.
    """
    out: FeatureMatrix = np.log(np.maximum(np.asarray(x, dtype=np.float64), floor))
    return out


__all__ = ["safe_log"]
