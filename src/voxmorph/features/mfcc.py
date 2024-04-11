"""Discrete cosine transform and MFCC extraction."""

from __future__ import annotations

import numpy as np

from voxmorph.typing import FeatureMatrix


def dct_ii(x: FeatureMatrix) -> FeatureMatrix:
    """Orthonormal type-II DCT applied along the last axis.

    Orthonormal scaling means the transform is energy-preserving (Parseval),
    which keeps MFCCs comparable across frames.
    """
    features = np.asarray(x, dtype=np.float64)
    n = features.shape[-1]
    idx = np.arange(n, dtype=np.float64)
    basis = np.cos(np.pi / n * (idx + 0.5) * idx.reshape(-1, 1))  # basis[k, m]
    scale = np.full(n, np.sqrt(2.0 / n))
    scale[0] = np.sqrt(1.0 / n)
    out: FeatureMatrix = (features @ basis.T) * scale
    return out
