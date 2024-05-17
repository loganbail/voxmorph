"""Instance normalization and AdaIN over spectral features.

Features are laid out ``(n_frames, n_bins)``; statistics are taken over the
time axis so each frequency channel is normalised independently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from voxmorph.typing import FeatureMatrix


@dataclass(frozen=True)
class ChannelStats:
    """Per-channel mean and standard deviation, each shape ``(1, n_bins)``."""

    mean: FeatureMatrix
    std: FeatureMatrix


def channel_stats(features: FeatureMatrix, eps: float = 1e-5) -> ChannelStats:
    """Mean/std of every channel across time."""
    x = np.asarray(features, dtype=np.float64)
    mean: FeatureMatrix = x.mean(axis=0, keepdims=True)
    std: FeatureMatrix = x.std(axis=0, keepdims=True) + eps
    return ChannelStats(mean=mean, std=std)


def instance_normalize(
    features: FeatureMatrix, eps: float = 1e-5
) -> tuple[FeatureMatrix, ChannelStats]:
    """Return ``(normalised_features, removed_stats)``.

    The normalised features have ~zero mean and unit variance per channel; the
    returned :class:`ChannelStats` capture the timbre that was factored out.
    """
    stats = channel_stats(features, eps)
    normalized: FeatureMatrix = (np.asarray(features, dtype=np.float64) - stats.mean) / stats.std
    return normalized, stats
