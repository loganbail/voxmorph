"""Griffin-Lim magnitude-to-waveform reconstruction.

Implements the fast Griffin-Lim algorithm (Perraudin et al., 2013): the classic
alternating projection between the amplitude constraint and the set of
consistent STFTs, accelerated by a momentum term.
"""

from __future__ import annotations

import numpy as np

from voxmorph.config import ConversionConfig, FeatureConfig
from voxmorph.features.stft import istft, stft
from voxmorph.typing import FeatureMatrix, Waveform


def griffin_lim(
    magnitude: FeatureMatrix,
    feature_config: FeatureConfig,
    conversion_config: ConversionConfig | None = None,
    length: int | None = None,
) -> Waveform:
    """Reconstruct a waveform from an STFT magnitude ``(n_frames, n_freqs)``."""
    conv = conversion_config or ConversionConfig()
    mag = np.asarray(magnitude, dtype=np.float64)
    n_fft = feature_config.n_fft
    hop = feature_config.hop_length
    win = feature_config.win_length
    window = feature_config.window

    if conv.init_phase == "random":
        rng = np.random.default_rng(conv.seed)
        phase = rng.uniform(-np.pi, np.pi, size=mag.shape)
    else:
        phase = np.zeros_like(mag)

    proj = mag * np.exp(1j * phase)
    prev = proj
    for _ in range(conv.griffin_lim_iters):
        estimate = stft(istft(proj, hop, win, window), n_fft, hop, win, window)
        proj = mag * np.exp(1j * np.angle(estimate))
        rebuilt = proj + conv.griffin_lim_momentum * (proj - prev)
        prev = proj
        proj = rebuilt

    out: Waveform = istft(mag * np.exp(1j * np.angle(proj)), hop, win, window, length=length)
    return out
