"""Mel-scale filterbank, mel-spectrogram and an approximate inversion.

The mel inversion (``mel_to_linear_magnitude``) uses the pseudo-inverse of the
filterbank. It is only approximate — mel projection is lossy — but combined with
Griffin-Lim it is good enough to resynthesise intelligible speech offline.
"""

from __future__ import annotations

import numpy as np

from voxmorph.typing import Waveform


def hz_to_mel(hz: Waveform) -> Waveform:
    """Convert Hz to mel using the HTK formula."""
    out: Waveform = 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)
    return out


def mel_to_hz(mel: Waveform) -> Waveform:
    """Inverse of :func:`hz_to_mel`."""
    out: Waveform = 700.0 * (np.power(10.0, np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)
    return out
