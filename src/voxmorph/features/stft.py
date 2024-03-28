"""Short-time Fourier transform and its inverse.

Arrays are laid out **time-major**: an STFT has shape ``(n_frames, n_freqs)``
with ``n_freqs == n_fft // 2 + 1``. This keeps the mel / MFCC stages, which
operate per frame, natural to read.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from voxmorph.exceptions import ConfigError
from voxmorph.features.window import get_window
from voxmorph.typing import ComplexSpectrogram, Waveform


def _padded_window(name: str, win_length: int, n_fft: int) -> Waveform:
    """Build a window and centre-pad it to ``n_fft`` if it is shorter."""
    if win_length > n_fft:
        raise ConfigError("win_length cannot exceed n_fft")
    window = get_window(name, win_length)
    if win_length == n_fft:
        return window
    pad = n_fft - win_length
    left = pad // 2
    return np.pad(window, (left, pad - left))


def stft(
    x: Waveform,
    n_fft: int = 400,
    hop_length: int = 160,
    win_length: int | None = None,
    window: str = "hann",
    center: bool = True,
) -> ComplexSpectrogram:
    """Compute the STFT of a 1-D signal, returning ``(n_frames, n_freqs)``."""
    if n_fft <= 0 or hop_length <= 0:
        raise ConfigError("n_fft and hop_length must be positive")
    signal = np.asarray(x, dtype=np.float64).reshape(-1)
    w = _padded_window(window, win_length or n_fft, n_fft)

    if center:
        signal = np.pad(signal, n_fft // 2, mode="reflect")

    frames = sliding_window_view(signal, n_fft)[::hop_length]
    windowed = frames * w
    spec: ComplexSpectrogram = np.fft.rfft(windowed, n=n_fft, axis=1).astype(np.complex128)
    return spec
