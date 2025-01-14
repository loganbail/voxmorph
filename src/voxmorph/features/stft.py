"""Short-time Fourier transform and its inverse.

Arrays are laid out **time-major**: an STFT has shape ``(n_frames, n_freqs)``
with ``n_freqs == n_fft // 2 + 1``. This keeps the mel / MFCC stages, which
operate per frame, natural to read.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from voxmorph.arrays import ComplexSpectrogram, Waveform
from voxmorph.backends import Backend, resolve_backend
from voxmorph.exceptions import ConfigError, ShapeError
from voxmorph.features.window import get_window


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
    backend: str | Backend | None = None,
) -> ComplexSpectrogram:
    """Compute the STFT of a 1-D signal, returning ``(n_frames, n_freqs)``."""
    if n_fft <= 0 or hop_length <= 0:
        raise ConfigError("n_fft and hop_length must be positive")
    be = resolve_backend(backend)
    signal: Waveform = np.asarray(x, dtype=np.float64).reshape(-1)
    if signal.shape[0] == 0:
        raise ShapeError("cannot take the STFT of an empty signal")
    w = _padded_window(window, win_length or n_fft, n_fft)

    if center:
        pad = n_fft // 2
        # ``reflect`` needs more samples than the pad width; fall back otherwise.
        if signal.shape[0] > pad:
            signal = np.pad(signal, pad, mode="reflect")
        else:
            signal = np.pad(signal, pad, mode="constant")
    if signal.shape[0] < n_fft:
        # Guarantee at least one full frame for very short inputs.
        signal = np.pad(signal, (0, n_fft - signal.shape[0]))

    frames = sliding_window_view(signal, n_fft)[::hop_length]
    windowed = frames * w
    spec: ComplexSpectrogram = be.rfft(windowed, n_fft)
    return spec


def istft(
    spec: ComplexSpectrogram,
    hop_length: int = 160,
    win_length: int | None = None,
    window: str = "hann",
    center: bool = True,
    length: int | None = None,
    backend: str | Backend | None = None,
) -> Waveform:
    """Invert an STFT via windowed overlap-add.

    With analysis and synthesis both windowed, the overlap-add is normalised by
    the summed squared window, giving near-exact reconstruction under COLA.
    """
    if hop_length <= 0:
        raise ConfigError("hop_length must be positive")
    be = resolve_backend(backend)
    S = np.asarray(spec, dtype=np.complex128)
    n_frames, n_freqs = S.shape
    n_fft = 2 * (n_freqs - 1)
    w = _padded_window(window, win_length or n_fft, n_fft)

    frames = be.irfft(S, n_fft) * w
    out_len = n_fft + hop_length * (n_frames - 1)
    y: Waveform = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    w_sq = w * w
    for i in range(n_frames):
        start = i * hop_length
        y[start : start + n_fft] += frames[i]
        wsum[start : start + n_fft] += w_sq

    nonzero = wsum > 1e-10
    y[nonzero] /= wsum[nonzero]

    if center:
        y = y[n_fft // 2 :]
    if length is not None:
        y = np.pad(y, (0, length - y.shape[0])) if y.shape[0] < length else y[:length]
    elif center:
        # No target length: also drop the right-hand centre padding.
        y = y[: max(0, y.shape[0] - n_fft // 2)]
    out: Waveform = np.asarray(y, dtype=np.float64)
    return out
