"""Analysis windows for the STFT front-end."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from voxmorph.exceptions import ConfigError
from voxmorph.typing import Waveform


def _cosine_window(a0: float, a1: float, length: int, periodic: bool) -> Waveform:
    if length <= 0:
        raise ConfigError("window length must be positive")
    if length == 1:
        return np.ones(1, dtype=np.float64)
    denom = length if periodic else length - 1
    n = np.arange(length, dtype=np.float64)
    out: Waveform = a0 - a1 * np.cos(2.0 * np.pi * n / denom)
    return out


def hann(length: int, periodic: bool = True) -> Waveform:
    """Hann window. ``periodic=True`` gives the DFT-even variant used for STFT."""
    return _cosine_window(0.5, 0.5, length, periodic)


def hamming(length: int, periodic: bool = True) -> Waveform:
    """Hamming window."""
    return _cosine_window(0.54, 0.46, length, periodic)


_WINDOWS: dict[str, Callable[[int, bool], Waveform]] = {
    "hann": hann,
    "hamming": hamming,
}


def get_window(name: str, length: int, periodic: bool = True) -> Waveform:
    """Look up a window by name."""
    try:
        builder = _WINDOWS[name]
    except KeyError:
        raise ConfigError(f"unknown window: {name!r}") from None
    return builder(length, periodic)


__all__ = ["hann", "hamming", "get_window"]
