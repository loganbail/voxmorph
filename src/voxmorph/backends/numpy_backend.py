"""NumPy FFT backend — the default, always-available implementation."""

from __future__ import annotations

import numpy as np

from voxmorph.arrays import ComplexSpectrogram, FeatureMatrix


class NumpyBackend:
    """FFT backend backed by :mod:`numpy.fft`."""

    name = "numpy"

    def rfft(self, frames: FeatureMatrix, n_fft: int) -> ComplexSpectrogram:
        data = np.asarray(frames, dtype=np.float64)
        out: ComplexSpectrogram = np.fft.rfft(data, n=n_fft, axis=-1).astype(np.complex128)
        return out

    def irfft(self, spec: ComplexSpectrogram, n_fft: int) -> FeatureMatrix:
        data = np.asarray(spec, dtype=np.complex128)
        out: FeatureMatrix = np.fft.irfft(data, n=n_fft, axis=-1).astype(np.float64)
        return out
