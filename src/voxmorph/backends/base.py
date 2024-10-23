"""Compute-backend protocol.

A backend only has to provide the two FFTs the STFT needs. This keeps the door
open for a GPU/torch implementation without touching the rest of the pipeline.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from voxmorph.arrays import ComplexSpectrogram, FeatureMatrix


@runtime_checkable
class Backend(Protocol):
    """Minimal FFT backend interface used by the STFT."""

    name: str

    def rfft(self, frames: FeatureMatrix, n_fft: int) -> ComplexSpectrogram:
        """Real FFT along the last axis."""
        ...

    def irfft(self, spec: ComplexSpectrogram, n_fft: int) -> FeatureMatrix:
        """Inverse real FFT along the last axis."""
        ...
