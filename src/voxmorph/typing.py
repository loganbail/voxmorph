"""Shared type aliases for audio buffers and feature arrays.

These aliases document the *intended* shape and dtype of NumPy arrays passed
around the package. They are not runtime-checked but make signatures readable.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

# A 1-D floating-point waveform, shape ``(num_samples,)``.
Waveform = npt.NDArray[np.floating]

# A 2-D real spectrogram / feature matrix, shape ``(num_frames, num_bins)``.
FeatureMatrix = npt.NDArray[np.floating]

# A complex STFT, shape ``(num_frames, n_fft // 2 + 1)``.
ComplexSpectrogram = npt.NDArray[np.complexfloating]

# A 1-D speaker embedding vector, shape ``(embed_dim,)``.
SpeakerEmbedding = npt.NDArray[np.floating]

__all__ = [
    "Waveform",
    "FeatureMatrix",
    "ComplexSpectrogram",
    "SpeakerEmbedding",
]
