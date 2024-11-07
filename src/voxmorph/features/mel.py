"""Mel-scale filterbank, mel-spectrogram and an approximate inversion.

The mel inversion (``mel_to_linear_magnitude``) uses the pseudo-inverse of the
filterbank. It is only approximate — mel projection is lossy — but combined with
Griffin-Lim it is good enough to resynthesise intelligible speech offline.
"""

from __future__ import annotations

import numpy as np

from voxmorph.arrays import FeatureMatrix, Waveform
from voxmorph.config import FeatureConfig
from voxmorph.features.stft import stft
from voxmorph.utils import safe_log


def hz_to_mel(hz: Waveform) -> Waveform:
    """Convert Hz to mel using the HTK formula."""
    out: Waveform = 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)
    return out


def mel_to_hz(mel: Waveform) -> Waveform:
    """Inverse of :func:`hz_to_mel`."""
    out: Waveform = 700.0 * (np.power(10.0, np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)
    return out


def mel_filterbank(config: FeatureConfig) -> FeatureMatrix:
    """Build a triangular mel filterbank of shape ``(n_mels, n_freqs)``."""
    fft_freqs = np.fft.rfftfreq(config.n_fft, d=1.0 / config.sample_rate)

    mel_min = float(hz_to_mel(np.array([config.fmin]))[0])
    mel_max = float(hz_to_mel(np.array([config.effective_fmax]))[0])
    mel_points = np.linspace(mel_min, mel_max, config.n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    # Vectorised triangular filters: broadcast the (n_mels, 1) band edges against
    # the (n_freqs,) FFT frequencies instead of looping over mel bands.
    lower = hz_points[:-2].reshape(-1, 1)
    center = hz_points[1:-1].reshape(-1, 1)
    upper = hz_points[2:].reshape(-1, 1)
    freqs = fft_freqs.reshape(1, -1)

    rising = (freqs - lower) / np.maximum(center - lower, 1e-12)
    falling = (upper - freqs) / np.maximum(upper - center, 1e-12)
    fb: FeatureMatrix = np.maximum(0.0, np.minimum(rising, falling))
    return fb


def power_spectrogram(x: Waveform, config: FeatureConfig) -> FeatureMatrix:
    """Magnitude-squared STFT, shape ``(n_frames, n_freqs)``."""
    spec = stft(
        x,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=config.window,
    )
    power: FeatureMatrix = np.abs(spec) ** 2
    return power


def melspectrogram(x: Waveform, config: FeatureConfig) -> FeatureMatrix:
    """Mel-scaled power spectrogram, shape ``(n_frames, n_mels)``."""
    power = power_spectrogram(x, config)
    fb = mel_filterbank(config)
    mel: FeatureMatrix = power @ fb.T
    return mel


def log_mel(mel: FeatureMatrix, floor: float = 1e-10) -> FeatureMatrix:
    """Natural-log mel with a floor, so it round-trips through :func:`exp_mel`."""
    return safe_log(mel, floor)


def exp_mel(log_features: FeatureMatrix) -> FeatureMatrix:
    """Inverse of :func:`log_mel`."""
    out: FeatureMatrix = np.exp(log_features)
    return out


def mel_to_linear_magnitude(mel: FeatureMatrix, config: FeatureConfig) -> FeatureMatrix:
    """Approximate the linear STFT magnitude from a mel-power spectrogram.

    Uses the pseudo-inverse of the filterbank; negative leakage is clipped.
    """
    fb = mel_filterbank(config)
    inv = np.linalg.pinv(fb)
    linear_power = np.maximum(mel @ inv.T, 0.0)
    mag: FeatureMatrix = np.sqrt(linear_power)
    return mag
