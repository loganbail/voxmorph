import numpy as np

from voxmorph.datasets import synth_speaker
from voxmorph.features.stft import istft, stft


def test_stft_shape() -> None:
    x = np.zeros(16_000)
    S = stft(x, n_fft=512, hop_length=128)
    assert S.shape[1] == 512 // 2 + 1


def test_stft_istft_roundtrip() -> None:
    x = synth_speaker("carol", content_seed=3, duration=0.5)
    S = stft(x, n_fft=512, hop_length=128)
    y = istft(S, hop_length=128, length=x.shape[0])
    assert y.shape == x.shape
    assert np.max(np.abs(y - x)) < 1e-6


def test_stft_detects_single_tone() -> None:
    sr, freq = 16_000, 1000.0
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * freq * t)
    S = stft(x, n_fft=1024, hop_length=256)
    mag = np.abs(S).mean(axis=0)
    peak_bin = int(np.argmax(mag))
    peak_freq = peak_bin * sr / 1024
    assert abs(peak_freq - freq) < sr / 1024
