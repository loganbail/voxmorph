import numpy as np

from voxmorph.config import FeatureConfig
from voxmorph.datasets import synth_speaker
from voxmorph.features.mel import (
    exp_mel,
    hz_to_mel,
    log_mel,
    mel_filterbank,
    mel_to_hz,
    mel_to_linear_magnitude,
    melspectrogram,
)


def test_hz_mel_monotonic_and_invertible() -> None:
    hz = np.array([0.0, 100.0, 1000.0, 4000.0, 8000.0])
    mel = hz_to_mel(hz)
    assert np.all(np.diff(mel) > 0)
    assert np.allclose(mel_to_hz(mel), hz, atol=1e-6)


def test_filterbank_shape_and_nonnegative() -> None:
    cfg = FeatureConfig(n_fft=512, n_mels=40)
    fb = mel_filterbank(cfg)
    assert fb.shape == (40, 512 // 2 + 1)
    assert np.all(fb >= 0.0)
    # every mel band should have some support
    assert np.all(fb.max(axis=1) > 0.0)


def test_melspectrogram_shape() -> None:
    cfg = FeatureConfig()
    x = synth_speaker("bob", content_seed=5, duration=0.3)
    mel = melspectrogram(x, cfg)
    assert mel.shape[1] == cfg.n_mels
    assert np.all(mel >= 0.0)


def test_log_exp_roundtrip() -> None:
    mel = np.abs(np.random.default_rng(0).standard_normal((10, 8))) + 1e-3
    assert np.allclose(exp_mel(log_mel(mel)), mel, atol=1e-9)


def test_mel_inversion_shape_and_nonnegative() -> None:
    cfg = FeatureConfig()
    x = synth_speaker("carol", content_seed=1, duration=0.3)
    mel = melspectrogram(x, cfg)
    mag = mel_to_linear_magnitude(mel, cfg)
    assert mag.shape == (mel.shape[0], cfg.n_freqs)
    assert np.all(mag >= 0.0)
