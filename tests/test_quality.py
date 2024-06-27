import numpy as np

from voxmorph.datasets import sine_wave, synth_speaker
from voxmorph.evaluation.quality import (
    log_spectral_distance,
    mel_cepstral_distortion,
    signal_to_noise_ratio,
    spectral_convergence,
)


def test_mcd_zero_for_identical() -> None:
    x = synth_speaker("alice", content_seed=1, duration=0.4)
    assert mel_cepstral_distortion(x, x) < 1e-6
    y = synth_speaker("bob", content_seed=9, duration=0.4)
    assert mel_cepstral_distortion(x, y) > 0.0


def test_snr_high_for_identical_and_drops_with_noise() -> None:
    x = sine_wave(220.0, 0.3, 16_000, amplitude=0.8)
    assert signal_to_noise_ratio(x, x) > 60.0
    noisy = x + 0.05 * np.random.default_rng(0).standard_normal(x.shape[0])
    louder = x + 0.2 * np.random.default_rng(1).standard_normal(x.shape[0])
    assert signal_to_noise_ratio(x, noisy) > signal_to_noise_ratio(x, louder)


def test_lsd_and_spectral_convergence_zero_for_identical() -> None:
    x = synth_speaker("carol", content_seed=2, duration=0.4)
    assert log_spectral_distance(x, x) < 1e-6
    assert spectral_convergence(x, x) < 1e-6


def test_spectral_convergence_positive_for_different() -> None:
    x = synth_speaker("alice", content_seed=1, duration=0.4)
    y = synth_speaker("bob", content_seed=2, duration=0.4)
    assert spectral_convergence(x, y) > 0.0
