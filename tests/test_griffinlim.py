import numpy as np

from voxmorph.config import ConversionConfig, FeatureConfig
from voxmorph.datasets import sine_wave, synth_speaker
from voxmorph.features.griffinlim import griffin_lim
from voxmorph.features.stft import stft


def _magnitude(x, cfg: FeatureConfig):
    return np.abs(stft(x, cfg.n_fft, cfg.hop_length, cfg.win_length, cfg.window))


def test_griffin_lim_matches_target_magnitude() -> None:
    cfg = FeatureConfig()
    x = synth_speaker("carol", content_seed=4, duration=0.4)
    mag = _magnitude(x, cfg)
    y = griffin_lim(mag, cfg, ConversionConfig(griffin_lim_iters=100), length=x.shape[0])
    sc = np.linalg.norm(mag - _magnitude(y, cfg)) / (np.linalg.norm(mag) + 1e-9)
    assert sc < 0.2


def test_griffin_lim_output_length() -> None:
    cfg = FeatureConfig()
    x = sine_wave(300.0, 0.3, cfg.sample_rate)
    mag = _magnitude(x, cfg)
    y = griffin_lim(mag, cfg, ConversionConfig(griffin_lim_iters=30), length=x.shape[0])
    assert y.shape[0] == x.shape[0]


def test_griffin_lim_random_init_runs() -> None:
    cfg = FeatureConfig()
    x = sine_wave(440.0, 0.2, cfg.sample_rate)
    mag = _magnitude(x, cfg)
    conv = ConversionConfig(griffin_lim_iters=20, init_phase="random", seed=7)
    y = griffin_lim(mag, cfg, conv, length=x.shape[0])
    assert np.all(np.isfinite(y))
