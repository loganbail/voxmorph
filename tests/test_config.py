import pytest

from voxmorph.config import ConversionConfig, FeatureConfig
from voxmorph.exceptions import ConfigError


def test_feature_config_defaults() -> None:
    cfg = FeatureConfig()
    assert cfg.n_freqs == cfg.n_fft // 2 + 1
    assert cfg.effective_fmax == cfg.sample_rate / 2.0


def test_effective_fmax_clamped_to_nyquist() -> None:
    cfg = FeatureConfig(sample_rate=16_000, fmax=20_000.0)
    assert cfg.effective_fmax == 8_000.0


def test_feature_config_rejects_bad_values() -> None:
    with pytest.raises(ConfigError):
        FeatureConfig(sample_rate=0)
    with pytest.raises(ConfigError):
        FeatureConfig(n_fft=400, win_length=800)
    with pytest.raises(ConfigError):
        FeatureConfig(fmin=4000.0, fmax=1000.0)


def test_conversion_config_validation() -> None:
    ConversionConfig()  # defaults are valid
    with pytest.raises(ConfigError):
        ConversionConfig(griffin_lim_iters=0)
    with pytest.raises(ConfigError):
        ConversionConfig(griffin_lim_momentum=1.5)
    with pytest.raises(ConfigError):
        ConversionConfig(init_phase="spiral")
