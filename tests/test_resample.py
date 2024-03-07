import numpy as np
import pytest

from voxmorph.audio.resample import resample
from voxmorph.datasets import sine_wave
from voxmorph.exceptions import ConfigError


def test_resample_identity() -> None:
    x = sine_wave(100.0, 0.1, 16_000)
    y = resample(x, 16_000, 16_000)
    assert np.array_equal(x, y)


def test_resample_changes_length() -> None:
    x = sine_wave(100.0, 0.5, 16_000)
    y = resample(x, 16_000, 8_000)
    assert abs(y.shape[0] - x.shape[0] // 2) <= 1


def test_resample_preserves_low_frequency() -> None:
    sr_in, sr_out, freq = 16_000, 8_000, 100.0
    x = sine_wave(freq, 0.2, sr_in, amplitude=0.9)
    y = resample(x, sr_in, sr_out)
    t = np.arange(y.shape[0]) / sr_out
    expected = 0.9 * np.sin(2 * np.pi * freq * t)
    # Ignore the last few samples where linear interpolation runs out.
    assert np.max(np.abs(y[:-4] - expected[:-4])) < 5e-3


def test_resample_rejects_bad_rate() -> None:
    with pytest.raises(ConfigError):
        resample(np.zeros(10), 0, 16_000)
