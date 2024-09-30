import numpy as np
import pytest

from voxmorph.datasets import (
    SPEAKER_PRESETS,
    chirp,
    sine_wave,
    synth_speaker,
    synth_voice,
    white_noise,
)
from voxmorph.exceptions import ConfigError


def test_sine_wave_has_expected_frequency() -> None:
    sr, freq = 16_000, 440.0
    x = sine_wave(freq, 1.0, sr)
    spectrum = np.abs(np.fft.rfft(x))
    peak = np.fft.rfftfreq(x.shape[0], 1 / sr)[int(np.argmax(spectrum))]
    assert abs(peak - freq) < 2.0


def test_synth_speaker_is_deterministic() -> None:
    a = synth_speaker("alice", content_seed=3, duration=0.3)
    b = synth_speaker("alice", content_seed=3, duration=0.3)
    assert np.array_equal(a, b)


def test_synth_voice_is_bounded() -> None:
    x = synth_voice(content_seed=1, duration=0.3)
    assert np.max(np.abs(x)) <= 0.9 + 1e-9
    assert np.all(np.isfinite(x))


def test_different_speakers_differ() -> None:
    a = synth_speaker("alice", content_seed=1, duration=0.3)
    b = synth_speaker("bob", content_seed=1, duration=0.3)
    assert not np.allclose(a, b)


def test_white_noise_and_chirp() -> None:
    n = white_noise(0.3, 16_000, amplitude=0.1, seed=0)
    assert abs(float(np.mean(n))) < 0.02
    c = chirp(100.0, 2000.0, 0.3, 16_000)
    assert np.all(np.isfinite(c))


def test_unknown_speaker_raises() -> None:
    assert "carol" in SPEAKER_PRESETS
    with pytest.raises(ConfigError):
        synth_speaker("nobody", content_seed=0)
