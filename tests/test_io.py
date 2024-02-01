import numpy as np
import pytest

from voxmorph.audio.io import read_wav, write_wav
from voxmorph.datasets import sine_wave
from voxmorph.exceptions import AudioIOError


def test_wav_roundtrip_16bit(tmp_path) -> None:
    sr = 16_000
    x = sine_wave(220.0, 0.25, sr, amplitude=0.8)
    path = tmp_path / "tone.wav"
    write_wav(path, x, sr)

    y, sr_read = read_wav(path)
    assert sr_read == sr
    assert y.shape == x.shape
    # 16-bit quantisation error is ~1/32768.
    assert np.max(np.abs(y - x)) < 1e-3


def test_wav_clips_out_of_range(tmp_path) -> None:
    path = tmp_path / "loud.wav"
    write_wav(path, np.array([2.0, -2.0, 0.0]), 8_000)
    y, _ = read_wav(path)
    assert y.max() <= 1.0
    assert y.min() >= -1.0


def test_unsupported_sample_width(tmp_path) -> None:
    with pytest.raises(AudioIOError):
        write_wav(tmp_path / "bad.wav", np.zeros(4), 8_000, sample_width=3)


def test_read_missing_file(tmp_path) -> None:
    with pytest.raises(AudioIOError):
        read_wav(tmp_path / "nope.wav")
