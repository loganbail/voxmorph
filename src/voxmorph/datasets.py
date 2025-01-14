"""Synthetic audio generators for offline demos and tests.

Everything here is deterministic given a seed, so the examples and the test
suite run fully offline — no real speech corpus is required. The ``synth_voice``
model deliberately factorises an utterance into

* **content** — a time-varying formant (vowel) trajectory, chosen by
  ``content_seed`` and shared across speakers, and
* **timbre** — a per-speaker pitch (``f0``), formant scaling and spectral tilt.

That factorisation is exactly what a voice-conversion system tries to recover,
which makes these signals convenient, controllable test material.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from voxmorph.arrays import Waveform
from voxmorph.exceptions import ConfigError

_TWO_PI = 2.0 * np.pi

# Canonical vowel formant targets (F1, F2, F3) in Hz.
_VOWELS = np.array(
    [
        [730.0, 1090.0, 2440.0],  # /a/
        [270.0, 2290.0, 3010.0],  # /i/
        [300.0, 870.0, 2240.0],  # /u/
        [530.0, 1840.0, 2480.0],  # /e/
        [570.0, 840.0, 2410.0],  # /o/
    ]
)


@dataclass(frozen=True)
class SpeakerTimbre:
    """A speaker's fixed timbre: pitch, formant scaling and spectral tilt."""

    name: str
    f0: float
    formant_scale: float
    brightness: float = 1.0


SPEAKER_PRESETS: dict[str, SpeakerTimbre] = {
    "alice": SpeakerTimbre("alice", f0=212.0, formant_scale=1.12, brightness=1.15),
    "bob": SpeakerTimbre("bob", f0=116.0, formant_scale=0.90, brightness=0.85),
    "carol": SpeakerTimbre("carol", f0=168.0, formant_scale=1.00, brightness=1.00),
}


def _time_axis(duration: float, sample_rate: int) -> Waveform:
    n = int(round(duration * sample_rate))
    if n <= 0:
        raise ConfigError("duration * sample_rate must be at least one sample")
    axis: Waveform = np.arange(n, dtype=np.float64) / float(sample_rate)
    return axis


def sine_wave(
    frequency: float,
    duration: float,
    sample_rate: int,
    amplitude: float = 0.5,
    phase: float = 0.0,
) -> Waveform:
    """A pure sinusoid."""
    t = _time_axis(duration, sample_rate)
    out: Waveform = amplitude * np.sin(_TWO_PI * frequency * t + phase)
    return out


def white_noise(
    duration: float,
    sample_rate: int,
    amplitude: float = 0.1,
    seed: int = 0,
) -> Waveform:
    """Zero-mean Gaussian white noise."""
    rng = np.random.default_rng(seed)
    n = int(round(duration * sample_rate))
    out: Waveform = amplitude * rng.standard_normal(n)
    return out


def chirp(
    f0: float,
    f1: float,
    duration: float,
    sample_rate: int,
    amplitude: float = 0.5,
) -> Waveform:
    """A linear frequency sweep from ``f0`` to ``f1`` Hz."""
    t = _time_axis(duration, sample_rate)
    inst_phase = _TWO_PI * (f0 * t + 0.5 * (f1 - f0) / duration * t * t)
    out: Waveform = amplitude * np.sin(inst_phase)
    return out


def _formant_trajectory(content_seed: int, n: int, n_segments: int = 6) -> Waveform:
    """Interpolated (F1, F2, F3) trajectory of shape ``(n, 3)``."""
    rng = np.random.default_rng(content_seed)
    idx = rng.integers(0, _VOWELS.shape[0], size=n_segments)
    targets = _VOWELS[idx]
    seg_pos = np.linspace(0.0, float(n - 1), n_segments)
    frames = np.arange(n, dtype=np.float64)
    traj = np.empty((n, 3), dtype=np.float64)
    for j in range(3):
        traj[:, j] = np.interp(frames, seg_pos, targets[:, j])
    return traj


def synth_voice(
    content_seed: int = 0,
    timbre: SpeakerTimbre | None = None,
    duration: float = 1.0,
    sample_rate: int = 16_000,
    n_harmonics: int = 50,
    vibrato_hz: float = 5.0,
    vibrato_depth: float = 0.015,
    noise_level: float = 0.004,
) -> Waveform:
    """Render a pseudo-voice by exciting a harmonic source through a formant filter.

    The same ``content_seed`` with two different ``timbre`` values yields two
    utterances that share a phonetic trajectory but differ in speaker identity.
    """
    if timbre is None:
        timbre = SPEAKER_PRESETS["carol"]
    n = int(round(duration * sample_rate))
    t = _time_axis(duration, sample_rate)
    rng = np.random.default_rng([content_seed, int(round(timbre.f0 * 100))])

    drift_phase = float(rng.uniform(0.0, _TWO_PI))
    inst_f0 = (
        timbre.f0
        * (1.0 + vibrato_depth * np.sin(_TWO_PI * vibrato_hz * t))
        * (1.0 + 0.02 * np.sin(_TWO_PI * 0.5 * t + drift_phase))
    )
    phase = _TWO_PI * np.cumsum(inst_f0) / sample_rate

    formants = _formant_trajectory(content_seed, n) * timbre.formant_scale
    bandwidths = np.array([80.0, 90.0, 120.0]) * timbre.formant_scale
    nyquist = sample_rate / 2.0

    sig: Waveform = np.zeros(n, dtype=np.float64)
    for k in range(1, n_harmonics + 1):
        fk = k * inst_f0
        src_amp = (1.0 / k) ** timbre.brightness
        env = np.zeros(n, dtype=np.float64)
        for j in range(3):
            env += np.exp(-0.5 * ((fk - formants[:, j]) / bandwidths[j]) ** 2)
        sig += np.where(fk < nyquist, src_amp * env * np.sin(k * phase), 0.0)

    sig += noise_level * rng.standard_normal(n)
    peak = float(np.max(np.abs(sig)))
    if peak > 0.0:
        sig = 0.9 * sig / peak
    out: Waveform = np.asarray(sig, dtype=np.float64)
    return out


def synth_speaker(
    name: str,
    content_seed: int = 0,
    duration: float = 1.0,
    sample_rate: int = 16_000,
) -> Waveform:
    """Render a preset speaker uttering ``content_seed``."""
    if name not in SPEAKER_PRESETS:
        raise ConfigError(f"unknown speaker preset: {name!r}")
    return synth_voice(
        content_seed=content_seed,
        timbre=SPEAKER_PRESETS[name],
        duration=duration,
        sample_rate=sample_rate,
    )


__all__ = [
    "SpeakerTimbre",
    "SPEAKER_PRESETS",
    "sine_wave",
    "white_noise",
    "chirp",
    "synth_voice",
    "synth_speaker",
]
