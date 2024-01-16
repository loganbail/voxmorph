"""Configuration dataclasses for feature extraction and conversion."""

from __future__ import annotations

from dataclasses import dataclass

from voxmorph.exceptions import ConfigError


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters controlling the STFT / mel front-end.

    The defaults target 16 kHz speech with a 25 ms window and 10 ms hop, which
    is a common configuration for voice-conversion front-ends.
    """

    sample_rate: int = 16_000
    n_fft: int = 400
    hop_length: int = 160
    win_length: int = 400
    window: str = "hann"
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float | None = None
    n_mfcc: int = 20
    preemphasis: float = 0.97

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ConfigError("sample_rate must be positive")
        if self.n_fft <= 0:
            raise ConfigError("n_fft must be positive")
        if self.hop_length <= 0:
            raise ConfigError("hop_length must be positive")
        if self.win_length > self.n_fft:
            raise ConfigError("win_length cannot exceed n_fft")
        if self.n_mels <= 0:
            raise ConfigError("n_mels must be positive")
        if self.fmax is not None and self.fmax <= self.fmin:
            raise ConfigError("fmax must be greater than fmin")

    @property
    def n_freqs(self) -> int:
        """Number of positive-frequency bins in the (r)FFT output."""
        return self.n_fft // 2 + 1

    @property
    def effective_fmax(self) -> float:
        """``fmax`` clamped to the Nyquist frequency."""
        nyquist = self.sample_rate / 2.0
        if self.fmax is None:
            return nyquist
        return min(self.fmax, nyquist)


@dataclass(frozen=True)
class ConversionConfig:
    """Parameters controlling waveform re-synthesis after feature conversion."""

    griffin_lim_iters: int = 60
    griffin_lim_momentum: float = 0.99
    init_phase: str = "zeros"
    seed: int = 0
    preserve_energy: bool = True

    def __post_init__(self) -> None:
        if self.griffin_lim_iters <= 0:
            raise ConfigError("griffin_lim_iters must be positive")
        if not 0.0 <= self.griffin_lim_momentum < 1.0:
            raise ConfigError("griffin_lim_momentum must be in [0, 1)")
        if self.init_phase not in {"zeros", "random"}:
            raise ConfigError("init_phase must be 'zeros' or 'random'")


__all__ = ["FeatureConfig", "ConversionConfig"]
