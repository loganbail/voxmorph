"""Speaker-invariant content encoder.

The content representation is the log-mel spectrogram with its per-channel
statistics normalised away. What remains is dominated by the phonetic
trajectory (which formants move when), largely independent of the speaker.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from voxmorph.config import FeatureConfig
from voxmorph.disentangle.instance_norm import ChannelStats, instance_normalize
from voxmorph.features.mel import log_mel, melspectrogram
from voxmorph.typing import FeatureMatrix, Waveform


@dataclass
class ContentEncoder:
    """Extract a speaker-invariant content representation from audio."""

    config: FeatureConfig = field(default_factory=FeatureConfig)

    def encode(self, waveform: Waveform) -> FeatureMatrix:
        """Return the instance-normalised log-mel content, ``(n_frames, n_mels)``."""
        content, _ = self.encode_with_stats(waveform)
        return content

    def encode_with_stats(self, waveform: Waveform) -> tuple[FeatureMatrix, ChannelStats]:
        """Return ``(content, removed_stats)`` for the given audio."""
        log_features = log_mel(melspectrogram(waveform, self.config))
        return instance_normalize(log_features)


__all__ = ["ContentEncoder"]
