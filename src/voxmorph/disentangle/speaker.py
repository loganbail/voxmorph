"""Speaker encoder producing a fixed-dimensional timbre embedding.

The embedding is the concatenation of the per-channel mean and standard
deviation of the log-mel spectrogram — exactly the statistics that instance
normalization strips out as "content" — L2-normalised. It requires no training
and generalises to unseen speakers, which is what makes conversion zero-shot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from voxmorph.config import FeatureConfig
from voxmorph.disentangle.instance_norm import ChannelStats, channel_stats
from voxmorph.features.mel import log_mel, melspectrogram
from voxmorph.typing import SpeakerEmbedding, Waveform


@dataclass
class SpeakerEncoder:
    """Compute L2-normalised speaker embeddings from audio."""

    config: FeatureConfig = field(default_factory=FeatureConfig)

    @property
    def embedding_dim(self) -> int:
        return 2 * self.config.n_mels

    def embed(self, waveform: Waveform) -> SpeakerEmbedding:
        """Return the unit-norm speaker embedding, shape ``(2 * n_mels,)``."""
        log_features = log_mel(melspectrogram(waveform, self.config))
        mean = log_features.mean(axis=0)
        std = log_features.std(axis=0)
        vector = np.concatenate([mean, std])
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector = vector / norm
        out: SpeakerEmbedding = np.asarray(vector, dtype=np.float64)
        return out

    def target_stats(self, waveform: Waveform) -> ChannelStats:
        """Per-channel log-mel statistics used as the AdaIN conversion target."""
        return channel_stats(log_mel(melspectrogram(waveform, self.config)))


__all__ = ["SpeakerEncoder"]
