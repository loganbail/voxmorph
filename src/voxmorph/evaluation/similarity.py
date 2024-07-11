"""说话人相似度评价。

以说话人嵌入的余弦相似度衡量转换后语音与目标说话人的接近程度，并提供在一组
（相似度, 标签）打分上计算等错误率（EER）的工具。
"""

from __future__ import annotations

import numpy as np

from voxmorph.disentangle.speaker import SpeakerEncoder
from voxmorph.typing import SpeakerEmbedding, Waveform


def cosine_similarity(a: SpeakerEmbedding, b: SpeakerEmbedding, eps: float = 1e-12) -> float:
    """两个向量的余弦相似度，范围约在 [-1, 1]。"""
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y)) + eps
    return float(np.dot(x, y) / denom)


def speaker_similarity(
    audio_a: Waveform,
    audio_b: Waveform,
    encoder: SpeakerEncoder | None = None,
) -> float:
    """两段语音说话人嵌入之间的余弦相似度。"""
    enc = encoder or SpeakerEncoder()
    return cosine_similarity(enc.embed(audio_a), enc.embed(audio_b))
