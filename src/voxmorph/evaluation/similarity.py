"""说话人相似度评价。

以说话人嵌入的余弦相似度衡量转换后语音与目标说话人的接近程度，并提供在一组
（相似度, 标签）打分上计算等错误率（EER）的工具。
"""

from __future__ import annotations

import numpy as np

from voxmorph.arrays import SpeakerEmbedding, Waveform
from voxmorph.disentangle.speaker import SpeakerEncoder
from voxmorph.exceptions import ShapeError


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


def equal_error_rate(scores: Waveform, labels: Waveform) -> float:
    """从验证打分计算等错误率（EER）。

    ``scores`` 越大表示越可能是同一说话人；``labels`` 中 1 表示同人（genuine），
    0 表示不同人（impostor）。返回 FAR 与 FRR 相交处的错误率，范围 ``[0, 1]``。
    """
    score_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    label_arr = np.asarray(labels, dtype=np.int64).reshape(-1)
    if score_arr.shape[0] != label_arr.shape[0]:
        raise ShapeError("scores and labels must have the same length")

    genuine = score_arr[label_arr == 1]
    impostor = score_arr[label_arr == 0]
    if genuine.size == 0 or impostor.size == 0:
        raise ShapeError("need at least one genuine and one impostor score")

    thresholds = np.unique(score_arr)
    best_gap = np.inf
    eer = 1.0
    for threshold in thresholds:
        far = float(np.mean(impostor >= threshold))
        frr = float(np.mean(genuine < threshold))
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap = gap
            eer = 0.5 * (far + frr)
    return float(eer)


__all__ = ["cosine_similarity", "speaker_similarity", "equal_error_rate"]
