"""频谱域转换质量指标。

包含梅尔倒谱失真（MCD）、信噪比（SNR）、对数谱距离（LSD）与谱收敛度。
两段信号长度不一致时按较短的一方对齐后再计算。
"""

from __future__ import annotations

import numpy as np

from voxmorph.config import FeatureConfig
from voxmorph.features.mfcc import mfcc
from voxmorph.features.stft import stft
from voxmorph.typing import FeatureMatrix, Waveform

# MCD 前置常数：10 / ln(10) * sqrt(2)
_MCD_SCALE = 10.0 / np.log(10.0) * np.sqrt(2.0)


def _align_frames(a: FeatureMatrix, b: FeatureMatrix) -> tuple[FeatureMatrix, FeatureMatrix]:
    n = min(a.shape[0], b.shape[0])
    return a[:n], b[:n]


def mel_cepstral_distortion(
    reference: Waveform,
    test: Waveform,
    config: FeatureConfig | None = None,
    n_mfcc: int | None = None,
) -> float:
    """梅尔倒谱失真（dB），排除第 0 维（能量）系数。数值越小越接近参考。"""
    cfg = config or FeatureConfig()
    ref = mfcc(reference, cfg, n_mfcc)
    tst = mfcc(test, cfg, n_mfcc)
    ref, tst = _align_frames(ref, tst)
    diff = ref[:, 1:] - tst[:, 1:]
    frame_distortion = _MCD_SCALE * np.sqrt(np.sum(diff**2, axis=1))
    return float(np.mean(frame_distortion))
