"""频谱域转换质量指标。

包含梅尔倒谱失真（MCD）、信噪比（SNR）、对数谱距离（LSD）与谱收敛度。
两段信号长度不一致时按较短的一方对齐后再计算。
"""

from __future__ import annotations

import numpy as np

from voxmorph.arrays import FeatureMatrix, Waveform
from voxmorph.config import FeatureConfig
from voxmorph.features.mfcc import mfcc
from voxmorph.features.stft import stft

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


def signal_to_noise_ratio(reference: Waveform, test: Waveform, eps: float = 1e-12) -> float:
    """时域信噪比（dB），把 ``reference - test`` 视为噪声。"""
    ref: Waveform = np.asarray(reference, dtype=np.float64).reshape(-1)
    tst: Waveform = np.asarray(test, dtype=np.float64).reshape(-1)
    n = min(ref.shape[0], tst.shape[0])
    ref, tst = ref[:n], tst[:n]
    signal_power = float(np.sum(ref**2))
    noise_power = float(np.sum((ref - tst) ** 2))
    return 10.0 * float(np.log10((signal_power + eps) / (noise_power + eps)))


def _power_spectrogram(x: Waveform, cfg: FeatureConfig) -> FeatureMatrix:
    spec = stft(x, cfg.n_fft, cfg.hop_length, cfg.win_length, cfg.window)
    power: FeatureMatrix = np.abs(spec) ** 2
    return power


def log_spectral_distance(
    reference: Waveform,
    test: Waveform,
    config: FeatureConfig | None = None,
    eps: float = 1e-10,
) -> float:
    """对数谱距离（dB），逐帧取频率维的均方根后再对帧求平均。"""
    cfg = config or FeatureConfig()
    ref_db = 10.0 * np.log10(_power_spectrogram(reference, cfg) + eps)
    tst_db = 10.0 * np.log10(_power_spectrogram(test, cfg) + eps)
    ref_db, tst_db = _align_frames(ref_db, tst_db)
    per_frame = np.sqrt(np.mean((ref_db - tst_db) ** 2, axis=1))
    return float(np.mean(per_frame))


def spectral_convergence(
    reference: Waveform,
    test: Waveform,
    config: FeatureConfig | None = None,
    eps: float = 1e-12,
) -> float:
    """谱收敛度：幅度谱差的 Frobenius 范数除以参考幅度谱的范数。"""
    cfg = config or FeatureConfig()
    ref = np.sqrt(_power_spectrogram(reference, cfg))
    tst = np.sqrt(_power_spectrogram(test, cfg))
    ref, tst = _align_frames(ref, tst)
    return float(np.linalg.norm(ref - tst) / (np.linalg.norm(ref) + eps))


__all__ = [
    "mel_cepstral_distortion",
    "signal_to_noise_ratio",
    "log_spectral_distance",
    "spectral_convergence",
]
