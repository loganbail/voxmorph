"""任意到任意（any-to-any）零样本语音转换器。

转换流程完全基于统计量重组，无需训练，因此对未见过的说话人也能直接使用：

1. 对源语音做 STFT，取对数幅度谱，实例归一化后得到 **内容表示**；
2. 从目标语音（或预先算好的统计量）取出每个频带的 **音色统计量**；
3. 用目标统计量对内容做 AdaIN 重组，得到转换后的对数幅度谱；
4. 取指数还原为线性幅度谱，再用 Griffin-Lim 合成波形。

AdaIN 之所以放在 STFT 幅度域而不是 mel 域，是因为 Griffin-Lim 会强制让重建
信号的幅度谱逼近给定幅度谱：在幅度域注入的目标统计量能被合成过程保留下来，
而经过 mel 逆映射的近似会在合成时被破坏。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from voxmorph.arrays import FeatureMatrix, Waveform
from voxmorph.config import ConversionConfig, FeatureConfig
from voxmorph.disentangle.instance_norm import (
    ChannelStats,
    apply_stats,
    channel_stats,
    instance_normalize,
)
from voxmorph.features.griffinlim import griffin_lim
from voxmorph.features.stft import stft
from voxmorph.utils import safe_log

_LOG_EPS = 1e-6


def _match_rms(signal: Waveform, reference: Waveform, eps: float = 1e-8) -> Waveform:
    """把 ``signal`` 的均方根能量缩放到与 ``reference`` 一致。"""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    sig = np.asarray(signal, dtype=np.float64).reshape(-1)
    ref_rms = float(np.sqrt(np.mean(ref**2)))
    sig_rms = float(np.sqrt(np.mean(sig**2)))
    if sig_rms < eps:
        return sig
    scaled: Waveform = sig * (ref_rms / sig_rms)
    return scaled


@dataclass
class VoiceConverter:
    """零样本语音转换器：把源语音的音色替换为目标说话人的音色。"""

    feature_config: FeatureConfig = field(default_factory=FeatureConfig)
    conversion_config: ConversionConfig = field(default_factory=ConversionConfig)

    def _log_magnitude(self, audio: Waveform) -> FeatureMatrix:
        cfg = self.feature_config
        spec = stft(audio, cfg.n_fft, cfg.hop_length, cfg.win_length, cfg.window)
        return safe_log(np.abs(spec), _LOG_EPS)

    def speaker_stats(self, audio: Waveform) -> ChannelStats:
        """目标说话人的每频带对数幅度统计量，可预先计算后复用。"""
        return channel_stats(self._log_magnitude(audio))

    def convert_spectrogram(self, source: Waveform, target: Waveform) -> FeatureMatrix:
        """特征域转换：源内容 + 目标音色统计量 → 转换后的对数幅度谱。"""
        content, _ = instance_normalize(self._log_magnitude(source))
        return apply_stats(content, self.speaker_stats(target))

    def convert_with_stats(
        self,
        source: Waveform,
        target_stats: ChannelStats,
        length: int | None = None,
    ) -> Waveform:
        """用预先算好的目标统计量转换 ``source``，便于对多段源语音复用同一目标音色。"""
        source_len = np.asarray(source, dtype=np.float64).reshape(-1).shape[0]
        content, _ = instance_normalize(self._log_magnitude(source))
        magnitude: FeatureMatrix = np.exp(apply_stats(content, target_stats))
        converted = griffin_lim(
            magnitude,
            self.feature_config,
            self.conversion_config,
            length=length if length is not None else source_len,
        )
        if self.conversion_config.preserve_energy:
            converted = _match_rms(converted, source)
        return converted

    def convert(self, source: Waveform, target: Waveform, length: int | None = None) -> Waveform:
        """把 ``source`` 的音色替换为 ``target`` 的音色，返回合成波形。"""
        return self.convert_with_stats(source, self.speaker_stats(target), length=length)


__all__ = ["VoiceConverter"]
