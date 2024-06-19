"""任意到任意（any-to-any）零样本语音转换器。

转换流程完全基于统计量重组，无需训练，因此对未见过的说话人也能直接使用：

1. 提取源语音的 log-mel，实例归一化后得到 **内容表示**；
2. 从目标语音（或预先算好的统计量）取出 **音色统计量**；
3. 用目标统计量对内容做 AdaIN 重组，得到转换后的 log-mel；
4. 近似还原到线性幅度谱，再用 Griffin-Lim 合成波形。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from voxmorph.config import ConversionConfig, FeatureConfig
from voxmorph.disentangle.instance_norm import (
    apply_stats,
    channel_stats,
    instance_normalize,
)
from voxmorph.features.mel import log_mel, melspectrogram
from voxmorph.typing import FeatureMatrix, Waveform


@dataclass
class VoiceConverter:
    """零样本语音转换器：把源语音的音色替换为目标说话人的音色。"""

    feature_config: FeatureConfig = field(default_factory=FeatureConfig)
    conversion_config: ConversionConfig = field(default_factory=ConversionConfig)

    def _log_mel(self, audio: Waveform) -> FeatureMatrix:
        return log_mel(melspectrogram(audio, self.feature_config))

    def convert_mel(self, source: Waveform, target: Waveform) -> FeatureMatrix:
        """特征域转换：源内容 + 目标音色统计量 → 转换后的 log-mel。"""
        content, _ = instance_normalize(self._log_mel(source))
        target_stats = channel_stats(self._log_mel(target))
        return apply_stats(content, target_stats)
