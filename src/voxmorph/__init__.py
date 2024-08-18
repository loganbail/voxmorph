"""voxmorph —— 零样本任意到任意（any-to-any）语音转换工具包。

核心思路：把语音拆成“语言内容”与“说话人音色”两部分，转换时保留源语音的
内容表示，替换为目标说话人的音色统计量，再重新合成波形。

常用入口：

* :class:`~voxmorph.convert.VoiceConverter` —— 一步完成零样本音色转换；
* :class:`~voxmorph.disentangle.speaker.SpeakerEncoder` —— 说话人嵌入；
* :class:`~voxmorph.disentangle.content.ContentEncoder` —— 说话人无关的内容表示；
* :class:`~voxmorph.config.FeatureConfig` / :class:`~voxmorph.config.ConversionConfig`。
"""

from __future__ import annotations

from voxmorph._version import __version__
from voxmorph.audio.io import read_wav, write_wav
from voxmorph.config import ConversionConfig, FeatureConfig
from voxmorph.convert import VoiceConverter
from voxmorph.disentangle.content import ContentEncoder
from voxmorph.disentangle.speaker import SpeakerEncoder

__all__ = [
    "__version__",
    "FeatureConfig",
    "ConversionConfig",
    "VoiceConverter",
    "SpeakerEncoder",
    "ContentEncoder",
    "read_wav",
    "write_wav",
]
