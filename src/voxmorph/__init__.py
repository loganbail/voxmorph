"""voxmorph —— 零样本任意到任意（any-to-any）语音转换工具包。

核心思路：把语音拆成“语言内容”与“说话人音色”两部分，转换时保留源语音的
内容表示，替换为目标说话人的音色统计量，再重新合成波形。
"""

from __future__ import annotations

from voxmorph._version import __version__

__all__ = ["__version__"]
