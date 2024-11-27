"""示例 01：从一段语音中提取 mel 谱与 MFCC 特征。

运行：``python examples/01_extract_features/run.py``
"""

from __future__ import annotations

import numpy as np

from voxmorph.config import FeatureConfig
from voxmorph.datasets import synth_speaker
from voxmorph.features.mel import melspectrogram
from voxmorph.features.mfcc import mfcc


def main() -> None:
    cfg = FeatureConfig()
    wav = synth_speaker("carol", content_seed=3, duration=1.0)
    print(f"波形: {wav.shape[0]} 采样点 @ {cfg.sample_rate} Hz")

    mel = melspectrogram(wav, cfg)
    mfccs = mfcc(wav, cfg)
    print(f"mel 谱:  {mel.shape}  (帧数, n_mels)")
    print(f"MFCC:    {mfccs.shape}  (帧数, n_mfcc)")
    print(f"mel 能量范围: [{float(mel.min()):.4g}, {float(mel.max()):.4g}]")
    print(f"每帧平均能量: {float(np.mean(mel)):.4g}")


if __name__ == "__main__":
    main()
