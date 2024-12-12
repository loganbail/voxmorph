"""示例 03：转换质量与说话人相似度评价。

运行：``python examples/03_evaluate_conversion/run.py``
"""

from __future__ import annotations

from voxmorph import VoiceConverter
from voxmorph.datasets import synth_speaker
from voxmorph.evaluation.quality import (
    log_spectral_distance,
    mel_cepstral_distortion,
    signal_to_noise_ratio,
)
from voxmorph.evaluation.similarity import speaker_similarity


def main() -> None:
    source = synth_speaker("alice", content_seed=4, duration=1.2)
    target = synth_speaker("carol", content_seed=8, duration=1.2)
    converted = VoiceConverter().convert(source, target)

    print("以目标语音为参考的客观指标：")
    print(f"  MCD  (梅尔倒谱失真, 越小越好): {mel_cepstral_distortion(target, converted):.3f}")
    print(f"  LSD  (对数谱距离,   越小越好): {log_spectral_distance(target, converted):.3f}")
    print(f"  SNR  (信噪比 dB):             {signal_to_noise_ratio(target, converted):.3f}")
    print(f"  说话人相似度 (越大越好):       {speaker_similarity(converted, target):.3f}")


if __name__ == "__main__":
    main()
