"""示例 02：零样本任意到任意音色转换。

用两个内置合成说话人演示：源提供“说什么”，目标提供“谁在说”。
运行：``python examples/02_zero_shot_convert/run.py``
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from voxmorph import VoiceConverter, write_wav
from voxmorph.config import ConversionConfig
from voxmorph.datasets import synth_speaker
from voxmorph.evaluation.similarity import speaker_similarity


def main() -> None:
    source = synth_speaker("alice", content_seed=1, duration=1.5)
    target = synth_speaker("bob", content_seed=9, duration=1.5)

    converter = VoiceConverter(conversion_config=ConversionConfig(griffin_lim_iters=80))
    converted = converter.convert(source, target)

    print("说话人相似度（余弦，越大越像目标）：")
    print(f"  转换前  source vs target = {speaker_similarity(source, target):.3f}")
    print(f"  转换后  output vs target = {speaker_similarity(converted, target):.3f}")

    out_dir = Path(tempfile.mkdtemp(prefix="voxmorph_"))
    out_path = out_dir / "converted.wav"
    write_wav(out_path, converted, 16_000)
    print(f"已写出转换结果: {out_path}")


if __name__ == "__main__":
    main()
