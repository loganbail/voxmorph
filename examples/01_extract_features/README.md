# 示例 01：特征提取

演示如何从一段（合成的）语音里提取 mel 谱和 MFCC 特征。

```bash
python examples/01_extract_features/run.py
```

输出包含波形长度、mel 谱与 MFCC 的形状，以及 mel 能量的范围。
无需任何外部音频文件，信号由 `voxmorph.datasets` 合成。
