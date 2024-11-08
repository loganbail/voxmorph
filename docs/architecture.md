# 架构

voxmorph 的处理链路可以分成四层：**信号前端 → 解耦 → 转换/评价 → 命令行**。
所有数组统一采用**时间在前**的布局，即形状为 `(帧数, 频带数)`。

```
                ┌─────────────────────────── voxmorph ───────────────────────────┐
  WAV ──▶ audio.io ──▶ features(stft/mel/mfcc) ──▶ disentangle ──▶ convert ──▶ WAV
              │              │                         │              │
          resample       griffinlim              instance_norm    griffin_lim
                                                 speaker/content   (幅度域 AdaIN)
                                                        │
                                                   evaluation(quality/similarity)
```

## 模块划分

| 模块 | 职责 |
| --- | --- |
| `audio.io` | 基于标准库 `wave` 的 WAV 读写（8/16/32-bit PCM） |
| `audio.resample` | 线性插值重采样 |
| `features.window` | Hann / Hamming 窗 |
| `features.stft` | STFT 与逆 STFT（加窗重叠相加，满足 COLA 时近似完美重建） |
| `features.mel` | mel 滤波器组、mel 谱、对数 mel 与近似逆映射 |
| `features.mfcc` | 正交 DCT-II 与 MFCC |
| `features.griffinlim` | 快速 Griffin-Lim 声码器 |
| `disentangle.instance_norm` | 实例归一化与 AdaIN |
| `disentangle.content` | 说话人无关的内容编码器 |
| `disentangle.speaker` | 说话人嵌入与目标统计量 |
| `convert` | 零样本语音转换器 |
| `evaluation` | 转换质量与说话人相似度指标 |
| `backends` | 可插拔 FFT 后端（NumPy / 可选 PyTorch） |
| `datasets` | 合成信号与合成说话人，用于离线示例和测试 |

## 数据流

1. **前端**：`stft` 把波形切帧、加窗、做 rFFT，得到复数谱；`mel` / `mfcc` 在其上派生特征。
2. **解耦**：对（对数幅度或对数 mel）谱做实例归一化，逐频带去掉均值与方差，
   得到内容表示；被去掉的均值/方差即说话人音色。
3. **转换**：用目标说话人的逐频带统计量对源内容做 AdaIN，得到转换后的对数幅度谱，
   取指数还原为线性幅度谱后交给 Griffin-Lim 合成波形。
4. **评价**：`evaluation` 在波形或谱层面计算客观指标。

## 后端抽象

`backends.Backend` 只约定 `rfft` / `irfft` 两个方法。`stft` / `istft` 默认使用
`NumpyBackend`，也可以传入 `backend="torch"` 切换到 GPU/Torch 实现，
其余代码无需改动。
