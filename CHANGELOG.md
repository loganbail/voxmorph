# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [0.1.0] - 2023-09-15

首个公开版本。

### Added

- 基于 NumPy 的信号前端：STFT / 逆 STFT、mel 滤波器组与 mel 谱、MFCC、
  快速 Griffin-Lim 声码器。
- 内容 / 音色解耦：实例归一化内容编码器、说话人嵌入编码器、AdaIN 重组。
- `VoiceConverter`：STFT 幅度域的零样本任意到任意音色转换。
- 客观评价：MCD、SNR、对数谱距离、谱收敛度，说话人相似度与等错误率。
- 可插拔 FFT 后端（NumPy 默认，可选 PyTorch）。
- 命令行：`convert` / `embed` / `features` / `evaluate`。
- 合成信号与合成说话人数据集，支持完全离线的示例与测试。

[Unreleased]: https://github.com/loganbail/voxmorph/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/loganbail/voxmorph/releases/tag/v0.1.0
