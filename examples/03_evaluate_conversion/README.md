# 示例 03：转换质量评价

对一次零样本转换，计算相对目标语音的 MCD、LSD、SNR 与说话人相似度。

```bash
python examples/03_evaluate_conversion/run.py
```

这些指标既可用于横向比较不同配置（如 Griffin-Lim 迭代次数），也可作为
回归测试的参考基线。
