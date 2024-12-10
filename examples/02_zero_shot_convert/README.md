# 示例 02：零样本音色转换

把源说话人（alice）的内容，用目标说话人（bob）的音色重新合成，
并打印转换前后与目标说话人的相似度对比。

```bash
python examples/02_zero_shot_convert/run.py
```

转换结果会写到临时目录下的 `converted.wav`。两个说话人都是离线合成的，
因此不需要任何真实语料。
