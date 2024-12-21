# 贡献指南

欢迎提交 issue 和 PR！本项目坚持离线优先、依赖极简，请在贡献时保持这一取向。

## 开发环境

```bash
uv sync --extra dev
uv run pytest
```

## 提交前检查

请确保以下命令全部通过（CI 也会执行同样的检查）：

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov=voxmorph
```

也可以安装 pre-commit 钩子自动执行：

```bash
uv run pre-commit install
```

## 约定

- **代码风格**：由 `ruff` 统一 lint 与格式化，行宽 100。
- **类型标注**：公开函数必须带类型标注，`mypy` 需通过；注意 NumPy 的
  `no-any-return`——返回数组时优先赋值给带标注的局部变量。
- **测试**：新增逻辑请配套测试；数值算法请给出与参考实现的误差量级或解析性质
  （如 Parseval、COLA 重建）。
- **注释与文档**：面向中文读者，注释解释「为什么」而非「做了什么」。
- **提交信息**：可用 Conventional Commits，也可用简短描述，保持一次提交只做一件事。

## 分支与发布

`main` 为主分支。发布通过打 `vX.Y.Z` 标签触发 `release` 工作流，同时更新
`CHANGELOG.md`。
