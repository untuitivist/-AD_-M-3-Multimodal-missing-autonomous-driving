# 第三方代码

这里存放外部代码、官方发布版本和 baseline 仓库。

当上游仓库公开且稳定时，优先使用 Git 子模块。如果必须使用快照，需要记录：

- 上游 URL；
- commit hash 或 release tag；
- 本地修改内容；
- 许可证兼容性；
- 在本文复现实验中的具体作用。

不要把大型数据集、检查点或生成的实验输出混入本目录。

## 已接入仓库

| 目录 | 上游仓库 | 接入方式 | 备注 |
| --- | --- | --- | --- |
| `Cross-Modal-Proxy-Tokens/` | `git@github.com:CSIPlab/Cross-Modal-Proxy-Tokens.git` | Git submodule | Cross-Modal Proxy Tokens 相关参考实现。 |
| `BML_TPAMI2024/` | `git@github.com:GeWu-Lab/BML_TPAMI2024.git` | Git submodule | BML TPAMI 2024 相关参考实现。 |
