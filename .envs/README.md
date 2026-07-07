# 本地环境目录

这里存放本项目的本地运行环境。真实环境文件默认不纳入 Git，只保留说明文件。

环境命名格式：

```text
{项目名}-{环境种类}
```

示例：

- `missing-modality-uv`：本项目基于 uv 的 Python 环境。
- `hawor-uv`：HaWoR 相关 uv 环境。
- `sqrtVINS-docker`：sqrtVINS 相关 Docker 环境说明或挂载目录。

约定：

- 环境构建脚本放在 `scripts/env/`，并纳入 Git。
- 不要把虚拟环境包、Docker 镜像层、缓存、检查点或数据文件提交到仓库。
- 若环境需要特殊 CUDA、驱动或系统依赖，应在对应环境目录的 `README.md` 中记录。
