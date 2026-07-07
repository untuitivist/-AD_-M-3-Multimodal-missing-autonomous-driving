# $AD_{M^3}$: Multimodal Missing Autonomous Driving

本仓库用于组织 `$AD_{M^3}$: Multimodal Missing Autonomous Driving` 的科研文章代码、对比实验、参考文献、复现实验配置和最终结果材料。当前内容是开源科研项目骨架，后续应在此基础上逐步补充自动驾驶多模态缺失场景下的方法实现、数据处理、训练评估流程和论文结果。

## 目录结构

```text
.
├── assets/               # 可公开的静态资源，例如示意图、小型演示素材
├── baselines/            # 对比方法的实现、适配器和配置片段
├── configs/              # 数据、模型、实验和 baseline 配置
├── data/                 # 本地数据；默认不纳入 Git
├── docs/                 # 项目文档、方法说明和复现实验说明
├── .envs/                # 本地环境目录；真实环境文件不纳入 Git
├── experiments/          # 训练运行、日志、检查点和实验元信息
├── models/               # 本地预训练权重和训练检查点
├── notebooks/            # 探索性分析 notebook
├── references/           # 参考论文、链接、笔记和引用信息
├── results/              # 论文图表、报告和对比实验汇总结果
├── scripts/              # 数据处理、训练、评估、可视化和 baseline 入口脚本
├── src/missing_modality/ # 可复用源码包
├── tests/                # 单元测试和集成测试
├── third-parties/        # 第三方代码、官方 baseline、Git 子模块或版本化快照
└── tools/                # 仓库内辅助工具
```

## 复现约定

- 可复用实现放在 `src/missing_modality/`。
- 可执行流程放在 `scripts/`，并通过显式配置文件驱动。
- 本地环境统一放在 `.envs/`，命名格式为 `{项目名}-{环境种类}`，例如 `missing-modality-uv`、`hawor-uv`、`sqrtVINS-docker`。
- 环境构建脚本放在 `scripts/env/`，必须纳入 Git，不能被 `.gitignore` 屏蔽。
- 完整实验配置放在 `configs/experiment/`。
- 对比实验配置、实现和入口分别放在 `configs/baselines/`、`baselines/`、`scripts/baselines/`。
- 第三方官方代码优先放在 `third-parties/`，建议使用 Git 子模块或记录清楚的版本快照。
- 数据、检查点、训练日志和大规模生成结果不直接提交到 Git。
- 论文最终图、表和报告整理到 `results/figures/`、`results/tables/`、`results/reports/`。

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[dev]"
pytest
```

推荐使用仓库内一键脚本构建标准环境：

```powershell
.\scripts\env\build-missing-modality-uv.ps1
```

## 当前状态

仓库目前完成了科研开源项目骨架初始化。下一步应补充真实方法代码、数据集适配器、baseline 复现脚本、实验配置和论文结果记录。
