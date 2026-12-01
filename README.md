# AD-M³ 标准研究区

AD-M³ 研究自动驾驶感知中相机、激光雷达或毫米波雷达缺失时的多模态学习。代码覆盖分类、目标检测、深度补全和轨迹预测。

## 工作区结构

| 路径 | 内容 |
| --- | --- |
| `src/missing_modality/` | 数据加载、模型、训练与评估的 Python 包 |
| `configs/` | 数据、模型及实验的 YAML 配置 |
| `scripts/` | 训练、检查点评估、环境搭建入口 |
| [data/](data/README.md) | nuScenes 本地部署说明 |
| [docs/](docs/README.md) | 项目报告、数据集调研、论文与代码对照 |
| [results/](results/README.md) | 实验汇总与生成文件说明 |
| [references/](references/README.md) | 论文索引 |
| [third-parties/](third-parties/README.md) | 外部参考实现 |

## 环境与数据

在仓库根目录执行以下命令。项目声明的 Python 版本为 3.10。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

将 nuScenes 的元数据和传感器文件放入 [数据目录](data/README.md) 所示的位置。查看外部参考代码时，可运行 `git submodule update --init --recursive`。

## 实验入口

先打印分类任务的计划，确认任务、方法与运行轮数。

```powershell
.\.venv\Scripts\python.exe scripts/train/run_all_experiments.py --tasks classification --methods identity --epochs 1 --dry-run
```

| 入口 | 用途 |
| --- | --- |
| `scripts/train/run_all_experiments.py` | 多任务训练、缺失模态评估 |
| `scripts/train/grid_search.py` | 网格搜索、续训、结果汇总 |
| `scripts/train/stagewise_pretrain.py` | 单模态预训练与任务头训练 |
| `scripts/eval/evaluate_identity_checkpoints.py` | 使用已有 identity 检查点运行评估 |

实验日志和明细写入 `experiments/` 或 `results/grid/`，检查点写入 `checkpoints/`。阶段一分类实验的结果见 [阶段一实验汇总](results/reports/stage1_summary.md)。
