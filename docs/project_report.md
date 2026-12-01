# AD-M3 三模态缺失自动驾驶实验 — 项目报告

---

## 一、项目概述

本项目的全称为 **AD-M3 (Autonomous Driving with Multi-Modal Missing Modality)**，研究在自动驾驶场景下，当部分传感器模态缺失（Camera、LiDAR、RADAR 中任意一个缺失）时，如何通过多模态相互调制来维持模型性能。

项目实现了一个**三模态特征提取 + 任务特定的输出头 + 6种调制方法**的完整实验框架，在 **nuScenes 数据集**上执行 4 种任务（分类、检测、深度补全、轨迹预测），每种任务对比 7 种模型配置（1 个基线与 6 种调制方法），共 28 个注册模型 × 4 种评估场景 = **112 组评估结果**。

---

## 二、核心代码文件引用关系（学习必读）

### 2.1 文件依赖图（箭头表示 import 关系）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           入口脚本层                                          │
│  scripts/train/grid_search.py                                               │
│  scripts/train/run_all_experiments.py                                       │
│           │                                                                  │
│           │ import                                                           │
│           ▼                                                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                           训练层                                              │
│  src/missing_modality/training/__init__.py                                  │
│           │                                                                  │
│     ┌─────┼──────────────────┐                                              │
│     │     │                  │                                               │
│     ▼     ▼                  ▼                                               │
│  trainer.py  evaluator.py   ──────►  utils/logger.py                        │
│     │     │                                                                  │
│     │     │                  ┌──────────────────────────────────┐           │
│     │     │                  │                                  │           │
│     ▼     ▼                  ▼                                  │           │
├─────────────────────────────────────────────────────────────── models/__init__.py
│                           模型层                              │           │
│                                                               │           │
│  models/__init__.py ◄─────────────────────────────────────────┘           │
│     │                                                                       │
│     ├──────────────────┬──────────────────┐                                │
│     │                  │                  │                                 │
│     ▼                  ▼                  ▼                                 │
│  base_task_model.py  modulations.py    task_models.py                     │
│     │                  │                  │                                 │
│     │◄─────────────────┤                  │                                 │
│     │   (继承/组合)     │                  │                                 │
│     │                  └──────────────────┤                                 │
│     │                                     │                                 │
│     └─────────────────────────────────────┘                                 │
│                                                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                           数据层                                              │
│  src/missing_modality/data/__init__.py                                      │
│     │                                                                       │
│     ├──────────────────┬──────────────────┬──────────────────┐            │
│     │                  │                  │                  │             │
│     ▼                  ▼                  ▼                  ▼             │
│  dataset.py       transforms.py      depth_dataset.py   detection_dataset.py
│     │                  │                  │                  │             │
│     │◄─────────────────┤                  │                  │             │
│     │   (继承)          │                  │                  │             │
│     │                  └──────────────────┴──────────────────┘            │
│     │                                     │                                │
│     └─────────────────────────────────────┴──────────────────── prediction_dataset.py
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 每个文件的详细引用关系

#### 入口脚本
| 文件 | import | 被谁调用 |
|------|--------|----------|
| `scripts/train/grid_search.py` | `training.__init__`, `models.__init__`, `data.__init__` | 用户命令行 |
| `scripts/train/run_all_experiments.py` | `training.__init__` | 用户命令行 |

#### 训练层
| 文件 | import | 被谁调用 |
|------|--------|----------|
| `training/__init__.py` | `trainer.Trainer`, `evaluator.Evaluator`, `models.create_model`, `data.get_data_loaders` | 入口脚本 |
| `training/trainer.py` | `utils.logger.ExperimentLogger` | `training/__init__.py` |
| `training/evaluator.py` | `torch.nn`, `torch.amp` | `training/__init__.py` |

#### 模型层
| 文件 | import | 被谁调用 |
|------|--------|----------|
| `models/__init__.py` | `base_task_model.*`, `modulations.*`, `task_models.*` | `training/__init__.py`, 入口脚本 |
| `models/base_task_model.py` | `torch.nn`, `modulations.FiLMGenerator`, `modulations.FiLMResidualBlock` | `models/__init__.py`, `task_models.py` |
| `models/modulations.py` | `torch.nn`, `torch.autograd` | `models/__init__.py`, `base_task_model.py` |
| `models/task_models.py` | `base_task_model.*` | `models/__init__.py` |

#### 数据层
| 文件 | import | 被谁调用 |
|------|--------|----------|
| `data/__init__.py` | `dataset.*`, `transforms.*`, `depth_dataset.*`, `detection_dataset.*`, `prediction_dataset.*` | `training/__init__.py`, 入口脚本 |
| `data/dataset.py` | `torch.utils.data`, `transforms.UrbanMultiSensorTransform` | `data/__init__.py`, `depth_dataset.py`, `detection_dataset.py`, `prediction_dataset.py` |
| `data/transforms.py` | `torchvision.transforms`, `torch` | `data/__init__.py`, `dataset.py` |
| `data/depth_dataset.py` | `dataset.UrbanMultiSensorDataset` | `data/__init__.py` |
| `data/detection_dataset.py` | `dataset.UrbanMultiSensorDataset` | `data/__init__.py` |
| `data/prediction_dataset.py` | `dataset.UrbanMultiSensorDataset` | `data/__init__.py` |

#### 工具层
| 文件 | import | 被谁调用 |
|------|--------|----------|
| `utils/__init__.py` | `logger.ExperimentLogger` | `training/trainer.py` |
| `utils/logger.py` | `torch.utils.tensorboard`, `matplotlib`, `json` | `utils/__init__.py` |

---

## 三、核心调用链路（学习必读）

### 3.1 从命令行到模型实例化

```
用户命令
    │
    ▼
scripts/train/grid_search.py
    │
    ├──► src/missing_modality/training/__init__.py::run_experiment()
    │         │
    │         ├──► data/__init__.py::get_data_loaders()
    │         │         │
    │         │         └──► dataset.py::UrbanMultiSensorDataset
    │         │                   └──► transforms.py::UrbanMultiSensorTransform
    │         │
    │         ├──► models/__init__.py::create_model(task_method)
    │         │         │
    │         │         └──► MODELS[task_method](**kwargs)  ← 查找注册表
    │         │                   │
    │         │                   └──► task_models.py 中的注册类
    │         │                             │
    │         │                             └──► 继承 base_task_model.py 中的基类
    │         │                                       │
    │         │                                       └──► 组合 modulations.py 中的调制方法
    │         │
    │         └──► trainer.py::Trainer.train()
    │                   │
    │                   └──► evaluator.py::Evaluator.evaluate()
    │                             └──► logger.py::ExperimentLogger
    │
    └──► 保存结果到 experiments/ 目录
```

### 3.2 模型实例化的完整路径

```python
# Step 1: 入口脚本调用 create_model
model = create_model("classification_opm", **kwargs)
#                     ↓
# Step 2: models/__init__.py 查找注册表
MODELS = {
    "classification_opm": ClassificationOPM,  # ← task_models.py 中注册
    ...
}
#                     ↓
# Step 3: task_models.py 中的类定义
@register_model("classification_opm")
class ClassificationOPM(BaseClassificationModel):
    def __init__(self, fusion_method="opm", **kwargs):
        super().__init__(fusion_method=fusion_method, **kwargs)
#                     ↓
# Step 4: base_task_model.py 中的基类
class BaseClassificationModel(BaseTaskModel):
    def __init__(self, fusion_method="identity", **kwargs):
        super().__init__(**kwargs)
        self.fusion = self._build_fusion(fusion_method)  # ← 构建调制方法
#                     ↓
# Step 5: modulations.py 中的调制方法
class OPMModulation(nn.Module):
    def forward(self, features):
        # OPM 算法核心逻辑
        ...
```

### 3.3 数据加载的完整路径

```python
# Step 1: 入口脚本调用 get_data_loaders
loaders = get_data_loaders(root_dir, batch_size=32, task_type="classification")
#                     ↓
# Step 2: data/__init__.py 选择数据集类
TASK_DATASET_MAP = {
    "classification": UrbanMultiSensorDataset,
    "depth": DepthDataset,
    ...
}
#                     ↓
# Step 3: 实例化数据集
dataset = UrbanMultiSensorDataset(root_dir, split="train", transform=...)
#                     ↓
# Step 4: dataset.py 加载 JSON 元数据
self.samples = json.load(open("sample.json"))
self.categories = json.load(open("category.json"))
#                     ↓
# Step 5: transforms.py 预处理
class UrbanMultiSensorTransform:
    def __call__(self, sample):
        # Camera: Resize → Normalize → ColorJitter
        # LiDAR: RandomDownsample → ZeroPad
        # RADAR: RandomDownsample → ZeroPad
        ...
```

---

## 四、核心算法逻辑（学习必读）

### 4.1 三模态编码流程

```python
# base_task_model.py::BaseTaskModel.encode()

def encode(self, camera, lidar, radar):
    # Step 1: LiDAR 编码
    lidar_feat = self.lidar_encoder(lidar)  # → (B, 512)

    # Step 2: RADAR 编码
    radar_feat = self.radar_encoder(radar)  # → (B, 512)

    # Step 3: 构建 Camera 的条件特征
    if self.fusion_method != "identity":
        cond_feat = torch.cat([lidar_feat, radar_feat], dim=1)  # → (B, 1024)
    else:
        cond_feat = None  # identity 方法不使用条件

    # Step 4: Camera 编码（带 FiLM 调制）
    camera_feat = self.camera_encoder(camera, cond_feat)  # → (B, 512)

    # Step 5: 返回三模态特征
    return {
        "camera": camera_feat,   # (B, 512)
        "lidar": lidar_feat,     # (B, 512)
        "radar": radar_feat,     # (B, 512)
    }
```

### 4.2 FiLM 调制机制

```python
# base_task_model.py::FiLMGenerator + FiLMResidualBlock

# Step 1: FiLM Generator 生成 γ, β
class FiLMGenerator(nn.Module):
    def forward(self, cond_feat):  # cond_feat: (B, 1024)
        params = self.net(cond_feat)  # → (B, C*2)
        gamma, beta = params.chunk(2, dim=-1)  # → (B, C) each
        return gamma, beta

# Step 2: FiLM Residual Block 应用调制
class FiLMResidualBlock(nn.Module):
    def forward(self, x, cond_feat):
        feat = self.block(x)  # → (B, C, H, W)
        gamma, beta = self.film_generator(cond_feat)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # → (B, C, 1, 1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)    # → (B, C, 1, 1)
        # 恒等初始化：(1+gamma)*feat+beta，初始时gamma=0 → 1*feat+0 = feat
        return (1 + gamma) * feat + beta
```

### 4.3 OPM（Online Performance Modulation）算法

```python
# modulations.py::OPMModulation

def forward(self, features, per_modality_logits):
    # Step 1: 计算每模态性能（softmax 置信度）
    performances = self._compute_performances(per_modality_logits)
    # performances = {"camera": 0.8, "lidar": 0.6, "radar": 0.4}

    # Step 2: 动态计算丢弃概率 q
    q = self.calcu_q(performances, q_base=0.2)
    # q = {"camera": 0.0, "lidar": 0.1, "radar": 0.3}  # 性能高的模态 q 小

    # Step 3: 执行 Bernoulli 丢弃
    modulated, valid_mask = self.execute_drop(features, q)
    # valid_mask: (B,) 表示样本是否被丢弃

    # Step 4: 期望修正梯度（自定义 autograd）
    return modulated, valid_mask, q
```

### 4.4 OGM（Online Gradient Modulation）算法

```python
# modulations.py::OGMModulation + trainer.py

# 训练时：backward 后缩放梯度
def backward_hook(self, performances):
    # Step 1: 计算梯度系数
    avg_all = sum(performances.values()) / len(performances)
    coeffs = {}
    for mod, perf in performances.items():
        ratio = perf / avg_all
        coeff = 1 - torch.tanh(self.alpha * torch.relu(ratio - 1))
        coeffs[mod] = max(coeff, 0.3)  # 最小 0.3 防止完全抑制

    # Step 2: 缩放编码器梯度
    for name, param in self.encoder.named_parameters():
        if 'camera' in name:
            param.grad *= coeffs['camera']
        elif 'lidar' in name:
            param.grad *= coeffs['lidar']
        elif 'radar' in name:
            param.grad *= coeffs['radar']
```

---

## 五、项目文件结构

```
src/missing_modality/              ← 核心代码包
├── __init__.py                     # 包入口，导出 models/data/training/utils 四个子模块
├── models/                         # 模型层
│   ├── __init__.py                 # 模型注册表（register_model / create_model）+ 28个模型导入
│   ├── base_task_model.py          # 三模态编码器 + 任务头 + 任务基类
│   ├── modulations.py              # 6种调制方法的完整实现
│   └── task_models.py              # 28个注册模型（4任务×7方法）
├── data/                           # 数据层
│   ├── __init__.py                 # get_data_loaders 工厂函数 + 任务→数据集映射
│   ├── dataset.py                  # UrbanMultiSensorDataset 基类数据集
│   ├── transforms.py               # 三模态数据预处理管线
│   ├── depth_dataset.py            # 深度补全任务数据集
│   ├── detection_dataset.py        # 3D检测任务数据集
│   └── prediction_dataset.py       # 轨迹预测任务数据集
├── training/                       # 训练层
│   ├── __init__.py                 # run_experiment 实验入口 + TASK_MODEL_MAP 映射
│   ├── trainer.py                  # Trainer 训练器（梯度缩放、AMP、早停、余弦退火）
│   └── evaluator.py                # Evaluator 评估器（全模态 + 3种缺失场景评估）
└── utils/                          # 工具层
    ├── __init__.py                 # 导出 ExperimentLogger
    └── logger.py                   # ExperimentLogger（TensorBoard + JSON + 训练曲线图）

scripts/train/                      ← 实验运行脚本
├── grid_search.py                  # 网格搜索（阶段1: 找最佳超参数，阶段2: 验证稳定性）
├── run_all_experiments.py          # 24组实验主入口（4任务×6方法）
└── stagewise_pretrain.py           # 两阶段解耦训练（单模态编码器预训练→冻结微调任务头）

scripts/eval/
└── evaluate_identity_checkpoints.py  # 从已有 identity 检查点评估模型
```

---

## 六、各 Python 文件详细职能

### 6.1 `src/missing_modality/__init__.py`
**职能：** 包入口文件。
- 将 `models`、`data`、`training`、`utils` 四个子模块导出为包的公开 API
- 声明版本号 `__version__ = "0.1.0"`

### 6.2 `src/missing_modality/models/__init__.py`
**职能：** 模型注册表与工厂函数。
- 实现 `register_model(name)` 装饰器（将类注册到全局 `MODELS` 字典）
- 实现 `create_model(method, **kwargs)` 工厂函数（从注册表中按名称查找并实例化）
- 导入所有基础组件和 28 个注册模型，使 `__all__` 包含完整的公开 API

### 6.3 `src/missing_modality/models/base_task_model.py`
**职能：** 神经网络架构的核心——三模态编码器 + 任务头。
- **CameraEncoder**：ResNet-18 骨干网络 + per-stage FiLM 注入
  - 4 个 stage（64→128→256→512 通道），每个 stage 2 个 BasicBlock
  - 每个 stage 后连接一个 `FiLMResidualBlock`，由 `FiLMGenerator(cond_dim=1024)` 生成 γ,β
  - 前向：cond_feat=None 时退化为纯 ResNet-18，有 cond_feat 时执行 FiLM 调制
  - 适配器插入点：[maxpool, stage1, stage2, stage3, stage4, fc]
- **LidarEncoder**：MLP(4→64→128→256) → maxpool(dim=1) → fc(256→512)
- **RadarEncoder**：MLP(4→32→64→128) → maxpool(dim=1) → fc(128→512)
- **BaseTaskModel.encode()**：三模态编码核心逻辑
  - LiDAR → 512-dim, RADAR → 512-dim
  - 非 identity 方法时 concat 得到 1024-dim cond_feat 驱动 Camera 的 FiLM
  - Camera → ResNet-18 + FiLM → 512-dim
  - 返回 `{"camera": 512, "lidar": 512, "radar": 512}`
- **任务头**：
  - `ClassificationHead`：concat(3×512=1536) → Linear(1536→512) → ReLU → Dropout(0.3) → Linear(512→23)
  - `DetectionHead`：concat(1536) → Linear(1536→512→256) → class_fc(256→23) + bbox_fc(256→8)
  - `DepthDecoder`：Linear(512→64×16×21) → view → 3×ConvTranspose2d → interpolate
  - `TrajectoryHead`：GRU(1536→512) → fc(512→12) → view(B, 6, 2)
- **4 个任务基类**：`BaseClassificationModel`、`BaseDetectionModel`、`BaseDepthModel`、`BasePredictionModel`
  - 每个包含 `encode()` + `compute_loss()` + `get_metrics()` 的完整实现

### 6.4 `src/missing_modality/models/modulations.py`
**职能：** 6 种调制方法的实现（本项目核心算法文件）。

| 方法 | 类名 | 核心机制 |
|------|------|----------|
| Identity | `IdentityModulation` | 恒等映射，不做任何调制，作为基线 |
| FiLM | `FiLMModulation` | 使用 MutualFiLMBlock 对三模态做相互 FiLM 调制 |
| OPM | `OPMModulation` | FiLM + 概率丢弃调制（p_exe=0.7, q_base=0.2），含自定义梯度 |
| OGM | `OGMModulation` | FiLM + 梯度调制（alpha=1.0），backward 后缩放梯度 |
| ScaleShift | `ScaleShiftModulation` | SSF 适配器：h_out = gamma * h_in + beta |
| AddLayer | `AddLayerModulation` | BitFit 适配器：h_out = h_in + beta（仅偏置） |
| AddMatrix | `AddMatrixModulation` | LoRA 适配器：h_out = h_in + h_in @ A @ B (r=32) |

关键算法细节：
- **OPM**：`_compute_performances()` 计算每模态 softmax 置信度 → `calcu_q()` 动态计算丢弃概率 → `execute_drop()` 执行 Bernoulli 丢弃 + 期望修正
- **OGM**：`_compute_coeffs()` 公式 `coeff_m = 1 − tanh(α · relu(perf_m/avg_all − 1))` → 训练循环中缩放编码器梯度
- **SSF/BitFit/LoRA**：基于适配器模式，forward() 中 features 直接传入编码器，适配器在 `CameraEncoder`/`LidarEncoder`/`RadarEncoder` 内部按 index 执行

### 6.5 `src/missing_modality/models/task_models.py`
**职能：** 28 个注册模型的声明。
- 每个任务 7 个模型：identity / film / opm / ogm / scale_shift / add_layer / add_matrix
- 通过 `@register_model("{task}_{method}")` 注册到 `MODELS` 字典
- 每个模型类是一个简单的继承：`class ClassificationOPM(BaseClassificationModel): pass`

### 6.6 `src/missing_modality/data/__init__.py`
**职能：** 数据加载的工厂函数。
- `TASK_DATASET_MAP`：任务类型到数据集类的映射
- `get_data_loaders(root_dir, batch_size, ..., task_type)`：返回 `{"train": DataLoader, "val": DataLoader, "test": DataLoader}`
  - 为每个 split 创建对应数据集 + transform → DataLoader
  - 使用独立的 `torch.Generator` 确保 shuffle 可重复

### 6.7 `src/missing_modality/data/dataset.py`
**职能：** 三模态数据集基类。
- `UrbanMultiSensorDataset`：从 nuScenes 的 JSON 元数据加载样本
  - 加载 8 个 JSON 文件：sample.json、sensor.json、calibrated_sensor.json、sample_data.json、category.json、sample_annotation.json、instance.json、ego_pose.json
  - **类别数动态计算**：从 `category.json` 读取实际条目数（23 类），无需硬编码
  - **过滤逻辑**：`_filter_samples_with_real_data()` 扫描磁盘传感器文件，只保留三模态都有真实文件的样本
  - **预加载支持**：可将整个 split 的数据预加载到内存加速训练
  - 每样本返回：`{"camera": (3,128,171), "lidar": (N,4), "radar": (N,4), "label": int, "modality_mask": (3,)}`
- `create_modality_mask(missing_modality)`：生成 `[camera, lidar, radar]` 存在掩码

### 6.8 `src/missing_modality/data/transforms.py`
**职能：** 三模态数据预处理管线。
- **Camera**：Resize → Normalize(ImageNet 均值/标准差) → 训练时额外 RandomHorizontalFlip + ColorJitter
- **LiDAR**：随机降采样到 1000 点 + zero padding 到固定长度
- **RADAR**：随机降采样到 200 点 + zero padding 到固定长度

### 6.9 `src/missing_modality/data/depth_dataset.py`
**职能：** 深度补全任务数据集。
- 继承 `UrbanMultiSensorDataset`，重写 `__getitem__`
- 将 LiDAR 点云通过相机内参投影到像素平面生成稀疏深度图
- 使用最近邻插值填充空洞得到稠密深度真值
- 输出：`depth` (稠密深度) + `sparse_depth` (稀疏深度)

### 6.10 `src/missing_modality/data/detection_dataset.py`
**职能：** 3D 目标检测任务数据集。
- 继承 `UrbanMultiSensorDataset`，返回 3D 包围盒标注
- 输出：`label` (类别) + `bbox` (8维: cx, cy, cz, w, l, h, sinθ, cosθ)

### 6.11 `src/missing_modality/data/prediction_dataset.py`
**职能：** 轨迹预测任务数据集。
- 继承 `UrbanMultiSensorDataset`，构建未来 6 帧轨迹真值
- 优先从 `sample_annotation.json` 加载真实轨迹坐标
- 回退使用基于 token 哈希的确定性随机位移
- 输出：`trajectory` (6, 2)

### 6.12 `src/missing_modality/training/__init__.py`
**职能：** 实验运行入口。
- `TASK_MODEL_MAP`：任务类型 × 调制方法 → 注册模型名的查找表
- `_build_model_kwargs()`：根据任务类型和实验配置构建模型初始化参数
- `run_experiment(experiment_config)`：完整实验流程
  1. 设置随机种子 + 确定性算法标志
  2. 创建 DataLoader（全模态训练）
  3. 通过 `create_model()` + `TASK_MODEL_MAP` 创建模型
  4. 训练（`Trainer.train()`）
  5. 评估（全模态 + 4 种缺失场景）
  6. 保存日志、JSON 结果、训练曲线图

### 6.13 `src/missing_modality/training/trainer.py`
**职能：** 训练器。
- **优化器**：AdamW (lr=5e-5, weight_decay=0.01)
- **学习率调度**：余弦退火 CosineAnnealingLR (T_max 与 epochs 同步)
- **混合精度**：AMP (GradScaler + autocast)
- **早停**：patience=15，基于验证损失或验证指标
- **梯度裁剪**：clip_grad_norm_(1.0)
- **OGM 支持**：backward() 后 `scaler.unscale_()` → 编码器梯度乘以 coeff → clip → step
- 返回完整训练历史：`{"train_loss": [], "val_loss": [], "val_metric": [], "lr": []}`

### 6.14 `src/missing_modality/training/evaluator.py`
**职能：** 评估器。
- `evaluate(test_loader)`：全模态测试集评估
- `evaluate_all_scenarios(test_loader)`：4 种场景评估
  - `full`：全模态（camera + lidar + radar）
  - `missing_camera`：仅 lidar + radar
  - `missing_lidar`：仅 camera + radar
  - `missing_radar`：仅 camera + lidar
- 支持通过 `model.compute_loss()` / `model.get_metrics()` 实现任务特定逻辑

### 6.15 `src/missing_modality/utils/logger.py`
**职能：** 实验日志记录器。
- 文本日志（逐行写入 txt）
- JSON 结果保存
- TensorBoard 可视化（训练/验证损失、指标、学习率）
- matplotlib 训练曲线图（损失 + 指标双轴图）
- 按 epoch 记录指标到 TensorBoard

---

## 七、实验设计总思路

### 7.1 研究问题

自动驾驶场景中，传感器可能因故障、遮挡或极端天气而部分缺失。本实验研究：**当 Camera / LiDAR / RADAR 三模态中任意一个模态缺失时，如何通过模态间的相互调制来维持模型性能。**

### 7.2 基线模型设计

**三模态特征提取架构：**
- **Camera 模态**：ResNet-18 骨干网络（4 stage × 2 blocks，64→128→256→512 通道）
  - 额外接受来自 LiDAR+RADAR 的 1024-dim 条件特征，通过 per-stage FiLM 注入
  - FiLM Generator 为每 stage 生成 γ (scale) 和 β (shift)，做 `(1+γ)·x + β` 通道级调制
- **LiDAR 模态**：MLP(4→64→128→256) → maxpool → fc(512)
- **RADAR 模态**：MLP(4→32→64→128) → maxpool → fc(512)
- **融合**：concat(3×512=1536) → 任务特定头

**关键设计决策：** 当 `cond_feat = None` 时（即 identity 模型），CameraEncoder 退化为纯 ResNet-18，与标准多模态融合基线一致。

### 7.3 6 种调制方法

从论文实现角度，6 种方法分为三大类：

| 类别 | 方法 | 论文来源 | 核心思想 |
|------|------|----------|----------|
| **相互调制** | FiLM | Perez et al., ECCV 2018 | 用两个模态的特征生成 γ/β 调制第三个模态 |
| **缺失感知** | OPM | BML_TPAMI2024 | 概率丢弃模态 + 期望修正梯度 |
| **缺失感知** | OGM | BML_TPAMI2024 | 根据模态性能动态缩放梯度 |
| **参数高效微调** | SSF | Lian et al., NeurIPS 2022 | 线性变换 γ·x + β |
| **参数高效微调** | BitFit | Zaken et al., ACL 2022 | 仅训练偏置项 x + β |
| **参数高效微调** | LoRA | Hu et al., ICLR 2022 | 低秩矩阵注入 x + x·A·B |

### 7.4 4 种任务

| 任务 | 输出 | 损失函数 | 评估指标 | 物理意义 |
|------|------|----------|----------|----------|
| 分类 | 23 类 logits | CrossEntropyLoss | Accuracy | 识别场景中的目标类别 |
| 检测 | 类别(23类) + 3D 包围盒(8-dim) | CrossEntropy + SmoothL1 | Accuracy | 定位并识别目标 |
| 深度补全 | 稠密深度图 (128×171) | L1Loss | MAE/RMSE | 估计场景的深度信息 |
| 轨迹预测 | 未来 6 帧轨迹 (6×2) | smooth_l1_loss | ADE/FDE | 预测目标未来运动轨迹 |

### 7.5 训练配置

| 参数 | 值 |
|------|-----|
| 优化器 | AdamW |
| 学习率 | 5e-5（网格搜索范围：1e-5 ~ 1e-4） |
| 权重衰减 | 0.01（网格搜索范围：0.001 ~ 0.1） |
| 批次大小 | 32 |
| 调度器 | 余弦退火 CosineAnnealingLR（T_max 与 epochs 同步） |
| 混合精度 | AMP (autocast + GradScaler) |
| 早停 | patience=15 |
| 梯度裁剪 | max_norm=1.0 |
| 训练轮数 | 阶段1（找最佳超参）：20轮；阶段2（验证稳定性）：150轮 |
| 随机种子 | 0, 1, 42 |
| 数据集划分 | train 60% / val 10% / test 30% |

---

## 八、方法与论文实现对应关系验证

| 方法 | 论文 | 实现关键 | 一致性 |
|------|------|----------|--------|
| FiLM | Perez et al. 2018 | (1+γ)·x + β 通道级调制, FiLMGenerator 含 hidden layer, 零初始化实现恒等 | 一致 |
| OPM | BML_TPAMI2024 | `calcu_q()` 公式、Bernoulli 丢弃 + OPMCustomAutograd 期望修正 | 一致 |
| OGM | BML_TPAMI2024 | `coeff_m = 1 − tanh(α · relu(ratio − 1))`、backward 梯度缩放 | 一致 |
| SSF | Lian et al. 2022 | `h_out = γ · h_in + β`, γ 初始为 1, β 初始为 0 | 一致 |
| BitFit | Zaken et al. 2022 | `h_out = h_in + β`, 仅训练偏置项 | 一致 |
| LoRA | Hu et al. 2022 | `h_out = h_in + h_in · A · B`, r=32, A 正态初始化, B 零初始化 | 一致 |
| CosineAnnealing | Loshchilov & Hutter 2017 | `CosineAnnealingLR(T_max=epochs)` | 一致 |
| Early Stopping | 标准实践 | patience=15，基于验证 loss 停止 | 标准 |

---

## 九、基线模型确认

用户指定的基线模型架构（已在代码中确认实现）：

| 组件 | 架构 | 验证结果 |
|------|------|----------|
| Camera 编码器 | ResNet-18（4 stage × 2 blocks） + per-stage FiLM 注入 | 已确认代码 `base_task_model.py CameraEncoder` |
| LiDAR 编码器 | MLP(4→64→128→256) → maxpool → fc(512) | 已确认代码 |
| RADAR 编码器 | MLP(4→32→64→128) → maxpool → fc(512) | 已确认代码 |
| FiLM 注入 | 1024-dim cond_feat (LiDAR+RADAR concat) → 4 个 FiLMGenerator | 已确认代码 |
| 融合方式 | concat(3×512=1536) → 任务头 | 已确认代码 |
| Identity 模型 | cond_feat=None → Camera 退化为纯 ResNet-18 | 已确认代码 `Encoder.forward()` |
