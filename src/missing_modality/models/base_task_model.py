"""多任务基础模型类。

为所有任务（分类/检测/深度补全/轨迹预测）提供共享的：
- 三模态编码器（Camera: ResNet-18 + per-stage FiLM, LiDAR/RADAR: MLP）
- 调制方法注入
- 抽象接口 forward / compute_loss / get_metrics

架构说明：
  ThreeModalFiLMNetwork 是所有方法的基线架构：
  - LiDAR/RADAR → MLP → 512-dim → concat → 1024-dim cond_feat
  - Camera → ResNet-18 backbone + per-stage FiLM注入(cond_feat驱动)
  - Identity: plain ResNet-18（无FiLM）
  - FiLM/OGM/OPM/SSF/BitFit/LoRA: per-stage FiLM + 特征级调制
"""

import torch
import torch.nn as nn

from .modulations import create_modulation, OPMModulation, OGMModulation


# ========== ResNet-18 基础组件 ==========

class BasicBlock(nn.Module):
    """标准的ResNet-18残差块。

    结构: conv3×3 → BN → ReLU → conv3×3 → BN → +identity → ReLU
    """
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out


# ========== FiLM 组件 ==========

class FiLMGenerator(nn.Module):
    """生成γ,β参数：cond_feat → γ, β per channel。

    结构: Linear(cond_dim→256) → ReLU → Linear(256→256) → ReLU → Linear(256→C*2)
    最后层zero-init确保初始时γ=0, β=0，配合(1+γ)*feat+β实现恒等输出。

    Args:
        cond_dim: 条件特征维度（LiDAR+RADAR concat后 = 1024）
        target_channels: 目标特征通道数（每个ResNet阶段不同：64/128/256/512）
        hidden_dim: 隐藏层维度（默认256）
    """
    def __init__(self, cond_dim, target_channels, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, target_channels * 2)
        )
        # Zero-init最后一层，使初始γ=0, β=0
        # 配合 FiLMResidualBlock 的 (1+gamma)*feat+beta，初始时 1*feat+0 = feat（恒等）
        nn.init.constant_(self.net[-1].weight, 0)
        nn.init.constant_(self.net[-1].bias, 0)

    def forward(self, cond_feat):
        """生成γ, β。

        Args:
            cond_feat: (B, cond_dim) 条件特征

        Returns:
            gamma: (B, target_channels)
            beta: (B, target_channels)
        """
        params = self.net(cond_feat)
        gamma, beta = params.chunk(2, dim=-1)
        return gamma, beta


class FiLMResidualBlock(nn.Module):
    """BasicBlock后施加FiLM调制。

    前向: x → BasicBlock → feat → gamma * feat + beta
    gamma/beta由FiLMGenerator根据cond_feat生成。

    Args:
        basic_block: BasicBlock实例
        film_generator: FiLMGenerator实例
    """
    def __init__(self, basic_block, film_generator):
        super().__init__()
        self.block = basic_block
        self.film_generator = film_generator

    def forward(self, x, cond_feat):
        """前向传播。

        Args:
            x: (B, C, H, W) 输入特征
            cond_feat: (B, cond_dim) 条件特征

        Returns:
            (B, C, H, W) FiLM调制后的特征
        """
        feat = self.block(x)
        gamma, beta = self.film_generator(cond_feat)
        # Expand: (B, C) → (B, C, 1, 1) for broadcasting
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        # (1+gamma)*feat+beta：零初始化时gamma=0 → 1*feat+0 = feat（恒等）
        return (1 + gamma) * feat + beta


class MultiArgSequential(nn.Module):
    """支持传递cond参数到所有block的Sequential容器。

    每个block的调用约定: block(x, cond)
    """
    def __init__(self, *blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, cond):
        for block in self.blocks:
            x = block(x, cond)
        return x


# ========== 三模态编码器 ==========

class CameraEncoder(nn.Module):
    """Camera模态编码器：ResNet-18 backbone + 可选的per-stage FiLM注入。

    输入: (B, 3, H, W), cond_feat (B, 1024) 来自LiDAR+RADAR
    输出: (B, feat_dim)

    架构:
      conv1(7×7,64,s2) → bn1 → relu → maxpool(3×3,s2)
      → film_layer1 [FiLMResidualBlock×2, 64ch]   ← cond_feat注入
      → film_layer2 [FiLMResidualBlock×2, 128ch]  ← cond_feat注入
      → film_layer3 [FiLMResidualBlock×2, 256ch]  ← cond_feat注入
      → film_layer4 [FiLMResidualBlock×2, 512ch]  ← cond_feat注入
      → adaptive_avgpool → fc(512, feat_dim)

    当cond_feat=None时，退化为普通ResNet-18（Identity方法使用）。
    适配器（SSF/BitFit/LoRA）在每阶段后插入。

    Args:
        adapters: 逐层适配器列表，每元素为 (layer_index, adapter_module)
    """
    def __init__(self, in_c=3, feat_dim=512, adapters=None):
        super().__init__()
        self.adapters = adapters or []

        # === ResNet-18 初始层 ===
        self.conv1 = nn.Conv2d(in_c, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # === 4个 FiLM Generator（分别对应64/128/256/512通道）===
        ch_list = [64, 128, 256, 512]
        self.film_generators = nn.ModuleList([
            FiLMGenerator(cond_dim=1024, target_channels=ch) for ch in ch_list
        ])

        # === ResNet-18 的4个阶段（每阶段2个残差块）===
        in_ch = 64
        self.layer1 = self._make_layer(in_ch, 64, 2, stride=1)   # → 64ch
        in_ch = 64
        self.layer2 = self._make_layer(in_ch, 128, 2, stride=2)  # → 128ch
        in_ch = 128
        self.layer3 = self._make_layer(in_ch, 256, 2, stride=2)  # → 256ch
        in_ch = 256
        self.layer4 = self._make_layer(in_ch, 512, 2, stride=2)  # → 512ch

        # === FiLM 包装后的层（用于cond_feat注入）===
        self.film_layer1 = self._wrap_layer(self.layer1, self.film_generators[0])
        self.film_layer2 = self._wrap_layer(self.layer2, self.film_generators[1])
        self.film_layer3 = self._wrap_layer(self.layer3, self.film_generators[2])
        self.film_layer4 = self._wrap_layer(self.layer4, self.film_generators[3])

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, feat_dim)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        """创建ResNet阶段（含downsample处理）。

        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            num_blocks: 残差块数量（ResNet-18每阶段2个）
            stride: 第一个残差块的stride
        """
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        layers = [BasicBlock(in_channels, out_channels, stride, downsample)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    @staticmethod
    def _wrap_layer(layer, film_gen):
        """将阶段中的每个BasicBlock用FiLMResidualBlock包装。

        Args:
            layer: nn.Sequential of BasicBlocks
            film_gen: FiLMGenerator（同阶段内共享）

        Returns:
            MultiArgSequential of FiLMResidualBlock
        """
        blocks = [FiLMResidualBlock(block, film_gen) for block in layer.children()]
        return MultiArgSequential(*blocks)

    def forward(self, x, cond_feat=None, return_spatial=False):
        """前向传播。

        Args:
            x: (B, 3, H, W) 图像输入
            cond_feat: (B, 1024) 条件特征（LiDAR+RADAR concat），None时退化为plain ResNet-18
            return_spatial: 是否返回空间特征（深度补全任务需要）

        Returns:
            (B, feat_dim) 或 (B, 512, H/32, W/32) 当return_spatial=True
        """
        if x is None:
            return None

        # conv1 → bn1 → relu → maxpool
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        for idx, adapter in self.adapters:
            if idx == 0:
                x = adapter(x)

        # Stage 1 (64ch)
        if cond_feat is not None:
            x = self.film_layer1(x, cond_feat)
        else:
            x = self.layer1(x)
        for idx, adapter in self.adapters:
            if idx == 1:
                x = adapter(x)

        # Stage 2 (128ch)
        if cond_feat is not None:
            x = self.film_layer2(x, cond_feat)
        else:
            x = self.layer2(x)
        for idx, adapter in self.adapters:
            if idx == 2:
                x = adapter(x)

        # Stage 3 (256ch)
        if cond_feat is not None:
            x = self.film_layer3(x, cond_feat)
        else:
            x = self.layer3(x)
        for idx, adapter in self.adapters:
            if idx == 3:
                x = adapter(x)

        # Stage 4 (512ch)
        if cond_feat is not None:
            x = self.film_layer4(x, cond_feat)
        else:
            x = self.layer4(x)
        for idx, adapter in self.adapters:
            if idx == 4:
                x = adapter(x)

        if return_spatial:
            return x  # (B, 512, H/32, W/32)

        # Global pooling + FC
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc(x)
        for idx, adapter in self.adapters:
            if idx == 5:
                x = adapter(x)
        return x


class LidarEncoder(nn.Module):
    """LiDAR模态编码器：MLP处理点云。

    输入: (B, N, 4) 其中4为(x,y,z,intensity)
    输出: (B, 512)

    Args:
        adapters: 逐层适配器列表，每元素为 (layer_index, adapter_module)
    """
    def __init__(self, in_channels=4, feat_dim=512, adapters=None):
        super().__init__()
        self.adapters = adapters or []

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU())
        self.fc = nn.Linear(256, feat_dim)

    def forward(self, x):
        if x is None:
            return None
        x = self.mlp(x)
        for idx, adapter in self.adapters:
            if idx == 0:
                x = adapter(x)
        x = x.max(dim=1)[0]
        x = self.fc(x)
        for idx, adapter in self.adapters:
            if idx == 1:
                x = adapter(x)
        return x


class RadarEncoder(nn.Module):
    """RADAR模态编码器：与LiDAR结构相同但独立参数。

    输入: (B, N, 4)
    输出: (B, 512)

    Args:
        adapters: 逐层适配器列表，每元素为 (layer_index, adapter_module)
    """
    def __init__(self, in_channels=4, feat_dim=512, adapters=None):
        super().__init__()
        self.adapters = adapters or []

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU())
        self.fc = nn.Linear(128, feat_dim)

    def forward(self, x):
        if x is None:
            return None
        x = self.mlp(x)
        for idx, adapter in self.adapters:
            if idx == 0:
                x = adapter(x)
        x = x.max(dim=1)[0]
        x = self.fc(x)
        for idx, adapter in self.adapters:
            if idx == 1:
                x = adapter(x)
        return x


MODALITY_ORDER = ["camera", "lidar", "radar"]


class BaseTaskModel(nn.Module):
    """多任务基础模型。

    三模态编码器 + 调制模块 + 任务头的统一架构。
    Camera使用ResNet-18 backbone + per-stage FiLM注入（cond_feat驱动）。
    LiDAR/RADAR使用MLP处理点云。
    子类只需实现 build_head()、compute_loss()、get_metrics()。
    """
    def __init__(self, task_name, modulation_method, feat_dim=512,
                 film_hidden_dim=256, in_c=3, out_c=64, **mod_kwargs):
        super().__init__()
        self.task_name = task_name
        self.modulation_method = modulation_method
        self.feat_dim = feat_dim

        # 调制模块（先创建，以便获取适配器）
        self.modulation = create_modulation(
            modulation_method, feat_dim, film_hidden_dim, **mod_kwargs)

        # 获取适配器（用于逐层插入）
        camera_adapters = []
        lidar_adapters = []
        radar_adapters = []
        if hasattr(self.modulation, 'get_adapters'):
            camera_adapters = self.modulation.get_adapters("camera")
            lidar_adapters = self.modulation.get_adapters("lidar")
            radar_adapters = self.modulation.get_adapters("radar")

        # 三模态编码器（共享）
        # Camera: ResNet-18 backbone + per-stage FiLM
        self.camera_encoder = CameraEncoder(in_c=in_c, feat_dim=feat_dim,
                                            adapters=camera_adapters)
        # LiDAR/RADAR: MLP处理点云
        self.lidar_encoder = LidarEncoder(adapters=lidar_adapters)
        self.radar_encoder = RadarEncoder(adapters=radar_adapters)

        # 任务头（由子类实现）
        self.task_head = self.build_head()

    def build_head(self):
        """子类必须实现：创建任务特定的头部。"""
        raise NotImplementedError

    def encode(self, data_dict):
        """三模态编码，返回特征字典。

        编码策略：
        - LiDAR/RADAR: MLP → 512-dim
        - cond_feat = concat(LiDAR, RADAR) → 1024-dim
        - Camera: ResNet-18 + per-stage FiLM(cond_feat驱动)
        - Identity方法不使用per-stage FiLM（退化为plain ResNet-18）
        """
        lidar_feat = self.lidar_encoder(data_dict.get("lidar"))
        radar_feat = self.radar_encoder(data_dict.get("radar"))

        # 计算cond_feat（非Identity方法使用per-stage FiLM）
        cond_feat = None
        if self.modulation_method != 'identity':
            if lidar_feat is not None and radar_feat is not None:
                cond_feat = torch.cat([lidar_feat, radar_feat], dim=-1)
            elif lidar_feat is not None:
                cond_feat = torch.cat([lidar_feat, lidar_feat], dim=-1)
            elif radar_feat is not None:
                cond_feat = torch.cat([radar_feat, radar_feat], dim=-1)

        camera_feat = self.camera_encoder(data_dict.get("camera"),
                                          cond_feat=cond_feat)

        return {
            "camera": camera_feat,
            "lidar": lidar_feat,
            "radar": radar_feat,
        }

    def modulate(self, features, labels=None):
        """应用调制方法。

        OPM/OGM 在训练时需要 labels 计算：
        - OPM: 每模态置信度 → 动态 q 值 → 模态丢弃
        - OGM: 每模态置信度 → 梯度缩放系数
        """
        if isinstance(self.modulation, (OPMModulation, OGMModulation)):
            return self.modulation(features, labels=labels)
        return self.modulation(features)

    def set_epoch(self, epoch):
        """设置当前epoch（OGM需要）。"""
        if hasattr(self.modulation, 'set_epoch'):
            self.modulation.set_epoch(epoch)

    def forward(self, data_dict):
        """前向传播，返回原始输出（未计算loss）。"""
        features = self.encode(data_dict)
        labels = data_dict.get("label")
        modulated = self.modulate(features, labels=labels)
        output = self.task_head(modulated)
        result = {
            "features": features,
            "modulated": modulated,
            "output": output,
        }
        # OPM valid_mask 传递：标记至少保留一个模态的样本
        if hasattr(self.modulation, 'get_valid_mask'):
            valid_mask = self.modulation.get_valid_mask()
            if valid_mask is not None:
                result["valid_mask"] = valid_mask
        return result

    def compute_loss(self, model_output, batch):
        """子类必须实现：计算损失。"""
        raise NotImplementedError

    def _auxiliary_modality_loss(self, batch):
        """计算 per-modality 辅助分类损失（训练 OPM/OGM 的 per-modality heads）。

        在主任务损失之外，对每个模态的 FiLM 输出单独做分类，
        驱动 per_modality_heads 学习，使 OGM/OPM 的置信度估计有意义。

        仅在 training 模式且调制方法支持 get_per_modality_logits 时生效。
        """
        if not (self.training and hasattr(self.modulation, 'get_per_modality_logits')):
            return 0.0
        film_feats = getattr(self.modulation, '_film_output', None)
        labels = batch.get("label")
        if film_feats is None or labels is None:
            return 0.0
        loss = 0.0
        mod_logits = self.modulation.get_per_modality_logits(film_feats)
        for mod, logits in mod_logits.items():
            if logits is not None:
                loss += 0.1 * nn.functional.cross_entropy(
                    logits, labels.to(logits.device))
        return loss

    def get_metrics(self, model_output, batch):
        """子类必须实现：计算评估指标。返回指标字典。"""
        raise NotImplementedError

    @staticmethod
    def collate_fn(batch):
        """数据 collate 函数（子类可重写）。"""
        return torch.utils.data.default_collate(batch)

    def encode_spatial(self, data_dict):
        """返回包含空间信息的特征（深度补全任务需要）。"""
        raise NotImplementedError("该模型不支持spatial特征")


class BaseClassificationModel(BaseTaskModel):
    """分类任务基础模型。

    使用三模态编码器 + 调制模块 + 分类头的统一架构。
    """
    def __init__(self, modulation_method, num_classes=23, feat_dim=512,
                 film_hidden_dim=256, **mod_kwargs):
        self.num_classes = num_classes
        # OPM/OGM 需要 num_classes 参数创建 per-modality 分类头
        if modulation_method in ('opm', 'ogm'):
            mod_kwargs.setdefault('num_classes', num_classes)
        super().__init__("classification", modulation_method, feat_dim,
                         film_hidden_dim, **mod_kwargs)

    def build_head(self):
        """分类头：三模态特征拼接后全连接分类。"""
        return ClassificationHead(self.feat_dim, self.num_classes)

    def compute_loss(self, model_output, batch):
        logits = model_output["output"]  # (B, num_classes)
        gt_class = batch["label"]  # (B,)

        # OPM valid_mask 过滤：只对至少保留一个模态的样本计算损失
        valid_mask = model_output.get("valid_mask")
        if valid_mask is not None:
            logits = logits[valid_mask]
            gt_class = gt_class[valid_mask]
            if logits.shape[0] == 0:
                return logits.sum() * 0.0

        loss = nn.functional.cross_entropy(logits, gt_class)
        loss += self._auxiliary_modality_loss(batch)
        return loss

    def get_metrics(self, model_output, batch):
        logits = model_output["output"]
        gt_class = batch["label"]

        # OPM valid_mask 过滤：只对至少保留一个模态的样本计算准确率
        valid_mask = model_output.get("valid_mask")
        if valid_mask is not None:
            logits = logits[valid_mask]
            gt_class = gt_class[valid_mask]
            if logits.shape[0] == 0:
                return {"accuracy": 0.0}

        pred_class = logits.argmax(dim=-1)
        accuracy = (pred_class == gt_class).float().mean().item()
        return {"accuracy": accuracy}


class BaseDetectionModel(BaseTaskModel):
    """目标检测基础模型。"""
    def __init__(self, modulation_method, num_classes=23, feat_dim=512,
                 film_hidden_dim=256, **mod_kwargs):
        self.num_classes = num_classes
        # OPM/OGM 需要 num_classes 参数创建 per-modality 分类头
        if modulation_method in ('opm', 'ogm'):
            mod_kwargs.setdefault('num_classes', num_classes)
        super().__init__("detection", modulation_method, feat_dim,
                         film_hidden_dim, **mod_kwargs)

    def build_head(self):
        """检测头：预测类别 + 3D包围盒参数。"""
        return DetectionHead(self.feat_dim, self.num_classes)

    def compute_loss(self, model_output, batch):
        """计算检测损失（分类CE + bbox SmoothL1）。

        使用 valid_mask 过滤被 OPM 完全丢弃的样本（所有模态特征均为零），
        防止这些样本的垃圾 logits 污染梯度信号。
        """
        output = model_output["output"]  # dict with class_logits, bbox_pred
        class_logits = output["class_logits"]
        bbox_pred = output["bbox_pred"]
        gt_class = batch["label"]
        gt_bbox = batch["bbox"]

        # valid_mask 过滤：只对至少保留一个模态的样本计算损失
        valid_mask = model_output.get("valid_mask")
        if valid_mask is not None:
            class_logits = class_logits[valid_mask]
            bbox_pred = bbox_pred[valid_mask]
            gt_class = gt_class[valid_mask]
            gt_bbox = gt_bbox[valid_mask]
            if class_logits.shape[0] == 0:
                # 所有样本都被丢弃，返回0损失
                return class_logits.sum() * 0.0

        loss_cls = nn.functional.cross_entropy(class_logits, gt_class)
        loss_bbox = nn.functional.smooth_l1_loss(bbox_pred, gt_bbox)
        loss = loss_cls + loss_bbox
        loss += self._auxiliary_modality_loss(batch)

        return loss

    def get_metrics(self, model_output, batch):
        output = model_output["output"]
        class_logits = output["class_logits"]
        gt_class = batch["label"]

        # OPM valid_mask 过滤
        valid_mask = model_output.get("valid_mask")
        if valid_mask is not None:
            class_logits = class_logits[valid_mask]
            gt_class = gt_class[valid_mask]
            if class_logits.shape[0] == 0:
                return {"accuracy": 0.0}

        pred_class = class_logits.argmax(dim=-1)
        accuracy = (pred_class == gt_class).float().mean().item()

        # bbox 误差指标（仅当 bbox 存在时计算）
        metrics = {"accuracy": accuracy}
        if "bbox_pred" in output and "bbox" in batch:
            bbox_pred = output["bbox_pred"]
            gt_bbox = batch["bbox"]
            if valid_mask is not None:
                bbox_pred = bbox_pred[valid_mask]
                gt_bbox = gt_bbox[valid_mask]
            bbox_mae = (bbox_pred - gt_bbox).abs().mean().item()
            bbox_rmse = ((bbox_pred - gt_bbox) ** 2).mean().sqrt().item()
            metrics["bbox_mae"] = bbox_mae
            metrics["bbox_rmse"] = bbox_rmse
        return metrics


class BaseDepthModel(BaseTaskModel):
    """深度补全基础模型。"""
    def __init__(self, modulation_method, feat_dim=512,
                 film_hidden_dim=256, **mod_kwargs):
        # OPM/OGM 需要 num_classes 参数创建 per-modality 分类头
        if modulation_method in ('opm', 'ogm'):
            mod_kwargs.setdefault('num_classes', 23)
        super().__init__("depth", modulation_method, feat_dim,
                         film_hidden_dim, **mod_kwargs)

    def build_head(self):
        return DepthDecoder(self.feat_dim)

    def forward(self, data_dict):
        """深度补全需要spatial特征。"""
        features = self.encode(data_dict)
        modulated = self.modulate(features, labels=data_dict.get("label"))
        # 对每个模态的特征独立解码深度，然后融合（累加均值避免中间张量堆积）
        depth_sum = None
        count = 0
        for m in MODALITY_ORDER:
            if modulated.get(m) is not None:
                d = self.task_head(modulated[m])
                if depth_sum is None:
                    depth_sum = d
                else:
                    depth_sum = depth_sum + d
                count += 1
                del d
        if depth_sum is not None and count > 0:
            depth = depth_sum / count
        else:
            non_none_feats = [v for v in features.values() if v is not None]
            if non_none_feats:
                B = non_none_feats[0].shape[0]
                dev = non_none_feats[0].device
            else:
                B, dev = 1, torch.device("cpu")
            H, W = 128, 171
            depth = torch.zeros(B, 1, H, W, device=dev)

        result = {
            "features": features,
            "modulated": modulated,
            "output": {"depth": depth},
        }
        # OPM valid_mask 传递
        if hasattr(self.modulation, 'get_valid_mask'):
            valid_mask = self.modulation.get_valid_mask()
            if valid_mask is not None:
                result["valid_mask"] = valid_mask
        return result

    def compute_loss(self, model_output, batch):
        depth_pred = model_output["output"]["depth"]
        gt_depth = batch.get("depth")
        if gt_depth is None:
            return torch.tensor(0.0, device=depth_pred.device, requires_grad=True)

        # valid_mask 过滤：只对至少保留一个模态的样本计算损失
        valid_mask = model_output.get("valid_mask")
        if valid_mask is not None:
            depth_pred = depth_pred[valid_mask]
            gt_depth = gt_depth[valid_mask]
            if depth_pred.shape[0] == 0:
                return depth_pred.sum() * 0.0

        # L1 loss（深度任务不使用分类辅助损失）
        loss = nn.functional.l1_loss(depth_pred, gt_depth)

        return loss

    def get_metrics(self, model_output, batch):
        depth_pred = model_output["output"]["depth"]
        gt_depth = batch.get("depth")
        if gt_depth is None:
            return {"mae": 0.0, "rmse": 0.0}

        # OPM valid_mask 过滤
        valid_mask = model_output.get("valid_mask")
        if valid_mask is not None:
            depth_pred = depth_pred[valid_mask]
            gt_depth = gt_depth[valid_mask]
            if depth_pred.shape[0] == 0:
                return {"mae": 0.0, "rmse": 0.0}

        diff = (depth_pred - gt_depth).abs()
        mae = diff.mean().item()
        rmse = (diff ** 2).mean().sqrt().item()
        return {"mae": mae, "rmse": rmse}


class BasePredictionModel(BaseTaskModel):
    """轨迹预测基础模型。"""
    def __init__(self, modulation_method, feat_dim=512,
                 film_hidden_dim=256, pred_len=6, **mod_kwargs):
        self.pred_len = pred_len
        # OPM/OGM 需要 num_classes 参数创建 per-modality 分类头
        if modulation_method in ('opm', 'ogm'):
            mod_kwargs.setdefault('num_classes', 23)
        super().__init__("prediction", modulation_method, feat_dim,
                         film_hidden_dim, **mod_kwargs)

    def build_head(self):
        return TrajectoryHead(self.feat_dim, self.pred_len)

    def compute_loss(self, model_output, batch):
        traj_pred = model_output["output"]["trajectory"]  # (B, pred_len, 2)
        gt_traj = batch["trajectory"]  # (B, pred_len, 2)

        # valid_mask 过滤：只对至少保留一个模态的样本计算损失
        valid_mask = model_output.get("valid_mask")
        if valid_mask is not None:
            traj_pred = traj_pred[valid_mask]
            gt_traj = gt_traj[valid_mask]
            if traj_pred.shape[0] == 0:
                return traj_pred.sum() * 0.0

        loss = nn.functional.l1_loss(traj_pred, gt_traj)
        # 轨迹预测任务不使用分类辅助损失

        return loss

    def get_metrics(self, model_output, batch):
        traj_pred = model_output["output"]["trajectory"]
        gt_traj = batch["trajectory"]

        # OPM valid_mask 过滤
        valid_mask = model_output.get("valid_mask")
        if valid_mask is not None:
            traj_pred = traj_pred[valid_mask]
            gt_traj = gt_traj[valid_mask]
            if traj_pred.shape[0] == 0:
                return {"ADE": 0.0, "FDE": 0.0}

        # ADE: average displacement error
        ade = (traj_pred - gt_traj).norm(dim=-1).mean().item()
        # FDE: final displacement error
        fde = (traj_pred[:, -1] - gt_traj[:, -1]).norm(dim=-1).mean().item()
        return {"ADE": ade, "FDE": fde}


# ========== 任务头部实现 ==========

class ClassificationHead(nn.Module):
    """将三模态特征融合后分类。

    融合策略：concatenate所有模态特征 -> FC层 -> 23类
    """
    def __init__(self, feat_dim=512, num_classes=23, num_modalities=3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim * num_modalities, feat_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(feat_dim, num_classes))

    def forward(self, features):
        # features: dict of 3 modalities' features (B, D)
        # 固定顺序：camera, lidar, radar
        # 缺失模态用零张量填充，保持输入维度始终为 3 * feat_dim
        order = ["camera", "lidar", "radar"]
        batch_size = None
        device = None
        feat_dim = None
        for v in features.values():
            if v is not None:
                batch_size = v.shape[0]
                device = v.device
                feat_dim = v.shape[-1]
                break
        if batch_size is None:
            raise ValueError("所有模态特征均为空")

        feats = []
        for mod in order:
            f = features.get(mod)
            if f is not None:
                feats.append(f)
            else:
                feats.append(torch.zeros(batch_size, feat_dim, device=device))

        combined = torch.cat(feats, dim=-1)
        return self.classifier(combined)


class DetectionHead(nn.Module):
    """检测头：预测类别 + 3D包围盒参数。"""
    def __init__(self, feat_dim=512, num_classes=23):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(feat_dim * 3, feat_dim), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(feat_dim, feat_dim // 2), nn.ReLU(),
        )
        self.class_fc = nn.Linear(feat_dim // 2, num_classes)
        # bbox: cx, cy, cz, w, l, h, sin(theta), cos(theta)
        self.bbox_fc = nn.Linear(feat_dim // 2, 8)

    def forward(self, modulated):
        order = ["camera", "lidar", "radar"]
        # 先确定 batch_size, device, feat_dim
        batch_size, device, feat_dim = None, None, None
        for m in order:
            f = modulated.get(m)
            if f is not None:
                batch_size, device = f.shape[0], f.device
                feat_dim = f.shape[-1]
                break

        if batch_size is None:
            raise ValueError("所有模态特征均为空")

        # 按固定顺序收集特征，缺失模态用零填充，确保输出维度恒为 3*feat_dim
        feats = []
        for m in order:
            f = modulated.get(m)
            if f is not None:
                feats.append(f)
            else:
                feats.append(torch.zeros(batch_size, feat_dim, device=device))

        cat = torch.cat(feats, dim=-1)
        h = self.net(cat)
        return {
            "class_logits": self.class_fc(h),
            "bbox_pred": self.bbox_fc(h),
        }


class DepthDecoder(nn.Module):
    """深度解码器：将flat特征映射到深度图。"""
    def __init__(self, feat_dim=512, out_size=(128, 171)):
        super().__init__()
        self.out_h, self.out_w = out_size
        # 将512维特征映射到 (64, 16, 21) 再上采样
        self.fc = nn.Linear(feat_dim, 64 * 16 * 21)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, 2, 1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, 2, 1, output_padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 3, 1, 1),
        )

    def forward(self, x):
        # x: (B, D)
        x = self.fc(x)  # (B, 64*16*21)
        x = x.view(-1, 64, 16, 21)  # (B, 64, 16, 21)
        x = self.decoder(x)  # (B, 1, 64, 84) -> (B, 1, 128, 168) -> (B, 1, 128, 171)
        # 调整到目标大小
        if x.shape[-2] != self.out_h or x.shape[-1] != self.out_w:
            x = nn.functional.interpolate(x, size=(self.out_h, self.out_w),
                                          mode='bilinear', align_corners=False)
        return x


class TrajectoryHead(nn.Module):
    """轨迹预测头：从融合特征预测未来轨迹。"""
    def __init__(self, feat_dim=512, pred_len=6):
        super().__init__()
        self.pred_len = pred_len
        self.gru = nn.GRU(feat_dim * 3, feat_dim, batch_first=True)
        self.fc = nn.Linear(feat_dim, pred_len * 2)

    def forward(self, modulated):
        order = ["camera", "lidar", "radar"]
        # 先确定 batch_size, device, feat_dim
        batch_size, device, feat_dim = None, None, None
        for m in order:
            f = modulated.get(m)
            if f is not None:
                batch_size, device = f.shape[0], f.device
                feat_dim = f.shape[-1]
                break

        if batch_size is None:
            raise ValueError("所有模态特征均为空")

        # 按固定顺序收集特征，缺失模态用零填充，确保输出维度恒为 3*feat_dim
        feats = []
        for m in order:
            f = modulated.get(m)
            if f is not None:
                feats.append(f)
            else:
                feats.append(torch.zeros(batch_size, feat_dim, device=device))

        cat = torch.cat(feats, dim=-1).unsqueeze(1)  # (B, 1, 3D)
        gru_out, _ = self.gru(cat)  # (B, 1, D)
        h = gru_out[:, -1]  # (B, D)
        traj = self.fc(h).view(-1, self.pred_len, 2)  # (B, pred_len, 2)
        return {"trajectory": traj}
