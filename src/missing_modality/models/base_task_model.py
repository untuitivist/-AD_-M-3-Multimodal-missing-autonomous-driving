"""多任务基础模型类。

为所有任务（分类/检测/深度补全/轨迹预测）提供共享的：
- 三模态编码器
- 调制方法注入
- 抽象接口 forward / compute_loss / get_metrics
"""

import torch
import torch.nn as nn

from .encoders import CameraEncoder, LidarEncoder, RadarEncoder
from .modulations import create_modulation, OGMModulation

MODALITY_ORDER = ["camera", "lidar", "radar"]


class BaseTaskModel(nn.Module):
    """多任务基础模型。

    子类只需实现 build_head()、compute_loss()、get_metrics()。
    """
    def __init__(self, task_name, modulation_method, feat_dim=512,
                 film_hidden_dim=256, in_c=3, out_c=64, **mod_kwargs):
        super().__init__()
        self.task_name = task_name
        self.modulation_method = modulation_method
        self.feat_dim = feat_dim

        # 三模态编码器（共享）
        self.camera_encoder = CameraEncoder(in_c, out_c)
        self.lidar_encoder = LidarEncoder()
        self.radar_encoder = RadarEncoder()

        # 调制模块
        self.modulation = create_modulation(
            modulation_method, feat_dim, film_hidden_dim, **mod_kwargs)

        # 任务头（由子类实现）
        self.task_head = self.build_head()

    def build_head(self):
        """子类必须实现：创建任务特定的头部。"""
        raise NotImplementedError

    def encode(self, data_dict):
        """三模态编码，返回特征字典。"""
        return {
            "camera": self.camera_encoder(data_dict.get("camera")),
            "lidar": self.lidar_encoder(data_dict.get("lidar")),
            "radar": self.radar_encoder(data_dict.get("radar")),
        }

    def modulate(self, features):
        """应用调制方法。"""
        # OGM需要特殊处理（梯度缩放）
        if isinstance(self.modulation, OGMModulation) and hasattr(self.modulation, 'forward_with_grad_scale'):
            return self.modulation.forward_with_grad_scale(features)
        return self.modulation(features)

    def set_epoch(self, epoch):
        """设置当前epoch（OGM需要）。"""
        if hasattr(self.modulation, 'set_epoch'):
            self.modulation.set_epoch(epoch)

    def forward(self, data_dict):
        """前向传播，返回原始输出（未计算loss）。"""
        features = self.encode(data_dict)
        modulated = self.modulate(features)
        output = self.task_head(modulated)
        return {
            "features": features,
            "modulated": modulated,
            "output": output,
        }

    def compute_loss(self, model_output, batch):
        """子类必须实现：计算损失。"""
        raise NotImplementedError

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


class BaseDetectionModel(BaseTaskModel):
    """目标检测基础模型。"""
    def __init__(self, modulation_method, num_classes=23, feat_dim=512,
                 film_hidden_dim=256, **mod_kwargs):
        self.num_classes = num_classes
        super().__init__("detection", modulation_method, feat_dim,
                         film_hidden_dim, **mod_kwargs)

    def build_head(self):
        """检测头：预测类别 + 3D包围盒参数。"""
        return DetectionHead(self.feat_dim, self.num_classes)

    def compute_loss(self, model_output, batch):
        """计算检测损失（分类CE + bbox SmoothL1）。"""
        output = model_output["output"]  # dict with class_logits, bbox_pred
        class_logits = output["class_logits"]
        bbox_pred = output["bbox_pred"]
        gt_class = batch["label"]
        gt_bbox = batch["bbox"]

        loss_cls = nn.functional.cross_entropy(class_logits, gt_class)
        loss_bbox = nn.functional.smooth_l1_loss(bbox_pred, gt_bbox)
        return loss_cls + loss_bbox

    def get_metrics(self, model_output, batch):
        output = model_output["output"]
        class_logits = output["class_logits"]
        gt_class = batch["label"]
        pred_class = class_logits.argmax(dim=-1)
        accuracy = (pred_class == gt_class).float().mean().item()
        return {"accuracy": accuracy}


class BaseDepthModel(BaseTaskModel):
    """深度补全基础模型。"""
    def __init__(self, modulation_method, feat_dim=512,
                 film_hidden_dim=256, **mod_kwargs):
        super().__init__("depth", modulation_method, feat_dim,
                         film_hidden_dim, **mod_kwargs)

    def build_head(self):
        return DepthDecoder(self.feat_dim)

    def forward(self, data_dict):
        """深度补全需要spatial特征。"""
        features = self.encode(data_dict)
        modulated = self.modulate(features)
        # 对每个模态的特征独立解码深度，然后融合
        depth_preds = {}
        for m in MODALITY_ORDER:
            if modulated.get(m) is not None:
                depth_preds[m] = self.task_head(modulated[m])
        # 融合多模态深度预测（取均值）
        valid_depths = [d for d in depth_preds.values() if d is not None]
        if valid_depths:
            depth = torch.stack(valid_depths).mean(dim=0)
        else:
            B = next(iter(features.values())).shape[0]
            H, W = 128, 171
            depth = torch.zeros(B, 1, H, W, device=next(iter(features.values())).device)

        return {
            "features": features,
            "modulated": modulated,
            "output": {"depth": depth},
            "depth_preds": depth_preds,
        }

    def compute_loss(self, model_output, batch):
        depth_pred = model_output["output"]["depth"]
        gt_depth = batch.get("depth")
        if gt_depth is None:
            return torch.tensor(0.0, device=depth_pred.device, requires_grad=True)
        # L1 loss + 可选的 SSIM loss
        loss = nn.functional.l1_loss(depth_pred, gt_depth)
        return loss

    def get_metrics(self, model_output, batch):
        depth_pred = model_output["output"]["depth"]
        gt_depth = batch.get("depth")
        if gt_depth is None:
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
        super().__init__("prediction", modulation_method, feat_dim,
                         film_hidden_dim, **mod_kwargs)

    def build_head(self):
        return TrajectoryHead(self.feat_dim, self.pred_len)

    def compute_loss(self, model_output, batch):
        traj_pred = model_output["output"]["trajectory"]  # (B, pred_len, 2)
        gt_traj = batch["trajectory"]  # (B, pred_len, 2)
        loss = nn.functional.l1_loss(traj_pred, gt_traj)
        return loss

    def get_metrics(self, model_output, batch):
        traj_pred = model_output["output"]["trajectory"]
        gt_traj = batch["trajectory"]
        # ADE: average displacement error
        ade = (traj_pred - gt_traj).norm(dim=-1).mean().item()
        # FDE: final displacement error
        fde = (traj_pred[:, -1] - gt_traj[:, -1]).norm(dim=-1).mean().item()
        return {"ADE": ade, "FDE": fde}


# ---- 任务头部实现 ----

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
