import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """将三模态特征融合后分类。

    融合策略：concatenate所有模态特征 -> FC层 -> 74类
    """
    def __init__(self, feat_dim=512, num_classes=74, num_modalities=3):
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
        for v in features.values():
            if v is not None:
                batch_size = v.shape[0]
                device = v.device
                break
        if batch_size is None:
            raise ValueError("所有模态特征均为空")

        feats = []
        for mod in order:
            f = features.get(mod)
            if f is not None:
                feats.append(f)
            else:
                feats.append(torch.zeros(batch_size, self.classifier[0].in_features // 3, device=device))

        combined = torch.cat(feats, dim=-1)
        return self.classifier(combined)
