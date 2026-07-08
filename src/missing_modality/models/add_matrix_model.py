import torch
import torch.nn as nn

from ..models.film_model import FiLMBase
from . import register_model


@register_model("add_matrix")
class AddMatrixNet(FiLMBase):
    """加矩阵: LoRA风格的低秩矩阵适配。

    ΔW = A @ B，其中A和B是低秩矩阵。
    在FiLM调制后的特征上应用ΔW。
    """
    def __init__(self, num_classes=74, feat_dim=512, film_hidden_c=256,
                 in_c=3, out_c=64, r=32):
        super().__init__(num_classes, feat_dim, film_hidden_c, in_c, out_c)
        self.r = r  # 低秩的秩

        # 每个模态的LoRA矩阵
        self.lora_a = nn.ParameterDict({
            mod: nn.Parameter(torch.randn(feat_dim, r) * 0.01)
            for mod in ["camera", "lidar", "radar"]
        })
        self.lora_b = nn.ParameterDict({
            mod: nn.Parameter(torch.randn(r, feat_dim) * 0.01)
            for mod in ["camera", "lidar", "radar"]
        })

    def forward(self, data_dict):
        features = {
            "camera": self.camera_encoder(data_dict.get("camera")),
            "lidar": self.lidar_encoder(data_dict.get("lidar")),
            "radar": self.radar_encoder(data_dict.get("radar")),
        }

        modulated, gammas, betas = self.film_block(features)

        # LoRA矩阵适配
        for mod in modulated:
            if modulated[mod] is not None:
                # ΔW = A @ B
                delta_w = self.lora_a[mod] @ self.lora_b[mod]  # (D, D)
                modulated[mod] = modulated[mod] + modulated[mod] @ delta_w.T

        logits = self.head(modulated)
        return {"logits": logits, "features": features, "modulated": modulated}
