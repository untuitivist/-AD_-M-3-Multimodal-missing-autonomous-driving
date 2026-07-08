import torch
import torch.nn as nn

from ..models.film_model import FiLMBase
from . import register_model


@register_model("scale_shift")
class ScaleShiftNet(FiLMBase):
    """Scale & Shift: 在FiLM调制基础上，额外增加可学习的γ和β参数。

    第二篇论文的方法：在融合层后插入额外的可学习scale和shift。
    """
    def __init__(self, num_classes=74, feat_dim=512, film_hidden_c=256,
                 in_c=3, out_c=64):
        super().__init__(num_classes, feat_dim, film_hidden_c, in_c, out_c)
        # 额外可学习的scale和shift参数（每个模态独立）
        self.extra_gamma = nn.ParameterDict({
            mod: nn.Parameter(torch.ones(feat_dim))
            for mod in ["camera", "lidar", "radar"]
        })
        self.extra_beta = nn.ParameterDict({
            mod: nn.Parameter(torch.zeros(feat_dim))
            for mod in ["camera", "lidar", "radar"]
        })

    def forward(self, data_dict):
        features = {
            "camera": self.camera_encoder(data_dict.get("camera")),
            "lidar": self.lidar_encoder(data_dict.get("lidar")),
            "radar": self.radar_encoder(data_dict.get("radar")),
        }

        modulated, gammas, betas = self.film_block(features)

        # 额外scale和shift
        for mod in modulated:
            if modulated[mod] is not None:
                modulated[mod] = (self.extra_gamma[mod] * modulated[mod]
                                  + self.extra_beta[mod])

        logits = self.head(modulated)
        return {"logits": logits, "features": features, "modulated": modulated}
