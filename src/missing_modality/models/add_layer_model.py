import torch.nn as nn

from ..models.film_model import FiLMBase
from . import register_model


@register_model("add_layer")
class AddLayerNet(FiLMBase):
    """加层: 在FiLM调制后插入额外的可适配线性层。

    每个模态的调制特征通过一个额外的FC层后再融合。
    """
    def __init__(self, num_classes=74, feat_dim=512, film_hidden_c=256,
                 in_c=3, out_c=64):
        super().__init__(num_classes, feat_dim, film_hidden_c, in_c, out_c)
        # 每个模态额外的一层
        self.extra_layers = nn.ModuleDict({
            mod: nn.Sequential(
                nn.Linear(feat_dim, feat_dim),
                nn.ReLU(),
                nn.Dropout(0.1))
            for mod in ["camera", "lidar", "radar"]
        })

    def forward(self, data_dict):
        features = {
            "camera": self.camera_encoder(data_dict.get("camera")),
            "lidar": self.lidar_encoder(data_dict.get("lidar")),
            "radar": self.radar_encoder(data_dict.get("radar")),
        }

        modulated, gammas, betas = self.film_block(features)

        # 额外层
        for mod in modulated:
            if modulated[mod] is not None:
                modulated[mod] = self.extra_layers[mod](modulated[mod])

        logits = self.head(modulated)
        return {"logits": logits, "features": features, "modulated": modulated}
