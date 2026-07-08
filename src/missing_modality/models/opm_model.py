import torch

from ..models.film_model import FiLMBase
from . import register_model


@register_model("opm")
class OPMNet(FiLMBase):
    """OPM: 前馈阶段动态丢弃主导模态特征。

    计算各模态的置信度，以概率p_exe丢弃置信度最高的模态。
    q_base控制丢弃门槛。
    """
    def __init__(self, num_classes=74, feat_dim=512, film_hidden_c=256,
                 in_c=3, out_c=64, p_exe=0.7, q_base=0.4):
        super().__init__(num_classes, feat_dim, film_hidden_c, in_c, out_c)
        self.p_exe = p_exe
        self.q_base = q_base

    def forward(self, data_dict):
        features = {
            "camera": self.camera_encoder(data_dict.get("camera")),
            "lidar": self.lidar_encoder(data_dict.get("lidar")),
            "radar": self.radar_encoder(data_dict.get("radar")),
        }

        # OPM: 前馈调制 - 计算各模态置信度，丢弃主导模态
        if self.training:
            valid_mods = {k: v for k, v in features.items() if v is not None}
            if len(valid_mods) > 1:
                # 对每个有效模态计算临时logits的置信度
                confidences = {}
                for mod, feat in valid_mods.items():
                    other_feats = [f for m, f in valid_mods.items() if m != mod]
                    temp_feat = torch.cat([feat] + other_feats, dim=-1)
                    temp_logits = self.head.classifier[0](temp_feat)
                    probs = torch.softmax(temp_logits, dim=-1)
                    confidences[mod] = probs.max(dim=-1)[0].mean()

                # 找到置信度最高的模态
                most_confident = max(confidences, key=confidences.get)
                # 以概率p_exe丢弃，且置信度超过q_base时才丢弃
                if (confidences[most_confident] > self.q_base and
                        torch.rand(1).item() < self.p_exe):
                    features[most_confident] = torch.zeros_like(features[most_confident])

        modulated, gammas, betas = self.film_block(features)
        logits = self.head(modulated)
        return {"logits": logits, "features": features, "modulated": modulated}
