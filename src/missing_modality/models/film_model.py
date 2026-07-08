import torch.nn as nn

from ..models.encoders import CameraEncoder, LidarEncoder, RadarEncoder
from ..models.fusion import MutualFiLMBlock
from ..models.heads import ClassificationHead
from . import register_model


@register_model("film")
class FiLMBase(nn.Module):
    """FiLM基线模型：三模态相互修正。

    结构：
    1. 三模态编码器分别提取特征
    2. MutualFiLMBlock相互调制
    3. 融合后分类
    """
    def __init__(self, num_classes=74, feat_dim=512, film_hidden_c=256,
                 in_c=3, out_c=64):
        super().__init__()
        self.camera_encoder = CameraEncoder(in_c, out_c)
        self.lidar_encoder = LidarEncoder()
        self.radar_encoder = RadarEncoder()
        self.film_block = MutualFiLMBlock(feat_dim, film_hidden_c)
        self.head = ClassificationHead(feat_dim, num_classes)

    def forward(self, data_dict):
        features = {
            "camera": self.camera_encoder(data_dict.get("camera")),
            "lidar": self.lidar_encoder(data_dict.get("lidar")),
            "radar": self.radar_encoder(data_dict.get("radar")),
        }
        modulated, gammas, betas = self.film_block(features)
        logits = self.head(modulated)
        return {
            "logits": logits,
            "features": features,
            "modulated": modulated,
            "gammas": gammas,
            "betas": betas,
        }
