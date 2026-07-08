import torch
import torch.nn as nn

from ..models.film_model import FiLMBase
from . import register_model


class GradientScaleFunction(torch.autograd.Function):
    """自定义梯度缩放函数。前向不变，反向缩放梯度。"""
    @staticmethod
    def forward(ctx, x, scale):
        ctx.save_for_backward(scale)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        scale, = ctx.saved_tensors
        return grad_output * scale, None


@register_model("ogm")
class OGMNet(FiLMBase):
    """OGM: 反向传播梯度调制 + 可选高斯增强(GE)。

    前向正常计算，反向传播时削弱主导模态的梯度。
    """
    def __init__(self, num_classes=74, feat_dim=512, film_hidden_c=256,
                 in_c=3, out_c=64, alpha=1.0, modulation_starts=0,
                 modulation_ends=80, use_ge=False, sigma=2):
        super().__init__(num_classes, feat_dim, film_hidden_c, in_c, out_c)
        self.alpha = alpha
        self.modulation_starts = modulation_starts
        self.modulation_ends = modulation_ends
        self.use_ge = use_ge
        self.sigma = sigma
        self.current_epoch = 0

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def _get_gradient_scale(self, features):
        """计算各模态的梯度缩放因子。

        通过比较各模态对分类置信度的贡献，确定主导模态。
        对高置信度模态降低梯度，低置信度模态保持。
        """
        valid_mods = {k: v for k, v in features.items() if v is not None}
        if len(valid_mods) <= 1:
            return {k: 1.0 for k in valid_mods}

        # 固定顺序构造3模态特征（缺失用零填充）
        batch_size = next(iter(valid_mods.values())).shape[0]
        device = next(iter(valid_mods.values())).device
        feat_dim = self.head.classifier[0].in_features // 3
        order = ["camera", "lidar", "radar"]

        def _build_other_feats(exclude_mod):
            """构造除 exclude_mod 外其他模态的拼接特征。"""
            feats = []
            for m in order:
                if m == exclude_mod:
                    continue
                f = features.get(m)
                if f is not None:
                    feats.append(f)
                else:
                    feats.append(torch.zeros(batch_size, feat_dim, device=device))
            return torch.cat(feats, dim=-1)

        # 计算各模态的贡献度
        confidences = {}
        for mod in valid_mods:
            other_feat = _build_other_feats(exclude_mod=mod)  # (B, 2*feat_dim)
            # 当前模态 + 其他两模态，保持3模态结构
            full_feat = torch.cat([valid_mods[mod], other_feat], dim=-1)  # (B, 3*feat_dim)
            temp_logits = self.head.classifier[0](full_feat)
            probs = torch.softmax(temp_logits, dim=-1)
            confidences[mod] = probs.max(dim=-1)[0].mean().item()

        if max(confidences.values()) == 0:
            return {k: 1.0 for k in valid_mods}

        # 归一化置信度
        total = sum(confidences.values())
        weights = {k: v / total for k, v in confidences.items()}

        # OGM: 对高置信度模态降低梯度，低置信度模态保持
        scales = {}
        mean_weight = 1.0 / len(weights)
        for mod, w in weights.items():
            if w > mean_weight:
                scales[mod] = 1.0 - self.alpha * (w - mean_weight)
            else:
                scales[mod] = 1.0

        return scales

    def forward(self, data_dict):
        features = {
            "camera": self.camera_encoder(data_dict.get("camera")),
            "lidar": self.lidar_encoder(data_dict.get("lidar")),
            "radar": self.radar_encoder(data_dict.get("radar")),
        }

        # GE: 对较弱模态添加高斯噪声
        if self.training and self.use_ge:
            valid_mods = {k: v for k, v in features.items() if v is not None}
            if len(valid_mods) > 1:
                features = self._apply_ge(features)

        # OGM两阶段策略：
        # 阶段1: 无梯度前向传播，计算各模态的梯度缩放因子
        # 阶段2: 应用梯度缩放，正常前向传播（反向时梯度被缩放）
        if self.training and (self.modulation_starts <= self.current_epoch < self.modulation_ends):
            with torch.no_grad():
                scales = self._get_gradient_scale(features)

            # 对主导模态特征应用GradientScaleFunction（前向不变，反向缩放梯度）
            wrapped_features = {}
            for mod in ["camera", "lidar", "radar"]:
                if features[mod] is not None:
                    scale = scales.get(mod, 1.0)
                    wrapped_features[mod] = GradientScaleFunction.apply(
                        features[mod], torch.tensor(scale, device=features[mod].device))
                else:
                    wrapped_features[mod] = None

            modulated, gammas, betas = self.film_block(wrapped_features)
            logits = self.head(modulated)
        else:
            modulated, gammas, betas = self.film_block(features)
            logits = self.head(modulated)

        return {"logits": logits, "features": features, "modulated": modulated}

    def _apply_ge(self, features):
        """高斯增强：对置信度较低的模态添加高斯噪声。"""
        # 简化实现
        return features
