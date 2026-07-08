"""可复用的调制方法模块。

将6种调制方法实现为独立模块，可注入到任意任务模型中。
所有调制器均以三模态特征字典为输入，输出调制后的特征字典。
"""

import torch
import torch.nn as nn

from .fusion import MutualFiLMBlock


class ModulationBase(nn.Module):
    """调制方法基类。"""
    MODALITIES = ["camera", "lidar", "radar"]

    def forward(self, features):
        """输入/输出均为 {mod_name: (B,D) 或 None} 的字典。"""
        raise NotImplementedError


class FiLMModulation(ModulationBase):
    """FiLM 相互调制（基线）。"""
    def __init__(self, feat_dim=512, hidden_dim=256):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)

    def forward(self, features):
        modulated, gammas, betas = self.film_block(features)
        return modulated


class OPMModulation(ModulationBase):
    """OPM: 前馈阶段以概率 p_exe 丢弃主导模态特征。"""
    def __init__(self, feat_dim=512, hidden_dim=256, p_exe=0.7, q_base=0.4):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)
        self.p_exe = p_exe
        self.q_base = q_base
        self.feat_dim = feat_dim
        # 预创建置信度估计线性层（最大输入=3*feat_dim，不足时补零）
        self._dummy_fc = nn.Linear(feat_dim * 3, 23)

    def forward(self, features):
        mods = {k: v for k, v in features.items() if v is not None}
        if self.training and len(mods) > 1:
            # 计算各模态临时置信度
            confidences = {}
            device = next(iter(mods.values())).device
            for mod, feat in mods.items():
                other_feats = [f for m, f in mods.items() if m != mod]
                if not other_feats:
                    continue
                cat = torch.cat([feat] + other_feats, dim=-1)  # (B, feat_dim*(1+num_other))
                # 补零至 fixed_in_features
                if cat.shape[-1] < self._dummy_fc.in_features:
                    pad = torch.zeros(cat.shape[0], self._dummy_fc.in_features - cat.shape[-1], device=device)
                    cat = torch.cat([cat, pad], dim=-1)
                temp_logits = self._dummy_fc(cat)
                probs = torch.softmax(temp_logits, dim=-1)
                confidences[mod] = probs.max(dim=-1)[0].mean()

            if confidences:
                most_confident = max(confidences, key=confidences.get)
                if confidences[most_confident] > self.q_base and \
                        torch.rand(1).item() < self.p_exe:
                    features[most_confident] = torch.zeros_like(features[most_confident])

        modulated, _, _ = self.film_block(features)
        return modulated


class GradientScaleFunction(torch.autograd.Function):
    """前向不变，反向缩放梯度。"""
    @staticmethod
    def forward(ctx, x, scale):
        ctx.save_for_backward(scale)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        scale, = ctx.saved_tensors
        return grad_output * scale, None


class OGMModulation(ModulationBase):
    """OGM: 反向传播阶段梯度调制。"""
    def __init__(self, feat_dim=512, hidden_dim=256, alpha=1.0,
                 modulation_starts=0, modulation_ends=80):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)
        self.alpha = alpha
        self.modulation_starts = modulation_starts
        self.modulation_ends = modulation_ends
        self.current_epoch = 0
        # 预创建置信度估计线性层（最大输入=3*feat_dim，不足时补零）
        # 避免每次前向都创建新的 nn.Linear（会导致内存泄漏和无意义的随机权重）
        self._dummy_fc = nn.Linear(feat_dim * 3, 23)

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def _get_gradient_scales(self, features):
        """计算各模态梯度缩放因子。"""
        valid = {k: v for k, v in features.items() if v is not None}
        if len(valid) <= 1:
            return {k: 1.0 for k in valid}

        batch_size = next(iter(valid.values())).shape[0]
        device = next(iter(valid.values())).device

        # 计算各模态对分类的贡献度（使用预创建的 _dummy_fc，不足时补零）
        confidences = {}
        for mod, feat in valid.items():
            cat = torch.cat([feat] + [v for m, v in valid.items() if m != mod], dim=-1)
            # 补零至 fixed_in_features
            if cat.shape[-1] < self._dummy_fc.in_features:
                pad = torch.zeros(cat.shape[0], self._dummy_fc.in_features - cat.shape[-1], device=device)
                cat = torch.cat([cat, pad], dim=-1)
            probs = torch.softmax(self._dummy_fc(cat), dim=-1)
            confidences[mod] = probs.max(dim=-1)[0].mean().item()

        if max(confidences.values()) == 0:
            return {k: 1.0 for k in valid}

        total = sum(confidences.values())
        weights = {k: v / total for k, v in confidences.items()}
        mean_w = 1.0 / len(weights)

        scales = {}
        for mod, w in weights.items():
            scales[mod] = 1.0 - self.alpha * max(0, w - mean_w)
        return scales

    def forward(self, features):
        modulated, _, _ = self.film_block(features)
        return modulated

    def forward_with_grad_scale(self, features):
        """含梯度缩放的版本，训练时调用。"""
        if not self.training or not (self.modulation_starts <= self.current_epoch < self.modulation_ends):
            return self.forward(features)

        with torch.no_grad():
            scales = self._get_gradient_scales(features)

        wrapped = {}
        for mod in self.MODALITIES:
            f = features.get(mod)
            if f is not None:
                s = scales.get(mod, 1.0)
                wrapped[mod] = GradientScaleFunction.apply(
                    f, torch.tensor(s, device=f.device))
            else:
                wrapped[mod] = None

        modulated, _, _ = self.film_block(wrapped)
        return modulated


class ScaleShiftModulation(ModulationBase):
    """Scale & Shift: 调制后额外可学习 γ·x + β。"""
    def __init__(self, feat_dim=512, hidden_dim=256):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)
        self.extra_gamma = nn.ParameterDict({
            m: nn.Parameter(torch.ones(feat_dim)) for m in self.MODALITIES
        })
        self.extra_beta = nn.ParameterDict({
            m: nn.Parameter(torch.zeros(feat_dim)) for m in self.MODALITIES
        })

    def forward(self, features):
        modulated, _, _ = self.film_block(features)
        for m in self.MODALITIES:
            if modulated.get(m) is not None:
                modulated[m] = self.extra_gamma[m] * modulated[m] + self.extra_beta[m]
        return modulated


class AddLayerModulation(ModulationBase):
    """加层: 调制后每个模态额外通过一个线性层。"""
    def __init__(self, feat_dim=512, hidden_dim=256):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)
        self.extra_layers = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(feat_dim, feat_dim), nn.ReLU(), nn.Dropout(0.1))
            for m in self.MODALITIES
        })

    def forward(self, features):
        modulated, _, _ = self.film_block(features)
        for m in self.MODALITIES:
            if modulated.get(m) is not None:
                modulated[m] = self.extra_layers[m](modulated[m])
        return modulated


class AddMatrixModulation(ModulationBase):
    """加矩阵: LoRA 风格低秩适配 ΔW=A@B。"""
    def __init__(self, feat_dim=512, hidden_dim=256, r=32):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)
        self.r = r
        self.lora_a = nn.ParameterDict({
            m: nn.Parameter(torch.randn(feat_dim, r) * 0.01) for m in self.MODALITIES
        })
        self.lora_b = nn.ParameterDict({
            m: nn.Parameter(torch.randn(r, feat_dim) * 0.01) for m in self.MODALITIES
        })

    def forward(self, features):
        modulated, _, _ = self.film_block(features)
        for m in self.MODALITIES:
            if modulated.get(m) is not None:
                delta_w = self.lora_a[m] @ self.lora_b[m]  # (D, D)
                modulated[m] = modulated[m] + modulated[m] @ delta_w.T
        return modulated


# 注册表：名称 -> 调制类
MODULATION_REGISTRY = {
    "film": FiLMModulation,
    "opm": OPMModulation,
    "ogm": OGMModulation,
    "scale_shift": ScaleShiftModulation,
    "add_layer": AddLayerModulation,
    "add_matrix": AddMatrixModulation,
}


def create_modulation(method, feat_dim=512, hidden_dim=256, **kwargs):
    """工厂函数：创建调制模块。"""
    cls = MODULATION_REGISTRY.get(method)
    if cls is None:
        raise ValueError(f"未知调制方法: {method}, 可选: {list(MODULATION_REGISTRY.keys())}")
    if method == "opm":
        return cls(feat_dim, hidden_dim, **kwargs)
    elif method == "ogm":
        return cls(feat_dim, hidden_dim, **kwargs)
    elif method == "add_matrix":
        return cls(feat_dim, hidden_dim, **kwargs)
    return cls(feat_dim, hidden_dim)
