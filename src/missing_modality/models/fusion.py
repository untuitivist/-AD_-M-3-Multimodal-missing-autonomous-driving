import torch
import torch.nn as nn


class FiLMModulator(nn.Module):
    """FiLM调制器：用两个模态的特征生成scale和shift，应用到目标模态。

    设计：给定模态a和b的特征，生成γ和β去修正模态c的特征。

    Args:
        feat_dim: 特征维度（默认512）
        hidden_dim: FiLM隐藏层维度（默认256）
    """
    def __init__(self, feat_dim=512, hidden_dim=256):
        super().__init__()
        self.gamma_net = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, feat_dim))
        self.beta_net = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, feat_dim))

    def forward(self, feat_a, feat_b, feat_target):
        """
        Args:
            feat_a, feat_b: 用于生成参数的两个模态特征 (B, D)
            feat_target: 被修正的目标模态特征 (B, D)
        Returns:
            修正后的目标模态特征 (B, D), gamma, beta
        """
        combined = torch.cat([feat_a, feat_b], dim=-1)  # (B, 2D)
        gamma = self.gamma_net(combined)  # (B, D)
        beta = self.beta_net(combined)    # (B, D)
        # FiLM调制: gamma * feat_target + beta
        modulated = gamma * feat_target + beta
        return modulated, gamma, beta


class MutualFiLMBlock(nn.Module):
    """相互FiLM调制块。

    对每个模态，用另外两个模态生成γ,β去修正它。
    输入: dict of 三个模态的特征 (B, D)
    输出: dict of 三个修正后的特征 (B, D)
    """
    MODALITIES = ["camera", "lidar", "radar"]

    def __init__(self, feat_dim=512, hidden_dim=256):
        super().__init__()
        # 三个调制器，每个对应一个目标模态
        self.modulators = nn.ModuleDict({
            "camera": FiLMModulator(feat_dim, hidden_dim),  # lidar+radar -> camera
            "lidar": FiLMModulator(feat_dim, hidden_dim),   # camera+radar -> lidar
            "radar": FiLMModulator(feat_dim, hidden_dim),   # camera+lidar -> radar
        })

    def _get_other_modalities(self, target_mod):
        """获取除了target_mod之外的另外两个模态名称。"""
        return [m for m in self.MODALITIES if m != target_mod]

    def forward(self, features):
        """
        Args:
            features: dict, {"camera": (B,D), "lidar": (B,D), "radar": (B,D)}
                      缺失模态的特征为None
        Returns:
            modulated: dict, 修正后的特征
            gammas: dict, 每个目标模态的gamma
            betas: dict, 每个目标模态的beta
        """
        modulated = {}
        gammas = {}
        betas = {}

        for target_mod in self.MODALITIES:
            feat_target = features[target_mod]
            if feat_target is None:
                modulated[target_mod] = None
                continue

            # 获取另外两个模态的特征
            other_mods = self._get_other_modalities(target_mod)
            feat_a = features[other_mods[0]]
            feat_b = features[other_mods[1]]

            # 如果缺失某个模态，用零填充
            if feat_a is None:
                feat_a = torch.zeros_like(feat_target)
            if feat_b is None:
                feat_b = torch.zeros_like(feat_target)

            # 应用FiLM调制
            mod_feat, gamma, beta = self.modulators[target_mod](feat_a, feat_b, feat_target)
            modulated[target_mod] = mod_feat
            gammas[target_mod] = gamma
            betas[target_mod] = beta

        return modulated, gammas, betas
