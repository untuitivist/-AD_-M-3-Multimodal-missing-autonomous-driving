"""可复用的调制方法模块。

将6种调制方法实现为独立模块，可注入到任意任务模型中。
所有调制器均以三模态特征字典为输入，输出调制后的特征字典。

也包含 FiLM 调制器基础组件（由 fusion.py 合并至此）。
"""

import torch
import torch.nn as nn


# ========== 基础组件 ==========

class FiLMModulator(nn.Module):
    """FiLM调制器：用两个模态的特征生成scale和shift，应用到目标模态。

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
        combined = torch.cat([feat_a, feat_b], dim=-1)
        gamma = self.gamma_net(combined)
        beta = self.beta_net(combined)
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
        self.modulators = nn.ModuleDict({
            "camera": FiLMModulator(feat_dim, hidden_dim),
            "lidar": FiLMModulator(feat_dim, hidden_dim),
            "radar": FiLMModulator(feat_dim, hidden_dim),
        })

    def _get_other_modalities(self, target_mod):
        return [m for m in self.MODALITIES if m != target_mod]

    def forward(self, features):
        modulated = {}
        gammas = {}
        betas = {}

        for target_mod in self.MODALITIES:
            feat_target = features[target_mod]
            if feat_target is None:
                modulated[target_mod] = None
                continue

            other_mods = self._get_other_modalities(target_mod)
            feat_a = features[other_mods[0]]
            feat_b = features[other_mods[1]]

            if feat_a is None:
                feat_a = torch.zeros_like(feat_target)
            if feat_b is None:
                feat_b = torch.zeros_like(feat_target)

            mod_feat, gamma, beta = self.modulators[target_mod](feat_a, feat_b, feat_target)
            modulated[target_mod] = mod_feat
            gammas[target_mod] = gamma
            betas[target_mod] = beta

        return modulated, gammas, betas


# ========== 基类 ==========

class ModulationBase(nn.Module):
    """调制方法基类。"""
    MODALITIES = ["camera", "lidar", "radar"]

    def forward(self, features):
        """输入/输出均为 {mod_name: (B,D) 或 None} 的字典。"""
        raise NotImplementedError


# ========== FiLM 调制 ==========

class FiLMModulation(ModulationBase):
    """FiLM 相互调制（基线）。"""
    def __init__(self, feat_dim=512, hidden_dim=256):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)

    def forward(self, features):
        modulated, gammas, betas = self.film_block(features)
        return modulated


# ========== OPM：前馈调制（对齐 BML_TPAMI2024 官方实现）==========

class OPMCustomAutograd(torch.autograd.Function):
    """期望修正：前向除以 (1-θ)，反向传播梯度也除以 (1-θ)。

    严格对齐 BML_TPAMI2024 的 custom_autograd。
    添加 epsilon 防护防止除零。
    """
    @staticmethod
    def forward(ctx, input, theta):
        ctx.save_for_backward(input, theta)
        return input / (1 - theta.item() + 1e-8)

    @staticmethod
    def backward(ctx, grad_output):
        input, theta = ctx.saved_tensors
        input_grad = 1 / (1 - theta.item() + 1e-8) * grad_output.clone()
        return input_grad, None


class OPMModulation(ModulationBase):
    """OPM: 前馈阶段以概率 p_exe 丢弃主导模态特征。

    严格对齐 BML_TPAMI2024 官方实现，扩展至三模态。
    - 每模态分类头（用于计算 softmax 置信度）
    - 动态 q 值计算（calcu_q）
    - Bernoulli mask 丢弃 + custom_autograd 期望修正
    - update_flag 标记被完全丢弃的样本
    """
    def __init__(self, feat_dim=512, hidden_dim=256, p_exe=0.7,
                 q_base=0.5, fix_lambda=0.5, num_classes=23):
        super().__init__()
        # 参数合法性校验
        if not 0 < p_exe <= 1:
            raise ValueError(f"OPM p_exe 必须在 (0,1] 范围内，实际: {p_exe}")
        if not 0 <= q_base <= 1:
            raise ValueError(f"OPM q_base 必须在 [0,1] 范围内，实际: {q_base}")
        if not 0 <= fix_lambda <= 1:
            raise ValueError(f"OPM fix_lambda 必须在 [0,1] 范围内，实际: {fix_lambda}")
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)
        self.p_exe = p_exe
        self.q_base = q_base
        self.fix_lambda = fix_lambda
        self.dim_list = torch.tensor([feat_dim] * 3)  # 三模态等维度

        # 每模态分类头（用于置信度估计）
        # 对应官方 AVClassifier_gb 中的 Fxy 权重子集
        self.per_modality_heads = nn.ModuleDict({
            m: nn.Linear(feat_dim, num_classes) for m in self.MODALITIES
        })

        self.softmax = nn.Softmax(dim=1)
        self._valid_mask = None
        self._modality_logits = None
        self._film_output = None

    def _compute_performances(self, features, labels):
        """计算每个模态的 softmax 置信度和。

        严格对齐官方实现：用分类头计算 logits → softmax →
        取正确类别的置信度 → sum(batch)。

        Args:
            features: {mod: (B, D)} 特征字典
            labels: (B,) 标签

        Returns:
            performances: {mod: scalar} 每模态置信度总和
        """
        performances = {}
        for mod in self.MODALITIES:
            feat = features.get(mod)
            if feat is None:
                continue
            head = self.per_modality_heads[mod]
            logits = head(feat)
            probs = self.softmax(logits)
            if labels is not None and labels.numel() > 0:
                safe_labels = labels.clamp(0, probs.shape[1] - 1).long()
                perf = probs.gather(1, safe_labels.unsqueeze(1)).sum()
            else:
                perf = torch.tensor(0.0, device=probs.device)
            performances[mod] = perf
        return performances

    def calcu_q(self, performances):
        """动态计算每个模态的丢弃概率 q。

        严格对齐官方 calcu_q 公式，扩展至三模态：
        对每个模态 m，计算其对其他模态平均性能的比率:
          ratio_m = tanh(relu(perf_m / avg_other - 1))
          q_m = q_base * (1 + lambda * ratio_m)  if ratio_m > 0 else 0
          q_m = clip(q_m, 0, 1)

        Args:
            performances: {mod: scalar}

        Returns:
            q: (3,) 每模态丢弃概率
        """
        device = next(self.parameters()).device
        q = torch.zeros(3, device=device)
        mods = [m for m in self.MODALITIES if m in performances]
        relu = nn.ReLU()

        for i, mod in enumerate(mods):
            others = [m for j, m in enumerate(mods) if j != i]
            if not others:
                continue
            avg_other = sum(performances[m] for m in others) / len(others)
            if avg_other == 0:
                continue

            ratio = torch.tanh(relu(performances[mod] / avg_other - 1))
            if ratio > 0:
                q[i] = self.q_base * (1 + self.fix_lambda * ratio)
            else:
                q[i] = 0.0

        q = torch.clip(q, 0.0, 1.0)
        return q

    def execute_drop(self, features, q):
        """执行模态丢弃。

        严格对齐官方 execute_drop：
        1. 以概率 p_exe 决定是否执行丢弃
        2. 计算 theta = sum(dim * q) / sum(dim)
        3. 生成 Bernoulli mask (1 - q)
        4. 应用 mask + custom_autograd 期望修正
        5. update_flag = 至少一个模态未被完全丢弃的样本

        Args:
            features: {mod: (B, D)} FiLM 调制后的特征
            q: (3,) 每模态丢弃概率

        Returns:
            cleaned_features: {mod: (B', D)} 丢弃后的特征（B' ≤ B）
            valid_mask: (B,) bool 有效样本掩码
        """
        B = next(iter(features.values())).shape[0]
        num_mod = len([m for m in self.MODALITIES if features.get(m) is not None])
        D = self.dim_list[0].item() if hasattr(self.dim_list, '__len__') and len(self.dim_list) > 0 else features[list(features.keys())[0]].shape[1]

        # 1. 是否执行丢弃
        exe_drop = torch.rand(1).item() < self.p_exe
        if not exe_drop:
            self._valid_mask = torch.ones(B, dtype=torch.bool, device=next(self.parameters()).device)
            return features

        # 2. 计算 theta
        d_sum = sum(self.dim_list[:num_mod]).item()
        q_sum = sum(self.dim_list[i] * q[i] for i in range(len(q))).item()
        theta = q_sum / d_sum if d_sum > 0 else 0.0

        # 3. 生成 Bernoulli mask
        # q: (num_mod,) → (1, 1, num_mod) → 沿 batch 维度采样
        mask_probs = 1 - q[:num_mod]  # 保留概率
        mask = torch.distributions.Bernoulli(mask_probs).sample([B, 1])
        mask = mask.permute(2, 1, 0).contiguous()  # (num_mod, 1, B) → 与官方一致
        mask = mask.reshape(num_mod, B, -1)  # (num_mod, B, D) 广播

        # 4. 应用 mask
        fead_list = [features[mod] for mod in self.MODALITIES if features.get(mod) is not None]
        concat_list = torch.stack(fead_list, dim=0)  # (num_mod, B, D)
        concat_list = torch.mul(concat_list, mask.to(concat_list.device))

        # 应用 custom_autograd 期望修正
        theta_tensor = torch.tensor([theta], device=concat_list.device)
        concat_list = OPMCustomAutograd.apply(concat_list, theta_tensor)

        # 5. update_flag: 至少有一个模态未被完全丢弃
        update_flag = torch.sum(mask.squeeze(-1), dim=0) > 0  # (B,)
        self._valid_mask = update_flag

        # 重组为 dict
        cleaned_features = {}
        idx = 0
        for mod in self.MODALITIES:
            if features.get(mod) is not None:
                cleaned_features[mod] = concat_list[idx]
                idx += 1
            else:
                cleaned_features[mod] = None

        # 如果全部丢弃，返回原始特征（避免 0 样本）
        if torch.sum(update_flag) == 0:
            self._valid_mask = torch.ones(B, dtype=torch.bool, device=concat_list.device)
            return features

        return cleaned_features

    def get_per_modality_logits(self, features):
        """计算每模态 logits，用于辅助损失。

        Args:
            features: {mod: (B, D)} 特征字典

        Returns:
            {mod: (B, num_classes)} logits 字典，或 None
        """
        logits = {}
        for mod in self.MODALITIES:
            feat = features.get(mod)
            if feat is None:
                continue
            logits[mod] = self.per_modality_heads[mod](feat)
        return logits

    def forward(self, features, labels=None):
        """OPM 前向传播。

        - 训练 + labels 提供 → 执行 FiLM + OPM（丢弃+期望修正）
        - 验证/测试 → 仅执行 FiLM

        Args:
            features: {mod: (B, D)} 特征字典
            labels: (B,) 标签（可选，训练时必需）

        Returns:
            dict: {mod: (B', D)} 调制后特征字典
        """
        # 1. 先执行 FiLM 相互调制
        modulated, _, _ = self.film_block(features)

        # 存储 FiLM 输出（供 per-modality 辅助损失使用）
        self._film_output = {k: v for k, v in modulated.items()}

        # 2. 训练时执行 OPM
        if self.training and labels is not None:
            valid_mods = {k: v for k, v in modulated.items() if v is not None}
            if len(valid_mods) > 1:
                performances = self._compute_performances(valid_mods, labels)
                q = self.calcu_q(performances)
                # 只对 valid 模态计算 q，对 None 模态设为 0
                full_q = torch.zeros(3, device=q.device)
                valid_indices = [i for i, m in enumerate(self.MODALITIES) if modulated.get(m) is not None]
                for idx_in_q, idx_in_full in enumerate(valid_indices):
                    if idx_in_q < len(q):
                        full_q[idx_in_full] = q[idx_in_q]
                modulated = self.execute_drop(modulated, full_q)
        else:
            self._valid_mask = None

        return modulated

    def get_valid_mask(self):
        """获取有效样本掩码（OPM 丢弃后仍保留的样本）。"""
        return getattr(self, '_valid_mask', None)


# ========== OGM：梯度调制（对齐 BML_TPAMI2024 官方实现）==========

class OGMModulation(ModulationBase):
    """OGM: 反向传播阶段梯度调制，抑制主导模态的梯度。

    严格对齐 BML_TPAMI2024 官方实现，扩展至三模态：
    - 每模态分类头计算 softmax 置信度
    - 使用官方公式: coeff = 1 - tanh(α * relu(ratio - 1))
    - 存储 _coeffs 供训练循环对 Conv2d 参数梯度缩放
    - 添加系数下限和三模态归一化，防止过度抑制
    """
    def __init__(self, feat_dim=512, hidden_dim=256, alpha=1.0,
                 modulation_starts=0, modulation_ends=40, num_classes=23,
                 coeff_min=0.3):
        super().__init__()
        # 参数合法性校验
        if not 0 <= modulation_starts < modulation_ends:
            raise ValueError(f"OGM modulation_ends({modulation_ends}) 必须大于 modulation_starts({modulation_starts})")
        if not 0 < coeff_min < 1:
            raise ValueError(f"OGM coeff_min 必须在 (0,1) 范围内，实际: {coeff_min}")
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)
        self.alpha = alpha
        self.modulation_starts = modulation_starts
        self.modulation_ends = modulation_ends
        self.current_epoch = 0
        self.coeff_min = coeff_min

        # 每模态分类头（用于置信度估计）
        self.per_modality_heads = nn.ModuleDict({
            m: nn.Linear(feat_dim, num_classes) for m in self.MODALITIES
        })

        self.softmax = nn.Softmax(dim=1)
        self._coeffs = None
        self._film_output = None

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def _compute_performances(self, features, labels):
        """计算每个模态的 softmax 置信度和。

        与 OPMModulation 一致。按官方实现风格：
        对每模态 logits 做 softmax，取正确类别置信度求和。

        Args:
            features: {mod: (B, D)} 特征字典
            labels: (B,) 标签

        Returns:
            performances: {mod: scalar} 每模态置信度总和
        """
        performances = {}
        for mod in self.MODALITIES:
            feat = features.get(mod)
            if feat is None:
                continue
            head = self.per_modality_heads[mod]
            logits = head(feat)
            probs = self.softmax(logits)
            if labels is not None and labels.numel() > 0:
                safe_labels = labels.clamp(0, probs.shape[1] - 1).long()
                perf = probs.gather(1, safe_labels.unsqueeze(1)).sum()
            else:
                perf = torch.tensor(0.0, device=probs.device)
            performances[mod] = perf
        return performances

    @torch.no_grad()
    def _compute_coeffs(self, performances):
        """计算每个模态的梯度缩放系数。

        对齐官方实现并改进三模态扩展：
        对每模态 m，计算比率并应用梯度抑制：
        - 归一化比率: ratio_m = perf_m / (sum(all_perfs) / num_mod)
        - ratio_m > 1: coeff_m = max(coeff_min, 1 - tanh(α * relu(ratio_m - 1)))
        - ratio_m ≤ 1: coeff_m = 1（保持）

        改进点：
        1. 使用所有模态的平均性能而非其他模态平均，避免极端值
        2. 添加系数下限 coeff_min，防止过度抑制
        3. 三模态归一化防止比率爆炸

        Args:
            performances: {mod: scalar}

        Returns:
            coeffs: {mod: scalar} 每模态梯度缩放系数
        """
        mods = [m for m in self.MODALITIES if m in performances]
        if not mods:
            return None
        device = next(iter(performances.values())).device
        coeffs = {m: torch.tensor(1.0, device=device) for m in mods}
        relu = nn.ReLU()

        total_perf = sum(performances[m] for m in mods)
        num_mod = len(mods)
        if total_perf == 0 or num_mod == 0:
            return coeffs

        avg_all = total_perf / num_mod

        for mod in mods:
            perf_m = performances[mod]
            if avg_all == 0:
                continue

            ratio = perf_m / avg_all
            if ratio > 1:
                raw_coeff = 1.0 - torch.tanh(self.alpha * relu(ratio - 1))
                coeffs[mod] = torch.max(raw_coeff, torch.tensor(self.coeff_min, device=device))

        return coeffs

    def get_per_modality_logits(self, features):
        """计算每模态 logits，与 OPMModulation 一致。"""
        logits = {}
        for mod in self.MODALITIES:
            feat = features.get(mod)
            if feat is None:
                continue
            logits[mod] = self.per_modality_heads[mod](feat)
        return logits

    def forward(self, features, labels=None):
        """OGM 前向传播。

        - 训练 + labels 提供 + 在 OGM epoch 范围内 → 计算并存储梯度系数
        - 验证/测试 → 仅执行 FiLM

        Args:
            features: {mod: (B, D)} 特征字典
            labels: (B,) 标签（可选）

        Returns:
            dict: {mod: (B, D)} FiLM 调制后特征字典
        """
        self._coeffs = None

        # 1. 先执行 FiLM 相互调制
        modulated, _, _ = self.film_block(features)

        # 存储 FiLM 输出（供 per-modality 辅助损失使用）
        self._film_output = {k: v for k, v in modulated.items()}

        # 2. 训练时：在 FiLM 调制后的特征上计算梯度缩放系数
        if self.training and labels is not None:
            if self.modulation_starts <= self.current_epoch < self.modulation_ends:
                valid_mods = {k: v for k, v in modulated.items() if v is not None}
                if len(valid_mods) > 1:
                    performances = self._compute_performances(valid_mods, labels)
                    self._coeffs = self._compute_coeffs(performances)

        return modulated

    def get_coeffs(self):
        """获取 OGM 梯度缩放系数。

        Returns:
            {mod: scalar} 或 None（不满足条件时）
        """
        return self._coeffs


# ========== 适配器类（用于逐层插入）==========

class SSFAdapter(nn.Module):
    """SSF适配器：对中间特征做缩放平移。

    论文公式: h_out = gamma ⊙ h_in + beta

    Args:
        feat_dim: 特征维度
    """
    def __init__(self, feat_dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(feat_dim))
        self.beta = nn.Parameter(torch.zeros(feat_dim))

    def forward(self, x):
        original_shape = x.shape
        if len(x.shape) == 4:
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1).reshape(B * H * W, C)
            x = self.gamma * x + self.beta
            x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)
        else:
            x = self.gamma * x + self.beta
        return x


class BitFitAdapter(nn.Module):
    """BitFit适配器：仅学习偏置项。

    论文公式: h_out = h_in + beta（SSF的特例，gamma=1）

    Args:
        feat_dim: 特征维度
    """
    def __init__(self, feat_dim):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(feat_dim))

    def forward(self, x):
        original_shape = x.shape
        if len(x.shape) == 4:
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1).reshape(B * H * W, C)
            x = x + self.beta
            x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)
        else:
            x = x + self.beta
        return x


class LoRAAdapter(nn.Module):
    """LoRA适配器：权重层面低秩更新。

    论文公式: h_out = W x + ΔW x，其中 ΔW = BA（低秩）

    Args:
        in_dim: 输入维度
        out_dim: 输出维度（通常与输入相同）
        r: 低秩维度
    """
    def __init__(self, in_dim, out_dim, r=32):
        super().__init__()
        self.r = r
        self.lora_a = nn.Parameter(torch.randn(in_dim, r) * 0.01)
        self.lora_b = nn.Parameter(torch.randn(r, out_dim) * 0.01)

    def forward(self, x):
        if len(x.shape) == 4:
            B, C, H, W = x.shape
            x_flat = x.permute(0, 2, 3, 1).reshape(B * H * W, C)
            delta_h = x_flat @ self.lora_a @ self.lora_b
            delta_h = delta_h.reshape(B, H, W, C).permute(0, 3, 1, 2)
            return x + delta_h
        else:
            return x + x @ self.lora_a @ self.lora_b


# ========== 适配器调制基类（SSF/BitFit/LoRA 共享逻辑）==========

class AdapterModulationBase(ModulationBase):
    """适配器调制基类：管理逐层适配器的创建和检索。

    子类只需实现 _make_adapter(dim, **kwargs) 工厂方法。
    """
    # Camera ResNet-18 各阶段输出维度
    CAMERA_STAGE_DIMS = [64, 64, 128, 256, 512]
    # LiDAR/RADAR MLP 中间层维度
    MLP_OUT_DIMS = {"lidar": 256, "radar": 128}

    def _build_adapters(self, feat_dim, **kwargs):
        """构建三模态逐层适配器。"""
        self.adapters = nn.ModuleDict()
        for m in self.MODALITIES:
            self.adapters[m] = nn.ModuleList()
            if m == "camera":
                for dim in self.CAMERA_STAGE_DIMS:
                    self.adapters[m].append(self._make_adapter(dim, **kwargs))
                self.adapters[m].append(self._make_adapter(feat_dim, **kwargs))
            else:
                mlp_dim = self.MLP_OUT_DIMS[m]
                self.adapters[m].append(self._make_adapter(mlp_dim, **kwargs))
                self.adapters[m].append(self._make_adapter(feat_dim, **kwargs))

    def _make_adapter(self, dim, **kwargs):
        """工厂方法：子类实现，返回指定维度的适配器模块。"""
        raise NotImplementedError

    def get_adapters(self, mod):
        """获取指定模态的适配器列表。"""
        if mod not in self.adapters:
            return []
        return [(i, adapter) for i, adapter in enumerate(self.adapters[mod])]

    def forward(self, features):
        return features


# ========== SSF（Scale & Shift Feature）— 对齐论文 arXiv 2310.03986 ==========

class ScaleShiftModulation(AdapterModulationBase):
    """SSF: 在编码器每层之后插入 γ·x + β 调制。"""
    def __init__(self, feat_dim=512, hidden_dim=256):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)
        self._build_adapters(feat_dim)

    def _make_adapter(self, dim, **kwargs):
        return SSFAdapter(dim)


# ========== BitFit（仅偏置）— 对齐论文 arXiv 2310.03986 ==========

class AddLayerModulation(AdapterModulationBase):
    """BitFit: 在编码器每层之后仅添加可学习偏置项。"""
    def __init__(self, feat_dim=512, hidden_dim=256):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)
        self._build_adapters(feat_dim)

    def _make_adapter(self, dim, **kwargs):
        return BitFitAdapter(dim)


# ========== LoRA（低秩适配）— 对齐论文 arXiv 2310.03986 ==========

class AddMatrixModulation(AdapterModulationBase):
    """LoRA: 在编码器每层之后插入低秩权重更新。"""
    def __init__(self, feat_dim=512, hidden_dim=256, r=32):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)
        self.r = r
        self._build_adapters(feat_dim, r=r)

    def _make_adapter(self, dim, **kwargs):
        r = kwargs.get("r", 32)
        return LoRAAdapter(dim, dim, r)


# ========== 恒等调制 ============

class IdentityModulation(ModulationBase):
    """FiLM基线调制：与FiLMModulation完全一致。

    作为基线对照组，其他方法（OGM/OPM/SSF/BitFit/LoRA）均在FiLM基础上
    添加额外机制。identity=FiLM确保公平对比：所有方法共享相同的FiLM融合，
    仅额外调制策略不同。
    """
    def __init__(self, feat_dim=512, hidden_dim=256):
        super().__init__()
        self.film_block = MutualFiLMBlock(feat_dim, hidden_dim)

    def forward(self, features):
        modulated, _, _ = self.film_block(features)
        return modulated





# ========== 注册表与工厂函数 ==========

MODULATION_REGISTRY = {
    "film": FiLMModulation,
    "opm": OPMModulation,
    "ogm": OGMModulation,
    "scale_shift": ScaleShiftModulation,
    "add_layer": AddLayerModulation,
    "add_matrix": AddMatrixModulation,
    "identity": IdentityModulation,
}


def create_modulation(method, feat_dim=512, hidden_dim=256, **kwargs):
    """工厂函数：创建调制模块。"""
    cls = MODULATION_REGISTRY.get(method)
    if cls is None:
        raise ValueError(f"未知调制方法: {method}, 可选: {list(MODULATION_REGISTRY.keys())}")
    if method in ("opm", "ogm", "add_matrix"):
        return cls(feat_dim, hidden_dim, **kwargs)
    return cls(feat_dim, hidden_dim)
