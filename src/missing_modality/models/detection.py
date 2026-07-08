"""6种目标检测模型，继承BaseDetectionModel并注册到MODELS。"""
from .base_task_model import BaseDetectionModel
from . import register_model


@register_model("detection_film")
class DetectionFiLM(BaseDetectionModel):
    """FiLM 相互调制（基线）。"""
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("film", num_classes, feat_dim, film_hidden_dim)


@register_model("detection_opm")
class DetectionOPM(BaseDetectionModel):
    """OPM: 前馈阶段动态丢弃主导模态特征。"""
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256,
                 p_exe=0.7, q_base=0.4):
        super().__init__("opm", num_classes, feat_dim, film_hidden_dim,
                         p_exe=p_exe, q_base=q_base)


@register_model("detection_ogm")
class DetectionOGM(BaseDetectionModel):
    """OGM: 反向传播梯度调制。"""
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256,
                 alpha=1.0, modulation_starts=0, modulation_ends=80):
        super().__init__("ogm", num_classes, feat_dim, film_hidden_dim,
                         alpha=alpha, modulation_starts=modulation_starts,
                         modulation_ends=modulation_ends)


@register_model("detection_scale_shift")
class DetectionScaleShift(BaseDetectionModel):
    """Scale & Shift: 调制后额外可学习 γ·x + β。"""
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("scale_shift", num_classes, feat_dim, film_hidden_dim)


@register_model("detection_add_layer")
class DetectionAddLayer(BaseDetectionModel):
    """加层: 调制后每个模态额外通过一个线性层。"""
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("add_layer", num_classes, feat_dim, film_hidden_dim)


@register_model("detection_add_matrix")
class DetectionAddMatrix(BaseDetectionModel):
    """加矩阵: LoRA 风格低秩适配 ΔW=A@B。"""
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256, r=32):
        super().__init__("add_matrix", num_classes, feat_dim, film_hidden_dim, r=r)
