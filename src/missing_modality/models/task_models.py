"""任务模型：4个任务 × 7种调制方法 = 28个注册模型。

合并自旧版 classification.py / detection.py / depth.py / prediction.py。
所有模型均使用统一的 @register_model 注册到 MODELS 注册表。
"""

from .base_task_model import (
    BaseClassificationModel, BaseDetectionModel,
    BaseDepthModel, BasePredictionModel,
)
from . import register_model


# ======================== 分类任务 (7) ========================

@register_model("classification_film")
class ClassificationFiLM(BaseClassificationModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("film", num_classes, feat_dim, film_hidden_dim)


@register_model("classification_opm")
class ClassificationOPM(BaseClassificationModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256,
                 p_exe=0.7, q_base=0.5):
        super().__init__("opm", num_classes, feat_dim, film_hidden_dim,
                         p_exe=p_exe, q_base=q_base)


@register_model("classification_ogm")
class ClassificationOGM(BaseClassificationModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256,
                 alpha=1.0, modulation_starts=0, modulation_ends=40):
        super().__init__("ogm", num_classes, feat_dim, film_hidden_dim,
                         alpha=alpha, modulation_starts=modulation_starts,
                         modulation_ends=modulation_ends)


@register_model("classification_scale_shift")
class ClassificationScaleShift(BaseClassificationModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("scale_shift", num_classes, feat_dim, film_hidden_dim)


@register_model("classification_add_layer")
class ClassificationAddLayer(BaseClassificationModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("add_layer", num_classes, feat_dim, film_hidden_dim)


@register_model("classification_add_matrix")
class ClassificationAddMatrix(BaseClassificationModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256, r=32):
        super().__init__("add_matrix", num_classes, feat_dim, film_hidden_dim, r=r)


@register_model("classification_identity")
class ClassificationIdentity(BaseClassificationModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("identity", num_classes, feat_dim, film_hidden_dim)


# ======================== 检测任务 (7) ========================

@register_model("detection_film")
class DetectionFiLM(BaseDetectionModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("film", num_classes, feat_dim, film_hidden_dim)


@register_model("detection_opm")
class DetectionOPM(BaseDetectionModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256,
                 p_exe=0.7, q_base=0.5):
        super().__init__("opm", num_classes, feat_dim, film_hidden_dim,
                         p_exe=p_exe, q_base=q_base)


@register_model("detection_ogm")
class DetectionOGM(BaseDetectionModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256,
                 alpha=1.0, modulation_starts=0, modulation_ends=40):
        super().__init__("ogm", num_classes, feat_dim, film_hidden_dim,
                         alpha=alpha, modulation_starts=modulation_starts,
                         modulation_ends=modulation_ends)


@register_model("detection_scale_shift")
class DetectionScaleShift(BaseDetectionModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("scale_shift", num_classes, feat_dim, film_hidden_dim)


@register_model("detection_add_layer")
class DetectionAddLayer(BaseDetectionModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("add_layer", num_classes, feat_dim, film_hidden_dim)


@register_model("detection_add_matrix")
class DetectionAddMatrix(BaseDetectionModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256, r=32):
        super().__init__("add_matrix", num_classes, feat_dim, film_hidden_dim, r=r)


@register_model("detection_identity")
class DetectionIdentity(BaseDetectionModel):
    def __init__(self, num_classes=23, feat_dim=512, film_hidden_dim=256):
        super().__init__("identity", num_classes, feat_dim, film_hidden_dim)


# ======================== 深度补全任务 (7) ========================

@register_model("depth_film")
class DepthFiLM(BaseDepthModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256):
        super().__init__("film", feat_dim, film_hidden_dim)


@register_model("depth_opm")
class DepthOPM(BaseDepthModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256,
                 p_exe=0.7, q_base=0.4):
        super().__init__("opm", feat_dim, film_hidden_dim,
                         p_exe=p_exe, q_base=q_base)


@register_model("depth_ogm")
class DepthOGM(BaseDepthModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256,
                 alpha=1.0, modulation_starts=0, modulation_ends=40):
        super().__init__("ogm", feat_dim, film_hidden_dim,
                         alpha=alpha, modulation_starts=modulation_starts,
                         modulation_ends=modulation_ends)


@register_model("depth_scale_shift")
class DepthScaleShift(BaseDepthModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256):
        super().__init__("scale_shift", feat_dim, film_hidden_dim)


@register_model("depth_add_layer")
class DepthAddLayer(BaseDepthModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256):
        super().__init__("add_layer", feat_dim, film_hidden_dim)


@register_model("depth_add_matrix")
class DepthAddMatrix(BaseDepthModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256, r=32):
        super().__init__("add_matrix", feat_dim, film_hidden_dim, r=r)


@register_model("depth_identity")
class DepthIdentity(BaseDepthModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256):
        super().__init__("identity", feat_dim, film_hidden_dim)


# ======================== 轨迹预测任务 (7) ========================

@register_model("prediction_film")
class PredictionFiLM(BasePredictionModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256, pred_len=6):
        super().__init__("film", feat_dim, film_hidden_dim, pred_len=pred_len)


@register_model("prediction_opm")
class PredictionOPM(BasePredictionModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256, pred_len=6,
                 p_exe=0.7, q_base=0.5):
        super().__init__("opm", feat_dim, film_hidden_dim, pred_len=pred_len,
                         p_exe=p_exe, q_base=q_base)


@register_model("prediction_ogm")
class PredictionOGM(BasePredictionModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256, pred_len=6,
                 alpha=1.0, modulation_starts=0, modulation_ends=40):
        super().__init__("ogm", feat_dim, film_hidden_dim, pred_len=pred_len,
                         alpha=alpha, modulation_starts=modulation_starts,
                         modulation_ends=modulation_ends)


@register_model("prediction_scale_shift")
class PredictionScaleShift(BasePredictionModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256, pred_len=6):
        super().__init__("scale_shift", feat_dim, film_hidden_dim, pred_len=pred_len)


@register_model("prediction_add_layer")
class PredictionAddLayer(BasePredictionModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256, pred_len=6):
        super().__init__("add_layer", feat_dim, film_hidden_dim, pred_len=pred_len)


@register_model("prediction_add_matrix")
class PredictionAddMatrix(BasePredictionModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256, pred_len=6, r=32):
        super().__init__("add_matrix", feat_dim, film_hidden_dim, pred_len=pred_len, r=r)


@register_model("prediction_identity")
class PredictionIdentity(BasePredictionModel):
    def __init__(self, num_classes=None, feat_dim=512, film_hidden_dim=256, pred_len=6):
        super().__init__("identity", feat_dim, film_hidden_dim, pred_len=pred_len)
