MODELS = {}


def register_model(name):
    def decorator(cls):
        MODELS[name] = cls
        return cls
    return decorator


def create_model(method, **kwargs):
    """根据方法名创建模型。"""
    if method not in MODELS:
        raise ValueError(f"未知方法: {method}, 可选: {list(MODELS.keys())}")
    return MODELS[method](**kwargs)


# 分类模型（原有）
from .film_model import FiLMBase
from .opm_model import OPMNet
from .ogm_model import OGMNet
from .scale_shift_model import ScaleShiftNet
from .add_layer_model import AddLayerNet
from .add_matrix_model import AddMatrixNet

# 编码器 & 融合
from .encoders import CameraEncoder, LidarEncoder, RadarEncoder
from .fusion import FiLMModulator, MutualFiLMBlock
from .heads import ClassificationHead

# 调制模块
from .modulations import (
    ModulationBase, FiLMModulation, OPMModulation, OGMModulation,
    ScaleShiftModulation, AddLayerModulation, AddMatrixModulation,
    create_modulation, MODULATION_REGISTRY,
)

# 多任务基础类
from .base_task_model import (
    BaseTaskModel, BaseDetectionModel, BaseDepthModel, BasePredictionModel,
    DetectionHead, DepthDecoder, TrajectoryHead,
)

# ---- 检测模型（6种方法 × 检测任务） ----
from .detection import (
    DetectionFiLM, DetectionOPM, DetectionOGM,
    DetectionScaleShift, DetectionAddLayer, DetectionAddMatrix,
)

# ---- 深度补全模型（6种方法 × 深度任务） ----
from .depth import (
    DepthFiLM, DepthOPM, DepthOGM,
    DepthScaleShift, DepthAddLayer, DepthAddMatrix,
)

# ---- 轨迹预测模型（6种方法 × 预测任务） ----
from .prediction import (
    PredictionFiLM, PredictionOPM, PredictionOGM,
    PredictionScaleShift, PredictionAddLayer, PredictionAddMatrix,
)

__all__ = [
    "MODELS", "register_model", "create_model",
    # 分类模型
    "FiLMBase", "OPMNet", "OGMNet",
    "ScaleShiftNet", "AddLayerNet", "AddMatrixNet",
    # 编码器 & 融合 & 头
    "CameraEncoder", "LidarEncoder", "RadarEncoder",
    "FiLMModulator", "MutualFiLMBlock",
    "ClassificationHead",
    # 调制模块
    "ModulationBase", "FiLMModulation", "OPMModulation", "OGMModulation",
    "ScaleShiftModulation", "AddLayerModulation", "AddMatrixModulation",
    "create_modulation", "MODULATION_REGISTRY",
    # 多任务基础
    "BaseTaskModel", "BaseDetectionModel", "BaseDepthModel", "BasePredictionModel",
    "DetectionHead", "DepthDecoder", "TrajectoryHead",
    # 检测模型
    "DetectionFiLM", "DetectionOPM", "DetectionOGM",
    "DetectionScaleShift", "DetectionAddLayer", "DetectionAddMatrix",
    # 深度补全模型
    "DepthFiLM", "DepthOPM", "DepthOGM",
    "DepthScaleShift", "DepthAddLayer", "DepthAddMatrix",
    # 轨迹预测模型
    "PredictionFiLM", "PredictionOPM", "PredictionOGM",
    "PredictionScaleShift", "PredictionAddLayer", "PredictionAddMatrix",
]
