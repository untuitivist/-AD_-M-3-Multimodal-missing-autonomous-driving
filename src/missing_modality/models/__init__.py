"""模型注册与工厂函数。

采用注册表模式（register_model / create_model），支持分类、检测、
深度补全、轨迹预测四种任务各7种调制方法（含Identity基线）。
所有模型共享同一个三模态 FiLM 神经网络基座（BaseTaskModel + MutualFiLMBlock）。
"""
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


# 基础组件：编码器、任务基类、任务头
from .base_task_model import (
    BaseTaskModel, BaseClassificationModel, BaseDetectionModel,
    BaseDepthModel, BasePredictionModel,
    CameraEncoder, LidarEncoder, RadarEncoder,
    ClassificationHead, DetectionHead, DepthDecoder, TrajectoryHead,
)

# 调制模块
from .modulations import (
    FiLMModulator, MutualFiLMBlock,
    ModulationBase, FiLMModulation, OPMModulation, OGMModulation,
    ScaleShiftModulation, AddLayerModulation, AddMatrixModulation,
    create_modulation, MODULATION_REGISTRY,
)

# 28个任务模型（4任务 × 7方法）
from .task_models import (
    ClassificationFiLM, ClassificationOPM, ClassificationOGM,
    ClassificationScaleShift, ClassificationAddLayer, ClassificationAddMatrix,
    ClassificationIdentity,
    DetectionFiLM, DetectionOPM, DetectionOGM,
    DetectionScaleShift, DetectionAddLayer, DetectionAddMatrix,
    DetectionIdentity,
    DepthFiLM, DepthOPM, DepthOGM,
    DepthScaleShift, DepthAddLayer, DepthAddMatrix,
    DepthIdentity,
    PredictionFiLM, PredictionOPM, PredictionOGM,
    PredictionScaleShift, PredictionAddLayer, PredictionAddMatrix,
    PredictionIdentity,
)

__all__ = [
    "MODELS", "register_model", "create_model",
    # 基类
    "BaseTaskModel", "BaseClassificationModel", "BaseDetectionModel",
    "BaseDepthModel", "BasePredictionModel",
    # 编码器 & 任务头
    "CameraEncoder", "LidarEncoder", "RadarEncoder",
    "ClassificationHead", "DetectionHead", "DepthDecoder", "TrajectoryHead",
    # 调制模块
    "FiLMModulator", "MutualFiLMBlock",
    "ModulationBase", "FiLMModulation", "OPMModulation", "OGMModulation",
    "ScaleShiftModulation", "AddLayerModulation", "AddMatrixModulation",
    "create_modulation", "MODULATION_REGISTRY",
    # 分类模型
    "ClassificationFiLM", "ClassificationOPM", "ClassificationOGM",
    "ClassificationScaleShift", "ClassificationAddLayer", "ClassificationAddMatrix",
    "ClassificationIdentity",
    # 检测模型
    "DetectionFiLM", "DetectionOPM", "DetectionOGM",
    "DetectionScaleShift", "DetectionAddLayer", "DetectionAddMatrix",
    "DetectionIdentity",
    # 深度模型
    "DepthFiLM", "DepthOPM", "DepthOGM",
    "DepthScaleShift", "DepthAddLayer", "DepthAddMatrix",
    "DepthIdentity",
    # 预测模型
    "PredictionFiLM", "PredictionOPM", "PredictionOGM",
    "PredictionScaleShift", "PredictionAddLayer", "PredictionAddMatrix",
    "PredictionIdentity",
]
