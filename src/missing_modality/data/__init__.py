"""数据加载模块。

提供 UrbanMultiSensorDataset、get_data_loaders、create_modality_mask，
以及各任务特定的数据集类。
"""

import torch
from torch.utils.data import DataLoader

from .dataset import UrbanMultiSensorDataset, create_modality_mask
from .transforms import UrbanMultiSensorTransform
from .detection_dataset import DetectionDataset
from .depth_dataset import DepthDataset
from .prediction_dataset import PredictionDataset

# 任务到数据集类的映射
TASK_DATASET_MAP = {
    "classification": UrbanMultiSensorDataset,
    "detection": DetectionDataset,
    "depth": DepthDataset,
    "prediction": PredictionDataset,
}

__all__ = [
    "UrbanMultiSensorDataset",
    "get_data_loaders",
    "create_modality_mask",
    "UrbanMultiSensorTransform",
    "DetectionDataset",
    "DepthDataset",
    "PredictionDataset",
    "TASK_DATASET_MAP",
]


def get_data_loaders(root_dir, batch_size=32, num_workers=0,
                     missing_modality=None, train_ratio=0.6, val_ratio=0.1,
                     seed=0, scale_h=128, scale_w=171, task_type="classification"):
    """创建 train/val/test DataLoader 的工厂函数。

    Args:
        root_dir: nuScenes 数据根目录
        batch_size: 批大小
        num_workers: DataLoader 工作进程数（默认为0，单进程加载；沙箱环境不支持>0）
        missing_modality: 缺失的模态名称，None 表示全模态
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        seed: 随机种子
        scale_h: 图像缩放高度
        scale_w: 图像缩放宽度
        task_type: 任务类型（classification/detection/depth/prediction）

    Returns:
        dict: {"train": DataLoader, "val": DataLoader, "test": DataLoader}
    """
    dataset_cls = TASK_DATASET_MAP.get(task_type, UrbanMultiSensorDataset)
    datasets = {}
    loaders = {}

    # 为 DataLoader 创建独立的 Generator，确保 shuffle 顺序完全可重复
    dataloader_generator = torch.Generator()
    dataloader_generator.manual_seed(seed)

    for split_name in ("train", "val", "test"):
        transform = UrbanMultiSensorTransform(
            split=split_name,
            scale_h=scale_h,
            scale_w=scale_w,
        )
        dataset = dataset_cls(
            root_dir=root_dir,
            split=split_name,
            missing_modality=missing_modality,
            transform=transform,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
        datasets[split_name] = dataset

        shuffle = split_name == "train"
        loaders[split_name] = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=dataloader_generator,
            num_workers=num_workers,
            drop_last=(split_name == "train"),
        )

    return loaders
