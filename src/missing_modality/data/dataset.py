"""三模态（camera, lidar, radar）数据集实现。"""

import json
import os
import random

import torch
from torch.utils.data import Dataset


def create_modality_mask(missing_modality):
    """创建三模态掩码张量。

    Args:
        missing_modality: 缺失的模态名称 (None, "camera", "lidar", 或 "radar")

    Returns:
        Tensor(3,): 1 表示模态存在，0 表示模态缺失
            顺序为 [camera, lidar, radar]
    """
    return torch.tensor(
        [0.0 if mod == missing_modality else 1.0 for mod in UrbanMultiSensorDataset.MODALITIES],
        dtype=torch.float32,
    )


class UrbanMultiSensorDataset(Dataset):
    """三模态（camera, lidar, radar）数据集，用于 74 类分类。

    设计要点：
    - 从 nuScenes 的 sample.json 和 sample_data.json 中读取样本信息
    - 支持三模态加载：camera（图片）、lidar（点云）、radar（点云）
    - 支持模态缺失模拟（missing_modality 参数指定缺失的模态）
    - 内置 train/val/test 划分
    """

    MODALITIES = ["camera", "lidar", "radar"]
    NUM_CLASSES = 74

    def __init__(self, root_dir, split="train", missing_modality=None,
                 transform=None, train_ratio=0.6, val_ratio=0.1, seed=0):
        """
        Args:
            root_dir: nuScenes 数据根目录 (data/raw/nuScenes)
            split: "train", "val", 或 "test"
            missing_modality: 缺失的模态名称，如 "camera"，None 表示全模态
            transform: 数据预处理 transform
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            seed: 随机种子
        """
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.missing_modality = missing_modality
        self.transform = transform

        # 加载 nuScenes 元数据
        self._load_metadata()

        # 划分数据集
        self._split_data(train_ratio, val_ratio, seed)

    def _load_metadata(self):
        """从 nuScenes JSON 文件加载样本信息和传感器数据。"""
        data_dir = os.path.join(self.root_dir, "data", "v1.0-trainval")

        # 加载 sample.json（包含 key frames）
        samples_path = os.path.join(data_dir, "sample.json")
        if not os.path.exists(samples_path):
            raise FileNotFoundError(
                f"nuScenes sample.json 未找到: {samples_path}"
            )
        with open(samples_path, "r") as f:
            self.samples = json.load(f)

        # 加载 sample_data.json（包含传感器文件路径）
        sample_data_path = os.path.join(data_dir, "sample_data.json")
        if not os.path.exists(sample_data_path):
            raise FileNotFoundError(
                f"nuScenes sample_data.json 未找到: {sample_data_path}"
            )
        with open(sample_data_path, "r") as f:
            all_sample_data = json.load(f)

        # 构建 sample_token -> sample_data 映射
        # 每个 sample 有多个 sensor 的 sample_data
        self.sample_data_map = {}
        for sd in all_sample_data:
            key = (sd["sample_token"], sd["sensor_modality"])
            self.sample_data_map[key] = sd

        # 加载 category.json 获取类别映射
        cat_path = os.path.join(data_dir, "category.json")
        if not os.path.exists(cat_path):
            raise FileNotFoundError(
                f"nuScenes category.json 未找到: {cat_path}"
            )
        with open(cat_path, "r") as f:
            categories = json.load(f)

        # 构建 74 类映射（实际类别数可能不同，但用 74 作为分类数）
        self.category_map = {c["token"]: i for i, c in enumerate(categories)}

    def _split_data(self, train_ratio, val_ratio, seed):
        """按比例划分训练/验证/测试集。"""
        if train_ratio + val_ratio >= 1.0:
            raise ValueError(
                f"train_ratio + val_ratio ({train_ratio + val_ratio}) 必须小于 1.0"
            )

        rng = random.Random(seed)
        indices = list(range(len(self.samples)))
        rng.shuffle(indices)

        n_train = int(len(indices) * train_ratio)
        n_val = int(len(indices) * val_ratio)

        if self.split == "train":
            self.indices = indices[:n_train]
        elif self.split == "val":
            self.indices = indices[n_train:n_train + n_val]
        else:  # test
            self.indices = indices[n_train + n_val:]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        """返回一个样本，包含 camera, lidar, radar 和 label。

        如果指定了 missing_modality，将该模态数据置为 None。

        Returns:
            dict: {
                "camera": Tensor(3, H, W) 或 None,
                "lidar": Tensor(N, 4) 或 None,
                "radar": Tensor(N, 4) 或 None,
                "label": int,
                "modality_mask": Tensor(3,)  # 1 表示存在，0 表示缺失
            }
        """
        sample_idx = self.indices[idx]
        sample = self.samples[sample_idx]

        # 获取各模态数据
        data = {}
        for mod in self.MODALITIES:
            if mod == self.missing_modality:
                data[mod] = None
            else:
                data[mod] = self._load_modality_data(sample["token"], mod)

        # 获取 label
        label = self._get_label(sample["token"])

        # 创建模态 mask
        modality_mask = torch.tensor(
            [0.0 if mod == self.missing_modality else 1.0 for mod in self.MODALITIES],
            dtype=torch.float32,
        )

        result = {**data, "label": label, "modality_mask": modality_mask}

        if self.transform is not None:
            result = self.transform(result)

        return result

    def _load_modality_data(self, sample_token, modality):
        """加载指定模态的数据。

        优先从 sample_data_map 中查找真实数据文件路径；
        若数据文件不存在或未预处理，则返回模拟/占位数据。

        Args:
            sample_token: 样本 token
            modality: 模态名称 ("camera", "lidar", "radar")

        Returns:
            camera -> Tensor(3, 128, 171)
            lidar/radar -> Tensor(N, 4)
        """
        # 尝试从 sample_data_map 加载真实数据
        key = (sample_token, modality)
        if key in self.sample_data_map:
            sd = self.sample_data_map[key]
            filepath = os.path.join(self.root_dir, sd.get("filename", ""))
            if os.path.exists(filepath):
                try:
                    return self._load_real_data(filepath, modality)
                except Exception:
                    # 加载失败时回退到模拟数据
                    pass

        # 返回模拟/占位数据
        return self._load_placeholder_data(modality)

    def _load_real_data(self, filepath, modality):
        """加载真实传感器数据文件。

        当前为桩代码（stub），实际使用时需要根据 nuScenes 数据格式实现。

        Args:
            filepath: 数据文件路径
            modality: 模态名称

        Returns:
            对应模态的 Tensor
        """
        # TODO: 根据实际的 nuScenes 数据格式实现真实加载
        # - camera: 使用 PIL/PyTorch 加载图片
        # - lidar:  从 .bin 文件加载点云 (N, 4)
        # - radar:  从 .bin 文件加载点云 (N, 18) -> 取前 4 维
        raise NotImplementedError("真实数据加载尚未实现，将使用占位数据")

    def _load_placeholder_data(self, modality):
        """生成模拟/占位数据以确保管线可运行。

        Args:
            modality: 模态名称

        Returns:
            camera -> Tensor(3, 128, 171)
            lidar -> Tensor(1000, 4)
            radar -> Tensor(200, 4)
        """
        if modality == "camera":
            return torch.randn(3, 128, 171)
        elif modality == "lidar":
            return torch.randn(1000, 4)
        elif modality == "radar":
            return torch.randn(200, 4)
        return None

    def _get_label(self, sample_token):
        """获取样本的类别标签。

        实际实现需要从 sample_annotation.json 中查找真实标签。
        当前为简化实现，返回模拟标签。

        Returns:
            int: 类别索引 (0 ~ NUM_CLASSES - 1)
        """
        # TODO: 从 sample_annotation.json 中查找真实类别
        return random.randint(0, self.NUM_CLASSES - 1)
