"""三模态数据预处理与增强管线。"""

import torch
from torchvision import transforms as T


class UrbanMultiSensorTransform:
    """三模态数据预处理管线。

    - camera: resize, normalize, random horizontal flip, color jitter
    - lidar: 降采样（占位，后续可扩展体素化）
    - radar: 降采样（占位）

    Args:
        split: "train" 或 "val"/"test"，控制是否启用数据增强
        scale_h: 图像缩放高度
        scale_w: 图像缩放宽度
        lidar_max_points: lidar 最大点数，超出则随机采样
        radar_max_points: radar 最大点数，超出则随机采样
    """

    def __init__(self, split="train", scale_h=128, scale_w=171,
                 lidar_max_points=1000, radar_max_points=200):
        self.split = split
        self.scale_h = scale_h
        self.scale_w = scale_w
        self.lidar_max_points = lidar_max_points
        self.radar_max_points = radar_max_points

        # 图像变换 - 仅处理值域归一化，不包含 ToTensor
        # 输入 camera 数据应为 float 类型 Tensor，值域不限
        if split == "train":
            self.image_transform = T.Compose([
                T.Resize((scale_h, scale_w), antialias=True),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.2, contrast=0.2),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.image_transform = T.Compose([
                T.Resize((scale_h, scale_w), antialias=True),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])

    def __call__(self, data_dict):
        """对 data_dict 中的各模态数据分别进行预处理。

        Args:
            data_dict: 包含 "camera", "lidar", "radar", "label", "modality_mask" 的字典

        Returns:
            预处理后的 data_dict
        """
        # 处理 camera 数据
        if "camera" in data_dict and data_dict["camera"] is not None:
            data_dict["camera"] = self._transform_camera(data_dict["camera"])

        # 处理 lidar 数据
        if "lidar" in data_dict and data_dict["lidar"] is not None:
            data_dict["lidar"] = self._transform_lidar(data_dict["lidar"])

        # 处理 radar 数据
        if "radar" in data_dict and data_dict["radar"] is not None:
            data_dict["radar"] = self._transform_radar(data_dict["radar"])

        return data_dict

    def _transform_camera(self, tensor):
        """对 camera 图像张量进行预处理。

        Args:
            tensor: Tensor(3, H, W)，值域不限

        Returns:
            Tensor(3, scale_h, scale_w)，已归一化
        """
        # 确保为 float32
        tensor = tensor.float()

        # 如果值域在 [0, 255]（整数图像）则缩放到 [0, 1]
        # 检查值域范围：若最大值 > 10 则认为是 [0,255] 范围
        if tensor.max() > 10.0:
            tensor = tensor / 255.0

        return self.image_transform(tensor)

    def _transform_lidar(self, tensor):
        """对 lidar 点云进行预处理。

        对点云进行随机降采样至 lidar_max_points 以内，
        点数不足时进行 zero padding 到固定长度。

        Args:
            tensor: Tensor(N, 4)，N 为点数

        Returns:
            Tensor(lidar_max_points, 4)，固定长度
        """
        n_points = tensor.size(0)
        if n_points > self.lidar_max_points:
            indices = torch.randperm(n_points)[:self.lidar_max_points]
            tensor = tensor[indices]
        elif n_points < self.lidar_max_points:
            # zero padding 到固定长度
            padding = tensor.new_zeros(
                self.lidar_max_points - n_points, tensor.size(1)
            )
            tensor = torch.cat([tensor, padding], dim=0)
        return tensor

    def _transform_radar(self, tensor):
        """对 radar 点云进行预处理。

        对点云进行随机降采样至 radar_max_points 以内，
        点数不足时进行 zero padding 到固定长度。

        Args:
            tensor: Tensor(N, 4)，N 为点数

        Returns:
            Tensor(radar_max_points, 4)，固定长度
        """
        n_points = tensor.size(0)
        if n_points > self.radar_max_points:
            indices = torch.randperm(n_points)[:self.radar_max_points]
            tensor = tensor[indices]
        elif n_points < self.radar_max_points:
            # zero padding 到固定长度
            padding = tensor.new_zeros(
                self.radar_max_points - n_points, tensor.size(1)
            )
            tensor = torch.cat([tensor, padding], dim=0)
        return tensor
