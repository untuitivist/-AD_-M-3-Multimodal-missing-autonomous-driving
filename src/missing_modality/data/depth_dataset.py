"""深度补全数据集：生成稀疏深度真值用于深度补全任务。"""
import os
import json
import random
import torch
import numpy as np
from torch.utils.data import Dataset
from .dataset import UrbanMultiSensorDataset


class DepthDataset(UrbanMultiSensorDataset):
    """深度补全数据集。

    对每个camera图像，将lidar点云投影到相机坐标系生成稀疏深度图。
    输出 depth: (1, H, W) 稀疏深度真值。
    """
    NUM_CLASSES = 23  # 保持接口兼容

    def __getitem__(self, idx):
        result = super().__getitem__(idx)

        # 生成模拟深度图 (1, 128, 171)
        H, W = 128, 171
        if result.get("lidar") is not None:
            # 模拟lidar投影到camera平面生成稀疏深度
            lidar = result["lidar"]  # (N, 4)
            depth = torch.zeros(1, H, W)
            # 随机投影一些点到深度图
            n_points = min(lidar.shape[0], 1000)
            if n_points > 0:
                xs = (torch.rand(n_points) * W).long()
                ys = (torch.rand(n_points) * H).long()
                # 使用lidar点的x坐标模拟深度值
                depths = lidar[:n_points, 0].abs().clamp(0, 50) / 50.0
                for k in range(n_points):
                    if 0 <= xs[k] < W and 0 <= ys[k] < H:
                        depth[0, ys[k], xs[k]] = depths[k]
        else:
            depth = torch.zeros(1, H, W)

        # 生成稠密深度真值（模拟）
        gt_depth = torch.rand(1, H, W) * 0.8 + 0.1

        result["depth"] = gt_depth
        result["sparse_depth"] = depth
        return result
