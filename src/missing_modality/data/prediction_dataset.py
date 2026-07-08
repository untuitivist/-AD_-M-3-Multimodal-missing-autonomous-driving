"""轨迹预测数据集：从nuScenes构建序列用于轨迹预测。"""
import os, json, random
import torch
import numpy as np
from torch.utils.data import Dataset
from .dataset import UrbanMultiSensorDataset


class PredictionDataset(UrbanMultiSensorDataset):
    """轨迹预测数据集。

    使用scene中的连续帧序列，用过去N帧预测未来M帧的轨迹。
    因为当前数据是按sample随机划分的，这里用模拟序列数据。

    每个样本返回：
    - camera/lidar/radar: 传感器数据（当前帧）
    - trajectory: (pred_len, 2) 未来轨迹点 [[x1,y1],...]
    """
    NUM_CLASSES = 23
    PRED_LEN = 6

    def __getitem__(self, idx):
        result = super().__getitem__(idx)

        # 模拟轨迹真值 (pred_len, 2)
        traj = torch.zeros(self.PRED_LEN, 2)
        start_x, start_y = torch.randn(2).tolist()
        for t in range(self.PRED_LEN):
            traj[t, 0] = start_x + torch.randn(1).item() * 0.5 * (t + 1)
            traj[t, 1] = start_y + torch.randn(1).item() * 0.5 * (t + 1)

        result["trajectory"] = traj
        # 保留label字段但实际不使用
        if "label" in result:
            del result["label"]
        return result
