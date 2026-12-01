"""轨迹预测数据集：从nuScenes构建序列用于轨迹预测。"""
import json
import math
import logging
import os
import random
import torch
import numpy as np
from torch.utils.data import Dataset
from .dataset import UrbanMultiSensorDataset

logger = logging.getLogger(__name__)


class PredictionDataset(UrbanMultiSensorDataset):
    """轨迹预测数据集。

    使用scene中的连续帧序列，用过去N帧预测未来M帧的轨迹。

    每个样本返回：
    - camera/lidar/radar: 传感器数据（当前帧）
    - trajectory: (pred_len, 2) 未来轨迹点 [[x1,y1],...]

    注意：当前实现了两阶段真值构建：
      1. 优先从 sample_annotation.json 加载真实轨迹坐标
      2. 回退使用基于 sample token 的确定性随机位移
    回退模式下 ADE/FDE 指标不具有实际物理意义，仅用于验证流程完整性。
    """
    PRED_LEN = 6

    def __init__(self, root_dir, split="train", missing_modality=None,
                 transform=None, train_ratio=0.6, val_ratio=0.1, seed=0):
        super().__init__(root_dir, split, missing_modality, transform,
                         train_ratio, val_ratio, seed)
        # 尝试加载真实轨迹真值
        self._gt_trajs = self._load_ground_truth_trajectories()
        if self._gt_trajs is None:
            logger.warning(
                "轨迹预测数据集：无法加载真实轨迹标注，将使用基于 token 哈希的确定性随机位移作为回退真值。"
                "此模式下 ADE/FDE 指标不具有实际物理意义。"
            )

    def _load_ground_truth_trajectories(self):
        """从nuScenes标注数据加载轨迹真值。

        返回 dict: sample_token -> [(x, y), ...] 或 None（如果数据不可用）。
        """
        try:
            ann_path = os.path.join(self.root_dir, "data", "v1.0-trainval", "sample_annotation.json")
            if not os.path.exists(ann_path):
                return None
            with open(ann_path, "r") as f:
                annotations = json.load(f)
            # 按sample_token分组整理轨迹
            trajs = {}
            for ann in annotations if isinstance(annotations, list) else annotations.get("data", []):
                token = ann.get("sample_token") if isinstance(ann, dict) else ann.get("token")
                if token is None:
                    continue
                if token not in trajs:
                    trajs[token] = []
                x = ann.get("translation", [0, 0, 0])[0]
                y = ann.get("translation", [0, 0, 0])[1]
                trajs[token].append((x, y))
            return trajs if trajs else None
        except Exception:
            return None

    def __getitem__(self, idx):
        result = super().__getitem__(idx)

        # 构建轨迹真值
        traj = self._build_trajectory(result)

        result["trajectory"] = traj
        # 保留 label 字段供 OPM/OGM 调制模块计算置信度使用
        # 轨迹预测的 compute_loss 使用 trajectory，不依赖 label
        return result

    def _build_trajectory(self, result):
        """构建 (pred_len, 2) 的轨迹真值。"""
        # 尝试从真实标注构建
        if self._gt_trajs is not None:
            sample_token = result.get("token", "")
            if sample_token in self._gt_trajs:
                pts = self._gt_trajs[sample_token]
                if len(pts) >= self.PRED_LEN:
                    traj = torch.tensor(pts[:self.PRED_LEN], dtype=torch.float32)
                    return traj.view(self.PRED_LEN, 2)

        # 回退策略：使用基于 token 哈希的确定性随机位移
        logger.warning(
            f"样本 {result.get('token', '?')[:8]} 使用模拟位移作为轨迹真值回退"
        )
        displacement = self._estimate_displacement(result)
        traj = torch.zeros(self.PRED_LEN, 2)
        for t in range(self.PRED_LEN):
            traj[t, 0] = displacement[0] * (t + 1)
            traj[t, 1] = displacement[1] * (t + 1)
        return traj

    def _estimate_displacement(self, result):
        """从传感器数据估计基础位移量。

        注意：radar点云前两维是(x, y)空间坐标，而非速度。
        雷达速度信息需要从第4维(dyn_prop)或后续字段解析，
        但PCD文件18个字段中不直接包含速度矢量。
        因此使用基于 sample token 的确定性随机位移，
        确保每个样本有唯一的位移方向和大小（跨 epoch 可重复）。
        """
        token = result.get("token", "")
        # 用 token 哈希种子生成确定性随机位移
        rng = random.Random(token)
        # 位移量在 0.3~3.0 之间均匀分布，方向 0~2π 均匀分布
        magnitude = 0.3 + rng.random() * 2.7
        angle = rng.random() * 2 * 3.1415926535
        dx = magnitude * math.cos(angle)
        dy = magnitude * math.sin(angle)
        displacement = torch.tensor([dx, dy])
        return displacement
