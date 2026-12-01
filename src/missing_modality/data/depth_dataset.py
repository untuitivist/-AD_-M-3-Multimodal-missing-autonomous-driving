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

    对每个camera图像，将lidar点云通过相机内参投影到相机坐标系生成稀疏深度图。
    使用稀疏深度图的稠密化版本作为训练真值。

    输出:
      - depth: (1, H, W) 稠密深度真值（由稀疏深度插值+小噪声得到）
      - sparse_depth: (1, H, W) 稀疏深度图（lidar投影）
    """
    NUM_CLASSES = 23  # 保持接口兼容
    H, W = 128, 171  # 深度图空间尺寸

    def __getitem__(self, idx):
        result = super().__getitem__(idx)

        # 从 lidar 点云投影生成稀疏深度图（传入 sample_token 用于获取校准数据）
        sample_token = result.get("token", "")
        sparse_depth = self._project_lidar_to_depth(result.get("lidar"), sample_token)

        # 生成稠密深度真值：稀疏深度插值填充 + 平滑噪声
        gt_depth = self._sparse_to_dense(sparse_depth)

        result["depth"] = gt_depth
        result["sparse_depth"] = sparse_depth
        return result

    def _project_lidar_to_depth(self, lidar, sample_token):
        """将 lidar 点云通过相机内参投影到图像平面，生成稀疏深度图。

        使用 nuScenes calibrated_sensor 数据中的相机内参和外参进行精确投影：
        1. 通过 sample_data_map 获取该样本的 lidar/camera 校准数据
        2. 使用 lidar 校准数据将点从 lidar 坐标系变换到 ego 坐标系
        3. 使用 camera 校准数据（逆变换）将点从 ego 坐标系变换到 camera 坐标系
        4. 使用 camera_intrinsic 将 camera 坐标系点投影到像素平面

        Args:
            lidar: (N, 4) lidar 点云张量
            sample_token: 当前样本的 token，用于查找校准数据

        Returns:
            Tensor(1, H, W): 稀疏深度图
        """
        H, W = self.H, self.W
        if lidar is None:
            return torch.zeros(1, H, W)

        lidar = lidar.cpu() if isinstance(lidar, torch.Tensor) else lidar

        # 尝试使用相机内参进行精确投影
        result = self._project_with_calibration(lidar, sample_token, H, W)
        if result is not None:
            return result

        # 回退：使用近似几何投影（基于 lidar 点云坐标的针孔模型估计）
        return self._project_approximate(lidar, H, W)

    def _project_with_calibration(self, lidar, sample_token, H, W):
        """使用相机内参和外参进行精确投影。"""
        # 查找该样本的 lidar 和 camera 传感器数据
        lidar_sd = self.sample_data_map.get((sample_token, "lidar"))
        camera_sd = self.sample_data_map.get((sample_token, "camera"))

        if not lidar_sd or not camera_sd:
            return None

        # 获取校准数据
        lidar_cs = self.calibrated_sensors.get(lidar_sd.get("calibrated_sensor_token", ""))
        camera_cs = self.calibrated_sensors.get(camera_sd.get("calibrated_sensor_token", ""))

        if not lidar_cs or not camera_cs or "camera_intrinsic" not in camera_cs:
            return None

        try:
            # 1. Lidar → Ego 变换矩阵
            lidar_T = self._sensor_to_ego_matrix(lidar_cs)

            # 2. Camera → Ego 变换矩阵，取逆得 Ego → Camera
            cam_T = self._sensor_to_ego_matrix(camera_cs)
            cam_T_inv = torch.inverse(cam_T)

            # 3. 相机内参矩阵
            K = torch.tensor(camera_cs["camera_intrinsic"], dtype=torch.float32)  # (3, 3)

            # 4. 组合变换: lidar_point → ego → camera → pixel
            points = lidar[:, :3]  # (N, 3)
            ones = torch.ones(points.shape[0], 1, dtype=torch.float32)
            points_h = torch.cat([points, ones], dim=1)  # (N, 4) 齐次坐标

            # Lidar → Ego
            ego_pts = (lidar_T @ points_h.T).T  # (N, 4)
            # Ego → Camera
            cam_pts = (cam_T_inv @ ego_pts.T).T  # (N, 4)

            # 过滤在相机前方的点
            valid_forward = cam_pts[:, 2] > 0.01
            cam_pts = cam_pts[valid_forward]
            if cam_pts.shape[0] < 10:
                return None

            # 透视投影
            uv = K @ cam_pts[:, :3].T  # (3, N)
            u = uv[0] / (uv[2] + 1e-8)
            v = uv[1] / (uv[2] + 1e-8)

            # 深度值归一化
            depths = cam_pts[:, 2].abs().clamp(0, 50) / 50.0

            # 过滤在图像范围内的点
            valid_uv = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            u, v, depths = u[valid_uv], v[valid_uv], depths[valid_uv]

            sparse = torch.zeros(1, H, W)
            if len(u) > 0:
                sparse[0, v.long(), u.long()] = depths

            return sparse

        except (KeyError, IndexError, TypeError, RuntimeError) as e:
            # 校准数据缺失或格式异常属于可预期情况，使用回退投影
            return None

    @staticmethod
    def _sensor_to_ego_matrix(calibrated_sensor):
        """从 calibrated_sensor 的 translation 和 rotation 构建 4x4 传感器→Ego 变换矩阵。

        Args:
            calibrated_sensor: dict，包含 "translation" 和 "rotation" 字段
                translation: [x, y, z]
                rotation: [w, x, y, z] 四元数

        Returns:
            Tensor(4, 4): 齐次变换矩阵
        """
        trans = calibrated_sensor["translation"]
        rot = calibrated_sensor["rotation"]

        # 四元数 [w, x, y, z] → 旋转矩阵
        w, x, y, z = rot
        R = torch.tensor([
            [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
            [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
            [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y],
        ], dtype=torch.float32)

        T = torch.eye(4, dtype=torch.float32)
        T[:3, :3] = R
        T[:3, 3] = torch.tensor(trans, dtype=torch.float32)
        return T

    def _project_approximate(self, lidar, H, W):
        """基于 lidar 点云几何关系的近似投影（校准数据不可用时的回退方案）。

        使用简单针孔模型假设，利用 lidar 点云坐标估计像素位置。
        """
        n_points = lidar.shape[0]

        # 近似焦距和图像中心
        fx, fy = float(W) * 0.6, float(H) * 0.6
        cx, cy = float(W) * 0.5, float(H) * 0.5

        xs = lidar[:, 0]  # x (forward)
        ys = lidar[:, 1]  # y (left)
        zs = lidar[:, 2]  # z (up)

        # 避免除零
        valid = xs.abs() > 0.01
        xs, ys, zs = xs[valid], ys[valid], zs[valid]
        if valid.sum() < 10:
            return torch.zeros(1, H, W)

        # 透视投影: u = fx * (y/x) + cx, v = fy * (z/x) + cy
        u = fx * (-ys / xs) + cx
        v = fy * (zs / xs) + cy

        depths = xs.abs().clamp(0, 50) / 50.0

        # 过滤在图像范围内的点
        valid_uv = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v, depths = u[valid_uv], v[valid_uv], depths[valid_uv]

        sparse = torch.zeros(1, H, W)
        if len(u) > 0:
            sparse[0, v.long(), u.long()] = depths

        return sparse

    def _sparse_to_dense(self, sparse_depth):
        """将稀疏深度图转换为稠密深度真值。

        使用 torch.cdist 向量化最近邻插值填充空洞，并添加小额平滑噪声。
        当有效点过多（>5000）时自动采样以避免 cdist O(H*W*N) 内存过高。
        当有效点不足时返回全零深度图（表示无可用深度信息）。
        """
        H, W = self.H, self.W
        if sparse_depth is None or sparse_depth.sum() < 1e-6:
            return torch.zeros(1, H, W)

        # 找到有深度值的像素位置
        mask = sparse_depth[0] > 0
        if mask.sum() < 10:
            return torch.zeros(1, H, W)

        # 使用 torch.cdist 向量化最近邻插值
        dense = sparse_depth.clone()
        ys_idx, xs_idx = mask.nonzero(as_tuple=True)
        n_valid = len(ys_idx)

        if n_valid > 0:
            # 有效点坐标 (N, 2)
            valid_coords = torch.stack([xs_idx.float(), ys_idx.float()], dim=-1)
            # 有效点深度值
            valid_depths = sparse_depth[0, ys_idx, xs_idx]

            # 当有效点过多时采样，避免 cdist O(H*W*N) 内存过大
            if n_valid > 5000:
                perm = torch.randperm(n_valid)[:5000]
                valid_coords = valid_coords[perm]
                valid_depths = valid_depths[perm]
            else:
                pass

            grid_y, grid_x = torch.meshgrid(
                torch.arange(H), torch.arange(W), indexing="ij"
            )
            # 网格坐标 (H*W, 2)
            grid_coords = torch.stack([grid_x.float(), grid_y.float()], dim=-1).view(-1, 2)
            # 最近邻查询: 分块处理避免 cdist O(H*W*N) 显存过高
            # 当 H=128, W=171 时 grid 有 21888 点，N≤5000，单次 cdist 约 1.09 亿对
            # 分块后峰值 1000×5000=500 万对，显存从 ~437MB 降至 ~20MB
            chunk_size = 1000
            n_grid = grid_coords.shape[0]
            nearest = torch.empty(n_grid, dtype=torch.long)
            for start in range(0, n_grid, chunk_size):
                end = min(start + chunk_size, n_grid)
                chunk = grid_coords[start:end]  # (chunk_size, 2)
                dist = torch.cdist(chunk, valid_coords)  # (chunk_size, N)
                nearest[start:end] = dist.argmin(dim=-1)
            dense[0] = valid_depths[nearest].view(H, W)

        # 添加小幅噪声使真值更真实
        noise = torch.randn_like(dense) * 0.02
        dense = (dense + noise).clamp(0.05, 1.0)
        return dense
