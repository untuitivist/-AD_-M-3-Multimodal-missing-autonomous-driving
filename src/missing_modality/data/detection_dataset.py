"""目标检测数据集：从nuScenes加载3D标注用于多模态检测任务。"""
import os
import json
import torch
from torch.utils.data import Dataset
from .dataset import UrbanMultiSensorDataset


class DetectionDataset(UrbanMultiSensorDataset):
    """检测数据集：返回3D包围盒标注。
    
    每个样本返回：
    - camera/lidar/radar: 传感器数据
    - label: 类别索引 (int)
    - bbox: 8维向量 [cx, cy, cz, w, l, h, sin(theta), cos(theta)]
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 父类 _load_metadata 已加载 self.ann_by_sample，此处不再重复加载
        # 仅构建类别名称到索引的映射
        data_dir = os.path.join(self.root_dir, "data", "v1.0-trainval")
        cat_path = os.path.join(data_dir, "category.json")
        if os.path.exists(cat_path):
            with open(cat_path) as f:
                cats = json.load(f)
            self.cat_to_idx = {c["name"]: i for i, c in enumerate(cats)}
        else:
            self.cat_to_idx = {}
    
    def __getitem__(self, idx):
        result = super().__getitem__(idx)
        # label 已由父类 __getitem__ 通过 _get_label 正确设置（instance_token → category_token 路径）
        
        # 获取该sample的第一个标注作为3D包围盒
        sample_token = result.get("token", "")
        annotations = self.ann_by_sample.get(sample_token, [])
        if annotations:
            ann = annotations[0]
            translation = ann.get("translation", [0,0,0])
            size = ann.get("size", [1,1,1])
            rotation = ann.get("rotation", [1,0,0,0])
            # bbox: cx, cy, cz, w, l, h, sin(theta), cos(theta)
            theta = 2 * torch.atan2(torch.tensor(rotation[2]), torch.tensor(rotation[0]))
            bbox = torch.tensor([
                translation[0], translation[1], translation[2],
                size[0], size[1], size[2],
                torch.sin(theta), torch.cos(theta)
            ], dtype=torch.float32)
        else:
            bbox = torch.zeros(8)
        
        result["bbox"] = bbox
        return result
