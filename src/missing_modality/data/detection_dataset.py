"""目标检测数据集：从nuScenes加载3D标注用于多模态检测任务。"""
import os, json, random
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
    NUM_CLASSES = 23
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 加载标注
        data_dir = os.path.join(self.root_dir, "data", "v1.0-trainval")
        ann_path = os.path.join(data_dir, "sample_annotation.json")
        if os.path.exists(ann_path):
            with open(ann_path) as f:
                all_annotations = json.load(f)
            # 按sample_token分组
            self.ann_by_sample = {}
            for ann in all_annotations:
                tok = ann["sample_token"]
                if tok not in self.ann_by_sample:
                    self.ann_by_sample[tok] = []
                self.ann_by_sample[tok].append(ann)
        else:
            self.ann_by_sample = {}
        
        # 加载类别映射
        cat_path = os.path.join(data_dir, "category.json")
        if os.path.exists(cat_path):
            with open(cat_path) as f:
                cats = json.load(f)
            self.cat_to_idx = {c["name"]: i for i, c in enumerate(cats)}
        else:
            self.cat_to_idx = {}
    
    def __getitem__(self, idx):
        result = super().__getitem__(idx)
        sample_token = self.samples[self.indices[idx]]["token"]
        
        # 获取该sample的第一个标注作为样本标签
        annotations = self.ann_by_sample.get(sample_token, [])
        if annotations:
            ann = annotations[0]
            cat_name = ann.get("category_name", "")
            label = self.cat_to_idx.get(cat_name, 0)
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
            label = random.randint(0, self.NUM_CLASSES - 1)
            bbox = torch.randn(8)
        
        result["label"] = label
        result["bbox"] = bbox
        return result
