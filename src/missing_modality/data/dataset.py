"""三模态（camera, lidar, radar）数据集实现。"""

import json
import os
import random

import numpy as np
import torch
from PIL import Image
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
    """三模态（camera, lidar, radar）数据集，用于多类分类。

    设计要点：
    - 从 nuScenes 的 sample.json 和 sample_data.json 中读取样本信息
    - 支持三模态加载：camera（图片）、lidar（点云）、radar（点云）
    - 支持模态缺失模拟（missing_modality 参数指定缺失的模态）
    - 内置 train/val/test 划分
    - 类别数由 category.json 实际条目数动态决定
    """

    MODALITIES = ["camera", "lidar", "radar"]
    _existing_files_cache = {}  # 类级别缓存：data_dir -> set(files)，避免重复扫描磁盘
    _lru_cache = {}  # 类级别LRU缓存：最多缓存N个样本
    _lru_keys = []  # LRU顺序跟踪
    _lru_max_size = 20  # 最多缓存20个样本（约6MB），避免内存墙

    def __init__(self, root_dir, split="train", missing_modality=None,
                 transform=None, train_ratio=0.6, val_ratio=0.1, seed=0,
                 preload_memory=False):
        """
        Args:
            root_dir: nuScenes 数据根目录 (data/raw/nuScenes)
            split: "train", "val", 或 "test"
            missing_modality: 缺失的模态名称，如 "camera"，None 表示全模态
            transform: 数据预处理 transform
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            seed: 随机种子
            preload_memory: 是否将数据预加载到内存（加速训练）
        """
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.missing_modality = missing_modality
        self.transform = transform
        self.preload_memory = preload_memory
        self._data_cache = {}

        # 加载 nuScenes 元数据
        self._load_metadata()

        # 过滤样本：仅保留三模态都有真实传感器文件的样本
        self._filter_samples_with_real_data()

        # 划分数据集
        self._split_data(train_ratio, val_ratio, seed)

        # 预加载数据到内存（加速训练）
        if self.preload_memory:
            self._preload_data_to_memory()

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

        # 加载 sensor.json 获取模态映射
        sensor_path = os.path.join(data_dir, "sensor.json")
        if not os.path.exists(sensor_path):
            raise FileNotFoundError(
                f"nuScenes sensor.json 未找到: {sensor_path}"
            )
        with open(sensor_path, "r") as f:
            sensors = json.load(f)
        self.sensor_modality_map = {s["token"]: s["modality"] for s in sensors}

        # 加载 calibrated_sensor.json 获取 sensor_token 映射
        calib_path = os.path.join(data_dir, "calibrated_sensor.json")
        if not os.path.exists(calib_path):
            raise FileNotFoundError(
                f"nuScenes calibrated_sensor.json 未找到: {calib_path}"
            )
        with open(calib_path, "r") as f:
            calib_sensors = json.load(f)
        self.calib_to_sensor = {c["token"]: c["sensor_token"] for c in calib_sensors}

        # 加载 sample_data.json（包含传感器文件路径）
        sample_data_path = os.path.join(data_dir, "sample_data.json")
        if not os.path.exists(sample_data_path):
            raise FileNotFoundError(
                f"nuScenes sample_data.json 未找到: {sample_data_path}"
            )
        with open(sample_data_path, "r") as f:
            all_sample_data = json.load(f)

        # 构建 sample_token -> modality -> sample_data 映射
        self.sample_data_map = {}
        for sd in all_sample_data:
            calib_token = sd.get("calibrated_sensor_token")
            if calib_token not in self.calib_to_sensor:
                continue
            sensor_token = self.calib_to_sensor[calib_token]
            if sensor_token not in self.sensor_modality_map:
                continue
            modality = self.sensor_modality_map[sensor_token]
            modality = modality.lower()
            if modality in self.MODALITIES:
                key = (sd["sample_token"], modality)
                self.sample_data_map[key] = sd

        # 加载 category.json 获取类别映射
        cat_path = os.path.join(data_dir, "category.json")
        if not os.path.exists(cat_path):
            raise FileNotFoundError(
                f"nuScenes category.json 未找到: {cat_path}"
            )
        with open(cat_path, "r") as f:
            categories = json.load(f)

        # 构建类别映射，类别数由 category.json 实际条目数决定
        self.num_classes = len(categories)
        self.category_map = {c["token"]: i for i, c in enumerate(categories)}

        # 加载 sample_annotation.json 获取标注（按 sample_token 分组）
        ann_path = os.path.join(data_dir, "sample_annotation.json")
        self.ann_by_sample = {}
        if os.path.exists(ann_path):
            with open(ann_path, "r") as f:
                all_annotations = json.load(f)
            for ann in all_annotations:
                tok = ann["sample_token"]
                if tok not in self.ann_by_sample:
                    self.ann_by_sample[tok] = []
                self.ann_by_sample[tok].append(ann)

        # 加载 instance.json 获取 instance_token -> category_token 映射
        # nuScenes 的 sample_annotation 不含 category_token，需通过 instance 间接获取
        inst_path = os.path.join(data_dir, "instance.json")
        self.instance_to_category = {}
        if os.path.exists(inst_path):
            with open(inst_path, "r") as f:
                all_instances = json.load(f)
            self.instance_to_category = {
                inst["token"]: inst["category_token"] for inst in all_instances
            }

        # 存储完整的 calibrated_sensor 记录（用于深度投影等需要相机内参的场景）
        # calib_sensors 已在前面从 calibrated_sensor.json 加载
        self.calibrated_sensors = {}
        for cs in calib_sensors:
            self.calibrated_sensors[cs["token"]] = cs

        # 加载 ego_pose.json（用于坐标变换）
        ego_path = os.path.join(data_dir, "ego_pose.json")
        self.ego_poses = {}
        if os.path.exists(ego_path):
            with open(ego_path, "r") as f:
                all_ego_poses = json.load(f)
            self.ego_poses = {ep["token"]: ep for ep in all_ego_poses}

    def _filter_samples_with_real_data(self):
        """过滤样本，仅保留三模态都有真实传感器文件的样本。

        由于仅解压了 blob01（~10% 数据），其余样本的传感器文件在磁盘上不存在，
        _load_modality_data 会回退到 torch.randn 占位数据，导致训练无意义。
        此方法在数据划分前过滤掉无真实文件的样本。

        优化策略：先扫描磁盘构建已存在文件的集合，避免对每个样本做离散的
        os.path.exists 调用（10万+次磁盘IO）。

        注意：传感器文件在 data/samples/ 和 data/sweeps/ 目录下，
        而 JSON 元数据在 data/v1.0-trainval/ 下。必须扫描 data/ 级别以覆盖传感器文件。
        """
        # 扫描 data/ 目录（传感器文件所在位置），构建已存在文件的集合
        data_dir = os.path.join(self.root_dir, "data")
        if data_dir in self._existing_files_cache:
            existing_files = self._existing_files_cache[data_dir]
            print(f"[数据集] 使用缓存: {len(existing_files)} 个传感器文件存在于 {data_dir}")
        else:
            existing_files = set()
            if os.path.isdir(data_dir):
                for dirpath, _, filenames in os.walk(data_dir):
                    for fname in filenames:
                        rel_path = os.path.relpath(os.path.join(dirpath, fname), data_dir)
                        existing_files.add(rel_path.replace("\\", "/"))
            self._existing_files_cache[data_dir] = existing_files
            print(f"[数据集] 扫描磁盘: {len(existing_files)} 个传感器文件存在于 {data_dir}")

        valid = []
        for sample in self.samples:
            token = sample["token"]
            all_exist = True
            for mod in self.MODALITIES:
                key = (token, mod)
                if key not in self.sample_data_map:
                    all_exist = False
                    break
                sd = self.sample_data_map[key]
                rel_path = sd.get("filename", "").replace("\\", "/")
                if rel_path not in existing_files:
                    all_exist = False
                    break
            if all_exist:
                valid.append(sample)

        removed = len(self.samples) - len(valid)
        self.samples = valid
        if removed > 0:
            print(f"[数据集] 过滤掉 {removed} 个无完整三模态真实文件的样本，保留 {len(self.samples)} 个")

        # 检查过滤后是否为空
        if len(self.samples) == 0:
            print("\n" + "!" * 80)
            print("  错误: 未找到任何包含完整三模态传感器数据的样本！")
            print("!" * 80)
            print("""
  可能的原因和解决方案:

  1. nuScenes 数据集未部署:
     请从 https://www.nuscenes.org/download 下载 nuScenes 完整数据集,
     并将数据解压到以下目录:
       {root_dir}/data/v1.0-trainval/   (JSON 元数据)
       {root_dir}/data/samples/          (传感器文件)
       {root_dir}/data/sweeps/           (补充传感器文件)

  2. 数据路径配置错误:
     当前 root_dir = {root_dir}
     请检查 configs/data/urban_multimodal.yaml 中的 root 配置项,
     或通过 dataset_path 参数传入正确的数据集路径。

  3. 仅解压了部分压缩包 (blob):
     nuScenes 完整数据集包含多个 blob, 请确保所有 blob 均已解压。
     如果仅解压了 blob01 (~10% 数据), 传感器文件不完整,
     请下载并解压完整数据集。

  4. 如需在无真实数据环境下测试管线功能:
     请使用模拟数据模式, 或修改 _filter_samples_with_real_data() 方法
     以允许使用 torch.randn 占位数据运行。
""".format(root_dir=self.root_dir))
            print("!" * 80)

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

    def _preload_data_to_memory(self):
        """将当前 split 的所有数据预加载到内存，大幅加速训练。"""
        print(f"[数据集] 预加载 {self.split} 数据到内存...")
        import time
        start = time.time()
        for idx in range(len(self.indices)):
            sample_idx = self.indices[idx]
            sample = self.samples[sample_idx]
            token = sample["token"]
            self._data_cache[token] = {}

            for mod in self.MODALITIES:
                if mod == self.missing_modality:
                    self._data_cache[token][mod] = None
                else:
                    self._data_cache[token][mod] = self._load_modality_data(token, mod)

            self._data_cache[token]["label"] = self._get_label(token)

            if (idx + 1) % 200 == 0:
                elapsed = time.time() - start
                remaining = (len(self.indices) - idx - 1) * elapsed / (idx + 1)
                print(f"[数据集] 预加载进度: {idx+1}/{len(self.indices)} ({elapsed:.1f}s, 剩余 {remaining:.1f}s)")

        elapsed = time.time() - start
        print(f"[数据集] 预加载完成，耗时 {elapsed:.1f}s")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        """返回一个样本，包含 camera, lidar, radar 和 label。

        如果指定了 missing_modality，将该模态数据置为 None。

        使用LRU缓存加速：最近访问的样本保持在内存中。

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
        token = sample["token"]

        # 优先从预加载缓存获取
        if self.preload_memory and token in self._data_cache:
            cached = self._data_cache[token]
            data = {}
            for mod in self.MODALITIES:
                if mod == self.missing_modality:
                    data[mod] = None
                else:
                    data[mod] = cached[mod]
            label = cached["label"]
        # 其次从LRU缓存获取
        elif token in self._lru_cache:
            cached = self._lru_cache[token]
            # 移动到队尾（最近使用）
            self._lru_keys.remove(token)
            self._lru_keys.append(token)
            data = {}
            for mod in self.MODALITIES:
                if mod == self.missing_modality:
                    data[mod] = None
                else:
                    data[mod] = cached[mod].clone()  # 克隆避免原地修改
            label = cached["label"]
        else:
            # 从磁盘加载
            data = {}
            for mod in self.MODALITIES:
                if mod == self.missing_modality:
                    data[mod] = None
                else:
                    data[mod] = self._load_modality_data(token, mod)
            label = self._get_label(token)

            # 加入LRU缓存
            if len(self._lru_keys) >= self._lru_max_size:
                # 淘汰最久未使用的样本
                old_token = self._lru_keys.pop(0)
                del self._lru_cache[old_token]
            self._lru_cache[token] = {mod: data[mod].clone() if data[mod] is not None else None for mod in self.MODALITIES}
            self._lru_cache[token]["label"] = label
            self._lru_keys.append(token)

        # 创建模态 mask
        modality_mask = create_modality_mask(self.missing_modality)

        result = {"token": token, **data, "label": label, "modality_mask": modality_mask}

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
            # nuScenes 的 filename 相对于 data 子目录
            filepath = os.path.join(self.root_dir, "data", sd.get("filename", ""))
            if os.path.exists(filepath):
                result = self._load_real_data(filepath, modality)
                if result is not None:
                    return result

        # 真实数据缺失或加载失败时回退到占位数据
        return self._load_placeholder_data(modality)

    def _load_real_data(self, filepath, modality):
        """加载真实传感器数据文件。

        Args:
            filepath: 数据文件路径
            modality: 模态名称 ("camera", "lidar", "radar")

        Returns:
            对应模态的 Tensor；文件缺失或解析失败时返回 None
        """
        if not os.path.exists(filepath):
            return None
        try:
            if modality == "camera":
                return self._load_camera_image(filepath)
            elif modality in ("lidar", "radar"):
                return self._load_pointcloud(filepath)
            return None
        except Exception:
            return None

    @staticmethod
    def _load_camera_image(filepath):
        """加载 camera 图像，resize 到 (3, 128, 171)。

        返回值域 [0, 255] 的 float32 张量，由后续 transform 归一化。
        """
        img = Image.open(filepath).convert("RGB")
        # PIL resize 参数为 (width, height)
        img = img.resize((171, 128), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)  # (128, 171, 3)
        tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (3, 128, 171)
        return tensor

    @staticmethod
    def _load_pointcloud(filepath):
        """加载点云文件，返回 (N, 4) 张量。

        支持两种格式：
        - PCD 文件（带文本 header，ASCII 或 binary data）：解析 header 后读取
        - 原始二进制文件（nuScenes lidar .pcd.bin）：直接按 float32 读取
        """
        # 检测文件是否为 PCD 格式（以 "# .PCD" 开头）
        with open(filepath, "rb") as f:
            header_start = f.read(8)

        if header_start.startswith(b"# .PCD"):
            points = UrbanMultiSensorDataset._parse_pcd(filepath)
        else:
            # nuScenes lidar .pcd.bin：原始二进制 float32，每点 4 维
            points = UrbanMultiSensorDataset._parse_raw_binary(filepath)

        if points is None or points.shape[0] == 0:
            return None
        return torch.from_numpy(points.astype(np.float32))

    @staticmethod
    def _parse_raw_binary(filepath):
        """读取原始二进制点云文件（nuScenes lidar .pcd.bin）。"""
        data = np.fromfile(filepath, dtype=np.float32)
        if data.size == 0:
            return np.zeros((0, 4), dtype=np.float32)
        # 每点 4 维 (x, y, z, intensity)，若不是 4 的倍数则截断尾部
        remainder = data.size % 4
        if remainder != 0:
            data = data[:-remainder]
        return data.reshape(-1, 4)

    @staticmethod
    def _parse_pcd(filepath):
        """解析 PCD 文件（支持 ASCII 和 binary 格式），返回 (N, 4) 数组。

        radar 的 PCD 文件有 18 个字段，取前 4 维 (x, y, z, dyn_prop)。
        """
        fields = []
        types = []
        sizes = []
        num_points = 0
        data_format = ""

        with open(filepath, "rb") as f:
            # 读取 header 直到 DATA 行
            while True:
                line = f.readline()
                if not line:
                    break
                line_str = line.strip().decode("utf-8", errors="ignore")
                if line_str.startswith("DATA"):
                    parts = line_str.split()
                    data_format = parts[1] if len(parts) > 1 else ""
                    break
                if line_str.startswith("FIELDS"):
                    fields = line_str.split()[1:]
                elif line_str.startswith("TYPE"):
                    types = line_str.split()[1:]
                elif line_str.startswith("SIZE"):
                    sizes = line_str.split()[1:]
                elif line_str.startswith("POINTS"):
                    num_points = int(line_str.split()[1])

            if not fields or num_points == 0:
                return np.zeros((0, 4), dtype=np.float32)

            # 构建 numpy dtype
            dtype_map = {
                ("F", 1): np.float16, ("F", 2): np.float16,
                ("F", 4): np.float32, ("F", 8): np.float64,
                ("I", 1): np.int8, ("I", 2): np.int16,
                ("I", 4): np.int32, ("I", 8): np.int64,
                ("U", 1): np.uint8, ("U", 2): np.uint16,
                ("U", 4): np.uint32, ("U", 8): np.uint64,
            }
            np_types = []
            for i, t in enumerate(types):
                sz = int(sizes[i]) if i < len(sizes) else 4
                np_types.append(dtype_map.get((t, sz), np.float32))

            if data_format.lower() == "ascii":
                raw = f.read().decode("utf-8", errors="ignore")
                pts = []
                for line in raw.strip().split("\n"):
                    parts = line.strip().split()
                    if len(parts) >= len(fields):
                        pts.append([float(parts[i]) for i in range(len(fields))])
                if not pts:
                    return np.zeros((0, 4), dtype=np.float32)
                arr = np.array(pts, dtype=np.float32)
            else:
                # binary 格式：用结构化 dtype 读取，取前 4 个字段
                structured = np.dtype({"names": fields, "formats": np_types})
                data = np.fromfile(f, dtype=structured, count=num_points)
                cols = [data[name].astype(np.float32) for name in fields[:4]]
                arr = np.column_stack(cols) if cols else np.zeros((0, 4), dtype=np.float32)

        return arr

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

        从 sample_annotation.json 查找该 sample 的标注，
        通过 instance.json 获取 category_token，再映射到类别索引。
        取第一个标注的类别作为样本标签。

        Returns:
            int: 类别索引 (0 ~ self.num_classes - 1)
        """
        annotations = self.ann_by_sample.get(sample_token, [])
        if not annotations:
            return 0
        # nuScenes 的 annotation 不含 category_token，需通过 instance 间接获取
        inst_token = annotations[0].get("instance_token", "")
        cat_token = self.instance_to_category.get(inst_token, "")
        if cat_token in self.category_map:
            return self.category_map[cat_token]
        return 0