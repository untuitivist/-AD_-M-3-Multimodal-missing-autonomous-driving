#!/usr/bin/env python
"""两阶段解耦训练脚本（Stagewise Pretrain）。

核心思路：
  Stage 1 — 单模态编码器预训练：
    分别为 Camera、LiDAR、RADAR 三个模态创建独立的分类模型
    （Encoder + Linear(512,23) 分类头），在 nuScenes 分类任务上
    各自训练到收敛，保存编码器 checkpoint。

  Stage 2 — 冻结编码器 + 训练任务头：
    加载三个预训练编码器权重，组装成全模态 identity 基线模型，
    冻结所有编码器参数，只训练任务头（覆盖全部4种任务）。

目标：
    解耦编码器训练与任务头训练，消除端到端训练中各组件互相干扰
    导致的收敛问题，使所有任务头充分收敛。
"""

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from missing_modality.models import (
    CameraEncoder, LidarEncoder, RadarEncoder,
    BaseClassificationModel, BaseDetectionModel,
    BaseDepthModel, BasePredictionModel,
    create_model,
)
from missing_modality.data import get_data_loaders
from missing_modality.training.trainer import Trainer
from missing_modality.training.evaluator import Evaluator
from missing_modality.training import TASK_MODEL_MAP, _build_model_kwargs
from missing_modality.utils.logger import ExperimentLogger

# ==================== 配置 ====================

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "stagewise_pretrain"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "stage1"
DATASET_PATH = str(PROJECT_ROOT / "data" / "raw" / "nuScenes")

STAGE1_CFG = {
    "epochs": 200,              # 上限大，实际由早停控制
    "batch_size": 32,
    "learning_rate": 5e-5,
    "weight_decay": 0.01,
    "optimizer": "AdamW",
    "use_cosine": True,
    "T_max": 200,
    "use_amp": True,
    "early_stop_patience": 20,  # 比默认更宽松，确保充分收敛
    "random_seed": 0,
    "num_classes": 23,
    "feat_dim": 512,
}

STAGE2_CFG = {
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 5e-5,      # 仅训练任务头，使用相同lr
    "weight_decay": 0.01,
    "optimizer": "AdamW",
    "use_cosine": True,
    "T_max": 100,
    "use_amp": True,
    "early_stop_patience": 15,
    "random_seed": 0,
    "num_classes": 23,
    "feat_dim": 512,
    "film_hidden_dim": 256,
}

ALL_TASKS = ["classification", "detection", "depth", "prediction"]
MODALITIES = ["camera", "lidar", "radar"]


# ==================== Stage 1: 单模态分类模型 ====================

class SingleModalityModel(nn.Module):
    """单模态编码器 + 分类头，用于 Stage 1 独立预训练。

    每个模态独立训练一个分类模型：
    - Camera: CameraEncoder (ResNet-18, 无 FiLM, cond_feat=None)
    - LiDAR:  LidarEncoder (MLP)
    - RADAR:  RadarEncoder (MLP)

    分类头: Linear(feat_dim, num_classes)
    """

    def __init__(self, modality, num_classes=23, feat_dim=512):
        super().__init__()
        self.modality = modality
        self.num_classes = num_classes
        self.feat_dim = feat_dim

        if modality == "camera":
            self.encoder = CameraEncoder(feat_dim=feat_dim)
        elif modality == "lidar":
            self.encoder = LidarEncoder(feat_dim=feat_dim)
        elif modality == "radar":
            self.encoder = RadarEncoder(feat_dim=feat_dim)
        else:
            raise ValueError(f"未知模态: {modality}")

        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, data_dict):
        """前向：只从 data_dict 中提取对应模态的数据。"""
        x = data_dict.get(self.modality)
        if x is None:
            raise RuntimeError(f"data_dict 中缺少模态 {self.modality}")
        feat = self.encoder(x)
        logits = self.classifier(feat)
        return {"logits": logits, "features": feat, "output": logits}

    def compute_loss(self, model_output, batch):
        """交叉熵损失。"""
        logits = model_output["logits"]
        labels = batch["label"]
        return F.cross_entropy(logits, labels)

    def get_metrics(self, model_output, batch):
        """分类准确率。"""
        logits = model_output["logits"]
        labels = batch["label"]
        pred = logits.argmax(dim=-1)
        acc = (pred == labels).float().mean().item()
        return {"accuracy": acc}


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_stage1():
    """Stage 1: 三个单模态分类模型独立预训练。

    对 camera/lidar/radar 各训练一个 SingleModalityModel，
    使用 nuScenes 分类数据集，各自训练到收敛（早停控制）。
    保存每个编码器的最佳 checkpoint 供 Stage 2 加载。
    """
    print("=" * 60)
    print("Stage 1: 单模态编码器预训练")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # 创建分类数据加载器
    loaders = get_data_loaders(
        root_dir=DATASET_PATH,
        batch_size=STAGE1_CFG["batch_size"],
        missing_modality=None,
        seed=STAGE1_CFG["random_seed"],
        task_type="classification",
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    results = {}

    for modality in MODALITIES:
        print(f"\n{'─' * 50}")
        print(f"训练 {modality.upper()} 编码器...")
        print(f"{'─' * 50}")

        # 设置种子，确保可重复性
        set_seed(STAGE1_CFG["random_seed"])

        model = SingleModalityModel(
            modality=modality,
            num_classes=STAGE1_CFG["num_classes"],
            feat_dim=STAGE1_CFG["feat_dim"],
        ).to(device)

        # 打印参数量
        n_params = sum(p.numel() for p in model.encoder.parameters())
        print(f"编码器参数量: {n_params:,}")

        # 创建 Trainer
        trainer = Trainer(model, device, STAGE1_CFG, task_type="classification")

        # 训练
        history = trainer.train(train_loader, val_loader)

        # 报告收敛结果
        best_val_loss = trainer.best_val_loss
        best_epoch = len(history["train_loss"]) - trainer.patience_counter
        print(f"  {modality}: 最佳验证损失 = {best_val_loss:.4f} "
              f"(在第 {best_epoch} 轮收敛)")

        # 保存编码器 checkpoint（只保存 encoder 部分，去除 classifier）
        encoder_state = {}
        for k, v in model.encoder.state_dict().items():
            encoder_state[k] = v.cpu().clone()
        ckpt_path = CHECKPOINT_DIR / f"{modality}_encoder.pt"
        torch.save(encoder_state, ckpt_path)
        print(f"  编码器保存至: {ckpt_path}")

        # 保存完整模型（含分类头）用于可能的恢复
        full_ckpt_path = CHECKPOINT_DIR / f"{modality}_full.pt"
        torch.save(model.state_dict(), full_ckpt_path)

        # 记录结果
        results[modality] = {
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "total_epochs": len(history["train_loss"]),
            "checkpoint": str(ckpt_path),
        }

        # 清理资源
        del model, trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 保存 Stage 1 汇总结果
    summary_path = CHECKPOINT_DIR / "stage1_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nStage 1 汇总已保存至: {summary_path}")

    return results


# ==================== Stage 2: 组装 + 冻结 + 训练任务头 ====================

def freeze_encoders(model):
    """冻结三模态编码器的所有参数，只训练 task_head。"""
    frozen_count = 0
    trainable_count = 0

    for name, param in model.named_parameters():
        # 编码器参数：camera_encoder.*, lidar_encoder.*, radar_encoder.*
        if any(enc in name for enc in ["camera_encoder", "lidar_encoder", "radar_encoder"]):
            param.requires_grad = False
            frozen_count += param.numel()
        else:
            param.requires_grad = True
            trainable_count += param.numel()

    print(f"冻结编码器: {frozen_count:,} 参数")
    print(f"训练任务头:  {trainable_count:,} 参数")
    return frozen_count, trainable_count


def load_pretrained_encoders(model, stage1_dir):
    """从 Stage 1 checkpoint 加载三模态编码器权重。"""
    for modality in MODALITIES:
        ckpt_path = Path(stage1_dir) / f"{modality}_encoder.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Stage 1 checkpoint 不存在: {ckpt_path}")

        encoder_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        encoder_attr = f"{modality}_encoder"

        # 只提取属于该编码器的键（不含 encoder. 前缀，直接匹配）
        model_encoder = getattr(model, encoder_attr)
        missing, unexpected = model_encoder.load_state_dict(encoder_state, strict=False)

        if missing:
            print(f"  [WARN] {modality}编码器缺少键: {missing[:5]}...")
        if unexpected:
            print(f"  [WARN] {modality}编码器意外键: {unexpected[:5]}...")

        n_loaded = len(encoder_state)
        print(f"  加载 {modality}_encoder: {n_loaded} 个权重张量")

    print("所有编码器权重加载完成。")


def get_task_model_cls(task_type):
    """根据任务类型返回 identity 模型类名。"""
    task_map = TASK_MODEL_MAP.get(task_type, TASK_MODEL_MAP["classification"])
    model_name = task_map["identity"]
    return model_name


def build_base_cfg_for_task(task_type):
    """构建任务对应的 base_cfg（与 run_all_experiments.py 对齐）。"""
    cfg = {
        "num_classes": STAGE2_CFG["num_classes"],
        "feat_dim": STAGE2_CFG["feat_dim"],
        "film_hidden_dim": STAGE2_CFG["film_hidden_dim"],
    }
    return cfg


def train_stage2(stage1_results=None):
    """Stage 2: 组装全模态基线 + 冻结编码器 + 训练4个任务头。

    步骤：
    1. 从 Stage 1 加载预训练编码器权重
    2. 对每个任务创建 identity 模型
    3. 冻结编码器参数
    4. 训练任务头到收敛
    5. 评估全模态 + 缺失模态场景
    """
    print("\n" + "=" * 60)
    print("Stage 2: 冻结编码器 + 训练任务头")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stage1_dir = CHECKPOINT_DIR

    all_task_results = {}

    for task_idx, task_type in enumerate(ALL_TASKS):
        print(f"\n{'█' * 60}")
        print(f"任务 {task_idx + 1}/{len(ALL_TASKS)}: {task_type}")
        print(f"{'█' * 60}")

        # 设置种子
        set_seed(STAGE2_CFG["random_seed"])

        # 创建 identity 模型
        model_name = get_task_model_cls(task_type)
        base_cfg = build_base_cfg_for_task(task_type)
        model_kwargs = _build_model_kwargs(task_type, base_cfg,
                                           {"fusion_method": "identity"})
        model = create_model(model_name, **model_kwargs)
        model = model.to(device)

        # 加载预训练编码器权重
        print("加载 Stage 1 预训练编码器...")
        load_pretrained_encoders(model, stage1_dir)

        # 冻结编码器
        freeze_encoders(model)

        # 创建数据加载器
        print(f"加载 {task_type} 数据...")
        loaders = get_data_loaders(
            root_dir=DATASET_PATH,
            batch_size=STAGE2_CFG["batch_size"],
            missing_modality=None,
            seed=STAGE2_CFG["random_seed"],
            task_type=task_type,
        )
        train_loader = loaders["train"]
        val_loader = loaders["val"]
        test_loader = loaders["test"]

        # 创建 Trainer
        trainer = Trainer(model, device, STAGE2_CFG, task_type=task_type)

        # 训练
        exp_name = f"{task_type}_stage2"
        logger = ExperimentLogger(str(OUTPUT_DIR), exp_name)

        print(f"开始训练 {task_type} 任务头...")
        history = trainer.train(train_loader, val_loader)

        # 记录训练曲线
        for epoch in range(len(history["train_loss"])):
            logger.log_epoch(
                epoch,
                history["train_loss"][epoch],
                history["val_loss"][epoch],
                history["val_metric"][epoch],
                history["lr"][epoch],
            )

        # 评估 - 全模态
        print("评估全模态测试集...")
        evaluator = Evaluator(model, device, use_amp=STAGE2_CFG["use_amp"])
        test_result = evaluator.evaluate(test_loader)
        metric_str = ", ".join(
            f"{k}={v:.4f}" for k, v in test_result.items() if k != "loss"
        )
        print(f"全模态测试: Loss={test_result['loss']:.4f}, {metric_str}")
        logger.log_test_result("full_modality", test_result)

        # 评估各缺失模态场景
        print("评估所有模态缺失场景...")
        scenario_results = evaluator.evaluate_all_scenarios(test_loader)
        for scenario, result in scenario_results.items():
            s_metric = ", ".join(
                f"{k}={v:.4f}" for k, v in result.items() if k != "loss"
            )
            print(f"  {scenario}: {s_metric}")
            logger.log_test_result(scenario, result)

        # 保存结果
        all_results_data = {
            "experiment_name": exp_name,
            "task_type": task_type,
            "method": "stagewise_pretrain",
            "test_result": test_result,
            "scenario_results": {k: v for k, v in scenario_results.items()},
            "best_val_loss": trainer.best_val_loss,
        }
        logger.save_results(all_results_data)

        # 保存训练曲线
        logger.save_history_plot(history, task_type=task_type)

        # 保存训练历史
        history_path = OUTPUT_DIR / f"{exp_name}_training_history.json"
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        logger.log(f"Stage 2 {task_type} 实验完成。")
        logger.close()

        # 记录结果
        all_task_results[task_type] = {
            "best_val_loss": trainer.best_val_loss,
            "test_loss": test_result["loss"],
            "scenario_results": scenario_results,
            "total_epochs": len(history["train_loss"]),
        }

        # 清理资源
        del model, trainer, evaluator, logger
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 保存全部 Stage 2 汇总
    summary_path = OUTPUT_DIR / "stage2_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_task_results, f, indent=2, default=str)
    print(f"\nStage 2 汇总已保存至: {summary_path}")

    return all_task_results


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="两阶段解耦训练（Stagewise Pretrain）")
    parser.add_argument("--stage1-only", action="store_true",
                        help="只运行 Stage 1（单模态编码器预训练）")
    parser.add_argument("--stage2-only", action="store_true",
                        help="只运行 Stage 2（加载已有 checkpoint 训练任务头）")
    parser.add_argument("--stage1-dir", type=str, default=str(CHECKPOINT_DIR),
                        help="Stage 1 checkpoint 目录（--stage2-only 时使用）")
    args = parser.parse_args()

    # 记录开始时间
    start_time = time.time()

    if not args.stage2_only:
        # Stage 1: 单模态编码器预训练
        stage1_results = train_stage1()
    else:
        # 只用已有 checkpoint
        print("跳过 Stage 1，使用已有 checkpoint...")
        summary_path = Path(args.stage1_dir) / "stage1_summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                stage1_results = json.load(f)
            print(f"从 {summary_path} 加载 Stage 1 结果")
        else:
            stage1_results = None
            print(f"[WARN] 未找到 {summary_path}，继续 Stage 2...")

    if not args.stage1_only:
        # Stage 2: 冻结编码器 + 训练任务头
        train_stage2(stage1_results)

    # 总耗时
    elapsed = time.time() - start_time
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    print(f"\n总耗时: {hours}小时{minutes}分钟")
    print("两阶段训练完成！")


if __name__ == "__main__":
    main()
