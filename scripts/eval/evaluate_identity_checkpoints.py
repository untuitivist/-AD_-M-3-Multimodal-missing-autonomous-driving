#!/usr/bin/env python
"""从已有 identity checkpoint 恢复评估，生成实验结果文件。

用法: python scripts/eval/evaluate_identity_checkpoints.py
"""

import gc
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from missing_modality.models import create_model
from missing_modality.data import get_data_loaders
from missing_modality.training.evaluator import Evaluator
from missing_modality.training import TASK_MODEL_MAP, _build_model_kwargs

OUTPUT_DIR = PROJECT_ROOT / "experiments"
DATASET_PATH = str(PROJECT_ROOT / "data" / "raw" / "nuScenes")
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

BASE_CFG = {
    "train": True,
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 5e-5,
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


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_model_for_task(task_type, base_cfg, device):
    task_map = TASK_MODEL_MAP.get(task_type, TASK_MODEL_MAP["classification"])
    model_name = task_map.get("identity", "identity")
    exp_cfg = {"fusion_method": "identity"}
    kwargs = _build_model_kwargs(task_type, base_cfg, exp_cfg)
    model = create_model(model_name, **kwargs)
    return model.to(device)


def evaluate_identity(task_type, device):
    ckpt_path = CHECKPOINT_DIR / f"{task_type}_identity_best.pth"
    output_dir = OUTPUT_DIR / f"{task_type}_identity"
    exp_name = f"{task_type}_identity"

    if not ckpt_path.exists():
        print(f"\n[跳过] {exp_name} → checkpoint 不存在: {ckpt_path}")
        return False

    # 检查是否已有结果
    if output_dir.exists() and (output_dir / "detailed_results.json").exists():
        print(f"\n[跳过] {exp_name} → 实验结果已存在")
        return True

    print(f"\n{'=' * 60}")
    print(f"  评估: {exp_name} ({ckpt_path})")
    print(f"{'=' * 60}")

    # 加载数据
    loaders = get_data_loaders(
        root_dir=DATASET_PATH,
        batch_size=BASE_CFG.get("batch_size", 32),
        missing_modality=None,
        seed=BASE_CFG.get("random_seed", 0),
        task_type=task_type,
    )

    # 创建模型并加载权重
    model = create_model_for_task(task_type, BASE_CFG, device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    print(f"  模型加载成功 (best_val_loss: {ckpt.get('best_val_loss', 'N/A')})")

    # 评估
    evaluator = Evaluator(model, device, use_amp=BASE_CFG.get("use_amp", True))
    test_result = evaluator.evaluate(loaders["test"])
    scenario_results = evaluator.evaluate_all_scenarios(loaders["test"])

    # 保存结果
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "name": exp_name,
        "task_type": task_type,
        "method": "identity",
        "test_result": test_result,
        "scenario_results": scenario_results,
        "best_val_loss": ckpt.get("best_val_loss", None),
        "elapsed_time": 0,
        "config": {
            "epochs": BASE_CFG.get("epochs"),
            "patience": BASE_CFG.get("early_stop_patience"),
            "learning_rate": BASE_CFG.get("learning_rate"),
        },
        "note": "实验一: 三模态 FiLM 基座（identity），从 checkpoint 恢复评估",
    }
    with open(output_dir / "detailed_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    with open(output_dir / "results.json", "w") as f:
        json.dump({
            "accuracy": test_result.get("accuracy", 0),
            "best_val_loss": ckpt.get("best_val_loss", None),
        }, f, indent=2)

    print(f"  全模态测试: {test_result}")
    print(f"  结果保存: {output_dir / 'detailed_results.json'}")
    return True


def main():
    device = get_device()
    print(f"  设备: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    completed = []
    for task_type in ALL_TASKS:
        ok = evaluate_identity(task_type, device)
        if ok:
            completed.append(task_type)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'=' * 60}")
    print(f"  已完成评估的任务: {completed}")
    print(f"  缺失的任务: {[t for t in ALL_TASKS if t not in completed]}")


if __name__ == "__main__":
    main()
