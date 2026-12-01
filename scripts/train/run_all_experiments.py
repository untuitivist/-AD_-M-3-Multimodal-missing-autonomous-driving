#!/usr/bin/env python
"""AD_M^3 全量实验脚本。

全部使用三模态 FiLM 作为所有神经网络基座（identity 模型），共 6 种调制方法 × 4 种任务 = 24 组实验。

实验设计（三层结构）：
  实验一 (identity):        全量训练三模态 FiLM 基座 → 保存结果 + 保存 checkpoint
  实验二 (ogm):             全量训练（梯度调制，论文1）
  实验三 (opm):             全量训练（参数调制，论文1）
  实验四 (ft_scale_shift):  加载 identity checkpoint → 冻结基座 → 微调 γ·x+β（论文2）
  实验五 (ft_add_layer):    加载 identity checkpoint → 冻结基座 → 微调 额外层（论文2）
  实验六 (ft_add_matrix):   加载 identity checkpoint → 冻结基座 → 微调 LoRA(A@B)（论文2）

所有实验共享同一个三模态 FiLM 神经网络架构，仅调制方法不同。
"""

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import numpy as np

# CuDNN 确定性设置：确保可重复性
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# 禁用 TF32（RTX 50xx Blackwell GPU 默认启用，导致非确定性）
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from missing_modality.models import create_model
from missing_modality.data import get_data_loaders
from missing_modality.training.trainer import Trainer
from missing_modality.training.evaluator import Evaluator
from missing_modality.training import run_experiment, TASK_MODEL_MAP, _build_model_kwargs

# ==================== 配置 ====================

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

ALL_METHODS = ["identity", "ogm", "opm", "scale_shift", "add_layer", "add_matrix"]
ALL_TASKS = ["classification", "detection", "depth", "prediction"]
FINETUNE_METHODS = {"scale_shift", "add_layer", "add_matrix"}


# ==================== 工具函数 ====================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_model_for_task(task_type, method, base_cfg, device, extra_cfg=None):
    """根据任务类型和调制方法创建模型。"""
    task_map = TASK_MODEL_MAP.get(task_type, TASK_MODEL_MAP["classification"])
    model_name = task_map.get(method, method)
    exp_cfg = {"fusion_method": method}
    if extra_cfg:
        exp_cfg.update(extra_cfg)
    kwargs = _build_model_kwargs(task_type, base_cfg, exp_cfg)
    model = create_model(model_name, **kwargs)
    return model.to(device)


def get_checkpoint_path(task_type):
    """获取 identity 基座 checkpoint 路径（供 ft_* 微调使用）。"""
    return CHECKPOINT_DIR / f"{task_type}_identity_best.pth"


# ==================== 实验一: identity（全量训练 + 保存 checkpoint）====================

def train_identity(task_type, base_cfg, device):
    """训练 identity（三模态 FiLM 基座）并保存 checkpoint + 实验结果。

    既是实验一（输出实验结果到 experiments/{task}_identity/），
    又是 ft_* 微调的 checkpoint 来源（保存到 checkpoints/{task}_identity_best.pth）。
    """
    checkpoint_dir = CHECKPOINT_DIR
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = get_checkpoint_path(task_type)
    exp_name = f"{task_type}_identity"
    output_dir = OUTPUT_DIR / exp_name

    # 检查是否已存在（checkpoint 和 实验结果都检查）
    both_exist = ckpt_path.exists() and (output_dir / "detailed_results.json").exists()
    if both_exist:
        print(f"\n  [跳过] {exp_name} → identity checkpoint 与实验结果已存在")
        return str(ckpt_path)

    print(f"\n{'=' * 60}")
    print(f"  [实验一] {task_type} identity — 三模态 FiLM 基座 "
          f"({base_cfg['epochs']}轮, patience={base_cfg['early_stop_patience']})")
    print(f"{'=' * 60}")

    set_seed(base_cfg.get("random_seed", 0))

    loaders = get_data_loaders(
        root_dir=DATASET_PATH,
        batch_size=base_cfg.get("batch_size", 32),
        missing_modality=None,
        seed=base_cfg.get("random_seed", 0),
        task_type=task_type,
    )

    model = create_model_for_task(task_type, "identity", base_cfg, device)
    print(f"  identity 参数总量: {sum(p.numel() for p in model.parameters()):,}")

    trainer = Trainer(model, device, base_cfg, task_type=task_type)
    start_time = time.time()
    history = trainer.train(loaders["train"], loaders["val"])
    elapsed = time.time() - start_time

    # 保存 checkpoint（供 ft_* 微调使用）
    torch.save({
        "model_state_dict": model.state_dict(),
        "best_val_loss": trainer.best_val_loss,
        "config": base_cfg,
    }, str(ckpt_path))
    print(f"  identity checkpoint 保存: {ckpt_path}")

    # 评估并保存实验一结果
    evaluator = Evaluator(model, device, use_amp=base_cfg.get("use_amp", True))
    test_result = evaluator.evaluate(loaders["test"])
    scenario_results = evaluator.evaluate_all_scenarios(loaders["test"])

    output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "name": exp_name,
        "task_type": task_type,
        "method": "identity",
        "test_result": test_result,
        "scenario_results": scenario_results,
        "best_val_loss": trainer.best_val_loss,
        "elapsed_time": elapsed,
        "config": {
            "epochs": base_cfg.get("epochs"),
            "patience": base_cfg.get("early_stop_patience"),
            "learning_rate": base_cfg.get("learning_rate"),
        },
        "note": "实验一: 三模态 FiLM 基座（identity），全量训练",
    }
    with open(output_dir / "detailed_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    with open(output_dir / "results.json", "w") as f:
        json.dump({
            "accuracy": test_result.get("accuracy", 0),
            "best_val_loss": trainer.best_val_loss,
        }, f, indent=2)
    history_path = output_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"  全模态测试: {test_result}")
    print(f"  identity 基座训练完成 ({elapsed:.1f}s)")
    print(f"  实验结果保存: {output_dir}")

    return str(ckpt_path)


# ==================== 冻结微调 ====================

def load_identity_weights(target_model, identity_ckpt_path, device):
    """加载 identity checkpoint 到目标模型的共享权重部分。"""
    ckpt = torch.load(identity_ckpt_path, map_location=device, weights_only=True)
    state = ckpt["model_state_dict"]

    target_state = target_model.state_dict()
    loaded_keys = []
    skipped_keys = []

    for key in target_state:
        if key in state:
            if target_state[key].shape == state[key].shape:
                target_state[key] = state[key]
                loaded_keys.append(key)
            else:
                skipped_keys.append(f"{key} (shape mismatch)")
        else:
            skipped_keys.append(f"{key} (not in checkpoint)")

    target_model.load_state_dict(target_state)

    print(f"  加载 {len(loaded_keys)} 组权重, 跳过 {len(skipped_keys)} 组 (新增参数)")
    if skipped_keys:
        print(f"  跳过的参数: {[k.split('.')[-1] for k in skipped_keys]}")

    return target_model


def freeze_base_params(model, method):
    """冻结基础参数，只保留新增的调制层参数可训练。

    论文2的三种方法使用逐层适配器：
    - scale_shift (SSF): modulation.adapters.*.gamma/beta
    - add_layer (BitFit): modulation.adapters.*.beta
    - add_matrix (LoRA): modulation.adapters.*.lora_a/lora_b
    """
    extra_param_patterns = {
        "scale_shift": ["modulation.adapters", "task_head"],
        "add_layer":   ["modulation.adapters", "task_head"],
        "add_matrix":  ["modulation.adapters", "task_head"],
    }
    keep_patterns = extra_param_patterns.get(method, [])
    frozen_count = 0
    trainable_count = 0

    for name, param in model.named_parameters():
        should_keep = any(pattern in name for pattern in keep_patterns)
        if should_keep:
            param.requires_grad = True
            trainable_count += 1
        else:
            param.requires_grad = False
            frozen_count += 1

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    method_display = {"scale_shift": "SSF(γ·x+β)", "add_layer": "BitFit(β)",
                      "add_matrix": "LoRA(ΔW=BA)"}.get(method, method)

    print(f"  冻结 {frozen_count} 组, 可训练 {trainable_count} 组")
    print(f"  可训练参数: {total_trainable:,}/{total_params:,} "
          f"({100 * total_trainable / total_params:.4f}%)")
    if total_trainable > 0:
        print(f"  训练参数: {keep_patterns} ({method_display})")
    else:
        print(f"  [警告] 无可训练参数! 请检查 freezing 逻辑。")

    return model


def run_finetune(task_type, method, identity_ckpt_path, base_cfg, device):
    """加载 identity checkpoint → 加额外层 → 冻结基础参数 → 微调。"""
    method_display = {"scale_shift": "ScaleShift",
                      "add_layer": "AddLayer",
                      "add_matrix": "AddMatrix"}.get(method, method)
    exp_name = f"{task_type}_ft_{method}"
    output_dir = OUTPUT_DIR / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  {exp_name} — 加载 identity → 冻结基座 → 微调 {method_display}")
    print(f"{'=' * 60}")

    loaders = get_data_loaders(
        root_dir=DATASET_PATH,
        batch_size=base_cfg.get("batch_size", 32),
        missing_modality=None,
        seed=base_cfg.get("random_seed", 0),
        task_type=task_type,
    )

    extra_cfg = {}
    if method == "add_matrix":
        extra_cfg["r"] = base_cfg.get("r", 32)
    model = create_model_for_task(task_type, method, base_cfg, device, extra_cfg)

    model = load_identity_weights(model, identity_ckpt_path, device)
    model = freeze_base_params(model, method)

    adapter_lr = base_cfg.get("adapter_learning_rate", 1e-3)
    print(f"  适配器学习率: {adapter_lr}")

    # 只传入可训练参数，冻结参数不传给优化器（避免 AdamW 对其维护动量状态浪费计算）
    adapter_params = [p for n, p in model.named_parameters() if p.requires_grad]
    custom_optimizer = torch.optim.AdamW(
        [{'params': adapter_params, 'lr': adapter_lr}],
        weight_decay=base_cfg.get("weight_decay", 0.01)
    )

    trainer = Trainer(model, device, base_cfg, task_type=task_type)
    trainer.optimizer = custom_optimizer
    # 重新创建调度器以匹配自定义优化器
    if base_cfg.get("use_cosine", True):
        trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            trainer.optimizer,
            T_max=base_cfg.get("T_max", 100)
        )
    else:
        trainer.scheduler = None
    start_time = time.time()
    history = trainer.train(loaders["train"], loaders["val"])
    elapsed = time.time() - start_time

    evaluator = Evaluator(model, device, use_amp=base_cfg.get("use_amp", True))
    test_result = evaluator.evaluate(loaders["test"])
    scenario_results = evaluator.evaluate_all_scenarios(loaders["test"])

    results = {
        "name": exp_name,
        "task_type": task_type,
        "method": method,
        "test_result": test_result,
        "scenario_results": scenario_results,
        "best_val_loss": trainer.best_val_loss,
        "elapsed_time": elapsed,
        "config": {
            "epochs": base_cfg.get("epochs"),
            "patience": base_cfg.get("early_stop_patience"),
            "learning_rate": base_cfg.get("learning_rate"),
            "frozen": ["camera_encoder", "lidar_encoder", "radar_encoder",
                       "task_head", "modulation.film_block"],
            "trainable_only": ["modulation.adapters.* (per-layer adapters)"],
            "checkpoint_source": "identity (实验一)",
            "adapter_type": {"scale_shift": "SSF(γ⊙x+β)", "add_layer": "BitFit(β)",
                             "add_matrix": "LoRA(ΔW=BA)"}.get(method, method),
        },
    }
    with open(output_dir / "detailed_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    history_path = output_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"  全模态测试: {test_result}")
    print(f"  {method_display} 冻结微调完成 ({elapsed:.1f}s)")

    return results


def print_finetune_summary(all_results):
    """打印冻结微调结果汇总。"""
    if not all_results:
        return

    method_names = {"scale_shift": "ScaleShift",
                    "add_layer": "AddLayer", "add_matrix": "AddMatrix"}

    for task_type in ALL_TASKS:
        task_results = [r for r in all_results if r.get("task_type") == task_type]
        if not task_results:
            continue

        print(f"\n{'=' * 90}")
        print(f"  {task_type.upper()} 任务 — 冻结微调实验结果")
        print(f"{'=' * 90}")

        header = (f"{'方法':<14} {'全模态':<14} {'缺Camera':<14} "
                  f"{'缺LiDAR':<14} {'缺RADAR':<14} {'最佳val_loss':<14} {'耗时(s)':<10}")
        print(header)
        print("-" * 90)

        for result in task_results:
            sr = result.get("scenario_results", {})
            method = result.get("method", "?")
            bvl = result.get("best_val_loss", "N/A")
            elap = result.get("elapsed_time", 0)

            def fmt(scenario):
                d = sr.get(scenario, {})
                if not d:
                    return "N/A"
                val = d.get("accuracy", next(iter(d.values()), None))
                return f"{val:.4f}" if val is not None else "N/A"

            bvl_str = f"{bvl:.4f}" if isinstance(bvl, (int, float)) else str(bvl)
            name = method_names.get(method, method)
            print(f"{name:<14} {fmt('full'):<14} {fmt('missing_camera'):<14} "
                  f"{fmt('missing_lidar'):<14} {fmt('missing_radar'):<14} "
                  f"{bvl_str:<14} {elap:<10.0f}")

        print("-" * 90)


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="AD_M³ 全量实验")
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=ALL_TASKS)
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=ALL_METHODS)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--force", action="store_true",
                        help="强制重跑已有实验")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    base_cfg = dict(BASE_CFG)
    if args.epochs is not None:
        base_cfg["epochs"] = args.epochs
        base_cfg["T_max"] = args.epochs

    device = get_device()

    print(f"\n  设备: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA: {torch.version.cuda}")
    print(f"  数据集: {DATASET_PATH}")
    print(f"  训练轮数: {base_cfg['epochs']}, 早停patience: {base_cfg['early_stop_patience']}")

    tasks = args.tasks
    methods = args.methods

    if args.dry_run:
        print(f"\n  实验计划 (全部使用三模态 FiLM 神经网络基座):")
        for task_type in tasks:
            print(f"\n  ── {task_type} ──")
            for method in methods:
                if method == "identity":
                    print(f"    {task_type}_identity (实验一: 三模态 FiLM 基座 → 保存结果+checkpoint)")
                elif method in FINETUNE_METHODS:
                    print(f"    {task_type}_ft_{method} (加载 identity checkpoint → 冻结基座 → 微调)")
                else:
                    print(f"    {task_type}_{method} (全量训练, 三模态 FiLM 基座 + {method} 调制)")
        return

    # ===== 收集所有实验 =====
    all_summaries = []
    all_ft_results = []

    for task_type in tasks:
        # ============================================================
        # 实验一: identity — 全量训练三模态 FiLM 基座
        #          既输出实验结果，又保存 checkpoint 供 ft_* 使用
        # ============================================================
        identity_ckpt_path = None
        if "identity" in methods:
            identity_ckpt_path = train_identity(task_type, base_cfg, device)

        # 检查 ft_* 方法所需的 identity checkpoint
        ft_methods_in_task = [m for m in methods if m in FINETUNE_METHODS]
        if ft_methods_in_task and identity_ckpt_path is None:
            ckpt_path = get_checkpoint_path(task_type)
            if ckpt_path.exists():
                identity_ckpt_path = str(ckpt_path)
                print(f"\n  [使用已有 identity checkpoint] {task_type}: {ckpt_path}")
            else:
                print(f"\n  [警告] {task_type} identity checkpoint 不存在，跳过 ft_* 方法: {ft_methods_in_task}")
                # 从 methods 中移除 ft_*，继续运行其他实验
                methods = [m for m in methods if m not in FINETUNE_METHODS]

        for method in methods:
            if method == "identity":
                # identity 已在上面独立处理（实验一），跳过循环
                continue

            if method in FINETUNE_METHODS:
                # ---- 实验四/五/六: 加载 identity checkpoint → 冻结微调 ----
                exp_name = f"{task_type}_ft_{method}"
                exp_done = (OUTPUT_DIR / exp_name / "detailed_results.json").exists()

                if exp_done and not args.force:
                    print(f"\n[跳过] {exp_name} → 已存在，使用 --force 重跑")
                    with open(OUTPUT_DIR / exp_name / "detailed_results.json") as f:
                        all_ft_results.append(json.load(f))
                    continue

                set_seed(base_cfg.get("random_seed", 0))
                result = run_finetune(task_type, method,
                                      identity_ckpt_path, base_cfg, device)
                all_ft_results.append(result)

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            else:
                # ---- 实验二/三: ogm/opm 全量训练 ----
                exp_name = f"{task_type}_{method}"
                exp_done = (OUTPUT_DIR / exp_name / f"{exp_name}_results.json").exists()

                if exp_done and not args.force:
                    print(f"\n[跳过] {exp_name} → 已存在")
                    continue

                print(f"\n{'=' * 60}")
                print(f"  训练: {exp_name} (三模态 FiLM 基座 + {method} 调制)")
                print(f"{'=' * 60}")

                config = {
                    "name": exp_name,
                    "task_type": task_type,
                    "fusion_method": method,
                    "base_cfg": base_cfg,
                    "dataset_path": DATASET_PATH,
                }

                if method == "ogm":
                    config["alpha"] = base_cfg.get("alpha", 1.0)
                    config["modulation_starts"] = base_cfg.get("modulation_starts", 0)
                    config["modulation_ends"] = base_cfg.get("modulation_ends", 40)
                elif method == "opm":
                    config["p_exe"] = base_cfg.get("p_exe", 0.7)
                    config["q_base"] = base_cfg.get("q_base", 0.5)
                start = time.time()
                try:
                    result = run_experiment(config)
                    elapsed = time.time() - start
                    summary = {
                        "name": exp_name,
                        "best_val_loss": result.get("best_val_loss"),
                        "scenario_results": result.get("scenario_results", {}),
                        "elapsed": elapsed,
                    }
                    all_summaries.append(summary)
                    print(f"\n  {exp_name} 完成 ({elapsed:.1f}s)")
                except Exception as e:
                    print(f"\n  [错误] {exp_name}: {e}")
                    import traceback
                    traceback.print_exc()

                gc.collect()

    # ===== 保存汇总 =====
    if all_summaries:
        summary_path = OUTPUT_DIR / "all_summary.json"
        with open(summary_path, "w") as f:
            json.dump(all_summaries, f, indent=2)
        print(f"\n  基线实验汇总 (ogm/opm): {summary_path}")

    if all_ft_results:
        ft_summary_path = OUTPUT_DIR / "finetune_summary.json"
        summary_data = [{
            "name": r["name"],
            "task_type": r.get("task_type"),
            "method": r.get("method"),
            "best_val_loss": r.get("best_val_loss"),
            "test_result": r.get("test_result", {}),
            "scenario_results": r.get("scenario_results", {}),
            "elapsed_time": r.get("elapsed_time"),
        } for r in all_ft_results]
        with open(ft_summary_path, "w") as f:
            json.dump(summary_data, f, indent=2)

        print(f"\n{'=' * 90}")
        print("  冻结微调实验结果汇总 (ft_*)")
        print(f"{'=' * 90}")
        print_finetune_summary(all_ft_results)
        print(f"\n  详细结果: {ft_summary_path}")


if __name__ == "__main__":
    main()
