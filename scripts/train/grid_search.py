#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AD_M3 training entry: supports grid search, continue, full training modes.

Modes:
  full (default): 4 tasks x 6 methods x 1 seed x 150 epochs
  grid_search: two-stage (20ep find best -> best config full run)
  continue: resume from checkpoint

Usage:
  python scripts/train/grid_search.py
  python scripts/train/grid_search.py --mode full --tasks classification --methods identity ogm
  python scripts/train/grid_search.py --mode grid_search
  python scripts/train/grid_search.py --mode continue --resume checkpoints/xxx.pth
"""

import argparse
import csv
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import numpy as np

# Force UTF-8 output on Windows to avoid GBK encoding errors
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from missing_modality.models import create_model
from missing_modality.data import get_data_loaders
from missing_modality.training.trainer import Trainer
from missing_modality.training.evaluator import Evaluator
from missing_modality.training import run_experiment, TASK_MODEL_MAP, _build_model_kwargs

# ==================== 路径 ====================
DATASET_PATH = str(PROJECT_ROOT / "data" / "raw" / "nuScenes")
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "grid"
RESULT_DIR = PROJECT_ROOT / "results" / "grid"

ALL_METHODS = ["identity", "ogm", "opm", "scale_shift", "add_layer", "add_matrix"]
ALL_TASKS = ["classification", "detection", "depth", "prediction"]
FINETUNE_METHODS = {"scale_shift", "add_layer", "add_matrix"}

# ==================== 默认配置 ====================
BASE_CFG = {
    "train": True,
    "epochs": 20,
    "batch_size": 32,
    "learning_rate": 5e-5,
    "weight_decay": 0.01,
    "optimizer": "AdamW",
    "use_cosine": True,
    "T_max": 20,
    "use_amp": True,
    "early_stop_patience": 15,
    "random_seed": 0,
    "num_classes": 23,
    "feat_dim": 512,
    "film_hidden_dim": 256,
    "grad_clip_norm": 5.0,
}

# ==================== 9 组超参数（网格搜索用） ====================
LR_GRID = [1e-5, 5e-5, 1e-4]
WD_GRID = [0.001, 0.01, 0.1]
SEEDS = [0, 1, 42]


def build_hyperparam_configs():
    configs = []
    for lr in LR_GRID:
        for wd in WD_GRID:
            cfg = {
                "learning_rate": lr,
                "weight_decay": wd,
                "alpha": 1.0 if lr == 5e-5 else (0.5 if lr < 5e-5 else 2.0),
                "modulation_starts": 2,
                "modulation_ends": 18,
                "p_exe": 0.7 if lr == 5e-5 else (0.5 if lr < 5e-5 else 0.9),
                "q_base": 0.2,
            }
            configs.append(cfg)
    return configs


HYPERPARAM_CONFIGS = build_hyperparam_configs()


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
    task_map = TASK_MODEL_MAP.get(task_type, TASK_MODEL_MAP["classification"])
    model_name = task_map.get(method, method)
    exp_cfg = {"fusion_method": method}
    if extra_cfg:
        exp_cfg.update(extra_cfg)
    kwargs = _build_model_kwargs(task_type, base_cfg, exp_cfg)
    model = create_model(model_name, **kwargs)
    return model.to(device)


def get_identity_checkpoint_path(task_type):
    return PROJECT_ROOT / "checkpoints" / f"{task_type}_identity_best.pth"


LOADER_CACHE = {}


def _get_cached_loaders(task_type, seed, batch_size):
    key = (task_type, seed)
    if key not in LOADER_CACHE:
        print(f"  [数据加载] task={task_type}, seed={seed} ...")
        LOADER_CACHE[key] = get_data_loaders(
            root_dir=DATASET_PATH,
            batch_size=batch_size,
            missing_modality=None,
            seed=seed,
            task_type=task_type,
        )
    return LOADER_CACHE[key]


def _clear_loader_cache(task_type=None, seed=None):
    """清除 DataLoader 缓存和数据集类级别缓存，释放内存。

    每完成一个任务后调用，防止 LOADER_CACHE 和类级别 LRU 缓存无限累积。
    涉及 3~4 个 dataset 实例（train/val/test），每个约 200~500MB 元数据。

    Args:
        task_type: 如果指定，只清除该任务的缓存；否则清除全部
        seed: 与 task_type 配合使用
    """
    if task_type is not None and seed is not None:
        key = (task_type, seed)
        if key in LOADER_CACHE:
            del LOADER_CACHE[key]
    elif task_type is not None:
        keys_to_remove = [k for k in LOADER_CACHE if k[0] == task_type]
        for k in keys_to_remove:
            del LOADER_CACHE[k]
    else:
        LOADER_CACHE.clear()

    # 清除数据集类级别 LRU 缓存
    from missing_modality.data.dataset import UrbanMultiSensorDataset
    UrbanMultiSensorDataset._lru_cache.clear()
    UrbanMultiSensorDataset._lru_keys.clear()
    UrbanMultiSensorDataset._existing_files_cache.clear()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==================== 全量训练模式 (4任务×6方法×1种子×150轮) ====================

def train_full_task_method(task_type, method, device, seed=0, epochs=150):
    """直接训练一个任务+方法的150轮完整实验。

    流程：
    - identity/ogm/opm: 从头训练
    - scale_shift/add_layer/add_matrix: 先训identity再微调
    """
    config = dict(BASE_CFG)
    config["epochs"] = epochs
    config["T_max"] = epochs
    config["random_seed"] = seed
    config["learning_rate"] = 5e-5
    config["weight_decay"] = 0.01

    # 内存密集型任务降低 batch_size
    if task_type in ("depth", "prediction"):
        config["batch_size"] = 16  # 深度/预测任务生成大张量，需降batch

    # ===== identity: 从头训练 =====
    if method == "identity":
        exp_tag = f"{task_type}_identity_seed{seed}_{epochs}ep"
        ckpt_path = CHECKPOINT_DIR / task_type / f"identity_seed{seed}_{epochs}ep.pth"
        result_path = RESULT_DIR / task_type / f"identity_seed{seed}_{epochs}ep_results.json"

        if ckpt_path.exists() and result_path.exists():
            print(f"  [跳过] {exp_tag} -> 已存在")
            return

        print(f"\n  {'='*60}")
        print(f"  {exp_tag}")
        print(f"  {'='*60}")

        set_seed(seed)
        loaders = _get_cached_loaders(task_type, seed, config.get("batch_size", 32))
        model = create_model_for_task(task_type, "identity", config, device)
        trainer = Trainer(model, device, config, task_type=task_type)

        start_time = time.time()
        history = trainer.train(loaders["train"], loaders["val"])
        elapsed = time.time() - start_time

        # 保存 checkpoint
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "best_val_loss": trainer.best_val_loss,
            "best_epoch": trainer.best_epoch,
            "config": config,
            "task_type": task_type,
            "method": method,
            "seed": seed,
        }, str(ckpt_path))

        # 评估
        evaluator = Evaluator(model, device, use_amp=config.get("use_amp", True))
        test_result = evaluator.evaluate(loaders["test"])
        scenario_results = evaluator.evaluate_all_scenarios(loaders["test"])

        # 保存结果
        result_path.parent.mkdir(parents=True, exist_ok=True)
        results = {
            "exp_tag": exp_tag,
            "task_type": task_type,
            "method": method,
            "seed": seed,
            "epochs": epochs,
            "best_val_loss": trainer.best_val_loss,
            "best_epoch": trainer.best_epoch,
            "test_result": test_result,
            "scenario_results": scenario_results,
            "elapsed_time": elapsed,
        }
        with open(result_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        print(f"  [完成] {exp_tag}: best_val_loss={trainer.best_val_loss:.4f} @ epoch {trainer.best_epoch}, {elapsed:.0f}s")

        # 额外保存到微调方法期望的路径
        ft_ckpt_path = get_identity_checkpoint_path(task_type)
        ft_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        if str(ckpt_path) != str(ft_ckpt_path):
            torch.save({
                "model_state_dict": model.state_dict(),
                "best_val_loss": trainer.best_val_loss,
                "best_epoch": trainer.best_epoch,
                "config": config,
                "task_type": task_type,
                "method": method,
                "seed": seed,
            }, str(ft_ckpt_path))

        del model, trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ===== OGM: 从头训练（固定最佳超参） =====
    elif method == "ogm":
        config["alpha"] = 1.0
        config["modulation_starts"] = 2      # 前2轮warmup，让分类头预热
        config["modulation_ends"] = 150      # 覆盖全程调制

        exp_tag = f"{task_type}_ogm_seed{seed}_{epochs}ep"
        ckpt_path = CHECKPOINT_DIR / task_type / f"ogm_seed{seed}_{epochs}ep.pth"
        result_path = RESULT_DIR / task_type / f"ogm_seed{seed}_{epochs}ep_results.json"

        if ckpt_path.exists() and result_path.exists():
            print(f"  [跳过] {exp_tag} -> 已存在")
            return

        print(f"\n  {'='*60}")
        print(f"  {exp_tag}")
        print(f"  OGM: modulation=[{config['modulation_starts']},{config['modulation_ends']}), alpha={config['alpha']}")
        print(f"  {'='*60}")

        set_seed(seed)
        loaders = _get_cached_loaders(task_type, seed, config.get("batch_size", 32))
        extra_cfg = {"fusion_method": "ogm", "alpha": config["alpha"],
                     "modulation_starts": config["modulation_starts"],
                     "modulation_ends": config["modulation_ends"]}
        kwargs = _build_model_kwargs(task_type, config, extra_cfg)
        model_name = TASK_MODEL_MAP.get(task_type, {}).get("ogm", f"{task_type}_ogm")
        model = create_model(model_name, **kwargs).to(device)
        trainer = Trainer(model, device, config, task_type=task_type)

        start_time = time.time()
        history = trainer.train(loaders["train"], loaders["val"])
        elapsed = time.time() - start_time

        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "best_val_loss": trainer.best_val_loss,
            "best_epoch": trainer.best_epoch,
            "config": config,
            "task_type": task_type,
            "method": method,
            "seed": seed,
        }, str(ckpt_path))

        evaluator = Evaluator(model, device, use_amp=config.get("use_amp", True))
        test_result = evaluator.evaluate(loaders["test"])
        scenario_results = evaluator.evaluate_all_scenarios(loaders["test"])

        result_path.parent.mkdir(parents=True, exist_ok=True)
        results = {
            "exp_tag": exp_tag, "task_type": task_type, "method": method,
            "seed": seed, "epochs": epochs,
            "best_val_loss": trainer.best_val_loss, "best_epoch": trainer.best_epoch,
            "test_result": test_result, "scenario_results": scenario_results,
            "elapsed_time": elapsed,
        }
        with open(result_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        print(f"  [完成] {exp_tag}: best_val_loss={trainer.best_val_loss:.4f} @ epoch {trainer.best_epoch}, {elapsed:.0f}s")

        del model, trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ===== OPM: 从头训练 =====
    elif method == "opm":
        config["p_exe"] = 0.7
        config["q_base"] = 0.2

        exp_tag = f"{task_type}_opm_seed{seed}_{epochs}ep"
        ckpt_path = CHECKPOINT_DIR / task_type / f"opm_seed{seed}_{epochs}ep.pth"
        result_path = RESULT_DIR / task_type / f"opm_seed{seed}_{epochs}ep_results.json"

        if ckpt_path.exists() and result_path.exists():
            print(f"  [跳过] {exp_tag} -> 已存在")
            return

        print(f"\n  {'='*60}")
        print(f"  {exp_tag}")
        print(f"  OPM: p_exe={config['p_exe']}, q_base={config['q_base']}")
        print(f"  {'='*60}")

        set_seed(seed)
        loaders = _get_cached_loaders(task_type, seed, config.get("batch_size", 32))
        extra_cfg = {"fusion_method": "opm", "p_exe": config["p_exe"],
                     "q_base": config["q_base"]}
        kwargs = _build_model_kwargs(task_type, config, extra_cfg)
        model_name = TASK_MODEL_MAP.get(task_type, {}).get("opm", f"{task_type}_opm")
        model = create_model(model_name, **kwargs).to(device)
        trainer = Trainer(model, device, config, task_type=task_type)

        start_time = time.time()
        history = trainer.train(loaders["train"], loaders["val"])
        elapsed = time.time() - start_time

        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "best_val_loss": trainer.best_val_loss,
            "best_epoch": trainer.best_epoch,
            "config": config,
            "task_type": task_type,
            "method": method,
            "seed": seed,
        }, str(ckpt_path))

        evaluator = Evaluator(model, device, use_amp=config.get("use_amp", True))
        test_result = evaluator.evaluate(loaders["test"])
        scenario_results = evaluator.evaluate_all_scenarios(loaders["test"])

        result_path.parent.mkdir(parents=True, exist_ok=True)
        results = {
            "exp_tag": exp_tag, "task_type": task_type, "method": method,
            "seed": seed, "epochs": epochs,
            "best_val_loss": trainer.best_val_loss, "best_epoch": trainer.best_epoch,
            "test_result": test_result, "scenario_results": scenario_results,
            "elapsed_time": elapsed,
        }
        with open(result_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        print(f"  [完成] {exp_tag}: best_val_loss={trainer.best_val_loss:.4f} @ epoch {trainer.best_epoch}, {elapsed:.0f}s")

        del model, trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ===== 微调方法: scale_shift / add_layer / add_matrix =====
    elif method in FINETUNE_METHODS:
        # 先确保 identity checkpoint 存在
        identity_ckpt = get_identity_checkpoint_path(task_type)
        if not identity_ckpt.exists():
            print(f"  identity checkpoint 不存在，先训练 identity ({task_type})...")
            train_full_task_method(task_type, "identity", device, seed, epochs)

        exp_tag = f"{task_type}_{method}_seed{seed}_{epochs}ep"
        ckpt_finetune = CHECKPOINT_DIR / task_type / f"{method}_seed{seed}_{epochs}ep_finetune.pth"
        result_path = RESULT_DIR / task_type / f"{method}_seed{seed}_{epochs}ep_finetune_results.json"

        if ckpt_finetune.exists() and result_path.exists():
            print(f"  [跳过] {exp_tag} -> 已存在")
            return

        print(f"\n  {'='*60}")
        print(f"  {exp_tag} (从 identity 微调)")
        print(f"  {'='*60}")

        set_seed(seed)
        loaders = _get_cached_loaders(task_type, seed, config.get("batch_size", 32))

        # 创建微调模型
        extra_cfg = {"fusion_method": method}
        if method == "add_matrix":
            extra_cfg["r"] = 32
        kwargs = _build_model_kwargs(task_type, config, extra_cfg)
        model_name = TASK_MODEL_MAP.get(task_type, {}).get(method)
        model = create_model(model_name, **kwargs).to(device)

        # 加载 identity 权重
        identity_data = torch.load(str(identity_ckpt), map_location=device, weights_only=True)
        id_state = identity_data["model_state_dict"]
        model_state = model.state_dict()
        loaded_keys = 0
        for key in model_state:
            if key in id_state and model_state[key].shape == id_state[key].shape:
                model_state[key] = id_state[key]
                loaded_keys += 1
        model.load_state_dict(model_state)
        print(f"  从 identity 加载了 {loaded_keys} 个参数")

        # 冻结基础参数，只训练适配器
        keep_patterns = ["modulation.adapters", "modulation.film_block", "task_head",
                         "camera_encoder.film_generators"]
        for name, param in model.named_parameters():
            param.requires_grad = any(pattern in name for pattern in keep_patterns)

        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_count = sum(p.numel() for p in model.parameters())
        print(f"  可训练参数: {trainable_count:,} / {total_count:,} "
              f"({100*trainable_count/total_count:.1f}%)")

        # 微调优化器: 只优化可训练参数
        adapter_params = [p for n, p in model.named_parameters() if p.requires_grad]
        finetune_lr = config.get("learning_rate", 5e-5)
        custom_optimizer = torch.optim.AdamW(
            [{'params': adapter_params, 'lr': finetune_lr}],
            weight_decay=config.get("weight_decay", 0.01))

        trainer = Trainer(model, device, config, task_type=task_type)
        trainer.optimizer = custom_optimizer
        trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            trainer.optimizer, T_max=epochs)

        start_time = time.time()
        history = trainer.train(loaders["train"], loaders["val"])
        elapsed = time.time() - start_time

        ckpt_finetune.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "best_val_loss": trainer.best_val_loss,
            "best_epoch": trainer.best_epoch,
            "config": config,
            "task_type": task_type,
            "method": method,
            "seed": seed,
            "finetuned_from": str(identity_ckpt),
        }, str(ckpt_finetune))

        evaluator = Evaluator(model, device, use_amp=config.get("use_amp", True))
        test_result = evaluator.evaluate(loaders["test"])
        scenario_results = evaluator.evaluate_all_scenarios(loaders["test"])

        result_path.parent.mkdir(parents=True, exist_ok=True)
        results = {
            "exp_tag": exp_tag, "task_type": task_type, "method": method,
            "seed": seed, "epochs": epochs,
            "best_val_loss": trainer.best_val_loss, "best_epoch": trainer.best_epoch,
            "test_result": test_result, "scenario_results": scenario_results,
            "elapsed_time": elapsed, "finetuned_from": str(identity_ckpt),
        }
        with open(result_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        print(f"  [完成] {exp_tag}: best_val_loss={trainer.best_val_loss:.4f} @ epoch {trainer.best_epoch}, {elapsed:.0f}s")

        del model, trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==================== Stage 1: 网格搜索 ====================

def run_grid_search(task_type, method, cfg_idx, hyper_cfg, seed, device):
    exp_tag = f"{task_type}_{method}_cfg{cfg_idx}_seed{seed}"

    run_cfg = dict(BASE_CFG)
    run_cfg.update(hyper_cfg)
    run_cfg["random_seed"] = seed
    run_cfg["T_max"] = run_cfg["epochs"]

    ckpt_path = CHECKPOINT_DIR / task_type / method / f"cfg{cfg_idx}_seed{seed}_20ep.pth"
    result_path = RESULT_DIR / task_type / method / f"cfg{cfg_idx}_seed{seed}_results.json"

    if ckpt_path.exists() and result_path.exists():
        print(f"  [跳过] {exp_tag} -> 已存在")
        return

    print(f"\n  -- {exp_tag} --")
    print(f"  lr={hyper_cfg['learning_rate']}, wd={hyper_cfg['weight_decay']}, seed={seed}")

    set_seed(seed)
    loaders = _get_cached_loaders(task_type, seed, run_cfg.get("batch_size", 32))

    if method in FINETUNE_METHODS:
        identity_ckpt = get_identity_checkpoint_path(task_type)
        if not identity_ckpt.exists():
            print(f"  identity checkpoint 不存在，先训练 identity...")
            _train_identity_for_grid(task_type, run_cfg, device)

        extra_cfg = {"fusion_method": method}
        if method == "add_matrix":
            extra_cfg["r"] = run_cfg.get("r", 32)
        kwargs = _build_model_kwargs(task_type, run_cfg, extra_cfg)
        model = create_model_for_task(task_type, method, run_cfg, device, extra_cfg)

        ckpt = torch.load(str(identity_ckpt), map_location=device, weights_only=True)
        state = ckpt["model_state_dict"]
        model_state = model.state_dict()
        for key in model_state:
            if key in state and model_state[key].shape == state[key].shape:
                model_state[key] = state[key]
        model.load_state_dict(model_state)
        _freeze_base_params(model, method)

        adapter_params = [p for n, p in model.named_parameters() if p.requires_grad]
        custom_optimizer = torch.optim.AdamW(
            [{'params': adapter_params, 'lr': hyper_cfg['learning_rate']}],
            weight_decay=hyper_cfg['weight_decay'])
        trainer = Trainer(model, device, run_cfg, task_type=task_type)
        trainer.optimizer = custom_optimizer
        if run_cfg.get("use_cosine", True):
            trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                trainer.optimizer, T_max=run_cfg.get("T_max", 20))
        else:
            trainer.scheduler = None
    else:
        if method == "identity":
            model = create_model_for_task(task_type, "identity", run_cfg, device)
        else:
            extra_cfg = {"fusion_method": method}
            for k in ["alpha", "modulation_starts", "modulation_ends", "p_exe", "q_base"]:
                if k in hyper_cfg:
                    extra_cfg[k] = hyper_cfg[k]
            kwargs = _build_model_kwargs(task_type, run_cfg, extra_cfg)
            model_name = TASK_MODEL_MAP.get(task_type, {}).get(method, method)
            model = create_model(model_name, **kwargs).to(device)
        trainer = Trainer(model, device, run_cfg, task_type=task_type)

    start_time = time.time()
    history = trainer.train(loaders["train"], loaders["val"])
    elapsed = time.time() - start_time

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "best_val_loss": trainer.best_val_loss,
        "best_epoch": trainer.best_epoch,
        "config": run_cfg,
        "hyper_cfg": hyper_cfg,
        "seed": seed,
        "cfg_idx": cfg_idx,
        "task_type": task_type,
        "method": method,
        "epochs_completed": len(history.get("train_loss", [])),
    }, str(ckpt_path))

    evaluator = Evaluator(model, device, use_amp=run_cfg.get("use_amp", True))
    test_result = evaluator.evaluate(loaders["test"])
    scenario_results = evaluator.evaluate_all_scenarios(loaders["test"])

    result_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "exp_tag": exp_tag, "task_type": task_type, "method": method,
        "cfg_idx": cfg_idx, "seed": seed,
        "hyperparams": {
            "learning_rate": hyper_cfg["learning_rate"],
            "weight_decay": hyper_cfg["weight_decay"],
            "alpha": hyper_cfg.get("alpha"),
            "p_exe": hyper_cfg.get("p_exe"),
        },
        "best_val_loss": trainer.best_val_loss, "best_epoch": trainer.best_epoch,
        "test_result": test_result, "scenario_results": scenario_results,
        "elapsed_time": elapsed, "checkpoint": str(ckpt_path),
    }
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"  [完成] {exp_tag}: best_val_loss={trainer.best_val_loss:.4f} @ epoch {trainer.best_epoch}, {elapsed:.0f}s")

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _train_identity_for_grid(task_type, base_cfg, device):
    ckpt_path = get_identity_checkpoint_path(task_type)
    if ckpt_path.exists():
        return str(ckpt_path)

    print(f"  训练 identity checkpoint: {task_type}")
    set_seed(base_cfg.get("random_seed", 0))

    loaders = _get_cached_loaders(
        task_type, base_cfg.get("random_seed", 0), base_cfg.get("batch_size", 32))

    model = create_model_for_task(task_type, "identity", base_cfg, device)
    trainer = Trainer(model, device, base_cfg, task_type=task_type)
    trainer.train(loaders["train"], loaders["val"])

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "best_val_loss": trainer.best_val_loss,
        "config": base_cfg,
    }, str(ckpt_path))

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return str(ckpt_path)


def _freeze_base_params(model, method):
    keep_patterns = ["modulation.adapters", "modulation.film_block", "task_head",
                     "camera_encoder.film_generators"]
    for name, param in model.named_parameters():
        param.requires_grad = any(pattern in name for pattern in keep_patterns)


# ==================== 汇总 ====================

def generate_summary(result_dir):
    rows = []
    result_dir = Path(result_dir)
    for task_dir in sorted(result_dir.iterdir()):
        if not task_dir.is_dir():
            continue
        for result_file in sorted(task_dir.glob("*_results.json")):
            with open(result_file) as f:
                data = json.load(f)
            rows.append({
                "task": data.get("task_type", "?"),
                "method": data.get("method", "?"),
                "seed": data.get("seed", "?"),
                "epochs": data.get("epochs", "?"),
                "best_val_loss": data.get("best_val_loss", "?"),
                "best_epoch": data.get("best_epoch", "?"),
                "elapsed": f"{data.get('elapsed_time', 0):.0f}s",
                "test_acc": data.get("test_result", {}).get("accuracy",
                        data.get("test_result", {}).get("mae", "N/A")),
            })

    if not rows:
        print("  无结果可汇总")
        return

    rows.sort(key=lambda r: r["best_val_loss"] if isinstance(r["best_val_loss"], (int, float)) else float('inf'))

    csv_path = result_dir.parent / "training_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n  汇总已保存: {csv_path}")
    print(f"  {'任务':<16} {'方法':<14} {'seed':<6} {'val_loss':<12} {'best_ep':<8} {'test':<10}")
    print(f"  {'-'*66}")
    for r in rows[:10]:
        val = f"{r['best_val_loss']:.4f}" if isinstance(r['best_val_loss'], (int, float)) else str(r['best_val_loss'])
        test = f"{r['test_acc']:.4f}" if isinstance(r['test_acc'], (int, float)) else str(r['test_acc'])
        print(f"  {r['task']:<16} {r['method']:<14} {r['seed']:<6} {val:<12} {r['best_epoch']:<8} {test:<10}")


# ==================== 清理旧文件 ====================

def clean_old_checkpoints():
    """清理旧的错误checkpoint和result文件。"""
    removed = 0
    for pattern in ["*_20ep.pth", "*_150ep.pth", "*_full.pth", "*_finetune.pth",
                    "*_20ep_results.json", "*_150ep_results.json", "*_full_results.json",
                    "*_finetune_results.json", "*_results.json"]:
        for f in CHECKPOINT_DIR.rglob(pattern):
            f.unlink()
            removed += 1
        for f in RESULT_DIR.rglob(pattern):
            f.unlink()
            removed += 1

    # 清理 grid_search_summary.csv
    summary_csv = PROJECT_ROOT / "results" / "grid_search_summary.csv"
    if summary_csv.exists():
        summary_csv.unlink()
        removed += 1
    training_csv = PROJECT_ROOT / "results" / "training_summary.csv"
    if training_csv.exists():
        training_csv.unlink()
        removed += 1

    print(f"  清理完成: 删除了 {removed} 个旧文件")


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="AD_M3 训练入口")
    parser.add_argument("--mode", choices=["full", "grid_search", "continue", "summary", "clean"],
                        default="full",
                        help="full: 4任务×6方法×150轮 | grid_search: 两阶段网格搜索 | continue: 续训 | summary: 汇总 | clean: 清理旧文件")
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=ALL_TASKS)
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=ALL_METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=150,
                        help="每实验训练轮数")
    parser.add_argument("--resume", type=str, default=None,
                        help="续训模式的 checkpoint 路径")
    parser.add_argument("--cfg_indices", type=int, nargs="+", default=list(range(9)),
                        help="网格搜索的配置索引")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    device = get_device()
    print(f"\n{'='*60}")
    print(f"  AD_M3 训练")
    print(f"{'='*60}")
    print(f"  设备: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  模式: {args.mode}")

    if args.mode == "full":
        # ===== 全量训练: 4任务 × 6方法 × 1种子 × 150轮 =====
        task_list = args.tasks
        method_list = args.methods
        seed = args.seeds[0] if args.seeds else 0
        epochs = args.epochs

        # 按正确依赖顺序: identity先跑, 微调方法后跑
        ordered_methods = []
        for m in method_list:
            if m not in FINETUNE_METHODS:
                ordered_methods.append(m)
        for m in method_list:
            if m in FINETUNE_METHODS:
                ordered_methods.append(m)

        total = len(task_list) * len(ordered_methods)
        print(f"\n  全量训练: {len(task_list)}任务 × {len(ordered_methods)}方法 × {epochs}轮 = {total}实验")
        print(f"  任务: {task_list}")
        print(f"  方法: {ordered_methods}")
        print(f"  种子: {seed}")
        print(f"  超参: lr=5e-5, wd=0.01")
        print(f"  OGM: modulation=[10,130), alpha=1.0")
        print(f"  OPM: p_exe=0.7, q_base=0.2")
        print()

        total_start = time.time()
        completed = 0
        prev_task_type = None
        for task_type in task_list:
            # 任务切换时清除上一个任务的数据集缓存，释放内存
            if prev_task_type is not None and prev_task_type != task_type:
                print(f"\n  [内存] 清除 {prev_task_type} 数据集缓存...")
                _clear_loader_cache(task_type=prev_task_type, seed=seed)
            prev_task_type = task_type

            for method in ordered_methods:
                print(f"\n{'#'*60}")
                print(f"  [{completed+1}/{total}] {task_type} / {method}")
                print(f"{'#'*60}")
                try:
                    train_full_task_method(task_type, method, device,
                                           seed=seed, epochs=epochs)
                except Exception as e:
                    print(f"  [错误] {task_type}/{method}: {e}")
                    import traceback
                    traceback.print_exc()
                    # 清理显存后继续下一个
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                completed += 1
                elapsed = time.time() - total_start
                remaining = (total - completed) * (elapsed / max(completed, 1))
                print(f"\n  [进度] {completed}/{total} "
                      f"({100*completed/total:.0f}%), "
                      f"耗时: {elapsed/60:.0f}m, "
                      f"预计剩余: {remaining/60:.0f}m")

            # 每个任务完成后清除数据集缓存
            _clear_loader_cache(task_type=task_type, seed=seed)

        total_elapsed = time.time() - total_start
        print(f"\n{'='*60}")
        print(f"  全量训练完成!")
        print(f"  总耗时: {total_elapsed/60:.0f}m ({total_elapsed/3600:.1f}h)")
        print(f"{'='*60}")

        generate_summary(str(RESULT_DIR))

    elif args.mode == "grid_search":
        # ===== 两阶段: 20轮找最佳超参 → 最佳配置跑全程 =====
        print(f"\n  网格搜索: {len(args.tasks)}任务 × {len(args.methods)}方法 × 9配置 = {len(args.tasks)*len(args.methods)*9}实验")

        total_start = time.time()
        best_configs = {}

        # 阶段1: seed=0 跑9配置，每个20轮
        for task_type in args.tasks:
            for method in args.methods:
                print(f"\n{'='*60}")
                print(f"  阶段1: {task_type} / {method}")
                print(f"{'='*60}")

                best_cfg = None
                best_loss = float('inf')
                for cfg_idx in args.cfg_indices:
                    hyper_cfg = HYPERPARAM_CONFIGS[cfg_idx]
                    run_grid_search(task_type, method, cfg_idx, hyper_cfg, 0, device)
                    result_path = RESULT_DIR / task_type / method / f"cfg{cfg_idx}_seed0_results.json"
                    if result_path.exists():
                        with open(result_path) as f:
                            result = json.load(f)
                            val_loss = result.get("best_val_loss", float('inf'))
                            if val_loss < best_loss:
                                best_loss = val_loss
                                best_cfg = cfg_idx
                best_configs[(task_type, method)] = (best_cfg, best_loss)
                print(f"  最佳配置: cfg{best_cfg}, val_loss={best_loss:.4f}")

        # 阶段2: 最佳配置跑3种子150轮
        print(f"\n  {'='*60}")
        print(f"  阶段2: 最佳配置验证 (3种子 × 150轮)")
        for (task_type, method), (best_cfg, _) in best_configs.items():
            print(f"\n  {task_type} / {method} -> cfg{best_cfg}")
            hyper_cfg = HYPERPARAM_CONFIGS[best_cfg]
            for seed in args.seeds:
                ckpt_150 = CHECKPOINT_DIR / task_type / method / f"cfg{best_cfg}_seed{seed}_150ep.pth"
                if ckpt_150.exists():
                    print(f"  [跳过] seed{seed} 已存在")
                    continue
                print(f"  训练 seed={seed}, 150ep")
                run_cfg = dict(BASE_CFG)
                run_cfg.update(hyper_cfg)
                run_cfg["random_seed"] = seed
                run_cfg["epochs"] = 150
                run_cfg["T_max"] = 150
                # OGM 150轮需要更长的调制窗口
                if method == "ogm":
                    run_cfg["modulation_starts"] = 10
                    run_cfg["modulation_ends"] = 130
                loaders = _get_cached_loaders(task_type, seed,
                                              run_cfg.get("batch_size", 32))
                model = create_model_for_task(task_type, method, run_cfg, device)
                trainer = Trainer(model, device, run_cfg, task_type=task_type)
                trainer.train(loaders["train"], loaders["val"])
                ckpt_150.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": trainer.optimizer.state_dict(),
                    "best_val_loss": trainer.best_val_loss,
                    "best_epoch": trainer.best_epoch,
                    "config": run_cfg,
                }, str(ckpt_150))
                del model, trainer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        total_elapsed = time.time() - total_start
        print(f"\n  完成! 总耗时: {total_elapsed/3600:.1f}h")
        generate_summary(str(RESULT_DIR))

    elif args.mode == "continue":
        if not args.resume or not Path(args.resume).exists():
            print("  [错误] --resume 必须指定有效的 checkpoint 路径")
            return
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        run_cfg = dict(ckpt["config"])
        run_cfg["epochs"] = args.epochs
        run_cfg["T_max"] = args.epochs
        task_type = ckpt.get("task_type", "classification")
        method = ckpt.get("method", "identity")
        seed = ckpt.get("seed", 0)
        if method == "ogm":
            run_cfg["modulation_starts"] = 10
            run_cfg["modulation_ends"] = 130
        set_seed(seed)
        loaders = get_data_loaders(root_dir=DATASET_PATH,
                                   batch_size=run_cfg.get("batch_size", 32),
                                   missing_modality=None, seed=seed,
                                   task_type=task_type)
        model = create_model_for_task(task_type, method, run_cfg, device)
        model.load_state_dict(ckpt["model_state_dict"])
        trainer = Trainer(model, device, run_cfg, task_type=task_type)
        trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            trainer.optimizer, T_max=args.epochs)
        history = trainer.train(loaders["train"], loaders["val"])
        evaluator = Evaluator(model, device, use_amp=run_cfg.get("use_amp", True))
        test_result = evaluator.evaluate(loaders["test"])
        scenario_results = evaluator.evaluate_all_scenarios(loaders["test"])
        print(f"\n  续训完成: best_val_loss={trainer.best_val_loss:.4f} @ {trainer.best_epoch}")

    elif args.mode == "summary":
        generate_summary(str(RESULT_DIR))

    elif args.mode == "clean":
        clean_old_checkpoints()


if __name__ == "__main__":
    main()