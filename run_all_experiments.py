#!/usr/bin/env python
"""AD_M^3 多任务对比实验入口脚本。

运行所有任务×调制方法的对比实验，汇总结果并以表格形式展示。

任务列表：
  - detection  : 目标检测（类别预测 + 3D包围盒回归）
  - depth      : 深度补全（稀疏深度→稠密深度）
  - prediction : 轨迹预测（未来轨迹点预测）

每项任务运行6种调制方法：
  1. FiLM      - 基线（三模态相互修正）
  2. OPM       - On-the-fly Prediction Modulation
  3. OGM       - On-the-fly Gradient Modulation
  4. ScaleShift - 加偏置+加权重
  5. AddLayer  - 加额外线性层
  6. AddMatrix - LoRA风格低秩适配

用法：
  python run_all_experiments.py                          # 运行所有任务×实验
  python run_all_experiments.py --tasks detection depth   # 仅运行指定任务
  python run_all_experiments.py --tasks detection --exp 1 3 5  # 特定任务+特定实验
  python run_all_experiments.py --dry-run                 # 仅打印配置
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# 实验定义（6种调制方法）
EXPERIMENTS = [
    {
        "name": "exp1_film",
        "fusion_method": "film",
        "description": "FiLM baseline with mutual modulation",
    },
    {
        "name": "exp2_opm",
        "fusion_method": "opm",
        "description": "On-the-fly Prediction Modulation",
        "p_exe": 0.7,
        "q_base": 0.4,
    },
    {
        "name": "exp3_ogm",
        "fusion_method": "ogm",
        "description": "On-the-fly Gradient Modulation",
    },
    {
        "name": "exp4_scale_shift",
        "fusion_method": "scale_shift",
        "description": "Scale & Shift modulation from Robust MML",
    },
    {
        "name": "exp5_add_layer",
        "fusion_method": "add_layer",
        "description": "Add extra linear layers for modulation",
    },
    {
        "name": "exp6_add_matrix",
        "fusion_method": "add_matrix",
        "description": "Low-rank matrix modulation (LoRA-style)",
    },
]

# 任务定义
TASKS = [
    {
        "name": "detection",
        "display": "目标检测",
        "metric_keys": ["accuracy"],
        "metric_display": "Acc",
    },
    {
        "name": "depth",
        "display": "深度补全",
        "metric_keys": ["mae", "rmse"],
        "metric_display": "MAE/RMSE",
    },
    {
        "name": "prediction",
        "display": "轨迹预测",
        "metric_keys": ["ADE", "FDE"],
        "metric_display": "ADE/FDE",
    },
]

# 通用训练配置
BASE_CFG = {
    "train": True,
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 5e-5,
    "optimizer": "Adamw",
    "use_cosine": True,
    "T_max": 100,
    "use_amp": True,
    "early_stop_patience": 15,
    "random_seed": 0,
    "alpha": 1.0,
    "modulation_starts": 0,
    "modulation_ends": 80,
    "num_classes": 23,           # nuScenes 实际 23 类
    "feat_dim": 512,
    "film_hidden_dim": 256,
    "pred_len": 6,
}

# 数据集路径
DATASET_PATH = str(PROJECT_ROOT / "data" / "raw" / "nuScenes")


def build_experiment_name(task_name, exp_def):
    """生成实验名称：{task}_{exp_name}。"""
    return f"{task_name}_{exp_def['name']}"


def load_experiment_config(task_name, exp_def):
    """加载实验配置。"""
    exp_name = build_experiment_name(task_name, exp_def)
    config = {
        "name": exp_name,
        "task_type": task_name,
        "fusion_method": exp_def["fusion_method"],
        "description": f"[{task_name}] {exp_def['description']}",
        "dataset_path": DATASET_PATH,
        "base_cfg": dict(BASE_CFG),
    }

    # 尝试加载 YAML 配置（如果存在则覆盖默认值）
    exp_yaml = CONFIG_DIR / "experiment" / f"{exp_name}.yaml"
    if exp_yaml.exists():
        with open(exp_yaml, "r", encoding="utf-8") as f:
            yaml_cfg = yaml.safe_load(f)
        if yaml_cfg and "training" in yaml_cfg:
            config["base_cfg"].update(yaml_cfg["training"])

    # 模型特定参数
    for key in ("p_exe", "q_base", "use_ge", "sigma", "r"):
        if key in exp_def:
            config[key] = exp_def[key]

    return config


def print_task_summary(task_name, task_display, all_results):
    """打印单个任务的对比总结表。"""
    print(f"\n{'=' * 100}")
    print(f"  {task_display} — 六种调制方法对比")
    print(f"{'=' * 100}")

    header = (f"{'实验':<28} {'全模态':<22} {'缺Camera':<22} "
              f"{'缺LiDAR':<22} {'缺RADAR':<22} {'最佳Val Loss':<14}")
    print(header)
    print("-" * 100)

    for result in all_results:
        if result.get("task_type") != task_name:
            continue

        sr = result.get("scenario_results", {})
        full = sr.get("full", {})
        miss_cam = sr.get("missing_camera", {})
        miss_lid = sr.get("missing_lidar", {})
        miss_rad = sr.get("missing_radar", {})

        def fmt_metrics(d):
            if not isinstance(d, dict) or not d:
                return "N/A"
            # 提取任务相关的关键指标
            task_info = next((t for t in TASKS if t["name"] == task_name), None)
            keys = task_info["metric_keys"] if task_info else list(d.keys())[:1]
            parts = []
            for k in keys:
                v = d.get(k)
                if v is not None:
                    parts.append(f"{v:.4f}")
            return " ".join(parts) if parts else f"{list(d.values())[0]:.4f}"

        best_val = result.get("best_val_loss", "N/A")
        if isinstance(best_val, float):
            best_val = f"{best_val:.4f}"

        print(f"{result['name']:<28} {fmt_metrics(full):<22} "
              f"{fmt_metrics(miss_cam):<22} {fmt_metrics(miss_lid):<22} "
              f"{fmt_metrics(miss_rad):<22} {best_val:<14}")

    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(
        description="AD_M^3 多任务对比实验框架"
    )
    parser.add_argument(
        "--tasks", "-t",
        type=str,
        nargs="+",
        choices=["detection", "depth", "prediction"],
        default=["detection", "depth", "prediction"],
        help="要运行的任务（默认全部）"
    )
    parser.add_argument(
        "--exp", "-e",
        type=int,
        nargs="+",
        choices=range(1, 7),
        help="要运行的实验编号（默认运行全部 1-6）"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印实验配置，不实际运行"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="覆盖训练轮数"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="覆盖批大小"
    )
    args = parser.parse_args()

    # 确定要运行的任务
    selected_tasks = [t for t in TASKS if t["name"] in args.tasks]

    # 确定要运行的实验
    if args.exp:
        exp_indices = [i - 1 for i in args.exp]
    else:
        exp_indices = list(range(len(EXPERIMENTS)))
    selected_experiments = [EXPERIMENTS[i] for i in exp_indices]

    # 计算总实验数
    total_exps = len(selected_tasks) * len(selected_experiments)

    print(f"AD_M^3 多模态缺失自动驾驶 — 多任务对比实验框架")
    print(f"{'=' * 60}")
    print(f"数据集: {DATASET_PATH}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"任务: {[t['display'] for t in selected_tasks]}")
    print(f"调制方法: {[e['name'] for e in selected_experiments]}")
    print(f"总实验数: {total_exps}")
    print()

    if args.dry_run:
        print("=" * 60)
        print("DRY RUN - 实验配置预览:")
        print("=" * 60)
        for task in selected_tasks:
            print(f"\n--- 任务: {task['display']} ---")
            for exp in selected_experiments:
                config = load_experiment_config(task["name"], exp)
                print(f"  {config['name']}: method={config['fusion_method']}, "
                      f"task={config['task_type']}")
                for k, v in sorted(config.get("base_cfg", {}).items()):
                    print(f"    {k}: {v}")
        return

    # 遍历运行实验
    all_results = []
    experiment_number = 0

    for task in selected_tasks:
        task_name = task["name"]
        task_display = task["display"]

        print(f"\n{'=' * 60}")
        print(f"任务: {task_display}")
        print(f"{'=' * 60}")

        for exp in selected_experiments:
            experiment_number += 1
            exp_name = build_experiment_name(task_name, exp)

            print(f"\n{'-' * 50}")
            print(f"实验 {experiment_number}/{total_exps}: {exp_name}")
            print(f"方法: {exp['description']}")
            print(f"{'-' * 50}")

            # 加载配置
            experiment_config = load_experiment_config(task_name, exp)

            # 覆盖训练参数
            if args.epochs is not None:
                experiment_config["base_cfg"]["epochs"] = args.epochs
            if args.batch_size is not None:
                experiment_config["base_cfg"]["batch_size"] = args.batch_size

            # 创建输出目录
            exp_output_dir = OUTPUT_DIR / exp_name
            exp_output_dir.mkdir(parents=True, exist_ok=True)

            # 保存实验配置
            with open(exp_output_dir / "experiment_config.json", "w") as f:
                json.dump(experiment_config, f, indent=2, default=str)

            # 导入训练模块
            sys.path.insert(0, str(PROJECT_ROOT / "src"))
            from missing_modality.training import run_experiment

            # 运行实验
            start_time = time.time()
            try:
                result = run_experiment(experiment_config)
                elapsed = time.time() - start_time

                result["name"] = exp_name
                result["task_type"] = task_name
                result["description"] = exp["description"]
                result["elapsed_time"] = elapsed
                all_results.append(result)

                print(f"\n✓ 实验 {exp_name} 完成，耗时 {elapsed:.1f}s")

                # 保存详细结果
                with open(exp_output_dir / "detailed_results.json", "w") as f:
                    json.dump({
                        "name": exp_name,
                        "task_type": task_name,
                        "description": exp["description"],
                        "config": experiment_config,
                        "test_result": result.get("test_result", {}),
                        "scenario_results": {
                            k: v for k, v in result.get("scenario_results", {}).items()
                        },
                        "best_val_loss": result.get("best_val_loss"),
                        "elapsed_time": elapsed,
                    }, f, indent=2, default=str)

            except Exception as e:
                print(f"\n✗ 实验 {exp_name} 失败: {e}")
                import traceback
                traceback.print_exc()
                continue

    # 按任务分别打印总结
    print(f"\n\n{'=' * 100}")
    print("                     AD_M^3 多任务对比实验总结")
    print(f"{'=' * 100}")

    for task in selected_tasks:
        print_task_summary(task["name"], task["display"], all_results)

    # 保存汇总结果
    summary_path = OUTPUT_DIR / "all_experiments_summary.json"
    summary = []
    for r in all_results:
        summary.append({
            "name": r["name"],
            "task_type": r.get("task_type"),
            "best_val_loss": r.get("best_val_loss"),
            "test_result": r.get("test_result", {}),
            "scenario_results": r.get("scenario_results", {}),
            "elapsed_time": r.get("elapsed_time"),
        })
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n汇总结果已保存至: {summary_path}")
    print(f"总共完成: {len(all_results)}/{total_exps} 个实验")


if __name__ == "__main__":
    main()
