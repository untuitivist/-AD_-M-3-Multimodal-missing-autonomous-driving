"""训练/评估模块。

提供统一的训练器(Trainer)、评估器(Evaluator)和
实验运行入口(run_experiment)，支持4种任务×6种调制方法的对比实验。

全部模型共享同一个三模态 FiLM 神经网络基座（BaseTaskModel + MutualFiLMBlock），
仅调制方法（identity/ogm/opm/scale_shift/add_layer/add_matrix）不同。
"""

import json
import os
import random

import torch
import numpy as np

from .trainer import Trainer
from .evaluator import Evaluator
from ..models import create_model
from ..data import get_data_loaders
from ..utils.logger import ExperimentLogger

__all__ = [
    "Trainer",
    "Evaluator",
    "run_experiment",
    "TASK_MODEL_MAP",
]


# 任务类型 → 调制方法 → 注册模型名的映射
TASK_MODEL_MAP = {
    "classification": {
        "opm": "classification_opm", "ogm": "classification_ogm",
        "scale_shift": "classification_scale_shift",
        "add_layer": "classification_add_layer",
        "add_matrix": "classification_add_matrix",
        "identity": "classification_identity",
    },
    "detection": {
        "opm": "detection_opm", "ogm": "detection_ogm",
        "scale_shift": "detection_scale_shift", "add_layer": "detection_add_layer",
        "add_matrix": "detection_add_matrix",
        "identity": "detection_identity",
    },
    "depth": {
        "opm": "depth_opm", "ogm": "depth_ogm",
        "scale_shift": "depth_scale_shift", "add_layer": "depth_add_layer",
        "add_matrix": "depth_add_matrix",
        "identity": "depth_identity",
    },
    "prediction": {
        "opm": "prediction_opm", "ogm": "prediction_ogm",
        "scale_shift": "prediction_scale_shift", "add_layer": "prediction_add_layer",
        "add_matrix": "prediction_add_matrix",
        "identity": "prediction_identity",
    },
}


def _build_model_kwargs(task_type, base_cfg, experiment_config):
    """根据任务类型构建模型关键字参数。"""
    kwargs = {}

    if task_type == "classification":
        kwargs["num_classes"] = base_cfg.get("num_classes", 23)
        kwargs["feat_dim"] = base_cfg.get("feat_dim", 512)
        kwargs["film_hidden_dim"] = base_cfg.get("film_hidden_dim", 256)

    elif task_type == "detection":
        kwargs["num_classes"] = base_cfg.get("num_classes", 23)
        kwargs["feat_dim"] = base_cfg.get("feat_dim", 512)
        kwargs["film_hidden_dim"] = base_cfg.get("film_hidden_dim", 256)

    elif task_type in ("depth", "prediction"):
        kwargs["feat_dim"] = base_cfg.get("feat_dim", 512)
        kwargs["film_hidden_dim"] = base_cfg.get("film_hidden_dim", 256)
        if task_type == "prediction":
            kwargs["pred_len"] = base_cfg.get("pred_len", 6)

    # OGM 参数
    raw_method = experiment_config.get("fusion_method", "identity")
    if raw_method == "ogm":
        kwargs["alpha"] = base_cfg.get("alpha", 1.0)
        kwargs["modulation_starts"] = base_cfg.get("modulation_starts", 0)
        kwargs["modulation_ends"] = base_cfg.get("modulation_ends", 40)

    # OPM 参数（优先级: 模型YAML(base_cfg) > exp_def(experiment_config) > 硬编码默认值）
    if raw_method == "opm":
        kwargs["p_exe"] = base_cfg.get("p_exe", experiment_config.get("p_exe", 0.7))
        kwargs["q_base"] = base_cfg.get("q_base", experiment_config.get("q_base", 0.5))

    # AddMatrix 参数
    if raw_method == "add_matrix":
        kwargs["r"] = experiment_config.get("r", 32)

    return kwargs


def _get_metric_str(metrics):
    """将指标字典格式化为可读字符串。"""
    if not metrics:
        return "N/A"
    return ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())


def run_experiment(experiment_config):
    """运行单个实验的完整流程。

    步骤：
    1. 设置随机种子
    2. 创建任务特定的数据加载器
    3. 创建模型（通过 TASK_MODEL_MAP 查找注册名）
    4. 训练（含早停、余弦退火、AMP）
    5. 评估（全模态 + 各单模态缺失场景）
    6. 保存日志、结果和训练曲线

    Args:
        experiment_config: 实验配置字典，需包含：
            - name: 实验名称
            - task_type: 任务类型 (classification/detection/depth/prediction)
            - fusion_method: 融合方法名
            - base_cfg: 训练配置
            - dataset_path: 数据集路径

    Returns:
        dict: {"history", "test_result", "scenario_results", "best_val_loss"}
    """
    # 提取配置
    name = experiment_config["name"]
    task_type = experiment_config.get("task_type", "classification")
    base_cfg = experiment_config.get("base_cfg", {})
    dataset_path = experiment_config.get("dataset_path", "")

    # 设置随机种子和确定性标志（确保每次运行结果可重复）
    seed = base_cfg.get("random_seed", 0)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # 禁用 TF32（RTX 50xx Blackwell GPU 默认启用 TF32，导致非确定性）
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 创建数据加载器（全模态训练）
    print(f"加载数据... (task_type={task_type})")
    loaders = get_data_loaders(
        root_dir=dataset_path,
        batch_size=base_cfg.get("batch_size", 32),
        missing_modality=None,
        seed=seed,
        task_type=task_type,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    test_loader = loaders["test"]

    # 模型创建前重新设置种子（确保 DataLoader 初始化不干扰模型参数初始化）
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 解析模型注册名
    raw_method = experiment_config.get("fusion_method", "identity")
    task_map = TASK_MODEL_MAP.get(task_type, TASK_MODEL_MAP["classification"])
    model_name = task_map.get(raw_method, raw_method)
    print(f"创建模型: {name} (task={task_type}, method={raw_method} -> model={model_name})...")

    # 构造模型参数
    model_kwargs = _build_model_kwargs(task_type, base_cfg, experiment_config)
    model = create_model(model_name, **model_kwargs)
    model = model.to(device)

    # 创建训练器
    trainer = Trainer(model, device, base_cfg, task_type=task_type)

    # 创建日志记录器
    output_dir = f"experiments/{name}"
    logger = ExperimentLogger(output_dir, name)
    logger.save_config(experiment_config)

    # 训练
    logger.log(f"开始实验: {name} (task={task_type})")
    history = trainer.train(train_loader, val_loader)

    # 记录训练曲线到TensorBoard
    for epoch in range(len(history["train_loss"])):
        logger.log_epoch(
            epoch,
            history["train_loss"][epoch],
            history["val_loss"][epoch],
            history["val_metric"][epoch],
            history["lr"][epoch],
        )

    # 评估 - 全模态
    logger.log("评估全模态测试集...")
    evaluator = Evaluator(model, device, use_amp=base_cfg.get("use_amp", True))
    test_result = evaluator.evaluate(test_loader)
    logger.log(f"全模态测试: Loss={test_result['loss']:.4f}, "
               f"Metrics={_get_metric_str({k: v for k, v in test_result.items() if k != 'loss'})}")
    logger.log_test_result("full_modality", test_result)

    # 评估各缺失模态场景
    logger.log("评估所有模态缺失场景...")
    scenario_results = evaluator.evaluate_all_scenarios(test_loader)
    for scenario, result in scenario_results.items():
        logger.log(f"  {scenario}: {_get_metric_str(result)}")
        logger.log_test_result(scenario, result)

    # 保存结果
    all_results = {
        "experiment_name": name,
        "task_type": task_type,
        "test_result": test_result,
        "scenario_results": {k: v for k, v in scenario_results.items()},
        "best_val_loss": trainer.best_val_loss,
    }
    logger.save_results(all_results)

    # 保存训练曲线（传递任务类型以动态设置标签）
    logger.save_history_plot(history, task_type=task_type)

    # 保存逐epoch训练历史 (JSON结构化数据,便于后续分析)
    history_path = os.path.join(output_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    logger.log("实验完成。")
    logger.close()

    return {
        "history": history,
        "test_result": test_result,
        "scenario_results": scenario_results,
        "best_val_loss": trainer.best_val_loss,
    }
