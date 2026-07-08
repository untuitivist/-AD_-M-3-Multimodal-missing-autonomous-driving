"""验证脚本：测试所有24个模型的创建和前向传播。

测试内容：
1. 6个分类模型（film, opm, ogm, scale_shift, add_layer, add_matrix）
2. 6个检测模型（detection_film, ...）
3. 6个深度补全模型（depth_film, ...）
4. 6个轨迹预测模型（prediction_film, ...）

每个模型测试：
- 创建成功
- 前向传播（mock数据）正常
- compute_loss / get_metrics 正常

用法：
  python scripts/validate_all_models.py
"""

import sys
import os
from pathlib import Path

# 添加项目 src 到路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

import torch
import numpy as np


def make_mock_data(task_type, batch_size=4):
    """创建 mock 输入数据。"""
    data = {
        "camera": torch.randn(batch_size, 3, 128, 171),
        "lidar": torch.randn(batch_size, 128, 4),
        "radar": torch.randn(batch_size, 32, 4),
    }

    if task_type == "classification":
        data["label"] = torch.randint(0, 23, (batch_size,))

    elif task_type == "detection":
        data["label"] = torch.randint(0, 23, (batch_size,))
        data["bbox"] = torch.randn(batch_size, 8)

    elif task_type == "depth":
        H, W = 128, 171
        data["depth"] = torch.rand(batch_size, 1, H, W)
        data["sparse_depth"] = torch.rand(batch_size, 1, H, W)

    elif task_type == "prediction":
        data["trajectory"] = torch.randn(batch_size, 6, 2)

    return data


def test_model_creation(model_name, model_kwargs):
    """测试模型创建。"""
    from missing_modality.models import create_model
    model = create_model(model_name, **model_kwargs)
    return model


def test_forward(model, data_dict):
    """测试前向传播。

    支持两种接口：
    - 新接口(BaseTaskModel): 返回 {"features", "modulated", "output"}
    - 旧接口(FiLMBase): 返回 {"logits"}
    """
    outputs = model(data_dict)
    assert isinstance(outputs, dict), "forward 必须返回 dict"

    # 判断接口类型
    if "output" in outputs:
        # 新接口
        assert "features" in outputs, "新接口必须含 features"
        assert "modulated" in outputs, "新接口必须含 modulated"
    else:
        # 旧接口（兼容分类模型）
        assert "logits" in outputs, "旧接口必须含 logits"

    return outputs


def test_loss_metrics(model, outputs, data_dict):
    """测试损失和指标计算。

    支持两种接口：
    - 新接口(BaseTaskModel): 有 compute_loss/get_metrics 方法
    - 旧接口(FiLMBase): 直接计算交叉熵和准确率
    """
    if hasattr(model, 'compute_loss') and hasattr(model, 'get_metrics'):
        # 新接口
        loss = model.compute_loss(outputs, data_dict)
        assert isinstance(loss, torch.Tensor), "compute_loss 必须返回 Tensor"
        metrics = model.get_metrics(outputs, data_dict)
        assert isinstance(metrics, dict), "get_metrics 必须返回 dict"
        return loss, metrics

    # 旧接口（兼容分类模型）
    logits = outputs["logits"]
    labels = data_dict.get("label")
    if labels is not None:
        loss = torch.nn.functional.cross_entropy(logits, labels)
        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean()
        return loss, {"accuracy": acc.item()}
    return torch.tensor(0.0), {}


def validate_task(task_type, model_names, model_kwargs_list):
    """验证一个任务下的所有模型。"""
    print(f"\n{'=' * 60}")
    print(f"验证任务: {task_type}")
    print(f"{'=' * 60}")

    data_dict = make_mock_data(task_type)

    passed, failed = 0, 0
    for model_name, kwargs in zip(model_names, model_kwargs_list):
        try:
            print(f"  [{model_name}] ", end="", flush=True)

            # 创建
            model = test_model_creation(model_name, kwargs)
            print("创建OK ", end="", flush=True)

            # 前向传播
            outputs = test_forward(model, data_dict)
            print("前向OK ", end="", flush=True)

            # 损失和指标
            loss, metrics = test_loss_metrics(model, outputs, data_dict)
            print(f"Loss={loss.item():.4f} ", end="", flush=True)
            metric_str = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"Metrics=[{metric_str}] ", end="", flush=True)

            print("✓")
            passed += 1

        except Exception as e:
            print(f"✗ 失败: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    return passed, failed


def main():
    print("=" * 60)
    print("AD_M^3 模型验证 — 24个模型创建 + 前向传播测试")
    print("=" * 60)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    print()

    total_passed, total_failed = 0, 0

    # 1. 分类模型
    cls_names = ["film", "opm", "ogm", "scale_shift", "add_layer", "add_matrix"]
    cls_kwargs = [
        {"num_classes": 23},
        {"num_classes": 23, "p_exe": 0.7, "q_base": 0.4},
        {"num_classes": 23, "alpha": 1.0, "modulation_starts": 0, "modulation_ends": 80},
        {"num_classes": 23},
        {"num_classes": 23},
        {"num_classes": 23, "r": 32},
    ]
    p, f = validate_task("classification", cls_names, cls_kwargs)
    total_passed += p
    total_failed += f

    # 2. 检测模型
    det_names = [
        "detection_film", "detection_opm", "detection_ogm",
        "detection_scale_shift", "detection_add_layer", "detection_add_matrix",
    ]
    det_kwargs = [
        {"num_classes": 23},
        {"num_classes": 23, "p_exe": 0.7, "q_base": 0.4},
        {"num_classes": 23, "alpha": 1.0, "modulation_starts": 0, "modulation_ends": 80},
        {"num_classes": 23},
        {"num_classes": 23},
        {"num_classes": 23, "r": 32},
    ]
    p, f = validate_task("detection", det_names, det_kwargs)
    total_passed += p
    total_failed += f

    # 3. 深度补全模型
    dep_names = [
        "depth_film", "depth_opm", "depth_ogm",
        "depth_scale_shift", "depth_add_layer", "depth_add_matrix",
    ]
    dep_kwargs = [
        {},
        {"p_exe": 0.7, "q_base": 0.4},
        {"alpha": 1.0, "modulation_starts": 0, "modulation_ends": 80},
        {},
        {},
        {"r": 32},
    ]
    p, f = validate_task("depth", dep_names, dep_kwargs)
    total_passed += p
    total_failed += f

    # 4. 轨迹预测模型
    pred_names = [
        "prediction_film", "prediction_opm", "prediction_ogm",
        "prediction_scale_shift", "prediction_add_layer", "prediction_add_matrix",
    ]
    pred_kwargs = [
        {"pred_len": 6},
        {"pred_len": 6, "p_exe": 0.7, "q_base": 0.4},
        {"pred_len": 6, "alpha": 1.0, "modulation_starts": 0, "modulation_ends": 80},
        {"pred_len": 6},
        {"pred_len": 6},
        {"pred_len": 6, "r": 32},
    ]
    p, f = validate_task("prediction", pred_names, pred_kwargs)
    total_passed += p
    total_failed += f

    # 总结
    print(f"\n{'=' * 60}")
    print(f"验证完成: {total_passed} 通过, {total_failed} 失败 / {total_passed + total_failed} 总计")
    print(f"{'=' * 60}")

    return total_failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
