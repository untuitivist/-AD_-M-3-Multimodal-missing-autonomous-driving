import torch
import numpy as np


def accuracy(logits, labels):
    """分类准确率。"""
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def compute_all_metrics(logits, labels, num_classes=74):
    """计算分类的所有评估指标。"""
    preds = logits.argmax(dim=1).cpu().numpy()
    labels = labels.cpu().numpy()

    acc = (preds == labels).mean()

    return {
        "accuracy": acc,
    }


def compute_detection_metrics(output, batch):
    """计算检测指标：accuracy。"""
    class_logits = output["class_logits"]
    gt_class = batch["label"]
    pred_class = class_logits.argmax(dim=-1)
    acc = (pred_class == gt_class).float().mean().item()
    return {"accuracy": acc}


def compute_depth_metrics(depth_pred, gt_depth):
    """计算深度补全指标：MAE, RMSE, δ1.25。"""
    diff = (depth_pred - gt_depth).abs()
    mae = diff.mean().item()
    rmse = (diff ** 2).mean().sqrt().item()

    # δ1.25: max(pred/gt, gt/pred) < 1.25 的比例
    ratio = torch.max(depth_pred / (gt_depth + 1e-8),
                      gt_depth / (depth_pred + 1e-8))
    delta125 = (ratio < 1.25).float().mean().item()

    return {"mae": mae, "rmse": rmse, "delta1.25": delta125}


def compute_prediction_metrics(traj_pred, gt_traj):
    """计算轨迹预测指标：ADE, FDE。"""
    # ADE: average displacement error
    ade = (traj_pred - gt_traj).norm(dim=-1).mean().item()
    # FDE: final displacement error
    fde = (traj_pred[:, -1] - gt_traj[:, -1]).norm(dim=-1).mean().item()
    return {"ADE": ade, "FDE": fde}


class AverageMeter:
    """累计并计算平均值。"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
