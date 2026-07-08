import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import time
import os


class Trainer:
    """统一训练器，支持多任务通用训练流程。

    特性：
    - AdamW优化器 + 余弦退火学习率调度
    - 自动混合精度(AMP)
    - 早停机制(patience=15)
    - 支持分类/检测/深度补全/轨迹预测四种任务
    - 训练/验证指标记录
    """

    def __init__(self, model, device, config, task_type="classification"):
        self.model = model
        self.device = device
        self.config = config
        self.task_type = task_type

        # 损失函数 - 默认交叉熵（分类任务使用）
        self.criterion = nn.CrossEntropyLoss()

        # 优化器 - AdamW
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get("learning_rate", 5e-5),
            weight_decay=config.get("weight_decay", 0.01)
        )

        # 学习率调度 - 余弦退火
        self.use_cosine = config.get("use_cosine", True)
        if self.use_cosine:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.get("T_max", 100)
            )
        else:
            self.scheduler = None

        # AMP
        self.use_amp = config.get("use_amp", True)
        self.scaler = GradScaler(enabled=self.use_amp)

        # 早停
        self.patience = config.get("early_stop_patience", 15)
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.best_model_state = None

        # 训练记录
        self.history = {"train_loss": [], "val_loss": [], "val_metric": [], "lr": []}

    def _compute_loss(self, outputs, batch):
        """通用损失计算。"""
        if hasattr(self.model, 'compute_loss'):
            return self.model.compute_loss(outputs, batch)
        # 分类任务兼容：model返回 {"logits": ...}
        logits = outputs.get("logits")
        labels = batch.get("label")
        if logits is not None and labels is not None:
            return self.criterion(logits, labels)
        raise ValueError("模型未实现 compute_loss 方法，且无法自动推断损失。")

    def _get_metrics(self, outputs, batch):
        """通用指标计算。"""
        if hasattr(self.model, 'get_metrics'):
            return self.model.get_metrics(outputs, batch)
        # 分类任务兼容
        logits = outputs.get("logits")
        labels = batch.get("label")
        if logits is not None and labels is not None:
            preds = logits.argmax(dim=1)
            acc = (preds == labels).float().mean().item()
            return {"accuracy": acc}
        return {}

    def train_epoch(self, train_loader):
        """训练一个epoch。"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc="Training", leave=False)
        for batch in pbar:
            # 数据移至设备
            data_dict = self._batch_to_device(batch)

            self.optimizer.zero_grad()

            # 前向传播（支持AMP）
            with autocast(enabled=self.use_amp):
                outputs = self.model(data_dict)
                loss = self._compute_loss(outputs, data_dict)

            # 反向传播（支持AMP）
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def validate(self, val_loader):
        """验证一个epoch。"""
        self.model.eval()
        total_loss = 0.0
        metric_sum = 0.0
        num_batches = 0

        for batch in tqdm(val_loader, desc="Validation", leave=False):
            data_dict = self._batch_to_device(batch)

            with autocast(enabled=self.use_amp):
                outputs = self.model(data_dict)
                loss = self._compute_loss(outputs, data_dict)

            total_loss += loss.item()
            num_batches += 1

            # 取第一个指标作为主要验证指标
            metrics = self._get_metrics(outputs, data_dict)
            if metrics:
                primary_metric = list(metrics.values())[0]
                metric_sum += primary_metric

        avg_loss = total_loss / max(num_batches, 1)
        avg_metric = metric_sum / max(num_batches, 1)

        return avg_loss, avg_metric

    def train(self, train_loader, val_loader, num_epochs=None):
        """完整训练流程，含早停和模型保存。"""
        if num_epochs is None:
            num_epochs = self.config.get("epochs", 100)

        print(f"开始训练, 共 {num_epochs} 个epoch")
        print(f"使用AMP: {self.use_amp}, 余弦退火: {self.use_cosine}, 早停patience: {self.patience}")

        for epoch in range(num_epochs):
            # 对OGM模型设置当前epoch
            if hasattr(self.model, 'set_epoch'):
                self.model.set_epoch(epoch)

            # 训练
            train_loss = self.train_epoch(train_loader)

            # 验证
            val_loss, val_metric = self.validate(val_loader)

            # 学习率更新
            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                self.scheduler.step()

            # 记录
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_metric"].append(val_metric)
            self.history["lr"].append(current_lr)

            # 打印
            print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Metric: {val_metric:.4f} | "
                  f"LR: {current_lr:.2e}")

            # 早停检查
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"早停触发! {self.patience}个epoch验证损失未改善。")
                    break

        # 恢复最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("已恢复最佳模型权重。")

        return self.history

    def _batch_to_device(self, batch):
        """将batch中的所有张量移至设备。"""
        result = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.to(self.device)
            elif isinstance(value, dict):
                result[key] = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in value.items()
                }
            else:
                result[key] = value
        return result
