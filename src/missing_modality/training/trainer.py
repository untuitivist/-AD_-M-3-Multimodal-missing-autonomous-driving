"""统一训练器，支持多任务通用训练流程。"""
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm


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

        # AMP（仅在 CUDA 可用时启用）
        self.use_amp = config.get("use_amp", True) and torch.cuda.is_available()
        self.scaler = GradScaler(self.device.type, enabled=self.use_amp)

        # 早停
        self.patience = config.get("early_stop_patience", 15)
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
        self.best_model_state = None
        # 基于指标的早停（默认关闭，使用验证损失）
        self.early_stop_by_metric = config.get("early_stop_by_metric", False)
        self.best_val_metric = -float('inf')

        # 训练记录
        self.history = {"train_loss": [], "val_loss": [], "val_metric": [], "lr": []}

    def _compute_loss(self, outputs, batch):
        """通用损失计算。"""
        if hasattr(self.model, 'compute_loss'):
            loss = self.model.compute_loss(outputs, batch)
        else:
            # 兼容 model.forward 输出结构中 "logits" 或 "output" 两种键名
            logits = outputs.get("logits") or outputs.get("output")
            labels = batch.get("label")
            if logits is not None and labels is not None:
                # OPM valid_mask 过滤：只对至少保留一个模态的样本计算损失
                valid_mask = outputs.get("valid_mask")
                if valid_mask is not None:
                    logits = logits[valid_mask]
                    labels = labels[valid_mask]
                    if logits.shape[0] == 0:
                        # 所有样本都被丢弃，返回0损失
                        return logits.sum() * 0.0
                loss = self.criterion(logits, labels)
            else:
                raise ValueError("模型未实现 compute_loss 方法，且无法自动推断损失。")

        # NaN/Inf 检测：跳过异常 batch，返回零损失保持梯度流
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  [WARN] loss={loss.item()}, 跳过此batch")
            # 从模型输出中找任意可求导张量，乘0产生零梯度
            for val in outputs.values():
                if isinstance(val, torch.Tensor) and val.requires_grad:
                    return val.sum() * 0.0
                if isinstance(val, dict):
                    for v in val.values():
                        if isinstance(v, torch.Tensor) and v.requires_grad:
                            return v.sum() * 0.0
            return torch.tensor(0.0, device=self.device, requires_grad=True)

        return loss

    def _get_metrics(self, outputs, batch):
        """通用指标计算。"""
        if hasattr(self.model, 'get_metrics'):
            return self.model.get_metrics(outputs, batch)
        # 兼容 model.forward 输出结构中 "logits" 或 "output" 两种键名
        logits = outputs.get("logits") or outputs.get("output")
        labels = batch.get("label")
        if logits is not None and labels is not None:
            # OPM valid_mask 过滤
            valid_mask = outputs.get("valid_mask")
            if valid_mask is not None:
                logits = logits[valid_mask]
                labels = labels[valid_mask]
                if logits.shape[0] == 0:
                    return {"accuracy": 0.0}
            preds = logits.argmax(dim=1)
            acc = (preds == labels).float().mean().item()
            return {"accuracy": acc}
        return {}

    def train_epoch(self, train_loader):
        """训练一个epoch。"""
        if len(train_loader) == 0:
            raise ValueError("训练 DataLoader 为空，请检查数据集路径和配置。")
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc="Training", leave=False)
        for batch in pbar:
            # 数据移至设备
            data_dict = self._batch_to_device(batch)

            self.optimizer.zero_grad()

            # 前向传播（支持AMP）
            with autocast(self.device.type, enabled=self.use_amp):
                outputs = self.model(data_dict)
                loss = self._compute_loss(outputs, data_dict)

            # 反向传播（支持AMP）
            self.scaler.scale(loss).backward()

            # OGM 梯度缩放 + 梯度裁剪：只调用一次 unscale_
            model_ref = self.model.module if hasattr(self.model, 'module') else self.model
            coeffs = None
            if hasattr(model_ref, 'modulation') and hasattr(model_ref.modulation, 'get_coeffs'):
                coeffs = model_ref.modulation.get_coeffs()

            clip_value = self.config.get("grad_clip_norm", 5.0)
            needs_unscale = (coeffs is not None) or (clip_value > 0)
            if needs_unscale:
                self.scaler.unscale_(self.optimizer)

            # OGM 梯度缩放：在 backward() 之后、step() 之前插入
            # 对编码器的所有参数生效（不再限于 Conv2d weight，以覆盖 LiDAR/RADAR 的 Linear 层）
            # 使用 model_ref 确保 DataParallel 包装下也能正确匹配参数名
            if coeffs is not None:
                for name, param in model_ref.named_parameters():
                    layer_name = name.split('.')[0]
                    for mod_name, coeff_val in coeffs.items():
                        if f'{mod_name}_encoder' in layer_name and param.grad is not None:
                            param.grad *= coeff_val

            # 梯度裁剪：防止梯度爆炸
            if clip_value > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_value)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            cur_loss = loss.item()
            total_loss += cur_loss
            num_batches += 1

            # 释放中间张量，避免GPU内存累积
            del outputs, loss, data_dict

            # 每16个batch清理一次GPU缓存，防止碎片化累积
            if num_batches % 16 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

            pbar.set_postfix({"loss": f"{cur_loss:.4f}"})

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def validate(self, val_loader):
        """验证一个epoch。"""
        if len(val_loader) == 0:
            raise ValueError("验证 DataLoader 为空，请检查数据集路径和配置。")
        self.model.eval()
        total_loss = 0.0
        metric_sums = {}
        num_batches = 0

        for batch in tqdm(val_loader, desc="Validation", leave=False):
            data_dict = self._batch_to_device(batch)

            with autocast(self.device.type, enabled=self.use_amp):
                outputs = self.model(data_dict)
                loss = self._compute_loss(outputs, data_dict)

            total_loss += loss.item()
            num_batches += 1

            # 汇总所有指标
            metrics = self._get_metrics(outputs, data_dict)
            for k, v in metrics.items():
                metric_sums[k] = metric_sums.get(k, 0.0) + v

            # 释放中间张量
            del outputs, loss, data_dict

        avg_loss = total_loss / max(num_batches, 1)
        # 对所有指标取平均（修正：之前返回了原始累加值，导致日志和 history 中数值偏大）
        metric_avgs = {k: v / max(num_batches, 1) for k, v in metric_sums.items()}
        # 使用第一个指标作为主要验证指标（兼容早期停止逻辑）
        primary_metric = list(metric_avgs.values())[0] if metric_avgs else 0.0

        return avg_loss, primary_metric, metric_avgs

    def train(self, train_loader, val_loader, num_epochs=None):
        """完整训练流程，含早停和模型保存。"""
        if num_epochs is None:
            num_epochs = self.config.get("epochs", 100)

        print(f"开始训练, 共 {num_epochs} 个epoch")
        print(f"使用AMP: {self.use_amp}, 余弦退火: {self.use_cosine}, 早停patience: {self.patience}")

        for epoch in range(num_epochs):
            # 对OGM模型设置当前epoch（支持DataParallel包装）
            model_ref = self.model.module if hasattr(self.model, 'module') else self.model
            if hasattr(model_ref, 'set_epoch'):
                model_ref.set_epoch(epoch)

            # 训练
            train_loss = self.train_epoch(train_loader)

            # 验证
            val_loss, val_primary_metric, val_all_metrics = self.validate(val_loader)

            # 每epoch后清理GPU缓存，防止内存累积
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 学习率更新
            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler is not None:
                self.scheduler.step()

            # 记录
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_metric"].append(val_primary_metric)
            self.history["lr"].append(current_lr)
            # 存储所有验证指标
            if "val_all_metrics" not in self.history:
                self.history["val_all_metrics"] = []
            self.history["val_all_metrics"].append(val_all_metrics)

            # 打印
            metric_str = ", ".join(f"{k}={v:.4f}" for k, v in val_all_metrics.items())
            print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Metrics: {{{metric_str}}} | "
                  f"LR: {current_lr:.2e}")

            # 早停检查
            if self.early_stop_by_metric:
                # 基于验证指标（最大化，如 accuracy）
                improved = val_primary_metric > self.best_val_metric
            else:
                # 基于验证损失（最小化）
                improved = val_loss < self.best_val_loss

            if improved:
                if self.early_stop_by_metric:
                    self.best_val_metric = val_primary_metric
                else:
                    self.best_val_loss = val_loss
                self.best_epoch = epoch + 1
                self.best_model_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    metric_name = "验证指标" if self.early_stop_by_metric else "验证损失"
                    print(f"早停触发! {self.patience}个epoch{metric_name}未改善。")
                    break

        # 恢复最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("已恢复最佳模型权重。")
            # 释放 CPU 端模型副本（~500MB），避免内存累积
            del self.best_model_state
            self.best_model_state = None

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
