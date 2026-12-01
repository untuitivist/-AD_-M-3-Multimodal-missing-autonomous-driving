"""评估器：测试全模态和各单模态缺失场景下的性能。"""
import torch
import torch.nn as nn
from torch.amp import autocast
from tqdm import tqdm


class Evaluator:
    """评估器：测试全模态和各单模态缺失场景下的性能。"""

    def __init__(self, model, device, criterion=None, use_amp=True):
        self.model = model
        self.device = device
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.use_amp = use_amp and torch.cuda.is_available()

    def _compute_loss(self, outputs, batch):
        """通用损失计算。"""
        if hasattr(self.model, 'compute_loss'):
            return self.model.compute_loss(outputs, batch)
        logits = outputs.get("logits") or outputs.get("output")
        labels = batch.get("label")
        if logits is not None and labels is not None:
            # OPM valid_mask 过滤：与训练器保持一致
            valid_mask = outputs.get("valid_mask")
            if valid_mask is not None:
                logits = logits[valid_mask]
                labels = labels[valid_mask]
                if logits.shape[0] == 0:
                    return logits.sum() * 0.0
            return self.criterion(logits, labels)
        return torch.tensor(0.0, device=self.device)

    def _get_metrics(self, outputs, batch):
        """通用指标计算。"""
        if hasattr(self.model, 'get_metrics'):
            return self.model.get_metrics(outputs, batch)
        logits = outputs.get("logits") or outputs.get("output")
        labels = batch.get("label")
        if logits is not None and labels is not None:
            # OPM valid_mask 过滤：与 _compute_loss 保持一致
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

    @torch.no_grad()
    def evaluate(self, test_loader):
        """在测试集上评估。返回loss和指标。"""
        if len(test_loader) == 0:
            raise ValueError("测试 DataLoader 为空，请检查数据集路径和配置。")
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        metric_sums = {}

        for batch in tqdm(test_loader, desc="Testing"):
            data_dict = self._batch_to_device(batch)

            with autocast(self.device.type, enabled=self.use_amp):
                outputs = self.model(data_dict)
            loss = self._compute_loss(outputs, data_dict)

            total_loss += loss.item()
            num_batches += 1

            metrics = self._get_metrics(outputs, data_dict)
            for k, v in metrics.items():
                metric_sums[k] = metric_sums.get(k, 0.0) + v

        result = {
            "loss": total_loss / max(num_batches, 1),
        }
        for k, v in metric_sums.items():
            result[k] = v / max(num_batches, 1)
        return result

    def evaluate_all_scenarios(self, test_loader):
        """评估所有模态缺失场景。

        场景：
        - 全模态：camera + lidar + radar
        - 缺camera：lidar + radar
        - 缺lidar：camera + radar
        - 缺radar：camera + lidar

        返回各场景下的指标字典。
        """
        results = {}
        scenarios = {
            "full": None,
            "missing_camera": "camera",
            "missing_lidar": "lidar",
            "missing_radar": "radar",
        }

        for scenario_name, missing_mod in scenarios.items():
            scenario_results = self._evaluate_scenario(test_loader, missing_mod)
            results[scenario_name] = scenario_results

        return results

    @torch.no_grad()
    def _evaluate_scenario(self, test_loader, missing_modality):
        """在特定缺失模态场景下评估。"""
        self.model.eval()
        metric_sums = {}
        num_batches = 0

        for batch in test_loader:
            data_dict = {}
            for key in ["camera", "lidar", "radar"]:
                if key == missing_modality:
                    data_dict[key] = None
                elif key in batch:
                    data_dict[key] = batch[key].to(self.device) if isinstance(batch[key], torch.Tensor) else batch[key]

            # 保留其他字段
            for key in batch:
                if key not in ["camera", "lidar", "radar"]:
                    data_dict[key] = batch[key].to(self.device) if isinstance(batch[key], torch.Tensor) else batch[key]

            with autocast(self.device.type, enabled=self.use_amp):
                outputs = self.model(data_dict)
            metrics = self._get_metrics(outputs, data_dict)
            for k, v in metrics.items():
                metric_sums[k] = metric_sums.get(k, 0.0) + v
            num_batches += 1

            # 显式清理，避免内存累积
            del data_dict, outputs, metrics
            if num_batches % 8 == 0:
                torch.cuda.empty_cache()

        return {k: v / max(num_batches, 1) for k, v in metric_sums.items()}

    def _batch_to_device(self, batch):
        result = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.to(self.device)
            else:
                result[key] = value
        return result
