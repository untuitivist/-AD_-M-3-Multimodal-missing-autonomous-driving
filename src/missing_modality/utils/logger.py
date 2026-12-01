"""实验日志记录器：TensorBoard 日志、训练曲线绘制、结果保存。"""
import json
import os
from datetime import datetime

from torch.utils.tensorboard import SummaryWriter


class ExperimentLogger:
    """实验日志记录器。

    支持：
    - 文本日志 (txt)
    - JSON结果保存
    - TensorBoard可视化
    - matplotlib训练曲线图
    """

    def __init__(self, output_dir, experiment_name):
        self.output_dir = output_dir
        self.experiment_name = experiment_name
        os.makedirs(output_dir, exist_ok=True)

        self.log_path = os.path.join(output_dir, f"{experiment_name}_log.txt")
        self.results_path = os.path.join(output_dir, f"{experiment_name}_results.json")

        # TensorBoard
        tb_dir = os.path.join(output_dir, "tensorboard")
        self.tb_writer = SummaryWriter(log_dir=tb_dir)
        self._tb_step = 0

    def log(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"
        print(line)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save_config(self, config):
        path = os.path.join(self.output_dir, "config.json")
        with open(path, "w") as f:
            json.dump(config, f, indent=2)

    def save_results(self, results):
        with open(self.results_path, "w") as f:
            json.dump(results, f, indent=2)
        self.log(f"结果已保存至 {self.results_path}")

    def save_history_plot(self, history, task_type="classification"):
        """保存训练曲线图。需要matplotlib。"""
        try:
            import matplotlib.pyplot as plt
            epochs = range(1, len(history["train_loss"]) + 1)

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))

            # 损失曲线
            axes[0].plot(epochs, history["train_loss"], label="Train Loss")
            axes[0].plot(epochs, history["val_loss"], label="Val Loss")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Loss")
            axes[0].legend()
            axes[0].set_title(f"{self.experiment_name} - Loss")

            # 指标曲线（根据任务类型动态设置标签）
            metric_label = {
                "classification": "Accuracy",
                "detection": "Accuracy",
                "depth": "MAE/RMSE",
                "prediction": "ADE/FDE",
            }.get(task_type, "Metric")
            axes[1].plot(epochs, history["val_metric"], label=f"Val {metric_label}", color="green")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel(metric_label)
            axes[1].legend()
            axes[1].set_title(f"{self.experiment_name} - {metric_label}")

            save_path = os.path.join(self.output_dir, "training_curves.png")
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()
            self.log(f"训练曲线已保存至 {save_path}")
        except ImportError:
            self.log("matplotlib未安装，跳过绘图。")

    def log_epoch(self, epoch, train_loss, val_loss, val_metric, lr):
        """记录每个epoch的指标到TensorBoard和文本日志。"""
        self.tb_writer.add_scalar("Loss/Train", train_loss, epoch)
        self.tb_writer.add_scalar("Loss/Val", val_loss, epoch)
        self.tb_writer.add_scalar("Metric/Val", val_metric, epoch)
        self.tb_writer.add_scalar("LR", lr, epoch)
        self.tb_writer.flush()

    def log_test_result(self, scenario, metrics):
        """记录测试结果到TensorBoard。"""
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                self.tb_writer.add_scalar(f"Test/{scenario}/{k}", v, 0)
        self.tb_writer.flush()

    def close(self):
        """关闭TensorBoard writer。"""
        self.tb_writer.close()
