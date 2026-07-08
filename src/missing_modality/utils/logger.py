import json
import os
from datetime import datetime


class ExperimentLogger:
    """实验日志记录器。"""

    def __init__(self, output_dir, experiment_name):
        self.output_dir = output_dir
        self.experiment_name = experiment_name
        os.makedirs(output_dir, exist_ok=True)

        self.log_path = os.path.join(output_dir, f"{experiment_name}_log.txt")
        self.results_path = os.path.join(output_dir, f"{experiment_name}_results.json")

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

    def save_history_plot(self, history):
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

            # 准确率曲线
            axes[1].plot(epochs, history["val_metric"], label="Val Metric", color="green")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("Accuracy")
            axes[1].legend()
            axes[1].set_title(f"{self.experiment_name} - Accuracy")

            save_path = os.path.join(self.output_dir, "training_curves.png")
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()
            self.log(f"训练曲线已保存至 {save_path}")
        except ImportError:
            self.log("matplotlib未安装，跳过绘图。")
