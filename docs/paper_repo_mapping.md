# 论文与代码仓库对照说明

## 论文概览

| 论文 | 方法 | 对应实验 |
|------|------|---------|
| **arXiv 2310.03986** (Reza et al.) | Scale/Shift + Low-rank Adaptation | exp4 ScaleShift、exp5 AddLayer、exp6 AddMatrix |
| **arXiv 2501.17823 / TMLR 2025** (Reza et al.) | Cross-Modal Proxy Tokens + LoRA | 本仓库实现的内容，与 exp1~6 均无关 |

---

## Cross-Modal-Proxy-Tokens 仓库详解

`third-parties/Cross-Modal-Proxy-Tokens`

### 整体架构

```
config.py              ← 实验配置（Sacred + JSON，含 LoRA 参数、缺失模态配置）
models/
├── clip.py            ← CLIP Vision Transformer + AST 基座（含 missing_tokens 实现）
├── image_text_model.py ← ViTBertMMT（图像-文本多模态模型）
├── audio_video_model.py ← AudioVideoModelWithMT（音频-视频多模态模型）
└── unimodal.py        ← 单模态分类器（ViT/BERT/AST）
scripts/
├── train_image_text_model.py
├── train_audio_video_model.py
├── train_unimodal.py
├── test_image_text_model.py
├── test_audio_video_model.py
└── test_unimodal.py
dataset/               ← MMIMDB、Food101、AVE、KineticsSound、CREMAD
utils/
├── metric.py          ← Accuracy、Precision/Recall/F1 (micro + macro)
├── optimizers.py      ← AdamW / SGD，weight_decay 按参数维度分组
├── schedulers.py      ← PolyLR、WarmupPolyLR、WarmupCosineLR
└── utils.py           ← 种子固定、日志、FLOPs 计算等
```

### 核心方法实现细节

**Cross-Modal Proxy Tokens（CMPT）**

位置：[clip.py](https://github.com/CSIPlab/Cross-Modal-Proxy-Tokens/blob/fefc7a981adde3f99e2384b67b5628d48706df93/models/clip.py)

```
CLIPVisionTransformer 或 ASTModel 编码器前：
  1. 提取真实模态的 class token
  2. 在 token 序列末尾拼接可学习的 missing_tokens（nn.Parameter）
  3. 送入标准 Transformer 编码器
  4. 取出 missing_tokens 对应位置的输出作为 "估计token"
```

关键组件：
- `self.missing_tokens = nn.Parameter(torch.zeros(1, 1, hidden_size))` — 可学习的缺失令牌
- `enable_mt` 开关控制是否启用（默认 True）
- 缺失模态信息通过 `missing_type` 张量传入，决定哪些样本需要启用 proxy tokens

**LoRA 配置**

位置：[config.py](https://github.com/CSIPlab/Cross-Modal-Proxy-Tokens/blob/fefc7a981adde3f99e2384b67b5628d48706df93/config.py)

```python
r = 1                        # LoRA 秩
lora_alpha = 1              # 缩放参数
lora_dropout = 0.1
enable_lora = True
vit_target_modules = ["q_proj", "k_proj", "v_proj", "out_proj"]
bert_target_modules = ["query", "key", "value", "attention.output.dense"]
ast_target_modules = ["query", "key", "value", "attention.output.dense"]
```

通过 Hugging Face `peft` 库的 `LoraConfig` + `get_peft_model` 注入，非手工实现。

**多模态融合**

- **图像-文本**（[image_text_model.py](https://github.com/CSIPlab/Cross-Modal-Proxy-Tokens/blob/fefc7a981adde3f99e2384b67b5628d48706df93/models/image_text_model.py)）：
  - ViT 提取视觉 token + BERT 提取文本 token
  - 各自经过 LayerNorm 后拼接
  - 全连接层分类
  - 可选：alignment loss（MSE 对齐视觉/文本的 real_tokens 与 estimated_tokens）

- **音频-视频**（[audio_video_model.py](https://github.com/CSIPlab/Cross-Modal-Proxy-Tokens/blob/fefc7a981adde3f99e2384b67b5628d48706df93/models/audio_video_model.py)）：
  - CLIP ViT 提取视频特征 + AST 提取音频特征
  - 各自 LayerNorm 后拼接
  - 全连接层分类
  - 同样支持 alignment loss

**缺失模态模拟**

配置参数：
```python
missing_info = {
    'ratio': 0.5,          # 缺失比例
    'type': 'uniform',     # 缺失类型
    'both_ratio': 0.0,     # 双模态同时缺失比例
    'simulate_missing': True,
    'only_paired': False
}
```

通过 `missing_type` 张量（每个样本的模态可用性标记）控制 DataLoader 的返回。

**训练配置**

- 优化器：AdamW（betas=0.9/0.999, eps=1e-8）
- 学习率调度：WarmupPolyLR（power=0.9, warmup=linear）
- 混合精度：AMP（GradScaler）
- 早停：未实现
- 评估指标：Accuracy、F1-micro、F1-macro

### 与我们的关键差异

| 维度 | Cross-Modal-Proxy-Tokens | 我们的 exp4/5/6 |
|------|--------------------------|-----------------|
| 处理缺失方式 | 可学习 token 近似缺失模态特征 | Scale/Shift/Add 调制现有特征 |
| 微调方式 | LoRA（冻结基座，只训练 adapter） | 全参数微调 |
| 基座模型 | ViT/BERT/AST（预训练） | Camera/Lidar/Radar 编码器（训练） |
| 缺失信号 | missing_type 张量显式传入 | 缺失处补零 + 互调制 |
| 辅助损失 | alignment loss（MSE） | 无 |

---

## 关系总结

```
Reza et al. 研究组
├── arXiv 2310.03986 ──→ Scale/Shift + LoRA ──→ exp4/5/6 理论来源（无公开代码）
└── arXiv 2501.17823 ──→ CMPT + LoRA ──→ third-parties/Cross-Modal-Proxy-Tokens（独立方法）
```
