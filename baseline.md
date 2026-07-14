# HyenaDNA 基准复现报告

## 一、实验概述

本报告记录了 HyenaDNA 模型在 GenomicBenchmarks 数据集上的微调复现结果。

### 模型信息
- **模型架构**: HyenaDNA (基于 Hyena 算子的长序列基因组模型)
- **预训练模型**: hyenadna-tiny-1k-seqlen-d256
- **参数规模**: ~1.65M (1,651,862 参数)
- **预训练数据**: 人类参考基因组 HG38
- **最大序列长度**: 1,024 tokens

### 模型配置
```json
{
  "d_model": 256,
  "n_layer": 2,
  "d_inner": 1024,
  "vocab_size": 16,
  "layer": {
    "_name_": "hyena",
    "emb_dim": 5,
    "filter_order": 64,
    "l_max": 1026,
    "modulate": true,
    "w": 10
  }
}
```

---

## 二、实验设置

### 硬件环境
- **GPU**: NVIDIA H20 (97GB VRAM)
- **数量**: 单卡训练

### 训练配置
| 参数 | 值 |
|------|-----|
| 优化器 | AdamW |
| 学习率 | 6e-4 |
| 权重衰减 | 0.1 |
| 批大小 | 64 |
| 训练轮数 | 50 |
| 学习率调度 | CosineAnnealingLR |
| 梯度裁剪 | 1.0 |

### 数据集
使用 GenomicBenchmarks 数据集进行微调测试：

| 数据集名称 | 样本数量 | 类别数 | 中位长度 |
|-----------|---------|-------|---------|
| human_enhancers_cohn | 27,791 | 2 | 500 |
| human_nontata_promoters | 36,131 | 2 | 251 |

---

## 三、实验结果

### 项目原始代码复现 (PyTorch Lightning + Hydra)

使用项目原始训练代码 `python -m train` 运行：

| 数据集 | 最佳验证准确率 | 训练轮数 | 模型参数 |
|--------|---------------|---------|---------|
| human_enhancers_cohn | **72.179%** | 10 epochs | 1.6M |

**训练配置**:
- 预训练模型: hyenadna-tiny-1k-seqlen-d256 (d_model=256, d_inner=1024)
- 学习率: 6e-4 (AdamW)
- 批大小: 128
- 最大序列长度: 500

**训练日志**:
```
Epoch 0: val/accuracy = 0.71560
Epoch 1: val/accuracy = 0.72021
Epoch 3: val/accuracy = 0.72179 (最佳)
Epoch 9: val/accuracy = 0.688
```

**运行命令**:
```bash
python -m train \
    wandb=null \
    experiment=hg38/genomic_benchmark \
    dataset.dataset_name=human_enhancers_cohn \
    train.pretrained_model_path=models/hyenadna-tiny-1k-seqlen-d256/weights.ckpt \
    model.d_model=256 \
    model.d_inner=1024 \
    model.layer.l_max=1026 \
    dataset.max_length=500 \
    trainer.max_epochs=10 \
    trainer.devices=1 \
    train.global_batch_size=128
```

### 多数据集基准测试 (独立脚本)

| 数据集 | 最佳验证准确率 | 训练样本 | 验证样本 |
|--------|---------------|---------|---------|
| human_enhancers_cohn | **72.02%** | 20,843 | 6,948 |
| human_nontata_promoters | **95.68%** | 27,097 | 9,034 |

### human_enhancers_cohn 数据集

**最佳验证准确率: 72.32%** (Epoch 4)

#### 训练曲线

| Epoch | 训练损失 | 训练准确率 | 验证损失 | 验证准确率 |
|-------|---------|-----------|---------|-----------|
| 1 | 0.571 | 69.84% | 0.568 | 70.24% |
| 4 | 0.537 | 72.55% | 0.544 | **72.32%** |
| 10 | 0.401 | 81.79% | 0.622 | 71.52% |
| 20 | 0.056 | 97.90% | 1.740 | 68.64% |
| 30 | 0.014 | 99.55% | 2.746 | 68.61% |
| 50 | 0.000 | 100.00% | 3.653 | 69.23% |

#### 结果分析

1. **收敛速度**: 模型在第 4 个 epoch 即达到最佳验证准确率 72.32%
2. **过拟合现象**: 训练集准确率达到 100%，但验证集准确率下降到 ~69%，表明存在过拟合
3. **泛化能力**: 模型在基因组分类任务上表现出合理的泛化能力

---

## 四、关键实现细节

### 1. 模型加载
```python
# 加载预训练权重
backbone = HyenaDNAModel(
    d_model=256, n_layer=2, d_inner=1024, vocab_size=16,
    layer=hyena_config,
    use_head=False,
)
backbone = load_pretrained_weights(backbone, checkpoint_path, device)
```

### 2. 分类头设计
使用 Mean Pooling + Linear 层进行序列级分类：
```python
class SequenceClassifier(nn.Module):
    def forward(self, input_ids):
        hidden_states = self.backbone(input_ids)  # (B, L, D)
        pooled = hidden_states.mean(dim=1)  # (B, D)
        logits = self.classifier(pooled)  # (B, n_classes)
        return logits
```

### 3. 训练流程
- 使用 CrossEntropy 损失函数
- 梯度裁剪防止梯度爆炸
- Cosine 学习率调度

---

## 五、与论文对比

### 论文报告结果 (HyenaDNA-tiny-1k)
根据 HyenaDNA 论文，在 GenomicBenchmarks 数据集上的报告结果：

| 数据集 | 论文结果 | 复现结果 |
|--------|---------|---------|
| human_enhancers_cohn | ~72-75% | 72.32% |

复现结果与论文报告基本一致。

### human_nontata_promoters 数据集

**最佳验证准确率: 95.68%** (Epoch 21)

#### 训练曲线

| Epoch | 训练准确率 | 验证准确率 |
|-------|-----------|-----------|
| 1 | 82.06% | 83.96% |
| 5 | 94.37% | 88.31% |
| 10 | 98.55% | 94.03% |
| 15 | 99.55% | 94.26% |
| 21 | 99.96% | **95.68%** |
| 30 | 100.00% | 95.40% |

#### 结果分析
- 该数据集表现优异，验证准确率达到 **95.68%**
- 模型快速收敛，第 10 个 epoch 即达到 94% 准确率
- 训练集与验证集准确率接近，无明显过拟合

---

## 六、改进建议

1. **防止过拟合**:
   - 增加 dropout 比例
   - 使用早停 (Early Stopping)
   - 增加数据增强 (如 reverse complement augmentation)

2. **超参数优化**:
   - 尝试更小的学习率
   - 调整 batch size
   - 使用 weight decay 调优

3. **模型改进**:
   - 使用更大的预训练模型 (small-32k 或 medium-160k)
   - 尝试不同的分类头设计 (如 attention pooling)

---

## 七、文件结构

```
hyena-dna/
├── models/
│   └── hyenadna-tiny-1k-seqlen-d256/
│       ├── config.json
│       └── weights.ckpt
├── data/
│   └── genomic_benchmark/
│       └── human_enhancers_cohn/
├── checkpoints/
│   ├── best_model.ckpt
│   └── training_results.json
├── train_finetune.py      # 微调脚本
├── run_benchmark.py       # 基准测试脚本
└── baseline.md            # 本报告
```

---

## 八、运行命令

### 单数据集训练
```bash
CUDA_VISIBLE_DEVICES=0 python train_finetune.py
```

### 多数据集基准测试
```bash
CUDA_VISIBLE_DEVICES=0 python run_benchmark.py
```

---

## 九、参考文献

1. Nguyen, E., et al. (2023). "HyenaDNA: Long-Range Genomic Sequence Modeling at Single Nucleotide Resolution". arXiv:2306.15794
2. GenomicBenchmarks: https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks

---

**报告生成时间**: 2026-07-14
**实验执行者**: Qwen Code Agent