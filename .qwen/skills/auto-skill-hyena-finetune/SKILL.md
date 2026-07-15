---
name: hyena-finetune
description: HyenaDNA模型微调的完整流程，包含独立脚本和项目原始代码两种方式
source: auto-skill
extracted_at: '2026-07-14T04:12:27.310Z'
---

# HyenaDNA 模型微调流程

## 概述
本技能描述了在 HyenaDNA 项目中进行模型微调的完整流程，包含两种方式：
1. **项目原始代码** (`python -m train`) - 使用 PyTorch Lightning + Hydra
2. **独立脚本** (`train_finetune.py`) - 无需 flash_attn 依赖

---

## 方式一：项目原始代码 (PyTorch Lightning + Hydra)

### 环境要求
- PyTorch Lightning 2.0+
- hydra-core
- timm
- flash_attn 兼容层 (项目已包含)

### 核心兼容性问题修复

#### 1. PyTorch Lightning v2.0 API 变更
`training_epoch_end` 方法已移除，需要修改 `train.py`:

```python
# 旧版 (PyTorch Lightning 1.x)
def training_epoch_end(self, outputs):
    super().training_epoch_end(outputs)

# 新版 (PyTorch Lightning 2.0+)
def on_train_epoch_end(self):
    pass  # torchmetrics 会自动处理
```

同样需要修改:
- `validation_epoch_end` → `on_validation_epoch_end`
- `test_epoch_end` → `on_test_epoch_end`

#### 2. 模型维度配置
预训练模型 `hyenadna-tiny-1k-seqlen-d256` 使用 `d_model=256, d_inner=1024`，但默认配置是 `d_model=128`。必须通过命令行指定：

```bash
python -m train \
    model.d_model=256 \
    model.d_inner=1024 \
    ...
```

#### 3. 缺少 timm 依赖
```bash
pip install timm
```

### 完整运行命令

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

### 关键参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| model.d_model | 必须匹配预训练模型 | 256 |
| model.d_inner | 必须匹配预训练模型 | 1024 |
| model.layer.l_max | 序列长度上限 | 1026 |
| dataset.max_length | 数据集序列长度 | 500 |
| train.global_batch_size | 全局批大小 | 128 |

---

## 方式二：独立脚本 (无需 flash_attn)

### 1. flash_attn 依赖问题
官方训练脚本依赖 flash_attn，但该库需要编译安装，在某些环境可能失败。

**解决方案**: 使用 `standalone_hyenadna.py` 中的独立模型实现：
```python
from standalone_hyenadna import HyenaDNAModel
```

### 2. Tokenizer 兼容性问题
新版 transformers 库中 `add_special_tokens` 参数会与方法名冲突。

**解决方案**: 使用修复后的 `src/dataloaders/datasets/hg38_char_tokenizer.py`，该版本：
- 在 `__init__` 中处理 `add_special_tokens` 参数
- 实现了 `get_vocab()` 方法满足新版 transformers 要求

### 3. 预训练权重加载
torch 2.6+ 默认 `weights_only=True`，需要显式设置。

**解决方案**:
```python
checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
```

## 完整训练脚本模板

```python
#!/usr/bin/env python
"""HyenaDNA 独立微调脚本"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from standalone_hyenadna import HyenaDNAModel
from src.dataloaders.datasets.hg38_char_tokenizer import CharacterTokenizer
from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset


class SequenceClassifier(nn.Module):
    """分类头：Mean Pooling + Linear"""
    def __init__(self, backbone, d_model, n_classes, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes)
        )
    
    def forward(self, input_ids):
        hidden_states = self.backbone(input_ids)
        pooled = hidden_states.mean(dim=1)
        return self.classifier(pooled)


def load_pretrained_weights(model, checkpoint_path, device='cuda'):
    """加载预训练权重，处理 state_dict 格式差异"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['state_dict']
    
    model_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith('model.'):
            key = key[6:]  # 移除前缀
        if 'backbone' in key or 'embeddings' in key or 'layers' in key:
            model_state_dict[key] = value
    
    model.load_state_dict(model_state_dict, strict=False)
    return model


def main():
    # 配置
    config = {
        'd_model': 256,
        'n_layer': 2,
        'd_inner': 1024,
        'vocab_size': 16,  # 必须匹配预训练模型
        'layer': {
            '_name_': 'hyena',
            'emb_dim': 5,
            'filter_order': 64,
            'l_max': 1026,
            'modulate': True,
            'w': 10,
        },
        'max_epochs': 50,
        'batch_size': 64,
        'lr': 6e-4,
        'max_length': 500,
    }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Tokenizer
    tokenizer = CharacterTokenizer(
        characters=['A', 'C', 'G', 'T', 'N'],
        model_max_length=config['max_length'] + 2,
        padding_side='left',
    )
    
    # 数据集
    train_dataset = GenomicBenchmarkDataset(...)
    val_dataset = GenomicBenchmarkDataset(...)
    
    # 模型
    backbone = HyenaDNAModel(
        d_model=config['d_model'],
        n_layer=config['n_layer'],
        d_inner=config['d_inner'],
        vocab_size=config['vocab_size'],
        layer=config['layer'],
        use_head=False,
    )
    backbone = load_pretrained_weights(backbone, pretrained_path, device)
    
    model = SequenceClassifier(backbone, config['d_model'], n_classes=2).to(device)
    
    # 训练
    optimizer = AdamW(model.parameters(), lr=config['lr'], weight_decay=0.1)
    scheduler = CosineAnnealingLR(optimizer, T_max=len(train_loader) * config['max_epochs'])
    
    for epoch in range(1, config['max_epochs'] + 1):
        # 训练循环...
        optimizer.step()
        scheduler.step()
```

## 关键参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| vocab_size | 必须与预训练模型匹配 | 16 |
| l_max | 序列长度上限 | 1026 |
| lr | 学习率 | 6e-4 |
| weight_decay | 权重衰减 | 0.1 |
| batch_size | 批大小 | 64 |

## 常见问题

### Q: 模型加载时 shape mismatch
确保 `vocab_size` 设置正确。预训练模型使用 vocab_size=16（包含 padding）。

### Q: 训练集准确率100%但验证集下降
典型的过拟合。解决方案：
- 使用早停 (Early Stopping)
- 增加 dropout
- 使用数据增强 (rc_aug=True)

### Q: GenomicBenchmarks 数据下载失败
网络问题可能导致下载失败。可以手动下载或重试。数据会缓存在 `data/genomic_benchmark/` 目录。

## 存储优化

### 预训练 vs 微调数据
项目中存在两类数据：
- **预训练数据** (`data/hg38/`) - 约3.8G，仅用于从头训练模型
- **微调数据** (`data/genomic_benchmark/`) - 约36M，用于下游任务微调

**如果只做微调**，可以安全删除 `data/hg38/` 目录，节省约3.8G空间。

### 模型文件
`models/` 目录包含多个预训练模型：
- `hyenadna-tiny-1k-seqlen-d256/` - **微调使用此模型** (19M)
- `hyenadna-tiny-1k-seqlen/` - 不需要 (5.2M)
- `hyenadna-small-32k-seqlen/` - 不需要 (41M)

### 清理命令
```bash
# 仅保留微调所需文件
rm -rf data/hg38/
rm -rf models/hyenadna-small-32k-seqlen/
rm -rf models/hyenadna-tiny-1k-seqlen/
rm -rf outputs/  # 历史训练输出
```

### 代码路径适配
清理后需要将硬编码路径改为相对路径：

```python
from pathlib import Path

# 获取项目根目录
PROJECT_ROOT = Path(__file__).parent.resolve()

# 使用相对路径
data_path = str(PROJECT_ROOT / 'data' / 'genomic_benchmark')
pretrained_path = str(PROJECT_ROOT / 'models' / 'hyenadna-tiny-1k-seqlen-d256' / 'weights.ckpt')
output_dir = str(PROJECT_ROOT / 'checkpoints')
```

**清理后项目大小**: 从 ~4G 减少到 ~190M

## 相关文件
- `standalone_hyenadna.py` - 独立模型实现
- `src/dataloaders/datasets/hg38_char_tokenizer.py` - 修复后的 tokenizer
- `train_finetune.py` - 完整训练脚本
- `run_benchmark.py` - 多数据集基准测试