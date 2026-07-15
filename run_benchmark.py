#!/usr/bin/env python
"""
HyenaDNA Benchmark Script (Enhanced v3) — 稳健微调
===============================================
在 v2 基础上新增：
  - Focal Loss 聚焦困难样本
  - EMA 指数移动平均模型权重
  - TTA 测试时数据增强
  - SGDR 两阶段余弦退火
"""

import os
import sys
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, CosineAnnealingWarmRestarts
from torch.cuda.amp import GradScaler
from torch.cuda.amp import autocast as amp_autocast
from tqdm import tqdm
import numpy as np
from pathlib import Path
import time
import copy
import random

from standalone_hyenadna import HyenaDNAModel
from src.dataloaders.datasets.hg38_char_tokenizer import CharacterTokenizer
from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset, string_reverse_complement

# Turn on TensorFloat32 for speed
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ============================================================================
# Model components (same as train_finetune.py)
# ============================================================================

class AttentionPooling(nn.Module):
    """Learnable attention-based pooling."""
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.attention.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, hidden_states, mask=None):
        scores = self.attention(hidden_states)
        if mask is not None:
            mask = mask.unsqueeze(-1).float()
            scores = scores.masked_fill(~mask.bool(), -1e9)
        attn_weights = F.softmax(scores, dim=1)
        pooled = (hidden_states * attn_weights).sum(dim=1)
        return pooled


class SequenceClassifier(nn.Module):
    """Classification head with attention pooling and layer-wise LR support."""
    def __init__(self, backbone, d_model, n_classes, dropout=0.2, backbone_lr_mult=0.1):
        super().__init__()
        self.backbone = backbone
        self.backbone_lr_mult = backbone_lr_mult
        self.attention_pool = AttentionPooling(d_model, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, n_classes),
        )
        self._init_head()

    def _init_head(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input_ids, attention_mask=None):
        hidden_states = self.backbone(input_ids)
        pooled = self.attention_pool(hidden_states, mask=attention_mask)
        logits = self.classifier(pooled)
        return logits


# ============================================================================
# Focal Loss
# ============================================================================
class FocalLoss(nn.Module):
    """Focal Loss — 聚焦困难样本"""
    def __init__(self, gamma=2.0, alpha=None, reduction='mean', label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_loss)
        focal_weight = (1 - pt) ** self.gamma
        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                alpha_t = self.alpha
            else:
                alpha_t = self.alpha.gather(0, targets)
            focal_weight = focal_weight * alpha_t
        loss = focal_weight * ce_loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


# ============================================================================
# EMA — 指数移动平均
# ============================================================================
class EMA:
    """Exponential Moving Average of model weights."""
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()

    def update(self):
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.shadow[name] = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]

    def apply_shadow(self):
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.backup[name] = param.data.clone().detach()
                    param.data.copy_(self.shadow[name])

    def restore(self):
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self):
        return {name: self.shadow[name].clone() for name in self.shadow}

    def load_state_dict(self, state_dict):
        self.shadow = {name: state_dict[name].clone() for name in state_dict}


# ============================================================================
# TTA — 测试时数据增强
# ============================================================================
def tta_predict(model, input_ids, device, n_tta=5, shift_max=10):
    """Test Time Augmentation with multiple views."""
    model.eval()
    batch_mode = input_ids.dim() == 2
    if not batch_mode:
        input_ids = input_ids.unsqueeze(0)
    B, L = input_ids.shape
    all_logits = []
    with torch.no_grad():
        for _ in range(n_tta):
            x = input_ids.clone()
            aug_type = random.randint(0, 3)
            if aug_type == 0:
                pass
            elif aug_type == 1:
                x = torch.flip(x, dims=[1])
            elif aug_type == 2:
                shift = random.randint(1, min(shift_max, L // 4))
                x = torch.cat([torch.full((B, shift), 4, dtype=x.dtype, device=x.device), x[:, :-shift]], dim=1)
            elif aug_type == 3:
                shift = random.randint(1, min(shift_max, L // 4))
                x = torch.cat([x[:, shift:], torch.full((B, shift), 4, dtype=x.dtype, device=x.device)], dim=1)
            logits = model(x, attention_mask=None)
            all_logits.append(logits)
    if n_tta <= 0:
        # 不使用 TTA，直接返回原始预测
        logits = model(input_ids, attention_mask=None)
        if not batch_mode:
            logits = logits.squeeze(0)
        return logits

    avg_logits = torch.stack(all_logits, dim=0).mean(dim=0)
    if not batch_mode:
        avg_logits = avg_logits.squeeze(0)
    return avg_logits


# ============================================================================
# Early Stopping
# ============================================================================
class EarlyStopping:
    """Early stopping with patience."""
    def __init__(self, patience=5, min_delta=0.001, mode='max', verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = -float('inf') if mode == 'max' else float('inf')
        self.early_stop = False
        self.best_state_dict = None
        self.compare = (lambda a, b: a > b + min_delta) if mode == 'max' else (lambda a, b: a < b - min_delta)

    def __call__(self, current_score, model):
        if self.compare(current_score, self.best_score):
            self.best_score = current_score
            self.counter = 0
            self.best_state_dict = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def load_best_state(self, model):
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)


def load_pretrained_weights(model, checkpoint_path, device='cuda'):
    """Load pretrained weights from checkpoint file."""
    print(f"  Loading pretrained weights from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    model_state_dict = {}
    skipped_keys = []
    loaded_smart = []
    for key, value in state_dict.items():
        new_key = key
        if new_key.startswith('model.'):
            new_key = new_key[6:]
        
        if new_key in model.state_dict():
            if model.state_dict()[new_key].shape == value.shape:
                model_state_dict[new_key] = value
            else:
                model_shape = model.state_dict()[new_key].shape
                if 'word_embeddings.weight' in new_key and len(model_shape) == 2 and len(value.shape) == 2:
                    min_vocab = min(model_shape[0], value.shape[0])
                    if value.shape[0] > model_shape[0]:
                        model_state_dict[new_key] = value[:model_shape[0], :]
                        loaded_smart.append(f"{new_key}: truncated vocab from {value.shape[0]} to {model_shape[0]}")
                    else:
                        padded = torch.zeros(model_shape)
                        padded[:value.shape[0], :] = value
                        model_state_dict[new_key] = padded
                        loaded_smart.append(f"{new_key}: padded vocab from {value.shape[0]} to {model_shape[0]}")
                elif 'pos_emb' in new_key and len(model_shape) == 3 and len(value.shape) == 3:
                    if value.shape[1] >= model_shape[1]:
                        model_state_dict[new_key] = value[:, :model_shape[1], :]
                        loaded_smart.append(f"{new_key}: truncated pos_emb from {value.shape[1]} to {model_shape[1]}")
                    else:
                        padded = torch.zeros(model_shape)
                        padded[:, :value.shape[1], :] = value
                        model_state_dict[new_key] = padded
                        loaded_smart.append(f"{new_key}: padded pos_emb from {value.shape[1]} to {model_shape[1]}")
                else:
                    skipped_keys.append(f"{new_key} (shape mismatch)")
        else:
            skipped_keys.append(f"{new_key} (not found)")

    missing, unexpected = model.load_state_dict(model_state_dict, strict=False)
    print(f"  Loaded weights. Loaded: {len(model_state_dict)}, Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    if len(loaded_smart) > 0:
        print(f"  Smart-loaded ({len(loaded_smart)}):")
        for s in loaded_smart:
            print(f"    {s}")
    if len(skipped_keys) > 0:
        print(f"  Skipped keys: {len(skipped_keys)}")
    return model


def train_epoch(model, dataloader, optimizer, scheduler, device, label_smoothing=0.1, 
                use_amp=True, scaler=None, gradient_accumulation_steps=1,
                focal_gamma=0.0, ema_model=None):
    """Train for one epoch with Focal Loss and EMA support."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    if focal_gamma > 0:
        loss_fn = FocalLoss(gamma=focal_gamma, label_smoothing=label_smoothing)
    else:
        loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    optimizer.zero_grad()

    for batch_idx, (seq_ids, targets) in enumerate(dataloader):
        seq_ids = seq_ids.to(device, non_blocking=True)
        targets = targets.squeeze().to(device, non_blocking=True)

        if use_amp and scaler is not None:
            with amp_autocast():
                logits = model(seq_ids)
                loss = loss_fn(logits, targets)
                loss = loss / gradient_accumulation_steps
        else:
            logits = model(seq_ids)
            loss = loss_fn(logits, targets)
            loss = loss / gradient_accumulation_steps

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            if use_amp and scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad()
            if ema_model is not None:
                ema_model.update()
            if scheduler is not None:
                scheduler.step()

        total_loss += loss.item() * gradient_accumulation_steps
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

    return total_loss / len(dataloader), correct / total


def evaluate(model, dataloader, device, use_amp=True, use_tta=False, n_tta=5):
    """Evaluate model with optional TTA."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    loss_fn = nn.CrossEntropyLoss()

    with torch.no_grad():
        for seq_ids, targets in dataloader:
            seq_ids = seq_ids.to(device, non_blocking=True)
            targets = targets.squeeze().to(device, non_blocking=True)

            if use_tta:
                logits = tta_predict(model, seq_ids, device, n_tta=n_tta)
            elif use_amp:
                with amp_autocast():
                    logits = model(seq_ids)
            else:
                logits = model(seq_ids)

            loss = loss_fn(logits, targets)
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

    return total_loss / len(dataloader), correct / total


# Datasets to test
DATASETS = [
    {'name': 'human_enhancers_cohn', 'max_length': 500, 'classes': 2},
    {'name': 'human_nontata_promoters', 'max_length': 300, 'classes': 2},
]


def run_dataset(dataset_info, pretrained_path, data_path, output_dir, device):
    """Run training on a single dataset with enhanced configuration."""
    dataset_name = dataset_info['name']
    max_length = dataset_info['max_length']

    print(f"\n{'=' * 60}")
    print(f"Dataset: {dataset_name}")
    print(f"Max Length: {max_length}")
    print(f"{'=' * 60}\n")

    # Model config (tiny-1k)
    d_model = 256
    n_layer = 2
    d_inner = 1024
    l_max = max_length + 2

    # Create tokenizer
    tokenizer = CharacterTokenizer(
        characters=['A', 'C', 'G', 'T', 'N'],
        model_max_length=l_max,
        padding_side='left',
    )

    # Create datasets
    train_dataset = GenomicBenchmarkDataset(
        split='train', max_length=max_length,
        dataset_name=dataset_name, tokenizer=tokenizer,
        tokenizer_name='char', use_padding=True,
        add_eos=False, dest_path=data_path,
    )

    val_dataset = GenomicBenchmarkDataset(
        split='val', max_length=max_length,
        dataset_name=dataset_name, tokenizer=tokenizer,
        tokenizer_name='char', use_padding=True,
        add_eos=False, dest_path=data_path,
    )

    test_dataset = GenomicBenchmarkDataset(
        split='test', max_length=max_length,
        dataset_name=dataset_name, tokenizer=tokenizer,
        tokenizer_name='char', use_padding=True,
        add_eos=False, dest_path=data_path,
    )

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}, Test samples: {len(test_dataset)}")
    print(f"Number of classes: {train_dataset.d_output}")

    batch_size = 64
    num_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False, 
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size * 2, shuffle=False, 
                             num_workers=num_workers, pin_memory=True)

    # Create model
    backbone = HyenaDNAModel(
        d_model=d_model, n_layer=n_layer, d_inner=d_inner, vocab_size=12,
        layer={'_name_': 'hyena', 'emb_dim': 5, 'filter_order': 64, 'local_order': 3,
               'l_max': l_max, 'modulate': True, 'w': 10},
        use_head=False, resid_dropout=0.1, embed_dropout=0.1,
    )

    if os.path.exists(pretrained_path):
        backbone = load_pretrained_weights(backbone, pretrained_path, device)
    else:
        print(f"  WARNING: Pretrained weights not found at {pretrained_path}, training from scratch")

    model = SequenceClassifier(
        backbone=backbone, d_model=d_model,
        n_classes=train_dataset.d_output, dropout=0.2,
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    # Layer-wise LR
    backbone_params = [p for n, p in model.named_parameters() if 'backbone' in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if 'backbone' not in n and p.requires_grad]

    lr = 6e-4
    head_lr = 3e-3
    optimizer = AdamW([
        {'params': backbone_params, 'lr': lr * 0.1, 'weight_decay': 0.05},
        {'params': head_params, 'lr': head_lr, 'weight_decay': 0.025},
    ], lr=lr, weight_decay=0.05, betas=(0.9, 0.999))

    # Focal Loss, EMA, TTA, SGDR 配置
    focal_gamma = 2.0
    ema_decay = 0.999
    use_tta = True
    n_tta = 5
    sgdr_t0 = 500
    sgdr_t_mult = 2

    # Scheduler: Warmup + SGDR (若 sgdr_t0 <= 0 则退化为普通余弦退火)
    max_epochs = 30
    total_steps = len(train_loader) * max_epochs
    warmup_steps = 200
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
    if sgdr_t0 > 0:
        sgdr_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=sgdr_t0, T_mult=sgdr_t_mult, eta_min=lr * 0.01)
        scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, sgdr_scheduler], milestones=[warmup_steps])
    else:
        cosine_scheduler = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=lr * 0.01)
        scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])

    # AMP
    scaler = GradScaler(enabled=True)

    # EMA
    ema_model = EMA(model=model, decay=ema_decay)

    # Early stopping
    early_stopping = EarlyStopping(patience=5, min_delta=0.001, mode='max', verbose=False)

    # Training
    best_val_acc = 0.0
    results = []
    start_time = time.time()

    print(f"  Config: focal_gamma={focal_gamma}, ema_decay={ema_decay}, TTA={use_tta}, SGDR T_0={sgdr_t0}")

    # Clean GPU cache before training
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for epoch in range(1, max_epochs + 1):
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, device, 
            label_smoothing=0.1, use_amp=True, scaler=scaler,
            gradient_accumulation_steps=2,
            focal_gamma=focal_gamma, ema_model=ema_model,
        )

        # 切换到 EMA 权重进行验证
        if ema_model is not None:
            ema_model.apply_shadow()

        val_loss, val_acc = evaluate(model, val_loader, device, use_amp=True, use_tta=use_tta, n_tta=n_tta)

        # 恢复原始权重
        if ema_model is not None:
            ema_model.restore()

        print(f"  Epoch {epoch}: Train Acc={train_acc * 100:.2f}%, Val Acc={val_acc * 100:.2f}%")

        results.append({
            'epoch': epoch, 'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss': val_loss, 'val_acc': val_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        early_stopping(val_acc, model)
        if early_stopping.early_stop:
            print(f"  Early stopping triggered at epoch {epoch}")
            early_stopping.load_best_state(model)
            best_val_acc = early_stopping.best_score
            break

    # Final evaluation on test set with EMA + TTA
    ema_model.apply_shadow()
    test_loss, test_acc = evaluate(model, test_loader, device, use_amp=True, use_tta=use_tta, n_tta=n_tta)
    ema_model.restore()

    elapsed_time = time.time() - start_time

    return {
        'dataset': dataset_name,
        'max_length': max_length,
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'test_samples': len(test_dataset),
        'best_val_acc': best_val_acc,
        'final_val_acc': val_acc,
        'test_acc': test_acc,
        'test_loss': test_loss,
        'training_time': elapsed_time,
        'epochs': max_epochs,
        'early_stopped': early_stopping.early_stop,
        'model': 'hyenadna-tiny-1k',
        'd_model': d_model,
        'n_layer': n_layer,
        'total_params': total_params,
        'focal_gamma': focal_gamma,
        'ema_decay': ema_decay,
        'use_tta': use_tta,
        'n_tta': n_tta,
        'sgdr_t0': sgdr_t0,
        'sgdr_t_mult': sgdr_t_mult,
        'results': results,
    }


def main():
    PROJECT_ROOT = Path(__file__).parent.resolve()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    pretrained_path = str(PROJECT_ROOT / 'models' / 'hyenadna-tiny-1k-seqlen-d256' / 'weights.ckpt')
    data_path = str(PROJECT_ROOT / 'data' / 'genomic_benchmark')
    output_dir = str(PROJECT_ROOT / 'checkpoints_enhanced')
    os.makedirs(output_dir, exist_ok=True)

    all_results = []

    for dataset_info in DATASETS:
        try:
            result = run_dataset(dataset_info, pretrained_path, data_path, output_dir, device)
            all_results.append(result)
        except Exception as e:
            print(f"Error running {dataset_info['name']}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({
                'dataset': dataset_info['name'],
                'error': str(e),
            })

    # Save all results
    results_path = os.path.join(output_dir, 'benchmark_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'=' * 60}")
    print("BENCHMARK SUMMARY")
    print(f"{'=' * 60}")
    for r in all_results:
        if 'error' in r:
            print(f"  {r['dataset']}: ERROR - {r['error']}")
        else:
            print(f"  {r['dataset']}:")
            print(f"    Best Val Acc = {r['best_val_acc'] * 100:.2f}%")
            print(f"    Test Acc = {r['test_acc'] * 100:.2f}%")
            print(f"    Training Time = {r['training_time'] / 60:.1f} min")
            print(f"    Parameters = {r['total_params']:,}")

    print(f"\nResults saved to: {results_path}")


if __name__ == '__main__':
    main()