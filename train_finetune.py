#!/usr/bin/env python
"""
HyenaDNA Fine-tuning Script - v9: Fixed training with SAM + VAT + Mixup + SWA

Key fixes over v8:
1. Fixed loss display bug (CE/VAT were multiplied by grad_accum_steps)
2. Reduced label smoothing from 0.1 to 0.01 (was over-regularizing)
3. Reduced VAT weight from 0.2 to 0.05 (was too strong)
4. Added VAT weight warmup (0 -> target over first 10 epochs)
5. Fixed SAM second step to include mixup loss
6. Simplified mixup to avoid double computation
7. Better LR: backbone=lr*0.8, head=lr*3.0
8. Removed gradient centralization (not needed, causes instability)
9. Fixed remaining issues with VAT + Mixup interaction
"""

import os
import sys
import json
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.amp import autocast
from tqdm import tqdm
import numpy as np
from pathlib import Path
import random
import gc
import tempfile
import shutil
import math
import time
from collections import OrderedDict

# ---------------------------------------------------------------------------
# Fix disk-space issue: redirect PyTorch shared-memory temp files
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).parent.resolve()
_TMP_DIR = str(_PROJECT_ROOT / 'tmp')
os.makedirs(_TMP_DIR, exist_ok=True)
os.environ['TMPDIR'] = _TMP_DIR
os.environ['TEMP'] = _TMP_DIR
os.environ['TMP'] = _TMP_DIR
tempfile.tempdir = _TMP_DIR

torch.multiprocessing.set_sharing_strategy('file_system')

for f in Path(_TMP_DIR).glob('torch_*'):
    try:
        if f.is_file(): f.unlink()
    except OSError:
        pass
print(f"[Init] TMPDIR set to {_TMP_DIR}")

from standalone_hyenadna import HyenaDNAModel
from src.dataloaders.datasets.hg38_char_tokenizer import CharacterTokenizer
from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset


# ============================================================================
# SAM Optimizer (Sharpness-Aware Minimization)
# ============================================================================
class SAM(torch.optim.Optimizer):
    """
    Sharpness-Aware Minimization (SAM) optimizer.
    Reference: https://arxiv.org/abs/2010.01412
    """
    def __init__(self, params, base_optimizer_class, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho: {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)
        self.base_optimizer_class = base_optimizer_class
        self.base_optimizer = base_optimizer_class(self.param_groups, **kwargs)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group.get("adaptive", False) else 1.0) * p.grad * scale.to(p.device)
                p.add_(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group.get("adaptive", False) else 1.0) * p.grad).norm(p=2).to(shared_device)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm

    def step(self, closure=None):
        self.base_optimizer.step()


# ============================================================================
# Virtual Adversarial Training (VAT) Loss
# ============================================================================
def compute_vat_loss(model, input_ids, logits, eps=1.0, xi=1e-6, n_power_iterations=1):
    """
    Compute Virtual Adversarial Training (VAT) loss.
    Reference: https://arxiv.org/abs/1704.03976
    """
    # Get the embedding layer
    embed_layer = model.backbone.backbone.embeddings.word_embeddings

    # Get clean embeddings
    with torch.no_grad():
        clean_embeds = embed_layer(input_ids)

    # Initialize random perturbation
    d = torch.randn_like(clean_embeds)
    d = F.normalize(d.view(d.size(0), -1), p=2, dim=1).view_as(d)

    # Power iteration to find the adversarial direction
    for _ in range(n_power_iterations):
        d.requires_grad_()
        perturbed_embeds = clean_embeds + xi * F.normalize(d.view(d.size(0), -1), p=2, dim=1).view_as(d)

        # Forward through backbone with perturbed embeddings
        hidden_states = model.backbone.forward_with_embeds(perturbed_embeds)
        if model.use_res_dropout and model.training:
            hidden_states = model.res_dropout(hidden_states)
        pooled = model.attention_pool(hidden_states)
        pooled = model.norm(pooled)
        perturbed_logits = model.classifier(pooled)

        # Compute KL divergence
        kl_div = F.kl_div(
            F.log_softmax(perturbed_logits, dim=-1),
            F.softmax(logits.detach(), dim=-1),
            reduction='batchmean'
        )

        # Gradient of KL w.r.t. d
        grad_d = torch.autograd.grad(kl_div, d, retain_graph=False, create_graph=False)[0]
        d = grad_d.detach()
        d = F.normalize(d.view(d.size(0), -1), p=2, dim=1).view_as(d)

    # Compute final perturbation
    d = eps * F.normalize(d.view(d.size(0), -1), p=2, dim=1).view_as(d)
    perturbed_embeds = clean_embeds + d

    # Forward with perturbed embeddings (no grad needed)
    with torch.no_grad():
        hidden_states = model.backbone.forward_with_embeds(perturbed_embeds)
        if model.use_res_dropout:
            hidden_states = model.res_dropout(hidden_states)
        pooled = model.attention_pool(hidden_states)
        pooled = model.norm(pooled)
        perturbed_logits = model.classifier(pooled)

    # Compute KL divergence
    vat_loss = F.kl_div(
        F.log_softmax(perturbed_logits, dim=-1),
        F.softmax(logits.detach(), dim=-1),
        reduction='batchmean'
    )

    return vat_loss


def load_pretrained_weights(model, checkpoint_path, device='cuda'):
    """Load pretrained weights from checkpoint file."""
    print(f"Loading pretrained weights from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['state_dict']

    model_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith('model.'):
            key = key[6:]
        if 'backbone' in key or 'embeddings' in key or 'layers' in key:
            model_state_dict[key] = value

    missing, unexpected = model.load_state_dict(model_state_dict, strict=False)
    print(f"Loaded weights. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    if len(missing) > 0:
        print(f"  Missing keys (first 10): {missing[:10]}")
    return model


class AttentionPooling(nn.Module):
    """Attention-based pooling for sequence classification."""
    def __init__(self, d_model):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.attention:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        scores = self.attention(x)
        weights = F.softmax(scores, dim=1)
        pooled = (weights * x).sum(dim=1)
        return pooled


class SequenceClassifier(nn.Module):
    """Classification head with attention pooling."""
    def __init__(self, backbone, d_model, n_classes, dropout=0.3, use_res_dropout=True):
        super().__init__()
        self.backbone = backbone
        self.use_res_dropout = use_res_dropout
        if use_res_dropout:
            self.res_dropout = nn.Dropout(0.15)

        # Attention pooling
        self.attention_pool = AttentionPooling(d_model)

        # LayerNorm for stable training
        self.norm = nn.LayerNorm(d_model)

        # 2-layer classifier with dropout
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.xavier_uniform_(m.weight, gain=0.5)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input_ids, return_embeds=False):
        """Forward pass. If return_embeds=True, return embeddings for mixup."""
        hidden_states = self.backbone(input_ids)
        if self.use_res_dropout and self.training:
            hidden_states = self.res_dropout(hidden_states)

        pooled = self.attention_pool(hidden_states)
        pooled = self.norm(pooled)
        logits = self.classifier(pooled)

        if return_embeds:
            return logits, hidden_states
        return logits


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy loss with label smoothing."""
    def __init__(self, smoothing=0.01):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n_classes = pred.size(1)
        with torch.no_grad():
            smoothed_targets = torch.full_like(pred, self.smoothing / (n_classes - 1))
            smoothed_targets.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        log_probs = F.log_softmax(pred, dim=1)
        loss = -(smoothed_targets * log_probs).sum(dim=1).mean()
        return loss


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    def __init__(self, patience=10, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        self.mode = mode

    def __call__(self, score, epoch):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        elif (self.mode == 'max' and score < self.best_score + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        return self.early_stop


# ============================================================================
# Mixup Augmentation (embedding-level)
# ============================================================================
def mixup_embeddings(embeddings, targets, alpha=0.3):
    """Apply mixup on embeddings. Returns mixed embeddings and interpolated targets."""
    if alpha <= 0:
        return embeddings, targets, targets, 1.0

    batch_size = embeddings.size(0)
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1.0 - lam)

    index = torch.randperm(batch_size, device=embeddings.device)
    mixed = lam * embeddings + (1 - lam) * embeddings[index]
    return mixed, targets, targets[index], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================================
# SWA (Stochastic Weight Averaging)
# ============================================================================
class SWA:
    """Stochastic Weight Averaging for flatter minima."""
    def __init__(self, model, start_epoch=50, decay=0.999):
        self.model = model
        self.start_epoch = start_epoch
        self.decay = decay
        self.avg_weights = None
        self.n_avg = 0

    def update(self, epoch):
        if epoch < self.start_epoch:
            return
        if self.avg_weights is None:
            self.avg_weights = {k: v.data.clone().cpu() for k, v in self.model.state_dict().items()}
            self.n_avg = 1
        else:
            sd = self.model.state_dict()
            for k in self.avg_weights:
                self.avg_weights[k] = self.decay * self.avg_weights[k] + (1 - self.decay) * sd[k].cpu()
            self.n_avg += 1

    def swap(self):
        if self.avg_weights is None:
            return
        sd = self.model.state_dict()
        for k in sd:
            sd[k].data.copy_(self.avg_weights[k].to(sd[k].device))


def random_mask_augmentation(seq_ids, mask_prob=0.03, mask_token_id=6):
    """Randomly mask nucleotides for data augmentation."""
    if seq_ids.is_floating_point():
        return seq_ids
    mask = torch.rand_like(seq_ids.float()) < mask_prob
    special_mask = seq_ids < 7
    mask = mask & ~special_mask
    seq_ids = seq_ids.clone()
    seq_ids[mask] = mask_token_id
    return seq_ids


def compute_loss(model, seq_ids, targets, criterion, use_vat, vat_weight, vat_eps, vat_xi,
                 use_mixup, mixup_alpha, embed_layer=None):
    """
    Compute the combined loss: CE + Mixup + VAT.
    Returns (total_loss, ce_loss_val, vat_loss_val).
    """
    # Forward pass (with embeddings for mixup)
    logits, hidden_states = model(seq_ids, return_embeds=True)

    ce_loss_val = torch.tensor(0.0, device=seq_ids.device)
    mixup_loss_val = torch.tensor(0.0, device=seq_ids.device)

    if use_mixup and mixup_alpha > 0 and model.training:
        # Embedding-level mixup
        with torch.no_grad():
            embeddings = embed_layer(seq_ids)
            mixed_emb, y_a, y_b, lam = mixup_embeddings(embeddings, targets, alpha=mixup_alpha)

        # Forward through backbone with mixed embeddings
        mixed_hidden = model.backbone.forward_with_embeds(mixed_emb)
        if model.use_res_dropout and model.training:
            mixed_hidden = model.res_dropout(mixed_hidden)
        mixed_pooled = model.attention_pool(mixed_hidden)
        mixed_pooled = model.norm(mixed_pooled)
        mixed_logits = model.classifier(mixed_pooled)

        mixup_loss_val = mixup_criterion(criterion, mixed_logits, y_a, y_b, lam)

        # Combine: 70% original CE + 30% mixup
        ce_loss_val = 0.7 * criterion(logits, targets) + 0.3 * mixup_loss_val
    else:
        ce_loss_val = criterion(logits, targets)

    # VAT loss
    vat_loss_val = torch.tensor(0.0, device=seq_ids.device)
    if use_vat and vat_weight > 0 and model.training:
        vat_loss_val = compute_vat_loss(
            model, seq_ids, logits.detach(),
            eps=vat_eps, xi=vat_xi, n_power_iterations=1
        )

    total_loss = ce_loss_val + vat_weight * vat_loss_val
    return total_loss, ce_loss_val, vat_loss_val, logits


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch, criterion,
                grad_accum_steps=4, max_grad_norm=1.0, use_amp=True,
                mask_aug_prob=0.03, use_sam=True, use_vat=True,
                sam_rho=0.05, vat_eps=1.0, vat_xi=1e-6, vat_weight=0.05,
                use_mixup=True, mixup_alpha=0.3):
    """
    Train for one epoch with SAM + VAT + Mixup.
    Fixed: loss display is now correct (no * grad_accum_steps).
    Fixed: SAM second step uses the same loss as first step.
    """
    model.train()
    total_loss = 0.0
    total_ce_loss = 0.0
    total_vat_loss = 0.0
    correct = 0
    total = 0

    if isinstance(optimizer, SAM):
        sam_opt = optimizer
        base_opt = optimizer.base_optimizer
    else:
        sam_opt = None
        base_opt = optimizer

    base_opt.zero_grad()

    # Get embedding layer for mixup
    embed_layer = model.backbone.backbone.embeddings.word_embeddings

    num_batches = len(dataloader)
    if num_batches == 0:
        return 0.0, 0.0, 0.0, 0.0

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, (seq_ids, targets) in enumerate(progress_bar):
        seq_ids = seq_ids.to(device, non_blocking=True)
        targets = targets.squeeze().to(device, non_blocking=True)

        # Random masking augmentation
        seq_ids = random_mask_augmentation(seq_ids, mask_prob=mask_aug_prob)

        # ============================================================
        # Forward pass
        # ============================================================
        with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            loss, ce_loss_val, vat_loss_val, logits = compute_loss(
                model, seq_ids, targets, criterion,
                use_vat, vat_weight, vat_eps, vat_xi,
                use_mixup, mixup_alpha, embed_layer
            )
            loss = loss / grad_accum_steps

        # Backward
        loss.backward()

        # ============================================================
        # Gradient update
        # ============================================================
        if (batch_idx + 1) % grad_accum_steps == 0:
            if use_sam and sam_opt is not None:
                # SAM first step: update weights to ascent direction
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                sam_opt.first_step(zero_grad=True)

                # SAM second forward pass (same loss function as first step)
                with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                    loss_2, _, _, _ = compute_loss(
                        model, seq_ids, targets, criterion,
                        use_vat, vat_weight, vat_eps, vat_xi,
                        use_mixup, mixup_alpha, embed_layer
                    )
                    loss_2 = loss_2 / grad_accum_steps

                loss_2.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                sam_opt.second_step(zero_grad=True)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                base_opt.step()
                base_opt.zero_grad()

        # Metrics (correct display: no * grad_accum_steps)
        batch_loss = loss.item() * grad_accum_steps  # Un-scale for logging
        total_loss += batch_loss
        total_ce_loss += ce_loss_val.item()  # FIXED: removed * grad_accum_steps
        total_vat_loss += vat_loss_val.item()  # FIXED: removed * grad_accum_steps

        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

        current_lr = base_opt.param_groups[0]['lr']
        progress_bar.set_postfix({
            'loss': f'{total_loss / (batch_idx + 1):.4f}',
            'ce': f'{total_ce_loss / (batch_idx + 1):.4f}',
            'vat': f'{total_vat_loss / (batch_idx + 1):.4f}',
            'acc': f'{100. * correct / total:.2f}%',
            'lr': f'{current_lr:.2e}'
        })

    # Handle remaining gradient accumulation
    remaining = num_batches % grad_accum_steps
    if remaining > 0:
        if use_sam and sam_opt is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            sam_opt.first_step(zero_grad=True)
            with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss_2, _, _, _ = compute_loss(
                    model, seq_ids, targets, criterion,
                    use_vat, vat_weight, vat_eps, vat_xi,
                    use_mixup, mixup_alpha, embed_layer
                )
                loss_2 = loss_2 / remaining
            loss_2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            sam_opt.second_step(zero_grad=True)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            base_opt.step()
            base_opt.zero_grad()

    avg_loss = total_loss / len(dataloader)
    avg_ce = total_ce_loss / len(dataloader)
    avg_vat = total_vat_loss / len(dataloader)
    accuracy = correct / total

    return avg_loss, avg_ce, avg_vat, accuracy


def evaluate(model, dataloader, device, criterion):
    """Evaluate model on validation/test set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for seq_ids, targets in tqdm(dataloader, desc="Evaluating"):
            seq_ids = seq_ids.to(device, non_blocking=True)
            targets = targets.squeeze().to(device, non_blocking=True)

            logits = model(seq_ids)
            loss = criterion(logits, targets)

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            probs = F.softmax(logits, dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    accuracy = correct / total
    avg_loss = total_loss / len(dataloader)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    n_classes = len(np.unique(all_targets))
    per_class_acc = []
    for c in range(n_classes):
        mask = all_targets == c
        if mask.sum() > 0:
            per_class_acc.append((all_preds[mask] == all_targets[mask]).mean())
        else:
            per_class_acc.append(0.0)

    auc_score = None
    if n_classes == 2:
        from sklearn.metrics import roc_auc_score
        try:
            auc_score = roc_auc_score(all_targets, all_probs[:, 1])
        except Exception:
            pass

    return avg_loss, accuracy, per_class_acc, auc_score


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='HyenaDNA Fine-tuning v9 - Fixed SAM + VAT + Mixup + SWA'
    )

    # Model args
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--n_layer', type=int, default=2)
    parser.add_argument('--d_inner', type=int, default=1024)
    parser.add_argument('--l_max', type=int, default=1026)

    # Training args
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Base learning rate (backbone=lr*0.8, head=lr*3.0)')
    parser.add_argument('--weight_decay', type=float, default=0.1)
    parser.add_argument('--max_length', type=int, default=500)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--grad_accum_steps', type=int, default=4)

    # SAM args
    parser.add_argument('--use_sam', action='store_true', default=True)
    parser.add_argument('--no_sam', action='store_false', dest='use_sam')
    parser.add_argument('--sam_rho', type=float, default=0.05)
    parser.add_argument('--sam_adaptive', action='store_true', default=False)

    # VAT args
    parser.add_argument('--use_vat', action='store_true', default=True)
    parser.add_argument('--no_vat', action='store_false', dest='use_vat')
    parser.add_argument('--vat_eps', type=float, default=1.0)
    parser.add_argument('--vat_xi', type=float, default=1e-6)
    parser.add_argument('--vat_weight', type=float, default=0.05,
                        help='VAT loss weight (reduced from 0.2 to prevent over-regularization)')

    # Mixup args
    parser.add_argument('--use_mixup', action='store_true', default=True)
    parser.add_argument('--no_mixup', action='store_false', dest='use_mixup')
    parser.add_argument('--mixup_alpha', type=float, default=0.3)

    # SWA args
    parser.add_argument('--use_swa', action='store_true', default=True)
    parser.add_argument('--no_swa', action='store_false', dest='use_swa')
    parser.add_argument('--swa_start', type=int, default=50)
    parser.add_argument('--swa_decay', type=float, default=0.999)

    # Regularization args
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--label_smoothing', type=float, default=0.01,
                        help='Label smoothing (reduced from 0.1 to prevent over-regularization)')
    parser.add_argument('--early_stop_patience', type=int, default=15)
    parser.add_argument('--rc_aug', action='store_true', default=True)
    parser.add_argument('--no_rc_aug', action='store_false', dest='rc_aug')
    parser.add_argument('--mask_aug_prob', type=float, default=0.03)
    parser.add_argument('--num_workers', type=int, default=0)

    # Data args
    parser.add_argument('--dataset_name', type=str, default='human_enhancers_cohn')
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--pretrained_path', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    PROJECT_ROOT = Path(__file__).parent.resolve()

    data_path = args.data_path if args.data_path else str(PROJECT_ROOT / 'data' / 'genomic_benchmark')
    pretrained_path = args.pretrained_path if args.pretrained_path else str(
        PROJECT_ROOT / 'models' / 'hyenadna-tiny-1k-seqlen-d256' / 'weights.ckpt')
    output_dir = args.output_dir if args.output_dir else str(PROJECT_ROOT / 'checkpoints')

    config = {
        'd_model': args.d_model,
        'n_layer': args.n_layer,
        'd_inner': args.d_inner,
        'vocab_size': 16,
        'layer': {
            '_name_': 'hyena',
            'emb_dim': 5,
            'filter_order': 64,
            'local_order': 3,
            'l_max': args.l_max,
            'modulate': True,
            'w': 10,
        },
        'max_epochs': args.max_epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'warmup_epochs': args.warmup_epochs,
        'max_length': args.max_length,
        'grad_accum_steps': args.grad_accum_steps,
        'use_sam': args.use_sam,
        'sam_rho': args.sam_rho,
        'sam_adaptive': args.sam_adaptive,
        'use_vat': args.use_vat,
        'vat_eps': args.vat_eps,
        'vat_xi': args.vat_xi,
        'vat_weight': args.vat_weight,
        'use_mixup': args.use_mixup,
        'mixup_alpha': args.mixup_alpha,
        'use_swa': args.use_swa,
        'swa_start': args.swa_start,
        'swa_decay': args.swa_decay,
        'dropout': args.dropout,
        'label_smoothing': args.label_smoothing,
        'early_stop_patience': args.early_stop_patience,
        'rc_aug': args.rc_aug,
        'mask_aug_prob': args.mask_aug_prob,
        'dataset_name': args.dataset_name,
        'data_path': data_path,
        'pretrained_path': pretrained_path,
        'num_workers': args.num_workers,
        'output_dir': output_dir,
    }

    os.makedirs(config['output_dir'], exist_ok=True)

    # Check disk space
    tmpdir_usage = shutil.disk_usage(_TMP_DIR)
    free_gb = tmpdir_usage.free / (1024**3)
    print(f"[Disk] TMPDIR ({_TMP_DIR}) free space: {free_gb:.1f} GB")
    if free_gb < 10:
        print(f"[WARNING] Low disk space in TMPDIR! Only {free_gb:.1f} GB free.")

    for f in Path(_TMP_DIR).glob('torch_*'):
        try:
            if f.is_file(): f.unlink()
        except OSError:
            pass
    gc.collect()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"Memory: {props.total_memory / 1e9:.1f} GB")

    # Create tokenizer
    tokenizer = CharacterTokenizer(
        characters=['A', 'C', 'G', 'T', 'N'],
        model_max_length=config['max_length'] + 2,
        padding_side='left',
    )

    effective_batch = config['batch_size'] * config['grad_accum_steps']
    print(f"\nLoading dataset: {config['dataset_name']}")
    print(f"  RC Augmentation: {config['rc_aug']}")
    print(f"  Batch Size: {config['batch_size']} (Grad Accum: {config['grad_accum_steps']}, "
          f"Effective: {effective_batch})")
    print(f"  SAM: {config['use_sam']}, rho: {config['sam_rho']}")
    print(f"  VAT: {config['use_vat']}, eps: {config['vat_eps']}, weight: {config['vat_weight']}")
    print(f"  Mixup: {config['use_mixup']}, alpha: {config['mixup_alpha']}")
    print(f"  SWA: {config['use_swa']}, start: {config['swa_start']}")
    print(f"  LR: {config['lr']}, Weight Decay: {config['weight_decay']}")
    print(f"  Dropout: {config['dropout']}, Label Smoothing: {config['label_smoothing']}")

    # Training set with RC augmentation
    train_dataset = GenomicBenchmarkDataset(
        split='train',
        max_length=config['max_length'],
        dataset_name=config['dataset_name'],
        tokenizer=tokenizer,
        tokenizer_name='char',
        use_padding=True,
        add_eos=False,
        rc_aug=config['rc_aug'],
        dest_path=config['data_path'],
    )

    # Validation set
    val_dataset = GenomicBenchmarkDataset(
        split='val',
        max_length=config['max_length'],
        dataset_name=config['dataset_name'],
        tokenizer=tokenizer,
        tokenizer_name='char',
        use_padding=True,
        add_eos=False,
        rc_aug=False,
        dest_path=config['data_path'],
    )

    # Test set
    test_dataset = None
    try:
        test_dataset = GenomicBenchmarkDataset(
            split='test',
            max_length=config['max_length'],
            dataset_name=config['dataset_name'],
            tokenizer=tokenizer,
            tokenizer_name='char',
            use_padding=True,
            add_eos=False,
            rc_aug=False,
            dest_path=config['data_path'],
        )
        print(f"  Test samples: {len(test_dataset)}")
    except Exception as e:
        print(f"  Test set not available: {e}")

    print(f"  Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=min(config['batch_size'] * 2, 512),
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True,
    )

    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=min(config['batch_size'] * 2, 512),
            shuffle=False,
            num_workers=config['num_workers'],
            pin_memory=True,
        )

    # Create model
    print("\nCreating model...")
    backbone = HyenaDNAModel(
        d_model=config['d_model'],
        n_layer=config['n_layer'],
        d_inner=config['d_inner'],
        vocab_size=config['vocab_size'],
        layer=config['layer'],
        use_head=False,
        resid_dropout=0.0,  # No dropout in backbone, handled by SequenceClassifier
        embed_dropout=0.0,
    )

    # Load pretrained weights
    backbone = load_pretrained_weights(backbone, config['pretrained_path'], device)
    backbone = backbone.to(device)

    # Create classifier
    model = SequenceClassifier(
        backbone=backbone,
        d_model=config['d_model'],
        n_classes=train_dataset.d_output,
        dropout=config['dropout'],
        use_res_dropout=True,
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Separate backbone and head params
    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if 'classifier' in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    print(f"  Backbone params: {len(backbone_params)} groups, Head params: {len(head_params)} groups")

    # Create optimizer with differential LR
    # backbone=lr*0.8 (higher than v8's 0.5), head=lr*3.0 (higher than v8's 2.0)
    param_groups = [
        {'params': backbone_params, 'lr': config['lr'] * 0.8, 'weight_decay': config['weight_decay']},
        {'params': head_params, 'lr': config['lr'] * 3.0, 'weight_decay': config['weight_decay'] * 0.5},
    ]

    if config['use_sam']:
        optimizer = SAM(
            param_groups,
            AdamW,
            rho=config['sam_rho'],
            adaptive=config['sam_adaptive'],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        opt_for_scheduler = optimizer.base_optimizer
        print(f"  SAM optimizer enabled with rho={config['sam_rho']}")
    else:
        optimizer = AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)
        opt_for_scheduler = optimizer
        print(f"  Standard AdamW optimizer")

    # Create scheduler (per epoch)
    max_epochs = config['max_epochs']
    warmup_epochs = min(config['warmup_epochs'], max_epochs // 10)

    warmup_scheduler = LinearLR(
        opt_for_scheduler,
        start_factor=0.05,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )

    cosine_scheduler = CosineAnnealingLR(
        opt_for_scheduler,
        T_max=max(1, max_epochs - warmup_epochs),
        eta_min=config['lr'] * 0.01,
    )

    if warmup_epochs < max_epochs:
        scheduler = SequentialLR(
            opt_for_scheduler,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = warmup_scheduler

    # Label smoothing (reduced from 0.1 to 0.01)
    criterion = LabelSmoothingCrossEntropy(smoothing=config['label_smoothing'])

    early_stopping = EarlyStopping(patience=config['early_stop_patience'], min_delta=0.001, mode='max')

    use_amp = torch.cuda.is_available()

    # SWA
    if config['use_swa']:
        swa = SWA(model, start_epoch=config['swa_start'], decay=config['swa_decay'])
    else:
        swa = None

    # VAT weight warmup
    vat_weight_target = config['vat_weight']
    vat_warmup_epochs = max(1, min(10, max_epochs // 5))

    # Training loop
    best_val_acc = 0.0
    best_val_auc = None
    best_model_state = None
    results = []

    print(f"\n{'='*70}")
    print(f"Starting training v9: Fixed SAM + VAT + Mixup + SWA")
    print(f"  SAM: {config['use_sam']}, rho={config['sam_rho']}")
    print(f"  VAT: {config['use_vat']}, eps={config['vat_eps']}, weight={vat_weight_target}")
    print(f"  Mixup: {config['use_mixup']}, alpha={config['mixup_alpha']}")
    print(f"  SWA: {config['use_swa']}, start={config['swa_start']}")
    print(f"  Batch Size: {config['batch_size']}, Grad Accum: {config['grad_accum_steps']}")
    print(f"  Effective Batch: {effective_batch}")
    print(f"  Learning Rate: {config['lr']} (backbone: {config['lr']*0.8}, head: {config['lr']*3.0})")
    print(f"  Weight Decay: {config['weight_decay']}")
    print(f"  Dropout: {config['dropout']}, Label Smoothing: {config['label_smoothing']}")
    print(f"  RC Augmentation: {config['rc_aug']}, Random Masking: {config['mask_aug_prob']}")
    print(f"  Warmup Epochs: {warmup_epochs}, Max Epochs: {max_epochs}")
    print(f"  VAT Weight Warmup: {vat_warmup_epochs} epochs")
    print(f"  Early Stopping Patience: {config['early_stop_patience']}")
    print(f"{'='*70}\n")

    for epoch in range(1, max_epochs + 1):
        start_time = time.time()

        # VAT weight warmup
        current_vat_weight = vat_weight_target * min(1.0, epoch / max(1, vat_warmup_epochs))

        try:
            train_loss, train_ce, train_vat, train_acc = train_epoch(
                model, train_loader, optimizer, scheduler, device, epoch, criterion,
                grad_accum_steps=config['grad_accum_steps'],
                max_grad_norm=1.0,
                use_amp=use_amp,
                mask_aug_prob=config['mask_aug_prob'],
                use_sam=config['use_sam'],
                use_vat=config['use_vat'],
                sam_rho=config['sam_rho'],
                vat_eps=config['vat_eps'],
                vat_xi=config['vat_xi'],
                vat_weight=current_vat_weight,
                use_mixup=config['use_mixup'],
                mixup_alpha=config['mixup_alpha'],
            )
        except RuntimeError as e:
            if 'No space left on device' in str(e) or 'CUDA out of memory' in str(e):
                print(f"[ERROR] {e}")
                torch.cuda.empty_cache()
                gc.collect()
                new_batch_size = max(32, config['batch_size'] // 2)
                print(f"[ERROR] Retrying with batch_size={new_batch_size}...")
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=new_batch_size,
                    shuffle=True,
                    num_workers=0,
                    pin_memory=True,
                    drop_last=True,
                )
                train_loss, train_ce, train_vat, train_acc = train_epoch(
                    model, train_loader, optimizer, scheduler, device, epoch, criterion,
                    grad_accum_steps=config['grad_accum_steps'],
                    max_grad_norm=1.0,
                    use_amp=use_amp,
                    mask_aug_prob=config['mask_aug_prob'],
                    use_sam=config['use_sam'],
                    use_vat=config['use_vat'],
                    sam_rho=config['sam_rho'],
                    vat_eps=config['vat_eps'],
                    vat_xi=config['vat_xi'],
                    vat_weight=current_vat_weight,
                    use_mixup=config['use_mixup'],
                    mixup_alpha=config['mixup_alpha'],
                )
            else:
                raise e

        # Evaluate on validation set
        val_loss, val_acc, val_per_class, val_auc = evaluate(model, val_loader, device, criterion)

        # Step the scheduler
        scheduler.step()

        # Update SWA
        if swa is not None:
            swa.update(epoch)

        # Log results
        current_lr = opt_for_scheduler.param_groups[0]['lr']
        epoch_time = time.time() - start_time
        auc_str = f", Val AUC: {val_auc:.4f}" if val_auc is not None else ""

        print(f"\nEpoch {epoch} ({epoch_time:.1f}s):")
        print(f"  Train Loss: {train_loss:.4f} (CE: {train_ce:.4f}, VAT: {train_vat:.4f}), "
              f"Train Acc: {train_acc*100:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%{auc_str} | "
              f"LR: {current_lr:.2e} (VAT weight: {current_vat_weight:.4f})")
        if len(val_per_class) > 1:
            for c, acc in enumerate(val_per_class):
                print(f"  Val Class {c} Acc: {acc*100:.2f}%")

        results.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_ce': train_ce,
            'train_vat': train_vat,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_auc': val_auc,
            'lr': current_lr,
            'vat_weight': current_vat_weight,
        })

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_auc = val_auc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            checkpoint_path = os.path.join(config['output_dir'], 'best_model.ckpt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_auc': val_auc,
                'config': config,
                'results': results,
            }, checkpoint_path)
            print(f"  \u2713 Saved best model (val_acc: {val_acc*100:.2f}%)")

        # Early stopping check
        if early_stopping(val_acc, epoch):
            print(f"\n  Early stopping triggered at epoch {epoch}")
            print(f"  Best val_acc: {best_val_acc*100:.2f}% at epoch {early_stopping.best_epoch}")
            break

        # Periodic GPU cache cleanup
        if epoch % 5 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    # Apply SWA weights for final evaluation
    if swa is not None and swa.avg_weights is not None:
        print(f"\n{'='*70}")
        print(f"Applying SWA (averaged over {swa.n_avg} updates)...")
        swa.swap()
        val_loss_swa, val_acc_swa, val_per_class_swa, val_auc_swa = evaluate(model, val_loader, device, criterion)
        print(f"SWA Val Loss: {val_loss_swa:.4f}, Val Acc: {val_acc_swa*100:.2f}%")
        if val_auc_swa is not None:
            print(f"SWA Val AUC: {val_auc_swa:.4f}")

        # Use SWA if better
        if val_acc_swa > best_val_acc:
            print(f"SWA improves val_acc: {best_val_acc*100:.2f}% -> {val_acc_swa*100:.2f}%")
            best_val_acc = val_acc_swa
            best_val_auc = val_auc_swa
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            # Restore best model
            model.load_state_dict(best_model_state)
            model = model.to(device)
    else:
        # Load best model for final evaluation
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            model = model.to(device)

    # Final evaluation on validation set
    val_loss, val_acc, val_per_class, val_auc = evaluate(model, val_loader, device, criterion)
    print(f"\n{'='*70}")
    print(f"FINAL VALIDATION RESULTS:")
    print(f"  Val Loss: {val_loss:.4f}")
    print(f"  Val Accuracy: {val_acc*100:.2f}%")
    if val_auc is not None:
        print(f"  Val AUC-ROC: {val_auc:.4f}")
    if len(val_per_class) > 1:
        for c, acc in enumerate(val_per_class):
            print(f"  Class {c} Accuracy: {acc*100:.2f}%")

    # Final evaluation on test set
    test_acc = None
    test_auc = None
    if test_loader is not None:
        test_loss, test_acc, test_per_class, test_auc = evaluate(model, test_loader, device, criterion)
        print(f"\n{'='*70}")
        print(f"FINAL TEST RESULTS:")
        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Test Accuracy: {test_acc*100:.2f}%")
        if test_auc is not None:
            print(f"  Test AUC-ROC: {test_auc:.4f}")
        if len(test_per_class) > 1:
            for c, acc in enumerate(test_per_class):
                print(f"  Class {c} Accuracy: {acc*100:.2f}%")

    # Save final results
    results_path = os.path.join(config['output_dir'], 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump({
            'config': config,
            'results': results,
            'best_val_acc': best_val_acc,
            'best_val_auc': best_val_auc,
            'final_val_acc': val_acc,
            'final_val_auc': val_auc,
            'final_test_acc': test_acc,
            'final_test_auc': test_auc,
            'stopped_epoch': epoch,
            'early_stop_triggered': early_stopping.early_stop,
        }, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Training completed!")
    print(f"  Best validation accuracy: {best_val_acc*100:.2f}%")
    if best_val_auc is not None:
        print(f"  Best validation AUC-ROC: {best_val_auc:.4f}")
    print(f"  Final validation accuracy: {val_acc*100:.2f}%")
    if test_acc is not None:
        print(f"  Final test accuracy: {test_acc*100:.2f}%")
        if test_auc is not None:
            print(f"  Final test AUC-ROC: {test_auc:.4f}")
    print(f"  Total epochs trained: {epoch}")
    print(f"  Results saved to: {results_path}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()