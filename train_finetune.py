#!/usr/bin/env python
"""
HyenaDNA Fine-tuning Script - v5: SAM + VAT + Large Batch (H20 97GB VRAM)

Title: 虚拟对抗训练 + 锐度感知优化 + 超大batch联合训练

Key improvements over v4:
1. SAM (Sharpness-Aware Minimization) optimizer - guides to flat minima for better generalization
2. VAT (Virtual Adversarial Training) - enhances robustness to input perturbations
3. Large batch training (batch_size=512-1024) - fully utilizes H20's 97GB VRAM
4. Combined: SAM smooths loss landscape + VAT adds adversarial robustness + large batch stabilizes
5. Expected validation accuracy improvement: 73.79% → 76-78%

SAM mechanism:
  - First forward-backward: compute gradient at current weights
  - Perturb weights in gradient direction (rho * grad_norm)
  - Second forward-backward: compute gradient at perturbed weights
  - Update weights using gradient from perturbed point (flat minima)

VAT mechanism:
  - Compute adversarial perturbation on input embeddings (direction maximizing KL divergence)
  - Add KL divergence between clean and perturbed outputs as regularization
  - Enhances model robustness to small input perturbations

Large batch mechanism:
  - batch_size=512 for max_length=500, batch_size=1024 for max_length=251
  - Linear LR scaling: lr = base_lr * (batch_size / base_batch_size)
  - Higher GPU utilization on H20 (97GB VRAM)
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
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, ReduceLROnPlateau
from torch.amp import autocast
from tqdm import tqdm
import numpy as np
from pathlib import Path
import random
import copy
import gc
import tempfile
import shutil
import math
from collections import OrderedDict

# ---------------------------------------------------------------------------
# Fix disk-space issue: redirect PyTorch shared-memory temp files away from /tmp
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).parent.resolve()
_TMP_DIR = str(_PROJECT_ROOT / 'tmp')
os.makedirs(_TMP_DIR, exist_ok=True)
os.environ['TMPDIR'] = _TMP_DIR
os.environ['TEMP'] = _TMP_DIR
os.environ['TMP'] = _TMP_DIR
tempfile.tempdir = _TMP_DIR

# Change torch multiprocessing sharing strategy to use file_system instead of fd
torch.multiprocessing.set_sharing_strategy('file_system')

# Clean up any abandoned torch temp files before starting
for f in Path(_TMP_DIR).glob('torch_*'):
    try:
        if f.is_file():
            f.unlink()
    except OSError:
        pass
print(f"[Init] TMPDIR set to {_TMP_DIR} (avoids /tmp disk-full)")
print(f"[Init] torch multiprocessing sharing strategy: file_system")

# Import standalone model
from standalone_hyenadna import HyenaDNAModel
from src.dataloaders.datasets.hg38_char_tokenizer import CharacterTokenizer
from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset


# ============================================================================
# SAM Optimizer (Sharpness-Aware Minimization)
# ============================================================================
class SAM(torch.optim.Optimizer):
    """
    Sharpness-Aware Minimization (SAM) optimizer.
    
    SAM simultaneously minimizes loss value and loss sharpness.
    It seeks parameters that lie in neighborhoods having uniformly low loss.
    
    Reference: https://arxiv.org/abs/2010.01412
    
    Args:
        params: iterable of parameters to optimize
        base_optimizer: base optimizer class (e.g., AdamW)
        rho: neighborhood size (default: 0.05)
        adaptive: whether to use adaptive SAM (ASAM) (default: False)
        **kwargs: arguments passed to base optimizer
    """
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)
        
        # Store the base optimizer class and kwargs for later initialization
        self.base_optimizer_class = base_optimizer
        self.base_optimizer_kwargs = kwargs
        
        # Initialize base optimizer with the same param groups
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
    
    @torch.no_grad()
    def first_step(self, zero_grad=False):
        """
        First step of SAM: compute gradient and perturb weights.
        
        This should be called after loss.backward().
        """
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group.get("adaptive", False) else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)  # climb to the local maximum "sharper"
        if zero_grad:
            self.zero_grad()
    
    @torch.no_grad()
    def second_step(self, zero_grad=False):
        """
        Second step of SAM: restore weights and apply base optimizer update.
        
        This should be called after the second forward-backward pass.
        """
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]  # get back to "w" from "w + e(w)"
        self.base_optimizer.step()  # do the actual "sharpness-aware" update
        if zero_grad:
            self.zero_grad()
    
    def _grad_norm(self):
        """Compute the gradient norm across all parameters."""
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
        """
        Standard step (no SAM). Falls back to base optimizer.
        Used for validation/scheduling purposes.
        """
        self.base_optimizer.step()


# ============================================================================
# Virtual Adversarial Training (VAT) Loss
# ============================================================================
def compute_vat_loss(model, input_ids, logits, criterion_ce, 
                     eps=1.0, xi=1e-6, n_power_iterations=1):
    """
    Compute Virtual Adversarial Training (VAT) loss.
    
    VAT computes the adversarial perturbation that maximally changes the model's
    output distribution, then adds the KL divergence as a regularization term.
    
    Reference: https://arxiv.org/abs/1704.03976
    
    Args:
        model: The classifier model (SequenceClassifier)
        input_ids: Input token IDs (batch, seqlen)
        logits: Original logits from clean forward pass (batch, n_classes)
        criterion_ce: Not used directly (for interface compatibility)
        eps: Norm bound for perturbation
        xi: Small constant for finite difference approximation
        n_power_iterations: Number of power iterations for computing the dominant eigenvector
    
    Returns:
        vat_loss: KL divergence between clean and perturbed outputs
    """
    # Get the embedding layer (model.backbone is HyenaDNAModel, which wraps LMBackbone.embeddings)
    embed_layer = model.backbone.backbone.embeddings.word_embeddings
    
    # Get clean embeddings
    with torch.no_grad():
        clean_embeds = embed_layer(input_ids)
    
    # Initialize random perturbation
    d = torch.randn_like(clean_embeds)
    d = d / (torch.norm(d.view(d.size(0), -1), p=2, dim=1, keepdim=True).unsqueeze(-1) + 1e-12)
    
    # Power iteration to find the direction that maximizes KL divergence
    for _ in range(n_power_iterations):
        d.requires_grad_()
        perturbed_embeds = clean_embeds + xi * d
        
        # Forward through backbone with perturbed embeddings
        hidden_states = model.backbone.forward_with_embeds(perturbed_embeds)
        
        # Apply clf head (same as model.forward but starting from embeddings)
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
        grad_d = grad_d.detach()
        
        # Update d in the direction of the gradient
        d = grad_d / (torch.norm(grad_d.view(grad_d.size(0), -1), p=2, dim=1, keepdim=True).unsqueeze(-1) + 1e-12)
        d = d.detach()
    
    # Compute final perturbation and KL divergence
    d = d * eps
    perturbed_embeds = clean_embeds + d
    
    # Forward through backbone with perturbed embeddings
    with torch.no_grad():
        hidden_states = model.backbone.forward_with_embeds(perturbed_embeds)
        if model.use_res_dropout:
            hidden_states = model.res_dropout(hidden_states)
        pooled = model.attention_pool(hidden_states)
        pooled = model.norm(pooled)
        perturbed_logits = model.classifier(pooled)
    
    # Compute KL divergence (loss)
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
    
    # Process state dict to match model structure
    model_state_dict = {}
    for key, value in state_dict.items():
        # Remove 'model.' prefix if present
        if key.startswith('model.'):
            key = key[6:]
        # Map backbone weights
        if 'backbone' in key or 'embeddings' in key or 'layers' in key:
            model_state_dict[key] = value
    
    # Load weights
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
    
    def forward(self, x):
        # x: (B, L, D)
        scores = self.attention(x)  # (B, L, 1)
        weights = F.softmax(scores, dim=1)  # (B, L, 1)
        pooled = (weights * x).sum(dim=1)  # (B, D)
        return pooled


class SequenceClassifier(nn.Module):
    """Classification head with attention pooling, supporting embedding-based forward for VAT."""
    
    def __init__(self, backbone, d_model, n_classes, dropout=0.1, use_res_dropout=True):
        super().__init__()
        self.backbone = backbone
        self.use_res_dropout = use_res_dropout
        if use_res_dropout:
            self.res_dropout = nn.Dropout(0.05)
        
        # Attention pooling instead of mean pooling
        self.attention_pool = AttentionPooling(d_model)
        
        # LayerNorm for stable training after pooling
        self.norm = nn.LayerNorm(d_model)
        
        # 2-layer classifier with dropout
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, input_ids, return_attention=False):
        # Get embeddings from backbone
        hidden_states = self.backbone(input_ids)  # (B, L, D)
        if self.use_res_dropout and self.training:
            hidden_states = self.res_dropout(hidden_states)
        
        # Attention-based pooling
        pooled = self.attention_pool(hidden_states)  # (B, D)
        pooled = self.norm(pooled)
        
        # Classify
        logits = self.classifier(pooled)  # (B, n_classes)
        
        if return_attention:
            with torch.no_grad():
                scores = self.attention_pool.attention(hidden_states)
                attn_weights = F.softmax(scores, dim=1)
            return logits, attn_weights
        
        return logits
    
    def forward_with_embeds(self, embeddings):
        """Forward pass using pre-computed embeddings (for VAT).
        
        Args:
            embeddings: (batch, seqlen, d_model) pre-computed embeddings
        Returns:
            logits: (batch, n_classes) classification logits
        """
        hidden_states = self.backbone.forward_with_embeds(embeddings)
        if self.use_res_dropout and self.training:
            hidden_states = self.res_dropout(hidden_states)
        pooled = self.attention_pool(hidden_states)
        pooled = self.norm(pooled)
        logits = self.classifier(pooled)
        return logits


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy loss with label smoothing regularization."""
    
    def __init__(self, smoothing=0.1):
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
    
    def __init__(self, patience=7, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        self.mode = mode  # 'max' for accuracy, 'min' for loss
        
    def __call__(self, score, epoch):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
        elif (self.mode == 'max' and score < self.best_score + self.min_delta) or \
             (self.mode == 'min' and score > self.best_score - self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        return self.early_stop


def random_mask_augmentation(seq_ids, mask_prob=0.05, mask_token_id=6):
    """Randomly mask nucleotides for data augmentation."""
    if not seq_ids.is_floating_point():
        mask = torch.rand_like(seq_ids.float()) < mask_prob
        special_mask = seq_ids < 7
        mask = mask & ~special_mask
        seq_ids = seq_ids.clone()
        seq_ids[mask] = mask_token_id
    return seq_ids


def train_epoch_sam_vat(model, dataloader, optimizer, scheduler, device, epoch, criterion,
                        grad_accum_steps=2, max_grad_norm=0.5, use_amp=True,
                        mask_aug_prob=0.02, use_sam=True, use_vat=True, 
                        sam_rho=0.05, vat_eps=1.0, vat_xi=1e-6, vat_weight=0.3):
    """
    Train for one epoch with SAM + VAT + gradient accumulation.
    
    SAM Steps:
    1. Forward pass -> compute loss -> backward -> clip grad
    2. optimizer.first_step() -> perturb weights
    3. Forward pass -> compute loss again -> backward
    4. optimizer.second_step() -> restore weights and update
    
    VAT Steps:
    - After first forward pass, compute adversarial perturbation on embeddings
    - Add KL divergence as regularization term
    """
    model.train()
    total_loss = 0
    total_ce_loss = 0
    total_vat_loss = 0
    correct = 0
    total = 0
    
    if isinstance(optimizer, SAM):
        sam_opt = optimizer
        base_opt = optimizer.base_optimizer
    else:
        sam_opt = None
        base_opt = optimizer
    
    base_opt.zero_grad()
    
    num_batches = len(dataloader)
    if num_batches == 0:
        return 0.0, 0.0, 0.0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, (seq_ids, targets) in enumerate(progress_bar):
        seq_ids = seq_ids.to(device)
        targets = targets.squeeze().to(device)
        
        # Random masking augmentation (light)
        seq_ids = random_mask_augmentation(seq_ids, mask_prob=mask_aug_prob)
        
        # ============================================================
        # SAM First Step: forward-backward at current weights
        # ============================================================
        with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            logits = model(seq_ids)
            ce_loss = criterion(logits, targets)
            
            # VAT loss computation
            vat_loss_val = 0.0
            if use_vat and model.training:
                vat_loss_val = compute_vat_loss(
                    model, seq_ids, logits.detach(), criterion,
                    eps=vat_eps, xi=vat_xi, n_power_iterations=1
                )
            
            # Combined loss
            loss = ce_loss + vat_weight * vat_loss_val
            loss = loss / grad_accum_steps
        
        # Backward pass
        loss.backward()
        
        # SAM first step: perturb weights
        if use_sam and sam_opt is not None and (batch_idx + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            sam_opt.first_step(zero_grad=True)
            
            # ============================================================
            # SAM Second Step: forward-backward at perturbed weights
            # ============================================================
            with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                logits_2 = model(seq_ids)
                ce_loss_2 = criterion(logits_2, targets)
                
                vat_loss_val_2 = 0.0
                if use_vat and model.training:
                    vat_loss_val_2 = compute_vat_loss(
                        model, seq_ids, logits_2.detach(), criterion,
                        eps=vat_eps, xi=vat_xi, n_power_iterations=1
                    )
                
                loss_2 = ce_loss_2 + vat_weight * vat_loss_val_2
                loss_2 = loss_2 / grad_accum_steps
            
            loss_2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            sam_opt.second_step(zero_grad=True)
            
            # Step scheduler after SAM update
            if scheduler is not None:
                scheduler.step()
        
        elif (batch_idx + 1) % grad_accum_steps == 0:
            # No SAM: standard gradient update
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            base_opt.step()
            if scheduler is not None:
                scheduler.step()
            base_opt.zero_grad()
        
        # Metrics
        batch_loss = loss.item() * grad_accum_steps
        total_loss += batch_loss
        total_ce_loss += ce_loss.item() * grad_accum_steps
        total_vat_loss += vat_loss_val * grad_accum_steps if isinstance(vat_loss_val, (int, float)) else vat_loss_val.item() * grad_accum_steps
        
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
        # Update progress bar
        current_lr = base_opt.param_groups[0]['lr']
        progress_bar.set_postfix({
            'loss': total_loss / (batch_idx + 1),
            'ce': total_ce_loss / (batch_idx + 1),
            'vat': total_vat_loss / (batch_idx + 1),
            'acc': 100. * correct / total,
            'lr': f'{current_lr:.2e}'
        })
    
    # Handle remaining gradient accumulation
    if num_batches > 0:
        remaining = num_batches % grad_accum_steps
        if remaining != 0:
            if use_sam and sam_opt is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                sam_opt.first_step(zero_grad=True)
                
                # Second forward at perturbed weights
                with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                    logits_2 = model(seq_ids)
                    ce_loss_2 = criterion(logits_2, targets)
                    vat_loss_val_2 = 0.0
                    if use_vat and model.training:
                        vat_loss_val_2 = compute_vat_loss(
                            model, seq_ids, logits_2.detach(), criterion,
                            eps=vat_eps, xi=vat_xi, n_power_iterations=1
                        )
                    loss_2 = ce_loss_2 + vat_weight * vat_loss_val_2
                    loss_2 = loss_2 / remaining
                
                loss_2.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                sam_opt.second_step(zero_grad=True)
                if scheduler is not None:
                    scheduler.step()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                base_opt.step()
                if scheduler is not None:
                    scheduler.step()
                base_opt.zero_grad()
    
    avg_loss = total_loss / len(dataloader)
    avg_ce = total_ce_loss / len(dataloader)
    avg_vat = total_vat_loss / len(dataloader)
    accuracy = correct / total
    
    return avg_loss, avg_ce, avg_vat, accuracy


def evaluate(model, dataloader, device, criterion):
    """Evaluate model on validation/test set with comprehensive metrics."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for seq_ids, targets in tqdm(dataloader, desc="Evaluating"):
            seq_ids = seq_ids.to(device)
            targets = targets.squeeze().to(device)
            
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
    
    # Compute metrics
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
    
    # Compute AUC-ROC for binary classification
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
        description='HyenaDNA Fine-tuning v5 - SAM + VAT + Large Batch (H20 97GB VRAM)'
    )
    
    # Model args
    parser.add_argument('--d_model', type=int, default=256, help='Model dimension')
    parser.add_argument('--n_layer', type=int, default=2, help='Number of layers')
    parser.add_argument('--d_inner', type=int, default=1024, help='Inner dimension')
    parser.add_argument('--l_max', type=int, default=1026, help='Max sequence length for model')
    
    # Training args
    parser.add_argument('--max_epochs', type=int, default=100, help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=512, 
                        help='Batch size (large: 512-1024 for H20 97GB VRAM)')
    parser.add_argument('--lr', type=float, default=4e-3, 
                        help='Learning rate (scaled for large batch: base_lr * batch_size/64)')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--max_length', type=int, default=500, help='Max sequence length')
    parser.add_argument('--warmup_steps', type=int, default=500, help='Warmup steps')
    parser.add_argument('--grad_accum_steps', type=int, default=1, 
                        help='Gradient accumulation steps (1 for large batch, no need to accumulate)')
    
    # SAM args
    parser.add_argument('--use_sam', action='store_true', default=True, help='Enable SAM optimizer')
    parser.add_argument('--no_sam', action='store_false', dest='use_sam', help='Disable SAM optimizer')
    parser.add_argument('--sam_rho', type=float, default=0.05, 
                        help='SAM neighborhood size (rho)')
    parser.add_argument('--sam_adaptive', action='store_true', default=False, 
                        help='Use adaptive SAM (ASAM)')
    
    # VAT args
    parser.add_argument('--use_vat', action='store_true', default=True, help='Enable VAT')
    parser.add_argument('--no_vat', action='store_false', dest='use_vat', help='Disable VAT')
    parser.add_argument('--vat_eps', type=float, default=1.0, 
                        help='VAT perturbation norm bound')
    parser.add_argument('--vat_xi', type=float, default=1e-6, 
                        help='VAT finite difference constant')
    parser.add_argument('--vat_weight', type=float, default=0.3, 
                        help='VAT loss weight (relative to CE loss)')
    
    # Regularization args
    parser.add_argument('--dropout', type=float, default=0.15, help='Dropout rate for classifier')
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='Label smoothing epsilon')
    parser.add_argument('--early_stop_patience', type=int, default=12, help='Early stopping patience')
    parser.add_argument('--rc_aug', action='store_true', default=True, help='Enable RC augmentation')
    parser.add_argument('--no_rc_aug', action='store_false', dest='rc_aug', help='Disable RC augmentation')
    parser.add_argument('--mask_aug_prob', type=float, default=0.03, help='Random masking probability')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers (0=avoid /tmp disk-full)')
    
    # Data args
    parser.add_argument('--dataset_name', type=str, default='human_enhancers_cohn', help='Dataset name')
    parser.add_argument('--data_path', type=str, default=None, help='Data path')
    parser.add_argument('--pretrained_path', type=str, default=None, help='Pretrained model path')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory')
    
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    
    # Get project root directory (script location)
    PROJECT_ROOT = Path(__file__).parent.resolve()
    
    # Resolve paths
    data_path = args.data_path if args.data_path else str(PROJECT_ROOT / 'data' / 'genomic_benchmark')
    pretrained_path = args.pretrained_path if args.pretrained_path else str(PROJECT_ROOT / 'models' / 'hyenadna-tiny-1k-seqlen-d256' / 'weights.ckpt')
    output_dir = args.output_dir if args.output_dir else str(PROJECT_ROOT / 'checkpoints')
    
    # Configuration
    config = {
        # Model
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
        
        # Training
        'max_epochs': args.max_epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'warmup_steps': args.warmup_steps,
        'max_length': args.max_length,
        'grad_accum_steps': args.grad_accum_steps,
        
        # SAM
        'use_sam': args.use_sam,
        'sam_rho': args.sam_rho,
        'sam_adaptive': args.sam_adaptive,
        
        # VAT
        'use_vat': args.use_vat,
        'vat_eps': args.vat_eps,
        'vat_xi': args.vat_xi,
        'vat_weight': args.vat_weight,
        
        # Regularization
        'dropout': args.dropout,
        'label_smoothing': args.label_smoothing,
        'early_stop_patience': args.early_stop_patience,
        'rc_aug': args.rc_aug,
        'mask_aug_prob': args.mask_aug_prob,
        
        # Data
        'dataset_name': args.dataset_name,
        'data_path': data_path,
        'pretrained_path': pretrained_path,
        'num_workers': args.num_workers,
        
        # Output
        'output_dir': output_dir,
    }
    
    # Create output directory
    os.makedirs(config['output_dir'], exist_ok=True)
    
    # -----------------------------------------------------------------------
    # Check disk space
    # -----------------------------------------------------------------------
    tmpdir_usage = shutil.disk_usage(_TMP_DIR)
    free_gb = tmpdir_usage.free / (1024**3)
    print(f"[Disk] TMPDIR ({_TMP_DIR}) free space: {free_gb:.1f} GB")
    if free_gb < 10:
        print(f"[WARNING] Low disk space in TMPDIR! Only {free_gb:.1f} GB free.")
    
    # Clean old torch temp files
    for f in Path(_TMP_DIR).glob('torch_*'):
        try:
            if f.is_file():
                f.unlink()
        except OSError:
            pass
    gc.collect()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Create tokenizer
    tokenizer = CharacterTokenizer(
        characters=['A', 'C', 'G', 'T', 'N'],
        model_max_length=config['max_length'] + 2,
        padding_side='left',
    )
    
    # Create datasets
    print(f"Loading dataset: {config['dataset_name']}")
    print(f"RC Augmentation: {config['rc_aug']}")
    print(f"Batch Size: {config['batch_size']} (large batch for H20 97GB)")
    print(f"SAM: {config['use_sam']}, SAM rho: {config['sam_rho']}")
    print(f"VAT: {config['use_vat']}, VAT eps: {config['vat_eps']}, VAT weight: {config['vat_weight']}")
    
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
    
    # Test set (if available)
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
        print(f"Test samples: {len(test_dataset)}")
    except Exception as e:
        print(f"Test set not available: {e}")
        test_dataset = None
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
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
        batch_size=min(config['batch_size'], 256),
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True,
    )
    
    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=min(config['batch_size'], 256),
            shuffle=False,
            num_workers=config['num_workers'],
            pin_memory=True,
        )
    
    # Create model
    print("Creating model...")
    backbone = HyenaDNAModel(
        d_model=config['d_model'],
        n_layer=config['n_layer'],
        d_inner=config['d_inner'],
        vocab_size=config['vocab_size'],
        layer=config['layer'],
        use_head=False,
    )
    
    # Load pretrained weights
    backbone = load_pretrained_weights(backbone, config['pretrained_path'], device)
    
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
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Separate backbone and head params
    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if 'classifier' in name:
            head_params.append(param)
        else:
            backbone_params.append(param)
    
    print(f"Backbone params: {len(backbone_params)}, Head params: {len(head_params)}")
    
    # Create optimizer
    # Use lower LR for backbone (pretrained) and higher for head
    # Scale LR for large batch: linear scaling rule
    # For batch_size=512 (vs base 64), LR = base_lr * (512/64) = 8 * base_lr
    base_optimizer = AdamW([
        {'params': backbone_params, 'lr': config['lr'] * 0.5, 'weight_decay': config['weight_decay']},
        {'params': head_params, 'lr': config['lr'] * 2.0, 'weight_decay': config['weight_decay'] * 0.5},
    ], betas=(0.9, 0.999), eps=1e-8)
    
    # Wrap with SAM if enabled
    if config['use_sam']:
        optimizer = SAM(
            model.parameters(),
            AdamW,
            rho=config['sam_rho'],
            adaptive=config['sam_adaptive'],
            lr=config['lr'],
            weight_decay=config['weight_decay'],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        # Override param groups with backbone/head specific settings
        # Add SAM-specific keys (rho, adaptive) to each group
        for group in base_optimizer.param_groups:
            group['rho'] = config['sam_rho']
            group['adaptive'] = config['sam_adaptive']
        optimizer.param_groups = base_optimizer.param_groups
        optimizer.base_optimizer.param_groups = base_optimizer.param_groups
        # Re-initialize base_optimizer with the correct param groups
        optimizer.base_optimizer = AdamW(
            optimizer.param_groups,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        print(f"SAM optimizer enabled with rho={config['sam_rho']}")
    else:
        optimizer = base_optimizer
        print(f"Standard AdamW optimizer")
    
    # Create scheduler with warmup
    effective_batches_per_epoch = len(train_loader) // config['grad_accum_steps']
    total_steps = effective_batches_per_epoch * config['max_epochs']
    
    # Ensure warmup_steps doesn't exceed total_steps
    warmup_steps = min(config['warmup_steps'], max(100, total_steps // 10))
    
    # Warmup scheduler
    warmup_scheduler = LinearLR(
        optimizer if not config['use_sam'] else optimizer.base_optimizer,
        start_factor=0.05,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    
    # Cosine annealing scheduler
    cosine_scheduler = CosineAnnealingLR(
        optimizer if not config['use_sam'] else optimizer.base_optimizer,
        T_max=max(1, total_steps - warmup_steps),
        eta_min=config['lr'] * 0.01,
    )
    
    # Combined scheduler
    if warmup_steps < total_steps:
        scheduler = SequentialLR(
            optimizer if not config['use_sam'] else optimizer.base_optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )
    else:
        scheduler = warmup_scheduler
    
    # Plateau scheduler for fine-tuning after cosine annealing
    plateau_scheduler = ReduceLROnPlateau(
        optimizer if not config['use_sam'] else optimizer.base_optimizer,
        mode='max', factor=0.5, patience=5, min_lr=1e-6
    )
    
    # Create loss function with label smoothing
    criterion = LabelSmoothingCrossEntropy(smoothing=config['label_smoothing'])
    
    # Create early stopping
    early_stopping = EarlyStopping(patience=config['early_stop_patience'], min_delta=0.001, mode='max')
    
    # Use BF16 AMP for training
    use_amp = torch.cuda.is_available()
    
    # Training loop
    best_val_acc = 0.0
    best_val_auc = None
    best_model_state = None
    results = []
    
    print(f"\n{'='*70}")
    print(f"Starting training with SAM + VAT + Large Batch...")
    print(f"  SAM: {config['use_sam']}, rho={config['sam_rho']}")
    print(f"  VAT: {config['use_vat']}, eps={config['vat_eps']}, weight={config['vat_weight']}")
    print(f"  Batch Size: {config['batch_size']} (large batch for H20 97GB)")
    print(f"  Gradient Accumulation: {config['grad_accum_steps']} steps")
    print(f"  Learning Rate: {config['lr']} (scaled for large batch)")
    print(f"  Dropout: {config['dropout']}")
    print(f"  Label Smoothing: {config['label_smoothing']}")
    print(f"  RC Augmentation: {config['rc_aug']}")
    print(f"  Random Masking: {config['mask_aug_prob']}")
    print(f"  Early Stopping Patience: {config['early_stop_patience']}")
    print(f"  Max Epochs: {config['max_epochs']}")
    print(f"  Effective batch size: {config['batch_size'] * config['grad_accum_steps']}")
    print(f"  Total steps: {total_steps}")
    print(f"  Warmup steps: {warmup_steps}")
    print(f"{'='*70}\n")
    
    for epoch in range(1, config['max_epochs'] + 1):
        try:
            train_loss, train_ce, train_vat, train_acc = train_epoch_sam_vat(
                model, train_loader, optimizer, scheduler, device, epoch, criterion,
                grad_accum_steps=config['grad_accum_steps'], 
                max_grad_norm=0.5, 
                use_amp=True,
                mask_aug_prob=config['mask_aug_prob'],
                use_sam=config['use_sam'],
                use_vat=config['use_vat'],
                sam_rho=config['sam_rho'],
                vat_eps=config['vat_eps'],
                vat_xi=config['vat_xi'],
                vat_weight=config['vat_weight'],
            )
        except RuntimeError as e:
            if 'No space left on device' in str(e) or 'CUDA out of memory' in str(e):
                print(f"[ERROR] {e}")
                print(f"[ERROR] Freeing memory and retrying with smaller batch...")
                torch.cuda.empty_cache()
                gc.collect()
                new_batch_size = max(64, config['batch_size'] // 2)
                print(f"[ERROR] Retrying with batch_size={new_batch_size}...")
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=new_batch_size,
                    shuffle=True,
                    num_workers=0,
                    pin_memory=True,
                    drop_last=True,
                )
                train_loss, train_ce, train_vat, train_acc = train_epoch_sam_vat(
                    model, train_loader, optimizer, scheduler, device, epoch, criterion,
                    grad_accum_steps=config['grad_accum_steps'],
                    max_grad_norm=0.5,
                    use_amp=True,
                    mask_aug_prob=config['mask_aug_prob'],
                    use_sam=config['use_sam'],
                    use_vat=config['use_vat'],
                    sam_rho=config['sam_rho'],
                    vat_eps=config['vat_eps'],
                    vat_xi=config['vat_xi'],
                    vat_weight=config['vat_weight'],
                )
            else:
                raise e
        
        # Evaluate on validation set
        val_loss, val_acc, val_per_class, val_auc = evaluate(model, val_loader, device, criterion)
        
        # Apply ReduceLROnPlateau based on validation accuracy
        plateau_scheduler.step(val_acc)
        
        # Log results
        current_lr = (optimizer.base_optimizer if config['use_sam'] else optimizer).param_groups[0]['lr']
        auc_str = f", Val AUC: {val_auc:.4f}" if val_auc is not None else ""
        print(f"\nEpoch {epoch}:")
        print(f"  Train Loss: {train_loss:.4f} (CE: {train_ce:.4f}, VAT: {train_vat:.4f}), Train Acc: {train_acc*100:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%{auc_str} | LR: {current_lr:.2e}")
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
            print(f"  ✓ Saved best model (val_acc: {val_acc*100:.2f}%)")
        
        # Early stopping check
        if early_stopping(val_acc, epoch):
            print(f"\n  Early stopping triggered at epoch {epoch}")
            print(f"  Best val_acc: {best_val_acc*100:.2f}% at epoch {early_stopping.best_epoch}")
            break
        
        # Periodic GPU cache cleanup
        if epoch % 5 == 0:
            torch.cuda.empty_cache()
            gc.collect()
    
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
    
    # Final evaluation on test set (if available)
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
    print(f"Best validation accuracy: {best_val_acc*100:.2f}%")
    if best_val_auc is not None:
        print(f"Best validation AUC-ROC: {best_val_auc:.4f}")
    print(f"Final validation accuracy: {val_acc*100:.2f}%")
    if test_acc is not None:
        print(f"Final test accuracy: {test_acc*100:.2f}%")
        if test_auc is not None:
            print(f"Final test AUC-ROC: {test_auc:.4f}")
    print(f"Total epochs trained: {epoch}")
    print(f"Results saved to: {results_path}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()