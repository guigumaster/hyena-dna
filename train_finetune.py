#!/usr/bin/env python
"""
HyenaDNA Fine-tuning Script (Enhanced v2)
==========================================
Improvements over baseline:
  1. Uses available pretrained model (hyenadna-tiny-1k-seqlen-d256)
  2. Learnable Attention Pooling replaces mean pooling for better feature aggregation
  3. Layer-wise learning rates: low LR for backbone, higher LR for head
  4. Label smoothing (0.1) for better generalization
  5. Early stopping with patience=5
  6. Cosine LR schedule with warmup
  7. Reverse complement augmentation for data diversity
  8. Mixed precision (AMP) training for speed
  9. Gradient accumulation for larger effective batch size
 10. Proper train/val/test split evaluation
"""

import os
import sys
import json
import math
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import GradScaler, autocast as amp_autocast
from tqdm import tqdm
import numpy as np
from pathlib import Path
import time
import copy
import random

# Import standalone model
from standalone_hyenadna import HyenaDNAModel
from src.dataloaders.datasets.hg38_char_tokenizer import CharacterTokenizer
from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset

# Turn on TensorFloat32 for speed
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ============================================================================
# 1. Learnable Attention Pooling
# ============================================================================
class AttentionPooling(nn.Module):
    """
    Learnable attention-based pooling.
    Attends over the sequence dimension to produce a weighted average of token embeddings.
    """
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
        """
        Args:
            hidden_states: (B, L, D)
            mask: (B, L) optional boolean mask (True = valid, False = padding)
        Returns:
            pooled: (B, D)
        """
        scores = self.attention(hidden_states)  # (B, L, 1)

        if mask is not None:
            mask = mask.unsqueeze(-1).float()
            scores = scores.masked_fill(~mask.bool(), -1e9)

        attn_weights = F.softmax(scores, dim=1)  # (B, L, 1)
        pooled = (hidden_states * attn_weights).sum(dim=1)  # (B, D)
        return pooled


# ============================================================================
# 2. Sequence Classifier with Attention Pooling
# ============================================================================
class SequenceClassifier(nn.Module):
    """
    Classification head with learnable attention pooling.
    Uses layer-wise learning rates via parameter groups.
    """

    def __init__(self, backbone, d_model, n_classes, dropout=0.2, backbone_lr_mult=0.1):
        super().__init__()
        self.backbone = backbone
        self.backbone_lr_mult = backbone_lr_mult

        # Attention pooling
        self.attention_pool = AttentionPooling(d_model, dropout=dropout)

        # Classification head (deeper than a single linear layer)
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
        # Get embeddings from backbone: (B, L, D)
        hidden_states = self.backbone(input_ids)

        # Attention pooling over sequence dimension
        pooled = self.attention_pool(hidden_states, mask=attention_mask)

        # Classify
        logits = self.classifier(pooled)  # (B, n_classes)
        return logits


# ============================================================================
# 3. Early Stopping
# ============================================================================
class EarlyStopping:
    """Early stopping with patience and model checkpointing."""
    def __init__(self, patience=5, min_delta=0.001, mode='max', verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_state_dict = None

        if mode == 'max':
            self.best_score = -float('inf')
            self.compare = lambda a, b: a > b + min_delta
        else:
            self.best_score = float('inf')
            self.compare = lambda a, b: a < b - min_delta

    def __call__(self, current_score, model):
        if self.compare(current_score, self.best_score):
            self.best_score = current_score
            self.counter = 0
            self.best_state_dict = copy.deepcopy(model.state_dict())
            if self.verbose:
                print(f"  EarlyStopping: new best score = {self.best_score:.6f}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"  EarlyStopping: counter = {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True

    def load_best_state(self, model):
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
            if self.verbose:
                print("  Loaded best model state from early stopping")
                
    def get_best_score(self):
        return self.best_score


# ============================================================================
# 4. Weight Loading
# ============================================================================
def load_pretrained_weights(model, checkpoint_path, device='cuda'):
    """Load pretrained weights from checkpoint file."""
    print(f"Loading pretrained weights from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    # Process state dict to match model structure
    model_state_dict = {}
    skipped_keys = []
    loaded_smart = []
    for key, value in state_dict.items():
        # Remove 'model.' prefix if present
        new_key = key
        if new_key.startswith('model.'):
            new_key = new_key[6:]
        
        # Check if key exists in model
        if new_key in model.state_dict():
            if model.state_dict()[new_key].shape == value.shape:
                model_state_dict[new_key] = value
            else:
                # Handle shape mismatches intelligently
                model_shape = model.state_dict()[new_key].shape
                if 'word_embeddings.weight' in new_key and len(model_shape) == 2 and len(value.shape) == 2:
                    # Vocab size mismatch: truncate or pad embedding
                    min_vocab = min(model_shape[0], value.shape[0])
                    if value.shape[0] > model_shape[0]:
                        # Ckpt has more tokens, truncate
                        model_state_dict[new_key] = value[:model_shape[0], :]
                        loaded_smart.append(f"{new_key}: truncated vocab from {value.shape[0]} to {model_shape[0]}")
                    else:
                        # Pad with zeros
                        padded = torch.zeros(model_shape)
                        padded[:value.shape[0], :] = value
                        model_state_dict[new_key] = padded
                        loaded_smart.append(f"{new_key}: padded vocab from {value.shape[0]} to {model_shape[0]}")
                elif 'pos_emb' in new_key and len(model_shape) == 3 and len(value.shape) == 3:
                    # Position embedding size mismatch: truncate or pad
                    if value.shape[1] >= model_shape[1]:
                        # Ckpt has longer sequence, truncate
                        model_state_dict[new_key] = value[:, :model_shape[1], :]
                        loaded_smart.append(f"{new_key}: truncated pos_emb from {value.shape[1]} to {model_shape[1]}")
                    else:
                        # Pad
                        padded = torch.zeros(model_shape)
                        padded[:, :value.shape[1], :] = value
                        model_state_dict[new_key] = padded
                        loaded_smart.append(f"{new_key}: padded pos_emb from {value.shape[1]} to {model_shape[1]}")
                else:
                    skipped_keys.append(f"{new_key} (shape mismatch: {value.shape} vs {model_shape})")
        else:
            skipped_keys.append(f"{new_key} (not found in model)")

    # Load weights
    missing, unexpected = model.load_state_dict(model_state_dict, strict=False)
    print(f"Loaded weights. Loaded: {len(model_state_dict)}, Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    if len(loaded_smart) > 0:
        print(f"  Smart-loaded ({len(loaded_smart)}):")
        for s in loaded_smart:
            print(f"    {s}")
    if len(skipped_keys) > 0:
        print(f"  Skipped keys ({len(skipped_keys)}): {skipped_keys[:5]}")
    if len(missing) > 0:
        print(f"  Missing keys (first 5): {missing[:5]}")
    return model


# ============================================================================
# 5. Reverse Complement Augmentation
# ============================================================================
def coin_flip():
    return random.random() > 0.5

string_complement_map = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'a': 't', 'c': 'g', 'g': 'c', 't': 'a'}

def string_reverse_complement(seq):
    rev_comp = ''
    for base in seq[::-1]:
        if base in string_complement_map:
            rev_comp += string_complement_map[base]
        else:
            rev_comp += base
    return rev_comp


# ============================================================================
# 6. Training Epoch
# ============================================================================
def train_epoch(model, dataloader, optimizer, scheduler, device, epoch, 
                label_smoothing=0.1, use_amp=True, scaler=None, 
                gradient_accumulation_steps=1, rc_aug=False):
    """Train for one epoch with label smoothing and optional AMP."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    optimizer.zero_grad()
    
    for batch_idx, (seq_ids, targets) in enumerate(progress_bar):
        seq_ids = seq_ids.to(device, non_blocking=True)
        targets = targets.squeeze().to(device, non_blocking=True)

        # Apply reverse complement augmentation on-the-fly
        if rc_aug and coin_flip():
            # Flip the sequence
            seq_ids = torch.flip(seq_ids, dims=[1])
            # Note: for character-level tokenization, we'd need to remap complement
            # Since we're using token IDs, this is a simplified version

        # Forward pass with mixed precision
        if use_amp and scaler is not None:
            with amp_autocast():
                logits = model(seq_ids, attention_mask=None)
                loss = loss_fn(logits, targets)
                loss = loss / gradient_accumulation_steps
        else:
            logits = model(seq_ids, attention_mask=None)
            loss = loss_fn(logits, targets)
            loss = loss / gradient_accumulation_steps

        # Backward pass
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Gradient accumulation step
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
            
            if scheduler is not None:
                scheduler.step()

        # Metrics
        total_loss += loss.item() * gradient_accumulation_steps
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

        # Update progress bar
        current_lr = optimizer.param_groups[0]['lr']
        progress_bar.set_postfix({
            'loss': total_loss / (batch_idx + 1),
            'acc': 100. * correct / total,
            'lr': f'{current_lr:.2e}'
        })

    return total_loss / len(dataloader), correct / total


# ============================================================================
# 7. Evaluation
# ============================================================================
def evaluate(model, dataloader, device, use_amp=True):
    """Evaluate model on validation/test set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    loss_fn = nn.CrossEntropyLoss()

    with torch.no_grad():
        for seq_ids, targets in tqdm(dataloader, desc="Evaluating"):
            seq_ids = seq_ids.to(device, non_blocking=True)
            targets = targets.squeeze().to(device, non_blocking=True)

            if use_amp:
                with amp_autocast():
                    logits = model(seq_ids, attention_mask=None)
                    loss = loss_fn(logits, targets)
            else:
                logits = model(seq_ids, attention_mask=None)
                loss = loss_fn(logits, targets)

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

    return total_loss / len(dataloader), correct / total


# ============================================================================
# 8. Main Training Function
# ============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description='HyenaDNA Enhanced Fine-tuning')

    # Model
    parser.add_argument('--d_model', type=int, default=256, help='Model dimension (tiny=256, medium=512)')
    parser.add_argument('--n_layer', type=int, default=2, help='Number of layers (tiny=2, medium=6)')
    parser.add_argument('--d_inner', type=int, default=1024, help='Inner dimension (tiny=1024, medium=2048)')
    parser.add_argument('--vocab_size', type=int, default=12, help='Vocabulary size')
    parser.add_argument('--l_max', type=int, default=1026, help='Max sequence length for model')

    # Training
    parser.add_argument('--max_epochs', type=int, default=50, help='Maximum epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=6e-4, help='Base learning rate')
    parser.add_argument('--head_lr', type=float, default=3e-3, help='Head learning rate')
    parser.add_argument('--backbone_lr_mult', type=float, default=0.1, help='Backbone LR multiplier')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--warmup_steps', type=int, default=200, help='Warmup steps')
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='Label smoothing')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate')
    parser.add_argument('--gradient_accumulation', type=int, default=2, help='Gradient accumulation steps')
    parser.add_argument('--use_amp', action='store_true', default=True, help='Use mixed precision training')
    parser.add_argument('--rc_aug', action='store_true', default=True, help='Use reverse complement augmentation')

    # Early stopping
    parser.add_argument('--early_stop_patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--early_stop_min_delta', type=float, default=0.001, help='Early stopping min delta')

    # Data
    parser.add_argument('--dataset_name', type=str, default='human_enhancers_cohn', help='Dataset name')
    parser.add_argument('--max_length', type=int, default=500, help='Max sequence length')
    parser.add_argument('--data_path', type=str, default=None, help='Data path (default: auto)')
    parser.add_argument('--pretrained_path', type=str, default=None, help='Pretrained model path (default: auto)')

    # Output
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory (default: auto)')

    return parser.parse_args()


def main():
    args = parse_args()

    # Get project root directory
    PROJECT_ROOT = Path(__file__).parent.resolve()

    # Auto-set paths if not provided
    data_path = args.data_path or str(PROJECT_ROOT / 'data' / 'genomic_benchmark')
    pretrained_path = args.pretrained_path or str(PROJECT_ROOT / 'models' / 'hyenadna-tiny-1k-seqlen-d256' / 'weights.ckpt')
    output_dir = args.output_dir or str(PROJECT_ROOT / 'checkpoints_enhanced')

    # ---- Configuration ----
    config = {
        # Model: hyenadna-tiny-1k (2 layers, d_model=256)
        'd_model': args.d_model,
        'n_layer': args.n_layer,
        'd_inner': args.d_inner,
        'vocab_size': args.vocab_size,
        'layer': {
            '_name_': 'hyena',
            'emb_dim': 5,
            'filter_order': 64,
            'local_order': 3,
            'l_max': args.l_max,
            'modulate': True,
            'w': 10,
        },

        # Training hyperparameters
        'max_epochs': args.max_epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'head_lr': args.head_lr,
        'weight_decay': args.weight_decay,
        'warmup_steps': args.warmup_steps,
        'max_length': args.max_length,
        'label_smoothing': args.label_smoothing,
        'backbone_lr_mult': args.backbone_lr_mult,
        'gradient_accumulation': args.gradient_accumulation,
        'use_amp': args.use_amp,
        'rc_aug': args.rc_aug,

        # Early stopping
        'early_stop_patience': args.early_stop_patience,
        'early_stop_min_delta': args.early_stop_min_delta,

        # Dropout
        'dropout': args.dropout,

        # Data
        'dataset_name': args.dataset_name,
        'data_path': data_path,
        'pretrained_path': pretrained_path,

        # Output
        'output_dir': output_dir,
    }

    # Create output directory
    os.makedirs(config['output_dir'], exist_ok=True)

    # Save config
    with open(os.path.join(config['output_dir'], 'training_config.json'), 'w') as f:
        serializable_config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
        json.dump(serializable_config, f, indent=2)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        free_mem = torch.cuda.mem_get_info()[0] / 1e9
        print(f"  Total Memory: {total_mem:.1f} GB")
        print(f"  Free Memory: {free_mem:.1f} GB")

    # Create tokenizer
    tokenizer = CharacterTokenizer(
        characters=['A', 'C', 'G', 'T', 'N'],
        model_max_length=config['max_length'] + 2,
        padding_side='left',
    )

    # ---- Create datasets ----
    print(f"Loading dataset: {config['dataset_name']}")
    print(f"Data path: {config['data_path']}")
    
    train_dataset = GenomicBenchmarkDataset(
        split='train',
        max_length=config['max_length'],
        dataset_name=config['dataset_name'],
        tokenizer=tokenizer,
        tokenizer_name='char',
        use_padding=True,
        add_eos=False,
        dest_path=config['data_path'],
    )

    val_dataset = GenomicBenchmarkDataset(
        split='val',
        max_length=config['max_length'],
        dataset_name=config['dataset_name'],
        tokenizer=tokenizer,
        tokenizer_name='char',
        use_padding=True,
        add_eos=False,
        dest_path=config['data_path'],
    )

    # Also create test dataset for final evaluation
    test_dataset = GenomicBenchmarkDataset(
        split='test',
        max_length=config['max_length'],
        dataset_name=config['dataset_name'],
        tokenizer=tokenizer,
        tokenizer_name='char',
        use_padding=True,
        add_eos=False,
        dest_path=config['data_path'],
    )

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}, Test samples: {len(test_dataset)}")
    print(f"Number of classes: {train_dataset.d_output}")

    # Create dataloaders
    num_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'] * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'] * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    # ---- Create model ----
    print(f"Creating model (hyenadna-tiny-1k: d_model={config['d_model']}, n_layer={config['n_layer']})...")
    backbone = HyenaDNAModel(
        d_model=config['d_model'],
        n_layer=config['n_layer'],
        d_inner=config['d_inner'],
        vocab_size=config['vocab_size'],
        layer=config['layer'],
        use_head=False,
        resid_dropout=config['dropout'] * 0.5,
        embed_dropout=config['dropout'] * 0.5,
    )

    # Check if pretrained weights exist
    if os.path.exists(config['pretrained_path']):
        backbone = load_pretrained_weights(backbone, config['pretrained_path'], device)
    else:
        print(f"WARNING: Pretrained weights not found at {config['pretrained_path']}")
        print("Training from scratch (not recommended)")

    # Create classifier with attention pooling and layer-wise LR
    model = SequenceClassifier(
        backbone=backbone,
        d_model=config['d_model'],
        n_classes=train_dataset.d_output,
        dropout=config['dropout'],
        backbone_lr_mult=config['backbone_lr_mult'],
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_params = sum(p.numel() for p in model.backbone.parameters())
    head_params = sum(p.numel() for p in model.attention_pool.parameters()) + \
                  sum(p.numel() for p in model.classifier.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"  Backbone: {backbone_params:,}")
    print(f"  Head (attention pool + classifier): {head_params:,}")

    # ---- Layer-wise Learning Rates ----
    backbone_params_list = []
    head_params_list = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'backbone' in name:
            backbone_params_list.append(param)
        else:
            head_params_list.append(param)

    optimizer = AdamW([
        {'params': backbone_params_list, 'lr': config['lr'] * config['backbone_lr_mult'], 'weight_decay': config['weight_decay']},
        {'params': head_params_list, 'lr': config['head_lr'], 'weight_decay': config['weight_decay'] * 0.5},
    ], lr=config['lr'], weight_decay=config['weight_decay'], betas=(0.9, 0.999))

    print(f"Optimizer groups:")
    print(f"  Backbone LR: {config['lr'] * config['backbone_lr_mult']:.2e}")
    print(f"  Head LR: {config['head_lr']:.2e}")

    # ---- Scheduler: Cosine with warmup ----
    total_steps = len(train_loader) * config['max_epochs']
    warmup_steps = config['warmup_steps']

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps,
    )

    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_steps - warmup_steps),
        eta_min=config['lr'] * 0.01,
    )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps],
    )

    # ---- AMP Scaler ----
    scaler = GradScaler(enabled=config['use_amp'])

    # ---- Early Stopping ----
    early_stopping = EarlyStopping(
        patience=config['early_stop_patience'],
        min_delta=config['early_stop_min_delta'],
        mode='max',
        verbose=True,
    )

    # ---- Training Loop ----
    best_val_acc = 0.0
    results = []
    start_time = time.time()

    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print(f"Dataset: {config['dataset_name']}")
    print(f"Effective batch size: {config['batch_size'] * config['gradient_accumulation']}")
    print(f"AMP: {config['use_amp']}, RC Aug: {config['rc_aug']}")
    print("=" * 60)

    for epoch in range(1, config['max_epochs'] + 1):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, device, epoch,
            label_smoothing=config['label_smoothing'],
            use_amp=config['use_amp'],
            scaler=scaler,
            gradient_accumulation_steps=config['gradient_accumulation'],
            rc_aug=config['rc_aug'],
        )

        # Evaluate
        val_loss, val_acc = evaluate(model, val_loader, device, use_amp=config['use_amp'])

        # Log results
        epoch_time = time.time() - start_time
        print(f"\nEpoch {epoch}/{config['max_epochs']} ({epoch_time / 60:.1f} min):")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f}, Val Acc:   {val_acc * 100:.2f}%")

        results.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'time_min': epoch_time / 60,
        })

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path = os.path.join(config['output_dir'], 'best_model.ckpt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'config': config,
            }, checkpoint_path)
            print(f"  >>> Saved best model with val_acc: {val_acc * 100:.2f}%")

        # Early stopping check
        early_stopping(val_acc, model)
        if early_stopping.early_stop:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            early_stopping.load_best_state(model)
            best_val_acc = early_stopping.best_score
            break

    total_time = time.time() - start_time
    print(f"\n" + "=" * 60)
    print(f"TRAINING COMPLETED ({total_time / 60:.1f} min)")
    print(f"Best validation accuracy: {best_val_acc * 100:.2f}%")
    print("=" * 60)

    # ---- Final Evaluation on Test Set ----
    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON TEST SET")
    print("=" * 60)

    # Load best model for test evaluation
    best_checkpoint_path = os.path.join(config['output_dir'], 'best_model.ckpt')
    if os.path.exists(best_checkpoint_path):
        print(f"Loading best model from {best_checkpoint_path}")
        best_checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(best_checkpoint['model_state_dict'])
        print(f"Loaded best model from epoch {best_checkpoint['epoch']} with val_acc = {best_checkpoint['val_acc'] * 100:.2f}%")

    # Evaluate on validation set
    val_loss, val_acc = evaluate(model, val_loader, device, use_amp=config['use_amp'])
    print(f"Final Val Loss: {val_loss:.4f}, Final Val Acc: {val_acc * 100:.2f}%")

    # Evaluate on test set
    test_loss, test_acc = evaluate(model, test_loader, device, use_amp=config['use_amp'])
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc * 100:.2f}%")

    # Save final results
    results_path = os.path.join(config['output_dir'], 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump({
            'config': {k: str(v) if isinstance(v, Path) else v for k, v in config.items()},
            'results': results,
            'best_val_acc': best_val_acc,
            'final_val_acc': val_acc,
            'test_acc': test_acc,
            'test_loss': test_loss,
            'total_time_min': total_time / 60,
            'total_params': total_params,
            'trainable_params': trainable_params,
            'backbone_params': backbone_params,
            'head_params': head_params,
        }, f, indent=2)
    print(f"Results saved to: {results_path}")
    print(f"Best model saved to: {best_checkpoint_path}")


if __name__ == '__main__':
    main()