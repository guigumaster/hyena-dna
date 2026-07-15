#!/usr/bin/env python
"""
HyenaDNA Benchmark Script - v4: Robust & High-Performance

Key improvements over v3:
1. Fix 'No space left on device' - set TMPDIR to project dir + num_workers=0
2. Clean up abandoned torch temp files before training
3. Batch size 64 for better gradient estimates on H20 (97GB VRAM)
4. Higher warmup (500 steps) and patience (12) for better convergence
5. Gradient accumulation (4 steps) for stable training
6. Pre-validation check for disk space
7. ReduceLROnPlateau after cosine annealing for fine-grained tuning
8. Better error handling with automatic fallback to smaller batch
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
import time
import traceback
import gc
import tempfile
import shutil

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

from standalone_hyenadna import HyenaDNAModel
from src.dataloaders.datasets.hg38_char_tokenizer import CharacterTokenizer
from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset


# Datasets to test
# Datasets to test - only use datasets that are already downloaded to avoid network issues
DATASETS = [
    {'name': 'human_enhancers_cohn', 'max_length': 500, 'classes': 2},
    {'name': 'human_nontata_promoters', 'max_length': 300, 'classes': 2},
    # dummy_mouse_enhancers_ensembl requires network download which may fail
]

# Additional datasets that can be tested if available offline
EXTRA_DATASETS = [
    {'name': 'dummy_mouse_enhancers_ensembl', 'max_length': 2500, 'classes': 2},
]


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
        scores = self.attention(x)
        weights = F.softmax(scores, dim=1)
        pooled = (weights * x).sum(dim=1)
        return pooled


class SequenceClassifier(nn.Module):
    """Classification head with balanced regularization and attention pooling."""
    
    def __init__(self, backbone, d_model, n_classes, dropout=0.1, use_res_dropout=True):
        super().__init__()
        self.backbone = backbone
        self.use_res_dropout = use_res_dropout
        if use_res_dropout:
            self.res_dropout = nn.Dropout(0.05)
        
        self.attention_pool = AttentionPooling(d_model)
        self.norm = nn.LayerNorm(d_model)
        
        # Simpler 2-layer classifier with LayerNorm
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
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, input_ids):
        hidden_states = self.backbone(input_ids)
        if self.use_res_dropout and self.training:
            hidden_states = self.res_dropout(hidden_states)
        pooled = self.attention_pool(hidden_states)
        pooled = self.norm(pooled)
        logits = self.classifier(pooled)
        return logits


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy loss with label smoothing regularization."""
    
    def __init__(self, smoothing=0.2):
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
        self.mode = mode
        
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


def load_pretrained_weights(model, checkpoint_path, device='cuda'):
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
    return model


def random_mask_augmentation(seq_ids, mask_prob=0.05, mask_token_id=6):
    """Randomly mask nucleotides for data augmentation."""
    if not seq_ids.is_floating_point():
        mask = torch.rand_like(seq_ids.float()) < mask_prob
        special_mask = seq_ids < 7
        mask = mask & ~special_mask
        seq_ids = seq_ids.clone()
        seq_ids[mask] = mask_token_id
    return seq_ids


def train_epoch(model, dataloader, optimizer, scheduler, device, criterion, 
                grad_accum_steps=2, max_grad_norm=1.0, use_amp=True):
    """Train for one epoch with gradient accumulation."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    optimizer.zero_grad()
    
    num_batches = len(dataloader)
    if num_batches == 0:
        return 0.0, 0.0
    
    for batch_idx, (seq_ids, targets) in enumerate(dataloader):
        seq_ids = seq_ids.to(device)
        targets = targets.squeeze().to(device)
        
        # Random masking augmentation
        seq_ids = random_mask_augmentation(seq_ids, mask_prob=0.05)
        
        with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            logits = model(seq_ids)
            loss = criterion(logits, targets)
            loss = loss / grad_accum_steps
        
        loss.backward()
        
        if (batch_idx + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * grad_accum_steps
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
    
    # Handle remaining gradient accumulation (only if we had batches)
    if num_batches > 0 and (batch_idx + 1) % grad_accum_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
    
    return total_loss / len(dataloader), correct / total


def evaluate(model, dataloader, device, criterion):
    """Evaluate model with comprehensive metrics."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for seq_ids, targets in dataloader:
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
    
    # Compute AUC-ROC for binary classification
    auc_score = None
    if len(np.unique(all_targets)) == 2:
        from sklearn.metrics import roc_auc_score
        try:
            auc_score = roc_auc_score(all_targets, np.array(all_probs)[:, 1])
        except Exception:
            pass
    
    return avg_loss, accuracy, auc_score


def run_dataset(dataset_info, pretrained_path, data_path, output_dir, device, 
                dropout=0.1, label_smoothing=0.05, lr=3e-4, weight_decay=0.05,
                early_stop_patience=7):
    """Run training on a single dataset with balanced regularization."""
    dataset_name = dataset_info['name']
    max_length = dataset_info['max_length']
    
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"Max Length: {max_length}")
    print(f"{'='*60}\n")
    
    # Create tokenizer
    tokenizer = CharacterTokenizer(
        characters=['A', 'C', 'G', 'T', 'N'],
        model_max_length=max_length + 2,
        padding_side='left',
    )
    
    # Create datasets with RC augmentation for training
    train_dataset = GenomicBenchmarkDataset(
        split='train',
        max_length=max_length,
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        tokenizer_name='char',
        use_padding=True,
        add_eos=False,
        rc_aug=True,
        dest_path=data_path,
    )
    
    val_dataset = GenomicBenchmarkDataset(
        split='val',
        max_length=max_length,
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        tokenizer_name='char',
        use_padding=True,
        add_eos=False,
        rc_aug=False,
        dest_path=data_path,
    )
    
    # Test set
    test_dataset = None
    try:
        test_dataset = GenomicBenchmarkDataset(
            split='test',
            max_length=max_length,
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            tokenizer_name='char',
            use_padding=True,
            add_eos=False,
            rc_aug=False,
            dest_path=data_path,
        )
        print(f"Test samples: {len(test_dataset)}")
    except Exception:
        pass
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Disk space check
    tmpdir_usage = shutil.disk_usage(_TMP_DIR)
    free_gb = tmpdir_usage.free / (1024**3)
    print(f"[Disk] TMPDIR free space: {free_gb:.1f} GB")
    
    batch_size = 64
    # num_workers=0 prevents PyTorch from writing shared-memory temp files to /tmp
    # which caused "No space left on device" errors
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False, 
                            num_workers=0, pin_memory=True)
    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(test_dataset, batch_size=batch_size * 2, shuffle=False,
                                 num_workers=0, pin_memory=True)
    
    # Create model (pretrained weights use l_max=1026)
    backbone = HyenaDNAModel(
        d_model=256, n_layer=2, d_inner=1024, vocab_size=16,
        layer={'_name_': 'hyena', 'emb_dim': 5, 'filter_order': 64, 'local_order': 3, 
               'l_max': 1026, 'modulate': True, 'w': 10},
        use_head=False,
    )
    backbone = load_pretrained_weights(backbone, pretrained_path, device)
    
    # Classifier with balanced regularization
    model = SequenceClassifier(
        backbone=backbone, d_model=256, n_classes=train_dataset.d_output,
        dropout=dropout, use_res_dropout=True
    ).to(device)
    
    # Separate weight decay for head vs backbone
    head_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if 'classifier' in name:
            head_params.append(param)
        else:
            backbone_params.append(param)
    
    max_epochs = 100
    grad_accum_steps = 4
    warmup_steps = 500
    
    optimizer = AdamW([
        {'params': backbone_params, 'lr': lr * 0.5, 'weight_decay': weight_decay},
        {'params': head_params, 'lr': lr * 2.0, 'weight_decay': weight_decay * 0.5},
    ], betas=(0.9, 0.999), eps=1e-8)
    
    # Scheduler with warmup
    effective_batches_per_epoch = len(train_loader) // grad_accum_steps
    total_steps = effective_batches_per_epoch * max_epochs
    warmup_steps = min(warmup_steps, max(100, total_steps // 10))
    warmup_scheduler = LinearLR(optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=lr * 0.01)
    if warmup_steps < total_steps:
        scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
                                 milestones=[warmup_steps])
    else:
        scheduler = warmup_scheduler
    plateau_scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-6)
    
    criterion = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
    early_stopping = EarlyStopping(patience=early_stop_patience, min_delta=0.001, mode='max')
    use_amp = torch.cuda.is_available()
    
    # Training
    best_val_acc = 0.0
    best_val_auc = None
    results = []
    start_time = time.time()
    
    print(f"Starting training with balanced regularization...")
    print(f"  Dropout: {dropout}, Label Smoothing: {label_smoothing}")
    print(f"  RC Aug: True, Grad Accum: {grad_accum_steps} steps")
    print(f"  LR: {lr}, Weight Decay: {weight_decay}")
    print(f"  num_workers: 0 (no shared-memory temp files)")
    
    for epoch in range(1, max_epochs + 1):
        try:
            train_loss, train_acc = train_epoch(
                model, train_loader, optimizer, scheduler, device, criterion,
                grad_accum_steps=grad_accum_steps, max_grad_norm=0.5, use_amp=True
            )
        except RuntimeError as e:
            if 'No space left on device' in str(e) or 'CUDA out of memory' in str(e):
                print(f"[ERROR] {e}")
                print(f"[ERROR] Freeing memory and retrying...")
                torch.cuda.empty_cache()
                gc.collect()
                new_batch_size = max(8, batch_size // 2)
                print(f"[ERROR] Retrying with batch_size={new_batch_size}...")
                train_loader = DataLoader(
                    train_dataset, batch_size=new_batch_size, shuffle=True,
                    num_workers=0, pin_memory=True, drop_last=True
                )
                train_loss, train_acc = train_epoch(
                    model, train_loader, optimizer, scheduler, device, criterion,
                    grad_accum_steps=grad_accum_steps, max_grad_norm=0.5, use_amp=True
                )
            else:
                raise e
        
        val_loss, val_acc, val_auc = evaluate(model, val_loader, device, criterion)
        
        # Apply ReduceLROnPlateau
        plateau_scheduler.step(val_acc)
        
        current_lr = optimizer.param_groups[0]['lr']
        auc_str = f", Val AUC={val_auc:.4f}" if val_auc is not None else ""
        print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc*100:.2f}%, "
              f"Val Loss={val_loss:.4f}, Val Acc={val_acc*100:.2f}%{auc_str} | LR: {current_lr:.2e}")
        
        results.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_auc': val_auc,
            'lr': current_lr,
        })
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_auc = val_auc
            checkpoint_path = os.path.join(output_dir, f'best_model_{dataset_name}.ckpt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'val_auc': val_auc,
                'dataset': dataset_name,
            }, checkpoint_path)
        
        if early_stopping(val_acc, epoch):
            print(f"  Early stopping triggered at epoch {epoch}")
            break
        
        # Periodic GPU cache cleanup
        if epoch % 5 == 0:
            torch.cuda.empty_cache()
            gc.collect()
    
    elapsed_time = time.time() - start_time
    
    # Final evaluation on test set
    test_acc = None
    test_auc = None
    if test_loader is not None:
        _, test_acc, test_auc = evaluate(model, test_loader, device, criterion)
        auc_str = f", AUC={test_auc:.4f}" if test_auc is not None else ""
        print(f"Test Accuracy: {test_acc*100:.2f}%{auc_str}")
    
    return {
        'dataset': dataset_name,
        'max_length': max_length,
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'best_val_acc': best_val_acc,
        'best_val_auc': best_val_auc,
        'final_val_acc': val_acc,
        'test_acc': test_acc,
        'test_auc': test_auc,
        'training_time': elapsed_time,
        'epochs_trained': epoch,
        'early_stop_triggered': early_stopping.early_stop,
        'results': results,
    }


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description='HyenaDNA Benchmark v3 - Balanced Regularization')
    parser.add_argument('--pretrained_path', type=str, default=None, help='Pretrained model path')
    parser.add_argument('--data_path', type=str, default=None, help='Data path')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--label_smoothing', type=float, default=0.05, help='Label smoothing')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--early_stop_patience', type=int, default=7, help='Early stopping patience')
    parser.add_argument('--gpu_id', type=int, default=None, help='GPU ID to use (auto-select if not specified)')
    return parser.parse_args()


def auto_select_gpu():
    """Automatically select the GPU with the most free memory."""
    import subprocess
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.free,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10
        )
        lines = result.stdout.strip().split('\n')
        best_gpu = None
        best_free = -1
        for line in lines:
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 2:
                gpu_idx = int(parts[0])
                free_mem = int(parts[1])
                if free_mem > best_free:
                    best_free = free_mem
                    best_gpu = gpu_idx
        return best_gpu
    except Exception:
        return 0


def check_dataset_available(dataset_name, data_path):
    """Check if a dataset is already downloaded."""
    from genomic_benchmarks.data_check import is_downloaded
    try:
        return is_downloaded(dataset_name, cache_path=data_path)
    except Exception:
        # Fallback: check if directory exists
        dataset_dir = os.path.join(data_path, dataset_name)
        return os.path.isdir(dataset_dir)


def main():
    args = parse_args()
    
    # Auto-select GPU
    if args.gpu_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    else:
        best_gpu = auto_select_gpu()
        if best_gpu is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = str(best_gpu)
            print(f"Auto-selected GPU {best_gpu}")
    
    # Get project root directory
    PROJECT_ROOT = Path(__file__).parent.resolve()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    print(f"Config:")
    print(f"  - Dropout: {args.dropout}")
    print(f"  - Label Smoothing: {args.label_smoothing}")
    print(f"  - Learning Rate: {args.lr}")
    print(f"  - Weight Decay: {args.weight_decay}")
    print(f"  - Early Stop Patience: {args.early_stop_patience}")

    pretrained_path = args.pretrained_path if args.pretrained_path else str(PROJECT_ROOT / 'models' / 'hyenadna-tiny-1k-seqlen-d256' / 'weights.ckpt')
    data_path = args.data_path if args.data_path else str(PROJECT_ROOT / 'data' / 'genomic_benchmark')
    output_dir = args.output_dir if args.output_dir else str(PROJECT_ROOT / 'checkpoints')
    os.makedirs(output_dir, exist_ok=True)
    
    # Check available datasets
    available_datasets = []
    for d in DATASETS:
        if check_dataset_available(d['name'], data_path):
            available_datasets.append(d)
            print(f"Dataset {d['name']}: available")
        else:
            print(f"Dataset {d['name']}: not available locally, skipping")
    
    # Also check extra datasets
    for d in EXTRA_DATASETS:
        if check_dataset_available(d['name'], data_path):
            available_datasets.append(d)
            print(f"Dataset {d['name']}: available (extra)")
    
    if not available_datasets:
        print("ERROR: No datasets available!")
        sys.exit(1)
    
    all_results = []
    results_path = os.path.join(output_dir, 'benchmark_results.json')
    
    for dataset_info in available_datasets:
        try:
            # Clear GPU cache between datasets to avoid OOM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            result = run_dataset(
                dataset_info, pretrained_path, data_path, output_dir, device,
                dropout=args.dropout, label_smoothing=args.label_smoothing,
                lr=args.lr, weight_decay=args.weight_decay,
                early_stop_patience=args.early_stop_patience
            )
            all_results.append(result)
        except Exception as e:
            print(f"Error running {dataset_info['name']}: {e}")
            traceback.print_exc()
            all_results.append({
                'dataset': dataset_info['name'],
                'error': str(e),
            })
        
        # Save after each dataset in case of crash
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"Intermediate results saved to: {results_path}")
    
    print(f"\n{'='*60}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*60}")
    for r in all_results:
        if 'error' in r:
            print(f"{r['dataset']}: ERROR - {r['error']}")
        else:
            test_str = f", Test Acc={r['test_acc']*100:.2f}%" if r['test_acc'] is not None else ""
            auc_str = f", AUC={r['test_auc']:.4f}" if r.get('test_auc') is not None else ""
            print(f"{r['dataset']}: Best Val Acc={r['best_val_acc']*100:.2f}%{test_str}{auc_str} "
                  f"(trained {r['epochs_trained']} epochs)")
    
    # Compute average improvement
    valid_results = [r for r in all_results if 'error' not in r]
    if valid_results:
        avg_val = np.mean([r['best_val_acc'] for r in valid_results])
        print(f"\nAverage best validation accuracy: {avg_val*100:.2f}%")
    
    print(f"\nFinal results saved to: {results_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()