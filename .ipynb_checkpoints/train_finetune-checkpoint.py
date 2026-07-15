#!/usr/bin/env python
"""
HyenaDNA Fine-tuning Script (Standalone)

This script fine-tunes HyenaDNA on GenomicBenchmarks datasets without requiring flash_attn.
It performs real fine-tuning with:
- Training loop with optimizer
- Loss calculation and backpropagation
- Parameter updates
- Checkpoint saving
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np
from pathlib import Path

# Import standalone model
from standalone_hyenadna import HyenaDNAModel
from src.dataloaders.datasets.hg38_char_tokenizer import CharacterTokenizer
from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset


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
    return model


class SequenceClassifier(nn.Module):
    """Classification head on top of HyenaDNA backbone."""
    
    def __init__(self, backbone, d_model, n_classes, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes)
        )
        
    def forward(self, input_ids):
        # Get embeddings from backbone
        hidden_states = self.backbone(input_ids)  # (B, L, D)
        # Pool over sequence dimension (mean pooling)
        pooled = hidden_states.mean(dim=1)  # (B, D)
        # Classify
        logits = self.classifier(pooled)  # (B, n_classes)
        return logits


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, (seq_ids, targets) in enumerate(progress_bar):
        seq_ids = seq_ids.to(device)
        targets = targets.squeeze().to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(seq_ids)
        loss = F.cross_entropy(logits, targets)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        # Metrics
        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': total_loss / (batch_idx + 1),
            'acc': 100. * correct / total,
            'lr': scheduler.get_last_lr()[0]
        })
    
    return total_loss / len(dataloader), correct / total


def evaluate(model, dataloader, device):
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for seq_ids, targets in tqdm(dataloader, desc="Evaluating"):
            seq_ids = seq_ids.to(device)
            targets = targets.squeeze().to(device)
            
            logits = model(seq_ids)
            loss = F.cross_entropy(logits, targets)
            
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    
    return total_loss / len(dataloader), correct / total


def main():
    # Configuration
    config = {
        # Model
        'd_model': 256,
        'n_layer': 2,
        'd_inner': 1024,
        'vocab_size': 16,  # Match pretrained model
        'layer': {
            '_name_': 'hyena',
            'emb_dim': 5,
            'filter_order': 64,
            'local_order': 3,
            'l_max': 1026,
            'modulate': True,
            'w': 10,
        },
        
        # Training
        'max_epochs': 50,
        'batch_size': 64,
        'lr': 6e-4,
        'weight_decay': 0.1,
        'warmup_steps': 100,
        'max_length': 500,
        
        # Data
        'dataset_name': 'human_enhancers_cohn',
        'data_path': '/inspire/cpfs/project/sais-ai-for-science-code/public/sais_all_model/biology/hyena-dna/data/genomic_benchmark',
        'pretrained_path': '/inspire/cpfs/project/sais-ai-for-science-code/public/sais_all_model/biology/hyena-dna/models/hyenadna-tiny-1k-seqlen-d256/weights.ckpt',
        
        # Output
        'output_dir': '/inspire/cpfs/project/sais-ai-for-science-code/public/sais_all_model/biology/hyena-dna/checkpoints',
    }
    
    # Create output directory
    os.makedirs(config['output_dir'], exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create tokenizer
    tokenizer = CharacterTokenizer(
        characters=['A', 'C', 'G', 'T', 'N'],
        model_max_length=config['max_length'] + 2,
        padding_side='left',
    )
    
    # Create datasets
    print(f"Loading dataset: {config['dataset_name']}")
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
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=4,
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
        dropout=0.1,
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.999),
    )
    
    # Create scheduler
    total_steps = len(train_loader) * config['max_epochs']
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=config['lr'] * 0.1,
    )
    
    # Training loop
    best_val_acc = 0.0
    results = []
    
    print("\nStarting training...")
    for epoch in range(1, config['max_epochs'] + 1):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, device, epoch
        )
        
        # Evaluate
        val_loss, val_acc = evaluate(model, val_loader, device)
        
        # Log results
        print(f"\nEpoch {epoch}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")
        
        results.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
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
                'config': config,
            }, checkpoint_path)
            print(f"  Saved best model with val_acc: {val_acc*100:.2f}%")
    
    # Save final results
    results_path = os.path.join(config['output_dir'], 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump({
            'config': config,
            'results': results,
            'best_val_acc': best_val_acc,
        }, f, indent=2)
    
    print(f"\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc*100:.2f}%")
    print(f"Results saved to: {results_path}")


if __name__ == '__main__':
    main()