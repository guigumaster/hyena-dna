#!/usr/bin/env python
"""
HyenaDNA Benchmark Script - Run fine-tuning on multiple GenomicBenchmarks datasets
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
import time

from standalone_hyenadna import HyenaDNAModel
from src.dataloaders.datasets.hg38_char_tokenizer import CharacterTokenizer
from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset


# Datasets to test
DATASETS = [
    {'name': 'human_enhancers_cohn', 'max_length': 500, 'classes': 2},
    {'name': 'human_nontata_promoters', 'max_length': 300, 'classes': 2},
    {'name': 'dummy_mouse_enhancers_ensembl', 'max_length': 2500, 'classes': 2},
]


class SequenceClassifier(nn.Module):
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
        logits = self.classifier(pooled)
        return logits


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
    return model


def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for seq_ids, targets in dataloader:
        seq_ids = seq_ids.to(device)
        targets = targets.squeeze().to(device)
        
        optimizer.zero_grad()
        logits = model(seq_ids)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
    
    return total_loss / len(dataloader), correct / total


def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for seq_ids, targets in dataloader:
            seq_ids = seq_ids.to(device)
            targets = targets.squeeze().to(device)
            
            logits = model(seq_ids)
            loss = F.cross_entropy(logits, targets)
            
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    
    return total_loss / len(dataloader), correct / total


def run_dataset(dataset_info, pretrained_path, data_path, output_dir, device):
    """Run training on a single dataset."""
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
    
    # Create datasets
    train_dataset = GenomicBenchmarkDataset(
        split='train',
        max_length=max_length,
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        tokenizer_name='char',
        use_padding=True,
        add_eos=False,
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
        dest_path=data_path,
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # Create model
    backbone = HyenaDNAModel(
        d_model=256, n_layer=2, d_inner=1024, vocab_size=16,
        layer={'_name_': 'hyena', 'emb_dim': 5, 'filter_order': 64, 'local_order': 3, 
               'l_max': 1026, 'modulate': True, 'w': 10},
        use_head=False,
    )
    backbone = load_pretrained_weights(backbone, pretrained_path, device)
    
    model = SequenceClassifier(backbone=backbone, d_model=256, n_classes=train_dataset.d_output, dropout=0.1).to(device)
    
    # Optimizer
    lr = 6e-4
    max_epochs = 30
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    total_steps = len(train_loader) * max_epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr*0.1)
    
    # Training
    best_val_acc = 0.0
    results = []
    start_time = time.time()
    
    for epoch in range(1, max_epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        
        print(f"Epoch {epoch}: Train Acc={train_acc*100:.2f}%, Val Acc={val_acc*100:.2f}%")
        
        results.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
        })
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
    
    elapsed_time = time.time() - start_time
    
    return {
        'dataset': dataset_name,
        'max_length': max_length,
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'best_val_acc': best_val_acc,
        'final_val_acc': val_acc,
        'training_time': elapsed_time,
        'epochs': max_epochs,
        'results': results,
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    pretrained_path = '/inspire/cpfs/project/sais-ai-for-science-code/public/sais_all_model/biology/hyena-dna/models/hyenadna-tiny-1k-seqlen-d256/weights.ckpt'
    data_path = '/inspire/cpfs/project/sais-ai-for-science-code/public/sais_all_model/biology/hyena-dna/data/genomic_benchmark'
    output_dir = '/inspire/cpfs/project/sais-ai-for-science-code/public/sais_all_model/biology/hyena-dna/checkpoints'
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = []
    
    for dataset_info in DATASETS:
        try:
            result = run_dataset(dataset_info, pretrained_path, data_path, output_dir, device)
            all_results.append(result)
        except Exception as e:
            print(f"Error running {dataset_info['name']}: {e}")
            all_results.append({
                'dataset': dataset_info['name'],
                'error': str(e),
            })
    
    # Save all results
    results_path = os.path.join(output_dir, 'benchmark_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*60}")
    for r in all_results:
        if 'error' in r:
            print(f"{r['dataset']}: ERROR - {r['error']}")
        else:
            print(f"{r['dataset']}: Best Val Acc = {r['best_val_acc']*100:.2f}%")
    
    print(f"\nResults saved to: {results_path}")


if __name__ == '__main__':
    main()