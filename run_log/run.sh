#!/bin/bash
# ============================================================================
# HyenaDNA Enhanced Training Pipeline
# ============================================================================
# Description:
#   - Uses available pretrained model: hyenadna-tiny-1k-seqlen-d256
#   - Learnable Attention Pooling (replaces mean pooling)
#   - Layer-wise learning rates (backbone low, head high)
#   - Label smoothing, early stopping, cosine LR with warmup
#   - Mixed precision (AMP) training
#   - Gradient accumulation
#   - Proper train/val/test evaluation
# ============================================================================

# Don't exit on error to allow pipeline to continue
set +e
set -x  # Print commands

# ============================================================================
# 0. Environment Setup
# ============================================================================
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

# 项目根目录（绝对路径）
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/be88d0cd-5030-45e8-b58f-288799fcf704/hyena-dna/code/09a9323a-e071-4a79-b6f4-ff5069cff07b/hyena-dna"
MODEL_DIR="${PROJECT_ROOT}/models"
DATA_DIR="${PROJECT_ROOT}/data"
CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints_enhanced"
LOGS_DIR="${PROJECT_ROOT}/run_log"

# 创建目录
mkdir -p "${MODEL_DIR}/hyenadna-tiny-1k-seqlen-d256"
mkdir -p "${DATA_DIR}/genomic_benchmark"
mkdir -p "${CHECKPOINT_DIR}"
mkdir -p "${LOGS_DIR}"

# ============================================================================
# 1. Hardware Information
# ============================================================================
echo "===== Hardware Information ====="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
echo "GPU Memory:"
nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits
echo "================================"

# ============================================================================
# 2. Verify Pretrained Model
# ============================================================================
echo ""
echo "===== Step 1: Verify pretrained model ====="

if [ -f "${MODEL_DIR}/hyenadna-tiny-1k-seqlen-d256/weights.ckpt" ]; then
    echo "Model weights found at ${MODEL_DIR}/hyenadna-tiny-1k-seqlen-d256/weights.ckpt"
    echo "Model size:"
    ls -lh "${MODEL_DIR}/hyenadna-tiny-1k-seqlen-d256/weights.ckpt"
else
    echo "ERROR: Model weights not found at ${MODEL_DIR}/hyenadna-tiny-1k-seqlen-d256/weights.ckpt"
    echo "Available models:"
    ls -la "${MODEL_DIR}/"
    exit 1
fi

echo "Model config:"
cat "${MODEL_DIR}/hyenadna-tiny-1k-seqlen-d256/config.json"

# ============================================================================
# 3. Dataset Verification
# ============================================================================
echo ""
echo "===== Step 2: Verify dataset ====="

python3 -c "
import os
from pathlib import Path

data_path = '${DATA_DIR}/genomic_benchmark/human_enhancers_cohn'
if os.path.exists(data_path):
    train_dir = os.path.join(data_path, 'train')
    test_dir = os.path.join(data_path, 'test')
    n_train = len([f for f in os.listdir(os.path.join(train_dir, '0'))]) if os.path.exists(os.path.join(train_dir, '0')) else 0
    n_train += len([f for f in os.listdir(os.path.join(train_dir, '1'))]) if os.path.exists(os.path.join(train_dir, '1')) else 0
    n_test = len([f for f in os.listdir(os.path.join(test_dir, '0'))]) if os.path.exists(os.path.join(test_dir, '0')) else 0
    n_test += len([f for f in os.listdir(os.path.join(test_dir, '1'))]) if os.path.exists(os.path.join(test_dir, '1')) else 0
    print(f'Dataset found: {data_path}')
    print(f'  Train samples: {n_train}')
    print(f'  Test samples: {n_test}')
else:
    print(f'Dataset not found at {data_path}. Will be auto-downloaded during training.')
" 2>&1 | tee "${LOGS_DIR}/dataset_check.log"

# ============================================================================
# 4. Enhanced Training on human_enhancers_cohn
# ============================================================================
echo ""
echo "===== Step 3: Enhanced Fine-tuning on human_enhancers_cohn ====="
echo "Model: hyenadna-tiny-1k (d_model=256, n_layer=2)"
echo "Pooling: Attention Pooling (learnable)"
echo "LR: Layer-wise (backbone: 6e-5, head: 3e-3)"
echo "Label Smoothing: 0.1, Early Stopping: patience=5"
echo "AMP: Enabled, Gradient Accumulation: 2 steps"
echo "============================================"

cd "${PROJECT_ROOT}"

# 运行增强训练脚本
python3 -u "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 32 \
    --max_epochs 50 \
    --lr 6e-4 \
    --head_lr 3e-3 \
    --backbone_lr_mult 0.1 \
    --label_smoothing 0.1 \
    --early_stop_patience 5 \
    --dropout 0.2 \
    --gradient_accumulation 2 \
    --use_amp \
    --rc_aug \
    --output_dir "${CHECKPOINT_DIR}" \
    2>&1 | tee "${LOGS_DIR}/train_human_enhancers_cohn.log"

echo "Training completed! Check log at ${LOGS_DIR}/train_human_enhancers_cohn.log"

# ============================================================================
# 5. Enhanced Training on human_nontata_promoters
# ============================================================================
echo ""
echo "===== Step 4: Enhanced Fine-tuning on human_nontata_promoters ====="

python3 -u "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_nontata_promoters \
    --max_length 300 \
    --batch_size 32 \
    --max_epochs 50 \
    --lr 6e-4 \
    --head_lr 3e-3 \
    --backbone_lr_mult 0.1 \
    --label_smoothing 0.1 \
    --early_stop_patience 5 \
    --dropout 0.2 \
    --gradient_accumulation 2 \
    --use_amp \
    --rc_aug \
    --output_dir "${CHECKPOINT_DIR}" \
    2>&1 | tee "${LOGS_DIR}/train_human_nontata_promoters.log"

echo "Training completed! Check log at ${LOGS_DIR}/train_human_nontata_promoters.log"

# ============================================================================
# 6. Full Benchmark (all datasets) 
# ============================================================================
echo ""
echo "===== Step 5: Full Benchmark Testing ====="

python3 -u "${PROJECT_ROOT}/run_benchmark.py" \
    2>&1 | tee "${LOGS_DIR}/benchmark_all.log"

echo "Benchmark completed! Check log at ${LOGS_DIR}/benchmark_all.log"

# ============================================================================
# 7. Evaluation of Best Model
# ============================================================================
echo ""
echo "===== Step 6: Evaluate Best Model ====="

BEST_MODEL="${CHECKPOINT_DIR}/best_model.ckpt"
if [ -f "${BEST_MODEL}" ]; then
    echo "Best model found at: ${BEST_MODEL}"
    echo "Model size:"
    ls -lh "${BEST_MODEL}"
else
    echo "No best model found yet. Train the model first."
fi

# ============================================================================
# 8. Summary of Results
# ============================================================================
echo ""
echo "===== SUMMARY ====="
echo "Project Root: ${PROJECT_ROOT}"
echo "Model: hyenadna-tiny-1k (d_model=256, n_layer=2)"
echo "Improvements:"
echo "  1. Attention Pooling (learnable)"
echo "  2. Layer-wise Learning Rates (backbone: 0.1x, head: 10x)"
echo "  3. Label Smoothing: 0.1"
echo "  4. Early Stopping: patience=5"
echo "  5. Cosine LR with Warmup"
echo "  6. Mixed Precision (AMP) Training"
echo "  7. Gradient Accumulation (2 steps)"
echo "  8. Reverse Complement Augmentation"
echo "  9. Test Set Evaluation"
echo ""
echo "Checkpoints: ${CHECKPOINT_DIR}"
echo "Logs: ${LOGS_DIR}"
echo ""

# 打印最佳结果
if [ -f "${CHECKPOINT_DIR}/training_results.json" ]; then
    echo "Best validation accuracy from training:"
    python3 -c "
import json
with open('${CHECKPOINT_DIR}/training_results.json') as f:
    data = json.load(f)
print(f'  Best Val Acc: {data[\"best_val_acc\"]*100:.2f}%')
print(f'  Final Val Acc: {data[\"final_val_acc\"]*100:.2f}%')
print(f'  Test Acc: {data[\"test_acc\"]*100:.2f}%')
print(f'  Total Time: {data[\"total_time_min\"]:.1f} min')
" 2>/dev/null || echo "  (results file not yet available)"
fi

# 打印 benchmark 结果
if [ -f "${CHECKPOINT_DIR}/benchmark_results.json" ]; then
    echo "Benchmark results:"
    python3 -c "
import json
with open('${CHECKPOINT_DIR}/benchmark_results.json') as f:
    data = json.load(f)
for r in data:
    if 'error' in r:
        print(f'  {r[\"dataset\"]}: ERROR - {r[\"error\"]}')
    else:
        print(f'  {r[\"dataset\"]}:')
        print(f'    Best Val Acc = {r[\"best_val_acc\"]*100:.2f}%')
        print(f'    Test Acc = {r[\"test_acc\"]*100:.2f}%')
        print(f'    Training Time = {r[\"training_time\"]/60:.1f} min')
" 2>/dev/null || echo "  (benchmark results not yet available)"
fi

echo ""
echo "===== DONE ====="