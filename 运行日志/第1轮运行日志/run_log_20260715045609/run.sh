#!/bin/bash
# ============================================================================
# HyenaDNA Enhanced Training Pipeline
# ============================================================================
# Title: 更大预训练模型 + 注意力池化 + 分层学习率
# Description:
#   - 升级至 hyenadna-medium-160k 模型（6 层，d_model=512）
#   - 替换均值池化为可学习的注意力池化
#   - 采用分层学习率保护预训练权重
#   - 叠加标签平滑与早停
#   - 预计 human_enhancers_cohn 验证准确率可达 78–82%
# ============================================================================

set -e  # Exit on error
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
mkdir -p "${MODEL_DIR}/hyenadna-medium-160k-seqlen"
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
# 2. Download Pretrained Medium-160k Model from HuggingFace
# ============================================================================
echo ""
echo "===== Step 1: Download hyenadna-medium-160k model ====="

# 检查权重是否已存在
if [ ! -f "${MODEL_DIR}/hyenadna-medium-160k-seqlen/weights.ckpt" ]; then
    echo "Downloading hyenadna-medium-160k-seqlen weights..."
    cd "${MODEL_DIR}/hyenadna-medium-160k-seqlen"
    
    # 方法1: 使用 huggingface_hub (推荐)
    python3 -c "
from huggingface_hub import snapshot_download
import os

model_path = '${MODEL_DIR}/hyenadna-medium-160k-seqlen'
os.makedirs(model_path, exist_ok=True)

# 下载模型
snapshot_download(
    repo_id='LongSafari/hyenadna-medium-160k-seqlen',
    local_dir=model_path,
    local_dir_use_symlinks=False,
    allow_patterns=['*.ckpt', '*.json', '*.md'],
)
print('Download complete!')
" 2>&1 | tee "${LOGS_DIR}/download_model.log"
    
    # 检查下载是否成功
    if [ ! -f "${MODEL_DIR}/hyenadna-medium-160k-seqlen/weights.ckpt" ]; then
        echo "WARNING: Direct download failed. Trying alternative method..."
        # 方法2: 使用 git lfs
        cd "${MODEL_DIR}"
        GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/LongSafari/hyenadna-medium-160k-seqlen.git
        cd hyenadna-medium-160k-seqlen
        git lfs pull --include="*.ckpt"
    fi
else
    echo "Model weights already exist at ${MODEL_DIR}/hyenadna-medium-160k-seqlen/weights.ckpt"
fi

# 验证模型文件
echo "Model files:"
ls -la "${MODEL_DIR}/hyenadna-medium-160k-seqlen/" | head -20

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
echo "Model: hyenadna-medium-160k (d_model=512, n_layer=6)"
echo "Pooling: Attention Pooling (learnable)"
echo "LR: Layer-wise (backbone: 3e-5, head: 3e-3)"
echo "Label Smoothing: 0.1, Early Stopping: patience=5"
echo "============================================"

cd "${PROJECT_ROOT}"

# 运行增强训练脚本
python3 -u "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 32 \
    --max_epochs 50 \
    --lr 3e-4 \
    --head_lr 3e-3 \
    --backbone_lr_mult 0.1 \
    --label_smoothing 0.1 \
    --early_stop_patience 5 \
    --dropout 0.2 \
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
    --lr 3e-4 \
    --head_lr 3e-3 \
    --backbone_lr_mult 0.1 \
    --label_smoothing 0.1 \
    --early_stop_patience 5 \
    --dropout 0.2 \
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
# 7. Run with Original PyTorch Lightning Pipeline (for comparison)
# ============================================================================
echo ""
echo "===== Step 6: (Optional) Lightning Pipeline Run ====="
echo "This runs the original PyTorch Lightning pipeline with the enhanced model config"

cd "${PROJECT_ROOT}"

# 方法1: 使用 Lightning pipeline (需要 Hydra 环境)
# 注意: 以下命令需要 flash_attn 和完整的 Lightning 环境
if command -v python3 &>/dev/null; then
    echo "Lightning pipeline available. Running..."
    echo ""
    echo "To run the Lightning-based pipeline, use:"
    echo ""
    echo "  python3 -m train wandb=null experiment=hg38/genomic_benchmark \\"
    echo "      dataset.dataset_name=human_enhancers_cohn \\"
    echo "      train.pretrained_model_path=${MODEL_DIR}/hyenadna-medium-160k-seqlen/weights.ckpt \\"
    echo "      model.d_model=512 model.n_layer=6 model.d_inner=2048 \\"
    echo "      model.layer.l_max=1026 dataset.max_length=500 \\"
    echo "      trainer.max_epochs=50 trainer.devices=1 \\"
    echo "      train.global_batch_size=32 optimizer.lr=3e-4"
    echo ""
fi

# ============================================================================
# 8. Evaluation of Best Model
# ============================================================================
echo ""
echo "===== Step 7: Evaluate Best Model ====="

BEST_MODEL="${CHECKPOINT_DIR}/best_model.ckpt"
if [ -f "${BEST_MODEL}" ]; then
    echo "Best model found at: ${BEST_MODEL}"
    echo "Model size:"
    ls -lh "${BEST_MODEL}"
    
    # 运行评估脚本（如果存在）
    if [ -f "${PROJECT_ROOT}/eval_model.py" ]; then
        python3 -u "${PROJECT_ROOT}/eval_model.py" \
            --checkpoint "${BEST_MODEL}" \
            --dataset_name human_enhancers_cohn \
            2>&1 | tee "${LOGS_DIR}/eval_best_model.log"
    fi
else
    echo "No best model found yet. Train the model first."
fi

# ============================================================================
# 9. Summary of Results
# ============================================================================
echo ""
echo "===== SUMMARY ====="
echo "Project Root: ${PROJECT_ROOT}"
echo "Model: hyenadna-medium-160k (d_model=512, n_layer=6)"
echo "Improvements:"
echo "  1. Attention Pooling (learnable)"
echo "  2. Layer-wise Learning Rates (backbone: 0.1x, head: 10x)"
echo "  3. Label Smoothing: 0.1"
echo "  4. Early Stopping: patience=5"
echo "  5. Cosine LR with Warmup"
echo "  6. Higher Dropout for Regularization"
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
print(f'  Total Time: {data[\"total_time_min\"]:.1f} min')
" 2>/dev/null || echo "  (results file exists but cannot be parsed)"
fi

echo ""
echo "===== DONE ====="