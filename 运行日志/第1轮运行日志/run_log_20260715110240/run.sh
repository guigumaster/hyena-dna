#!/bin/bash
# ============================================================================
# HyenaDNA: SAM + VAT + Large Batch Joint Training Pipeline
# 标题: 虚拟对抗训练 + 锐度感知优化 + 超大batch联合训练
# 
# 说明：
#   本脚本利用 H20 GPU (97GB VRAM) 的资源优势，通过结合
#   1. SAM (Sharpness-Aware Minimization) 优化器
#   2. VAT (Virtual Adversarial Training) 虚拟对抗训练
#   3. 超大batch训练 (batch_size=512-1024)
#   从损失景观优化的根本角度提升模型泛化能力。
#   
#   预期效果：验证准确率从 73.79% 提升至 76-78%
# ============================================================================

set -e  # 出错时停止执行
set -x  # 打印执行的命令（方便调试）

# ============================================================================
# 0. 环境变量与路径设置
# ============================================================================
# 项目根目录（绝对路径）
export PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/be88d0cd-5030-45e8-b58f-288799fcf704/hyena-dna/code/80186d58-29be-43d3-b6fb-81fdecdadc1d/hyena-dna"

# 切换到项目目录
cd "${PROJECT_ROOT}"

# 设置临时目录到项目目录（避免 /tmp 空间不足）
export TMPDIR="${PROJECT_ROOT}/tmp"
export TEMP="${PROJECT_ROOT}/tmp"
export TMP="${PROJECT_ROOT}/tmp"
mkdir -p "${TMPDIR}"

# 设置 CUDA 可见设备（使用 GPU 0，可根据需要调整）
export CUDA_VISIBLE_DEVICES=0

# 设置 PyTorch 内存分配策略（减少碎片化）
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256

# 创建日志目录
LOG_DIR="${PROJECT_ROOT}/run_log"
mkdir -p "${LOG_DIR}"

# 创建检查点目录
CKPT_DIR="${PROJECT_ROOT}/checkpoints"
mkdir -p "${CKPT_DIR}"

# 创建临时目录
mkdir -p "${PROJECT_ROOT}/tmp"

# 打印硬件信息
echo "=========================================="
echo "Hardware Information:"
echo "=========================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
echo ""

echo "=========================================="
echo "Pipeline: SAM + VAT + Large Batch Training"
echo "=========================================="
echo "Project Root: ${PROJECT_ROOT}"
echo "Start Time: $(date)"
echo ""

# ============================================================================
# 1. 环境准备 - 检查依赖
# ============================================================================
echo ""
echo "=========================================="
echo "Step 1: Environment Check"
echo "=========================================="

# 检查 Python
python3 --version
pip3 list 2>/dev/null | grep -E "torch|transformers|einops|genomic-benchmarks|tqdm|scikit-learn" || echo "Some packages may need installation"

echo "Environment check complete."
echo ""

# ============================================================================
# 2. 清理操作 - 释放磁盘空间
# ============================================================================
echo ""
echo "=========================================="
echo "Step 2: Cleanup Temporary Files"
echo "=========================================="

# 清理旧的 PyTorch 临时文件
find "${PROJECT_ROOT}/tmp" -name "torch_*" -type f -delete 2>/dev/null || true
find "${PROJECT_ROOT}/tmp" -name "*.nfs" -type f -delete 2>/dev/null || true

# 清理旧的检查点（保留最新 5 个）
ls -t "${CKPT_DIR}"/*.ckpt 2>/dev/null | tail -n +6 | xargs rm -f 2>/dev/null || true

echo "Cleanup complete."
echo ""

# ============================================================================
# 3. 单数据集训练 - human_enhancers_cohn (主要评估数据集)
# ============================================================================
echo ""
echo "=========================================="
echo "Step 3: Train on human_enhancers_cohn"
echo "  (SAM + VAT + Large Batch, batch_size=512)"
echo "=========================================="

python3 "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 512 \
    --lr 4e-3 \
    --weight_decay 0.05 \
    --dropout 0.15 \
    --label_smoothing 0.1 \
    --max_epochs 100 \
    --warmup_steps 500 \
    --grad_accum_steps 1 \
    --use_sam \
    --sam_rho 0.05 \
    --use_vat \
    --vat_eps 1.0 \
    --vat_xi 1e-6 \
    --vat_weight 0.3 \
    --rc_aug \
    --mask_aug_prob 0.03 \
    --early_stop_patience 12 \
    --num_workers 0 \
    --output_dir "${CKPT_DIR}/human_enhancers_cohn_sam_vat" \
    2>&1 | tee "${LOG_DIR}/train_cohn_sam_vat.log"

echo "human_enhancers_cohn training complete."
echo ""

# ============================================================================
# 4. 单数据集训练 - human_nontata_promoters
# ============================================================================
echo ""
echo "=========================================="
echo "Step 4: Train on human_nontata_promoters"
echo "  (SAM + VAT + Large Batch, batch_size=1024)"
echo "=========================================="

python3 "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_nontata_promoters \
    --max_length 300 \
    --batch_size 1024 \
    --lr 8e-3 \
    --weight_decay 0.05 \
    --dropout 0.15 \
    --label_smoothing 0.1 \
    --max_epochs 100 \
    --warmup_steps 500 \
    --grad_accum_steps 1 \
    --use_sam \
    --sam_rho 0.05 \
    --use_vat \
    --vat_eps 1.0 \
    --vat_xi 1e-6 \
    --vat_weight 0.3 \
    --rc_aug \
    --mask_aug_prob 0.03 \
    --early_stop_patience 12 \
    --num_workers 0 \
    --output_dir "${CKPT_DIR}/human_nontata_promoters_sam_vat" \
    2>&1 | tee "${LOG_DIR}/train_promoters_sam_vat.log"

echo "human_nontata_promoters training complete."
echo ""

# ============================================================================
# 5. 多数据集基准测试（所有可用数据集）
# ============================================================================
echo ""
echo "=========================================="
echo "Step 5: Benchmark All Datasets"
echo "  (SAM + VAT + Large Batch)"
echo "=========================================="

python3 "${PROJECT_ROOT}/run_benchmark.py" \
    --batch_size 512 \
    --lr 4e-3 \
    --weight_decay 0.05 \
    --dropout 0.15 \
    --label_smoothing 0.1 \
    --early_stop_patience 12 \
    --use_sam \
    --sam_rho 0.05 \
    --use_vat \
    --vat_eps 1.0 \
    --vat_xi 1e-6 \
    --vat_weight 0.3 \
    --grad_accum_steps 1 \
    --output_dir "${CKPT_DIR}/benchmark_sam_vat" \
    2>&1 | tee "${LOG_DIR}/benchmark_sam_vat.log"

echo "Benchmark complete."
echo ""

# ============================================================================
# 6. 消融实验：仅 SAM（无 VAT）
# ============================================================================
echo ""
echo "=========================================="
echo "Step 6: Ablation - SAM Only (no VAT)"
echo "=========================================="

python3 "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 512 \
    --lr 4e-3 \
    --weight_decay 0.05 \
    --dropout 0.15 \
    --label_smoothing 0.1 \
    --max_epochs 100 \
    --warmup_steps 500 \
    --grad_accum_steps 1 \
    --use_sam \
    --sam_rho 0.05 \
    --no_vat \
    --rc_aug \
    --mask_aug_prob 0.03 \
    --early_stop_patience 12 \
    --num_workers 0 \
    --output_dir "${CKPT_DIR}/abl_sam_only" \
    2>&1 | tee "${LOG_DIR}/abl_sam_only.log"

echo "SAM only ablation complete."
echo ""

# ============================================================================
# 7. 消融实验：仅 VAT（无 SAM）
# ============================================================================
echo ""
echo "=========================================="
echo "Step 7: Ablation - VAT Only (no SAM)"
echo "=========================================="

python3 "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 512 \
    --lr 4e-3 \
    --weight_decay 0.05 \
    --dropout 0.15 \
    --label_smoothing 0.1 \
    --max_epochs 100 \
    --warmup_steps 500 \
    --grad_accum_steps 1 \
    --no_sam \
    --use_vat \
    --vat_eps 1.0 \
    --vat_xi 1e-6 \
    --vat_weight 0.3 \
    --rc_aug \
    --mask_aug_prob 0.03 \
    --early_stop_patience 12 \
    --num_workers 0 \
    --output_dir "${CKPT_DIR}/abl_vat_only" \
    2>&1 | tee "${LOG_DIR}/abl_vat_only.log"

echo "VAT only ablation complete."
echo ""

# ============================================================================
# 8. 消融实验：基线（无SAM、无VAT，小batch）
# ============================================================================
echo ""
echo "=========================================="
echo "Step 8: Ablation - Baseline (no SAM, no VAT, small batch)"
echo "=========================================="

python3 "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 64 \
    --lr 5e-4 \
    --weight_decay 0.05 \
    --dropout 0.15 \
    --label_smoothing 0.1 \
    --max_epochs 100 \
    --warmup_steps 500 \
    --grad_accum_steps 4 \
    --no_sam \
    --no_vat \
    --rc_aug \
    --mask_aug_prob 0.03 \
    --early_stop_patience 12 \
    --num_workers 0 \
    --output_dir "${CKPT_DIR}/abl_baseline" \
    2>&1 | tee "${LOG_DIR}/abl_baseline.log"

echo "Baseline ablation complete."
echo ""

# ============================================================================
# 9. 汇总结果
# ============================================================================
echo ""
echo "=========================================="
echo "Step 9: Results Summary"
echo "=========================================="

echo ""
echo "===== Training Results Summary ====="
echo ""

# 提取各实验的最佳验证准确率
extract_best_val() {
    local logfile="$1"
    local label="$2"
    if [ -f "${LOG_DIR}/${logfile}" ]; then
        local best_val=$(grep -oP "Best validation accuracy: \K[0-9.]+" "${LOG_DIR}/${logfile}" | tail -1)
        echo "${label}: ${best_val}%"
    else
        echo "${label}: log file not found"
    fi
}

extract_best_val "train_cohn_sam_vat.log" "SAM+VAT+Large Batch (cohn)"
extract_best_val "train_promoters_sam_vat.log" "SAM+VAT+Large Batch (promoters)"
extract_best_val "abl_sam_only.log" "Ablation: SAM only (cohn)"
extract_best_val "abl_vat_only.log" "Ablation: VAT only (cohn)"
extract_best_val "abl_baseline.log" "Ablation: Baseline (cohn)"

echo ""
echo "===== GPU Utilization Report ====="
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader

echo ""
echo "=========================================="
echo "Pipeline Complete!"
echo "End Time: $(date)"
echo "=========================================="