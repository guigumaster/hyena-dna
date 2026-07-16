#!/bin/bash
# ============================================================================
# HyenaDNA: SAM + VAT + Mixup + SWA Training Pipeline v9 (Fixed)
# 标题: 修复了loss显示、标签平滑、VAT权重等问题的v9版本
#
# v9 改进 (基于v8失败分析):
# 1. 修复loss显示bug (CE/VAT被乘以grad_accum_steps)
# 2. 降低标签平滑: 0.1 -> 0.01 (防止过正则化)
# 3. 降低VAT权重: 0.2 -> 0.05 (防止过正则化)
# 4. 添加VAT权重warmup (0 -> 目标值, 10个epoch)
# 5. 修复SAM第二步: 现在包含mixup损失
# 6. 简化mixup: 避免重复计算
# 7. 提高学习率: backbone=lr*0.8, head=lr*3.0
# 8. 移除梯度中心化 (引起不稳定)
# ============================================================================

set -e
set -x

# ============================================================================
# 0. 环境变量与路径设置
# ============================================================================
export PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/be88d0cd-5030-45e8-b58f-288799fcf704/hyena-dna/code/80186d58-29be-43d3-b6fb-81fdecdadc1d/hyena-dna"

cd "${PROJECT_ROOT}"

# 设置临时目录到项目目录（避免 /tmp 空间不足）
export TMPDIR="${PROJECT_ROOT}/tmp"
export TEMP="${PROJECT_ROOT}/tmp"
export TMP="${PROJECT_ROOT}/tmp"
mkdir -p "${TMPDIR}"

# 使用 GPU 0（H20 97GB VRAM）
export CUDA_VISIBLE_DEVICES=0

# 设置 PyTorch 内存分配策略（减少碎片化）
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# 创建日志目录
LOG_DIR="${PROJECT_ROOT}/run_log"
mkdir -p "${LOG_DIR}"

# 创建检查点目录
CKPT_DIR="${PROJECT_ROOT}/checkpoints"
mkdir -p "${CKPT_DIR}"

# 打印硬件信息
echo "=========================================="
echo "Hardware Information:"
echo "=========================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
echo ""

echo "=========================================="
echo "Pipeline v9: Fixed SAM + VAT + Mixup + SWA"
echo "=========================================="
echo "Project Root: ${PROJECT_ROOT}"
echo "Start Time: $(date)"
echo ""

# ============================================================================
# 1. 环境准备
# ============================================================================
echo ""
echo "=========================================="
echo "Step 1: Environment Check"
echo "=========================================="

python3 --version
pip3 list 2>/dev/null | grep -E "torch|transformers|einops|genomic-benchmarks|tqdm|scikit-learn" || echo "Some packages may need installation"

echo "Environment check complete."
echo ""

# ============================================================================
# 2. 清理临时文件
# ============================================================================
echo ""
echo "=========================================="
echo "Step 2: Cleanup Temporary Files"
echo "=========================================="

find "${PROJECT_ROOT}/tmp" -name "torch_*" -type f -delete 2>/dev/null || true
find "${PROJECT_ROOT}/tmp" -name "*.nfs" -type f -delete 2>/dev/null || true
find "${PROJECT_ROOT}/tmp" -name "tmp*" -type f -delete 2>/dev/null || true
ls -t "${CKPT_DIR}"/*.ckpt 2>/dev/null | tail -n +11 | xargs rm -f 2>/dev/null || true

echo "Cleanup complete."
echo ""

# ============================================================================
# 3. 主训练 - human_enhancers_cohn (v9)
# ============================================================================
echo ""
echo "=========================================="
echo "Step 3: Main Training - human_enhancers_cohn"
echo "  (v9: Fixed SAM + VAT + Mixup + SWA, batch_size=256, grad_accum=4, eff=1024)"
echo "=========================================="

python3 "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 256 \
    --lr 5e-4 \
    --weight_decay 0.1 \
    --dropout 0.3 \
    --label_smoothing 0.01 \
    --max_epochs 100 \
    --warmup_epochs 5 \
    --grad_accum_steps 4 \
    --use_sam \
    --sam_rho 0.05 \
    --use_vat \
    --vat_eps 1.0 \
    --vat_xi 1e-6 \
    --vat_weight 0.05 \
    --use_mixup \
    --mixup_alpha 0.3 \
    --use_swa \
    --swa_start 50 \
    --swa_decay 0.999 \
    --rc_aug \
    --mask_aug_prob 0.03 \
    --early_stop_patience 15 \
    --num_workers 0 \
    --output_dir "${CKPT_DIR}/human_enhancers_cohn_v9" \
    2>&1 | tee "${LOG_DIR}/train_cohn_v9.log"

echo "human_enhancers_cohn v9 training complete."
echo ""

# ============================================================================
# 4. 主训练 - human_nontata_promoters (v9)
# ============================================================================
echo ""
echo "=========================================="
echo "Step 4: Main Training - human_nontata_promoters"
echo "  (v9: Fixed SAM + VAT + Mixup + SWA, batch_size=256, grad_accum=4, eff=1024)"
echo "=========================================="

python3 "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_nontata_promoters \
    --max_length 300 \
    --batch_size 256 \
    --lr 5e-4 \
    --weight_decay 0.1 \
    --dropout 0.3 \
    --label_smoothing 0.01 \
    --max_epochs 100 \
    --warmup_epochs 5 \
    --grad_accum_steps 4 \
    --use_sam \
    --sam_rho 0.05 \
    --use_vat \
    --vat_eps 1.0 \
    --vat_xi 1e-6 \
    --vat_weight 0.05 \
    --use_mixup \
    --mixup_alpha 0.3 \
    --use_swa \
    --swa_start 50 \
    --swa_decay 0.999 \
    --rc_aug \
    --mask_aug_prob 0.03 \
    --early_stop_patience 15 \
    --num_workers 0 \
    --output_dir "${CKPT_DIR}/human_nontata_promoters_v9" \
    2>&1 | tee "${LOG_DIR}/train_promoters_v9.log"

echo "human_nontata_promoters v9 training complete."
echo ""

# ============================================================================
# 5. 基准测试 - 所有可用数据集 (v9)
# ============================================================================
echo ""
echo "=========================================="
echo "Step 5: Benchmark All Datasets"
echo "  (v9: Fixed SAM + VAT + Mixup + SWA)"
echo "=========================================="

python3 "${PROJECT_ROOT}/run_benchmark.py" \
    --batch_size 256 \
    --lr 5e-4 \
    --weight_decay 0.1 \
    --dropout 0.3 \
    --label_smoothing 0.01 \
    --early_stop_patience 15 \
    --use_sam \
    --sam_rho 0.05 \
    --use_vat \
    --vat_eps 1.0 \
    --vat_xi 1e-6 \
    --vat_weight 0.05 \
    --use_mixup \
    --mixup_alpha 0.3 \
    --use_swa \
    --swa_start 50 \
    --grad_accum_steps 4 \
    --output_dir "${CKPT_DIR}/benchmark_v9" \
    2>&1 | tee "${LOG_DIR}/benchmark_v9.log"

echo "Benchmark v9 complete."
echo ""

# ============================================================================
# 6. 汇总结果
# ============================================================================
echo ""
echo "=========================================="
echo "Step 6: Results Summary"
echo "=========================================="

echo ""
echo "===== Training Results Summary (v9) ====="
echo ""

extract_best_val() {
    local logfile="$1"
    local label="$2"
    if [ -f "${LOG_DIR}/${logfile}" ]; then
        local best_val=$(grep -oP "Best validation accuracy: \K[0-9.]+" "${LOG_DIR}/${logfile}" | tail -1)
        local final_val=$(grep -oP "Final validation accuracy: \K[0-9.]+" "${LOG_DIR}/${logfile}" | tail -1)
        local final_test=$(grep -oP "Final test accuracy: \K[0-9.]+" "${LOG_DIR}/${logfile}" | tail -1)
        local best_auc=$(grep -oP "Best validation AUC-ROC: \K[0-9.]+" "${LOG_DIR}/${logfile}" | tail -1)
        if [ -n "${best_val}" ]; then
            echo "${label}: Best Val=${best_val}%"
            [ -n "${final_val}" ] && echo "${label}: Final Val=${final_val}%"
            [ -n "${final_test}" ] && echo "${label}: Final Test=${final_test}%"
            [ -n "${best_auc}" ] && echo "${label}: Best AUC=${best_auc}"
        else
            echo "${label}: results not found"
        fi
    else
        echo "${label}: log file not found"
    fi
}

extract_best_val "train_cohn_v9.log" "v9 SAM+VAT+Mixup+SWA (cohn)"
extract_best_val "train_promoters_v9.log" "v9 SAM+VAT+Mixup+SWA (promoters)"

# Compare with baseline and previous versions
echo ""
echo "===== Comparison with Baseline ====="
echo "Baseline (from baseline.md):"
echo "  human_enhancers_cohn: 72.32%"
echo "  human_nontata_promoters: 95.68%"
echo ""
echo "v8 (previous round):"
echo "  human_enhancers_cohn: 72.71% (display bug inflated CE/VAT by 4x)"
echo "  human_nontata_promoters: 94.09%"
echo ""
echo "v9 (this round - fixed):"
if [ -f "${LOG_DIR}/train_cohn_v9.log" ]; then
    grep -oP "Best validation accuracy: [0-9.]+" "${LOG_DIR}/train_cohn_v9.log" | tail -1
fi
if [ -f "${LOG_DIR}/train_promoters_v9.log" ]; then
    grep -oP "Best validation accuracy: [0-9.]+" "${LOG_DIR}/train_promoters_v9.log" | tail -1
fi

echo ""
echo "===== GPU Utilization Report ====="
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader

echo ""
echo "=========================================="
echo "Pipeline v9 Complete!"
echo "End Time: $(date)"
echo "=========================================="