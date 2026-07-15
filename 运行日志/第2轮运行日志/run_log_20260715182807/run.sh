#!/bin/bash
# ============================================================================
# HyenaDNA: SAM + VAT + Moderate Batch Joint Training Pipeline v6
# 标题: 虚拟对抗训练 + 锐度感知优化 + 适中batch联合训练
#
# v6 改进 (基于v5失败分析):
# 1. batch_size从512/1024降至128 - 大batch对1.6M小模型不利
# 2. LR从4e-3/8e-3降至3e-4 - 避免大batch+高LR导致的不稳定
# 3. SAM rho从0.05降至0.02 - 减小扰动幅度
# 4. VAT weight从0.3降至0.1 - 避免正则化项压倒CE loss
# 5. VAT eps从1.0降至0.5 - 减小对抗扰动幅度
# 6. 梯度累积从1增至2 - 有效batch=256, 保持良好稳定性
# 7. 调度器从per-batch改为per-epoch - 避免过早衰减
# 8. 修复SAM优化器的param_group管理问题
# 9. Label smoothing从0.1降至0.05 - 更温和的正则化
# 10. Dropout从0.15增至0.2 - 更强的正则化
# 11. Weight decay从0.05增至0.1 - 更强的正则化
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

# 使用 GPU 1（有更多空闲内存）
export CUDA_VISIBLE_DEVICES=1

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
echo "Pipeline v6: SAM + VAT + Moderate Batch Training"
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
# 3. 主训练 - human_enhancers_cohn (v6)
# ============================================================================
echo ""
echo "=========================================="
echo "Step 3: Main Training - human_enhancers_cohn"
echo "  (SAM + VAT + Moderate Batch, batch_size=128, grad_accum=2, eff=256)"
echo "=========================================="

python3 "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 128 \
    --lr 3e-4 \
    --weight_decay 0.1 \
    --dropout 0.2 \
    --label_smoothing 0.05 \
    --max_epochs 100 \
    --warmup_epochs 3 \
    --grad_accum_steps 2 \
    --use_sam \
    --sam_rho 0.02 \
    --use_vat \
    --vat_eps 0.5 \
    --vat_xi 1e-6 \
    --vat_weight 0.1 \
    --rc_aug \
    --mask_aug_prob 0.03 \
    --early_stop_patience 10 \
    --num_workers 0 \
    --output_dir "${CKPT_DIR}/human_enhancers_cohn_v6" \
    2>&1 | tee "${LOG_DIR}/train_cohn_v6.log"

echo "human_enhancers_cohn v6 training complete."
echo ""

# ============================================================================
# 4. 主训练 - human_nontata_promoters (v6)
# ============================================================================
echo ""
echo "=========================================="
echo "Step 4: Main Training - human_nontata_promoters"
echo "  (SAM + VAT + Moderate Batch, batch_size=128, grad_accum=2, eff=256)"
echo "=========================================="

python3 "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_nontata_promoters \
    --max_length 300 \
    --batch_size 128 \
    --lr 3e-4 \
    --weight_decay 0.1 \
    --dropout 0.2 \
    --label_smoothing 0.05 \
    --max_epochs 100 \
    --warmup_epochs 3 \
    --grad_accum_steps 2 \
    --use_sam \
    --sam_rho 0.02 \
    --use_vat \
    --vat_eps 0.5 \
    --vat_xi 1e-6 \
    --vat_weight 0.1 \
    --rc_aug \
    --mask_aug_prob 0.03 \
    --early_stop_patience 10 \
    --num_workers 0 \
    --output_dir "${CKPT_DIR}/human_nontata_promoters_v6" \
    2>&1 | tee "${LOG_DIR}/train_promoters_v6.log"

echo "human_nontata_promoters v6 training complete."
echo ""

# ============================================================================
# 5. 基准测试 - 所有可用数据集 (v6)
# ============================================================================
echo ""
echo "=========================================="
echo "Step 5: Benchmark All Datasets"
echo "  (SAM + VAT + Moderate Batch v6)"
echo "=========================================="

python3 "${PROJECT_ROOT}/run_benchmark.py" \
    --batch_size 128 \
    --lr 3e-4 \
    --weight_decay 0.1 \
    --dropout 0.2 \
    --label_smoothing 0.05 \
    --early_stop_patience 10 \
    --use_sam \
    --sam_rho 0.02 \
    --use_vat \
    --vat_eps 0.5 \
    --vat_xi 1e-6 \
    --vat_weight 0.1 \
    --grad_accum_steps 2 \
    --output_dir "${CKPT_DIR}/benchmark_v6" \
    2>&1 | tee "${LOG_DIR}/benchmark_v6.log"

echo "Benchmark v6 complete."
echo ""

# ============================================================================
# 6. 汇总结果
# ============================================================================
echo ""
echo "=========================================="
echo "Step 6: Results Summary"
echo "=========================================="

echo ""
echo "===== Training Results Summary (v6) ====="
echo ""

extract_best_val() {
    local logfile="$1"
    local label="$2"
    if [ -f "${LOG_DIR}/${logfile}" ]; then
        local best_val=$(grep -oP "Best validation accuracy: \K[0-9.]+" "${LOG_DIR}/${logfile}" | tail -1)
        local final_val=$(grep -oP "Final validation accuracy: \K[0-9.]+" "${LOG_DIR}/${logfile}" | tail -1)
        local final_test=$(grep -oP "Final test accuracy: \K[0-9.]+" "${LOG_DIR}/${logfile}" | tail -1)
        if [ -n "${best_val}" ]; then
            echo "${label}: Best Val=${best_val}%"
            [ -n "${final_val}" ] && echo "${label}: Final Val=${final_val}%"
            [ -n "${final_test}" ] && echo "${label}: Final Test=${final_test}%"
        else
            echo "${label}: results not found"
        fi
    else
        echo "${label}: log file not found"
    fi
}

extract_best_val "train_cohn_v6.log" "v6 SAM+VAT (cohn)"
extract_best_val "train_promoters_v6.log" "v6 SAM+VAT (promoters)"

# Compare with baseline
echo ""
echo "===== Comparison with Baseline ====="
echo "Baseline (from baseline.md):"
echo "  human_enhancers_cohn: 72.32%"
echo "  human_nontata_promoters: 95.68%"
echo ""
echo "v5 (previous round):"
echo "  human_enhancers_cohn: 71.91%"
echo "  human_nontata_promoters: 82.29%"
echo ""
echo "v6 (this round):"
if [ -f "${LOG_DIR}/train_cohn_v6.log" ]; then
    grep -oP "Best validation accuracy: [0-9.]+" "${LOG_DIR}/train_cohn_v6.log" | tail -1
fi
if [ -f "${LOG_DIR}/train_promoters_v6.log" ]; then
    grep -oP "Best validation accuracy: [0-9.]+" "${LOG_DIR}/train_promoters_v6.log" | tail -1
fi

echo ""
echo "===== GPU Utilization Report ====="
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader

echo ""
echo "=========================================="
echo "Pipeline v6 Complete!"
echo "End Time: $(date)"
echo "=========================================="