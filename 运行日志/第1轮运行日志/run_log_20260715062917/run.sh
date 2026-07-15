#!/bin/bash
# ============================================================
# HyenaDNA 改进版训练脚本 v3
# 改进内容：
#   1. 反向互补数据增强 (RC Augmentation)
#   2. 随机核苷酸掩码 (Random Masking, 5%)
#   3. 适度正则化 (Dropout 0.2, Label Smoothing 0.1)
#   4. 注意力池化 (Attention Pooling)
#   5. 梯度累积 (Gradient Accumulation)
#   6. 学习率预热 (LR Warmup)
#   7. 早停策略 (Early Stopping, patience=5)
#   8. 测试集评估 (Test Set Evaluation)
#   9. 混合精度训练 (BF16 AMP)
#  10. GPU缓存清理避免OOM
#  11. 中间结果实时保存
# ============================================================

# 项目根目录（绝对路径）
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/be88d0cd-5030-45e8-b58f-288799fcf704/hyena-dna/code/e6c7ffb0-3877-4a55-b4e0-22f4232e46cb/hyena-dna"

# 预训练模型路径
PRETRAINED_PATH="${PROJECT_ROOT}/models/hyenadna-tiny-1k-seqlen-d256/weights.ckpt"

# 数据路径
DATA_PATH="${PROJECT_ROOT}/data/genomic_benchmark"

# 输出目录
OUTPUT_DIR="${PROJECT_ROOT}/checkpoints"

# 日志目录
LOG_DIR="${PROJECT_ROOT}/run_log"

# 确保目录存在
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${LOG_DIR}"

# 当前时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

# ============================================================
# 硬件信息检查
# ============================================================
echo "========================================"
echo "硬件信息检查"
echo "========================================"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader 2>/dev/null || echo "N/A"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "GPU数量: $(nvidia-smi -L 2>/dev/null | wc -l)"
echo "========================================"

# ============================================================
# 任务1: 单数据集训练 (human_enhancers_cohn)
# 使用改进后的 train_finetune.py v3
# 预期效果: 验证准确率 > 72.32% (baseline水平)
# ============================================================
echo ""
echo "========================================"
echo "任务1: human_enhancers_cohn 单数据集训练"
echo "配置: RC增强 + 随机掩码 + Dropout0.2 + 标签平滑0.1 + 注意力池化 + 梯度累积 + 早停"
echo "========================================"

cd "${PROJECT_ROOT}" || exit 1

python3 -u "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 32 \
    --lr 5e-4 \
    --weight_decay 0.1 \
    --max_epochs 100 \
    --dropout 0.2 \
    --label_smoothing 0.1 \
    --rc_aug \
    --mask_aug_prob 0.05 \
    --warmup_steps 100 \
    --grad_accum_steps 2 \
    --early_stop_patience 5 \
    --pretrained_path "${PRETRAINED_PATH}" \
    --data_path "${DATA_PATH}" \
    --output_dir "${OUTPUT_DIR}" 2>&1 | tee "${LOG_DIR}/train_human_enhancers_cohn_${TIMESTAMP}.log"

# 记录任务1结果并清理GPU缓存
TASK1_EXIT_CODE=$?
echo "任务1退出码: ${TASK1_EXIT_CODE}"
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null

# ============================================================
# 任务2: 多数据集基准测试
# 测试所有数据集的改进效果
# ============================================================
echo ""
echo "========================================"
echo "任务2: 多数据集基准测试"
echo "测试数据集: human_enhancers_cohn, human_nontata_promoters, dummy_mouse_enhancers_ensembl"
echo "========================================"

# 在运行基准测试前再次确保清理GPU缓存
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null

python3 -u "${PROJECT_ROOT}/run_benchmark.py" \
    --pretrained_path "${PRETRAINED_PATH}" \
    --data_path "${DATA_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --dropout 0.2 \
    --label_smoothing 0.1 \
    --lr 5e-4 \
    --weight_decay 0.1 \
    --early_stop_patience 5 2>&1 | tee "${LOG_DIR}/benchmark_${TIMESTAMP}.log"

TASK2_EXIT_CODE=$?
echo "任务2退出码: ${TASK2_EXIT_CODE}"

echo ""
echo "========================================"
echo "所有任务执行完成!"
echo "日志文件: ${LOG_DIR}/"
echo "检查点: ${OUTPUT_DIR}/"
echo "========================================"