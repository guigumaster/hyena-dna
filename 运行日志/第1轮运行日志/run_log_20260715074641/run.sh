#!/bin/bash
# ============================================================
# HyenaDNA 改进版训练脚本 v5 - 修复磁盘空间与性能提升
#
# 核心改进：
#   1. TMPDIR 指向项目目录（15TB空间），避免 /tmp 磁盘满错误
#   2. 清理废弃的 torch 临时文件
#   3. 自动选择空闲GPU，避免OOM
#   4. 反向互补数据增强 (RC Augmentation)
#   5. 轻量随机核苷酸掩码 (Random Masking, 3%)
#   6. 适度正则化 (Dropout 0.15, Label Smoothing 0.05)
#   7. 注意力池化 + LayerNorm (Attention Pooling + LayerNorm)
#   8. 梯度累积 (Gradient Accumulation, 4 steps)
#   9. 学习率预热 + Cosine退火 + ReduceLROnPlateau
#  10. 早停策略 (Early Stopping, patience=12)
#  11. 测试集评估 + AUC-ROC指标
#  12. 混合精度训练 (BF16 AMP)
#  13. GPU缓存定期清理 + 自动降级机制
#  14. num_workers=0 避免共享内存临时文件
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

# 临时文件目录（项目目录有15TB空间，避免/tmp磁盘满）
export TMPDIR="${PROJECT_ROOT}/tmp"
export TEMP="${PROJECT_ROOT}/tmp"
export TMP="${PROJECT_ROOT}/tmp"
mkdir -p "${TMPDIR}"

# 确保目录存在
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${LOG_DIR}"

# 清理废弃的 torch 临时文件
find "${TMPDIR}" -name 'torch_*' -type f -delete 2>/dev/null

# 当前时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# ============================================================
# 自动选择最佳GPU
# ============================================================
echo "========================================"
echo "GPU状态检查与自动选择"
echo "========================================"

# 显示所有GPU状态
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null

# 自动选择空闲GPU最多的设备
BEST_GPU=$(python3 -c "
import subprocess, sys
result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free,memory.total', '--format=csv,noheader,nounits'],
    capture_output=True, text=True, timeout=10)
lines = result.stdout.strip().split('\n')
best_gpu, best_free = None, -1
for line in lines:
    parts = [p.strip() for p in line.split(',')]
    if len(parts) >= 2:
        gpu_idx = int(parts[0])
        free_mem = int(parts[1])
        if free_mem > best_free:
            best_free = free_mem
            best_gpu = gpu_idx
if best_gpu is not None:
    print(best_gpu)
else:
    print(0)
" 2>/dev/null)

if [ -z "${BEST_GPU}" ]; then
    BEST_GPU=0
fi

export CUDA_VISIBLE_DEVICES=${BEST_GPU}
echo "选择GPU: ${BEST_GPU}"
echo ""

# 设置环境变量
export OMP_NUM_THREADS=8
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export TORCH_DATA_SHARING_STRATEGY=file_system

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
# 配置: 平衡正则化 (Dropout 0.1, Label Smoothing 0.05, Mask 2%)
# 预期效果: 验证准确率 > 72.32% (baseline水平)
# ============================================================
echo ""
echo "========================================"
echo "任务1: human_enhancers_cohn 单数据集训练"
echo "配置: RC增强 + 掩码3% + Dropout0.15 + 标签平滑0.05 + AttentionPool + LayerNorm + 梯度累积x4 + 早停patience=12"
echo "========================================"

cd "${PROJECT_ROOT}" || exit 1

python3 -u "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 64 \
    --lr 5e-4 \
    --weight_decay 0.05 \
    --max_epochs 100 \
    --dropout 0.15 \
    --label_smoothing 0.05 \
    --rc_aug \
    --mask_aug_prob 0.03 \
    --warmup_steps 500 \
    --grad_accum_steps 4 \
    --early_stop_patience 12 \
    --num_workers 0 \
    --pretrained_path "${PRETRAINED_PATH}" \
    --data_path "${DATA_PATH}" \
    --output_dir "${OUTPUT_DIR}" 2>&1 | tee "${LOG_DIR}/train_human_enhancers_cohn_${TIMESTAMP}.log"

# 记录任务1结果并清理GPU缓存
TASK1_EXIT_CODE=$?
echo "任务1退出码: ${TASK1_EXIT_CODE}"
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null

# ============================================================
# 任务2: 多数据集基准测试
# 测试所有已下载数据集的改进效果
# ============================================================
echo ""
echo "========================================"
echo "任务2: 多数据集基准测试"
echo "测试数据集: human_enhancers_cohn, human_nontata_promoters (自动跳过未下载的数据集)"
echo "========================================"

# 在运行基准测试前再次确保清理GPU缓存
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null

python3 -u "${PROJECT_ROOT}/run_benchmark.py" \
    --pretrained_path "${PRETRAINED_PATH}" \
    --data_path "${DATA_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --dropout 0.15 \
    --label_smoothing 0.05 \
    --lr 5e-4 \
    --weight_decay 0.05 \
    --early_stop_patience 12 2>&1 | tee "${LOG_DIR}/benchmark_${TIMESTAMP}.log"

TASK2_EXIT_CODE=$?
echo "任务2退出码: ${TASK2_EXIT_CODE}"

echo ""
echo "========================================"
echo "所有任务执行完成!"
echo "日志文件: ${LOG_DIR}/"
echo "检查点: ${OUTPUT_DIR}/"
echo "========================================"