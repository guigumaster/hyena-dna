#!/bin/bash
# ============================================================
# HyenaDNA 改进版训练脚本
# 改进内容：反向互补数据增强 + 强正则化策略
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
export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=8
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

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
# 使用改进后的 train_finetune.py
# 预期效果: 验证准确率从 72.32% 提升至 75-77%
# ============================================================
echo ""
echo "========================================"
echo "任务1: human_enhancers_cohn 单数据集训练"
echo "改进: RC增强 + Dropout0.3 + 标签平滑 + 早停"
echo "========================================"

cd "${PROJECT_ROOT}" || exit 1

python3 -u "${PROJECT_ROOT}/train_finetune.py" \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --batch_size 64 \
    --lr 5e-4 \
    --weight_decay 0.15 \
    --max_epochs 100 \
    --dropout 0.3 \
    --label_smoothing 0.1 \
    --rc_aug \
    --early_stop_patience 10 \
    --pretrained_path "${PRETRAINED_PATH}" \
    --data_path "${DATA_PATH}" \
    --output_dir "${OUTPUT_DIR}" 2>&1 | tee "${LOG_DIR}/train_human_enhancers_cohn_${TIMESTAMP}.log"

# ============================================================
# 任务2: 多数据集基准测试
# 测试所有数据集的改进效果
# ============================================================
echo ""
echo "========================================"
echo "任务2: 多数据集基准测试"
echo "测试数据集: human_enhancers_cohn, human_nontata_promoters, dummy_mouse_enhancers_ensembl"
echo "========================================"

python3 -u "${PROJECT_ROOT}/run_benchmark.py" \
    --pretrained_path "${PRETRAINED_PATH}" \
    --data_path "${DATA_PATH}" \
    --output_dir "${OUTPUT_DIR}" 2>&1 | tee "${LOG_DIR}/benchmark_${TIMESTAMP}.log"

# ============================================================
# 任务3: 使用 Lightning 框架训练 (Hydra 配置)
# 使用改进后的 config 配置
# ============================================================
echo ""
echo "========================================"
echo "任务3: Lightning + Hydra 框架训练"
echo "使用改进配置: rc_aug=true, resid_dropout=0.1, label_smoothing=0.1"
echo "========================================"

python3 -m train \
    wandb=null \
    experiment=hg38/genomic_benchmark \
    dataset.dataset_name=human_enhancers_cohn \
    train.pretrained_model_path="${PRETRAINED_PATH}" \
    model.d_model=256 \
    model.d_inner=1024 \
    model.resid_dropout=0.1 \
    model.embed_dropout=0.1 \
    model.layer.l_max=1026 \
    dataset.max_length=500 \
    dataset.rc_aug=true \
    trainer.max_epochs=50 \
    trainer.devices=1 \
    train.global_batch_size=128 \
    optimizer.lr=5e-4 \
    optimizer.weight_decay=0.15 \
    2>&1 | tee "${LOG_DIR}/lightning_train_${TIMESTAMP}.log"

# ============================================================
# 任务4: 对比实验 - 无改进的基线
# 用于验证改进效果
# ============================================================
echo ""
echo "========================================"
echo "任务4: 基线对比实验 (无改进)"
echo "rc_aug=false, dropout=0.1, 无标签平滑, 无早停"
echo "========================================"

# 创建临时基线配置文件
BASELINE_CONFIG="${PROJECT_ROOT}/configs/experiment/hg38/genomic_benchmark_baseline.yaml"
if [ ! -f "${BASELINE_CONFIG}" ]; then
    cp "${PROJECT_ROOT}/configs/experiment/hg38/genomic_benchmark.yaml" "${BASELINE_CONFIG}"
    # 临时修改为基线设置
    sed -i 's/rc_aug: true/rc_aug: false/' "${BASELINE_CONFIG}"
    sed -i 's/resid_dropout: 0.1/resid_dropout: 0.0/' "${BASELINE_CONFIG}"
fi

python3 -m train \
    wandb=null \
    experiment=hg38/genomic_benchmark_baseline \
    dataset.dataset_name=human_enhancers_cohn \
    train.pretrained_model_path="${PRETRAINED_PATH}" \
    model.d_model=256 \
    model.d_inner=1024 \
    model.layer.l_max=1026 \
    dataset.max_length=500 \
    trainer.max_epochs=10 \
    trainer.devices=1 \
    train.global_batch_size=128 \
    2>&1 | tee "${LOG_DIR}/baseline_${TIMESTAMP}.log"

echo ""
echo "========================================"
echo "所有任务执行完成!"
echo "日志文件: ${LOG_DIR}/"
echo "检查点: ${OUTPUT_DIR}/"
echo "预期改进: human_enhancers_cohn 验证准确率从 72.32% 提升至 75-77%"
echo "========================================"