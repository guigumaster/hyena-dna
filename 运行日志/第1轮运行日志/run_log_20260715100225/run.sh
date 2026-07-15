#!/bin/bash
# =============================================================================
# HyenaDNA 稳健微调 — 运行脚本 (Focal Loss + EMA + TTA + SGDR)
# =============================================================================
# 项目根目录（绝对路径）
export PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/be88d0cd-5030-45e8-b58f-288799fcf704/hyena-dna/code/14bf0df6-6cf6-4fdc-8d4a-e32dba551a9c/hyena-dna"

# 日志目录
LOG_DIR="${PROJECT_ROOT}/run_log"
mkdir -p "${LOG_DIR}"

# 预训练模型路径
TINY_CKPT="${PROJECT_ROOT}/models/hyenadna-tiny-1k-seqlen-d256/weights.ckpt"
MEDIUM_CKPT="${PROJECT_ROOT}/models/hyenadna-medium-160k-seqlen/weights.ckpt"

# 数据路径
DATA_PATH="${PROJECT_ROOT}/data/genomic_benchmark"

# GPU 配置
export CUDA_VISIBLE_DEVICES=0  # 单卡训练（H20 97GB 显存）
NUM_GPUS=1

# ============================================================================
# 系统环境检测
# ============================================================================
echo "=========================================="
echo "   HyenaDNA 稳健微调运行脚本"
echo "=========================================="
echo "项目根目录: ${PROJECT_ROOT}"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null)"
echo "GPU 显存: $(nvidia-smi --query-gpu=memory.total --format=csv,noheader -i 0 2>/dev/null)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "运行时间: $(date)"
echo "=========================================="

# ============================================================================
# 步骤 1: 单数据集训练 — human_enhancers_cohn
# ============================================================================
echo ""
echo "=========================================="
echo " [Step 1] 单数据集训练 — human_enhancers_cohn"
echo " 模型: hyenadna-tiny-1k-seqlen-d256"
echo " 改进: Focal Loss(γ=2.0) + EMA(decay=0.999) + TTA(n=5) + SGDR(T0=500)"
echo "=========================================="

cd "${PROJECT_ROOT}" && python -u train_finetune.py \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --d_model 256 \
    --n_layer 2 \
    --d_inner 1024 \
    --vocab_size 12 \
    --l_max 1026 \
    --max_epochs 50 \
    --batch_size 32 \
    --lr 6e-4 \
    --head_lr 3e-3 \
    --backbone_lr_mult 0.1 \
    --weight_decay 0.05 \
    --warmup_steps 200 \
    --label_smoothing 0.1 \
    --dropout 0.2 \
    --gradient_accumulation 2 \
    --use_amp \
    --rc_aug \
    --focal_gamma 2.0 \
    --ema_decay 0.999 \
    --ema_eval \
    --use_tta \
    --n_tta 5 \
    --sgdr_t0 500 \
    --sgdr_t_mult 2 \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.001 \
    --data_path "${DATA_PATH}" \
    --pretrained_path "${TINY_CKPT}" \
    --output_dir "${PROJECT_ROOT}/checkpoints_enhanced/human_enhancers_cohn_v3" \
    2>&1 | tee "${LOG_DIR}/train_human_enhancers_cohn_v3.log"

echo " [Step 1] 完成 — 日志: ${LOG_DIR}/train_human_enhancers_cohn_v3.log"
# 清理 GPU 缓存
python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true

# ============================================================================
# 步骤 2: 单数据集训练 — human_nontata_promoters
# ============================================================================
echo ""
echo "=========================================="
echo " [Step 2] 单数据集训练 — human_nontata_promoters"
echo "=========================================="

cd "${PROJECT_ROOT}" && python -u train_finetune.py \
    --dataset_name human_nontata_promoters \
    --max_length 300 \
    --d_model 256 \
    --n_layer 2 \
    --d_inner 1024 \
    --vocab_size 12 \
    --l_max 1026 \
    --max_epochs 50 \
    --batch_size 32 \
    --lr 6e-4 \
    --head_lr 3e-3 \
    --backbone_lr_mult 0.1 \
    --weight_decay 0.05 \
    --warmup_steps 200 \
    --label_smoothing 0.1 \
    --dropout 0.2 \
    --gradient_accumulation 2 \
    --use_amp \
    --rc_aug \
    --focal_gamma 2.0 \
    --ema_decay 0.999 \
    --ema_eval \
    --use_tta \
    --n_tta 5 \
    --sgdr_t0 500 \
    --sgdr_t_mult 2 \
    --early_stop_patience 5 \
    --early_stop_min_delta 0.001 \
    --data_path "${DATA_PATH}" \
    --pretrained_path "${TINY_CKPT}" \
    --output_dir "${PROJECT_ROOT}/checkpoints_enhanced/human_nontata_promoters_v3" \
    2>&1 | tee "${LOG_DIR}/train_human_nontata_promoters_v3.log"

echo " [Step 2] 完成 — 日志: ${LOG_DIR}/train_human_nontata_promoters_v3.log"

# ============================================================================
# 步骤 3: 多数据集基准测试 (自动化 benchmark)
# ============================================================================
echo ""
echo "=========================================="
echo " [Step 3] 多数据集基准测试"
echo " 数据集: human_enhancers_cohn + human_nontata_promoters"
echo "=========================================="

cd "${PROJECT_ROOT}" && python -u run_benchmark.py \
    2>&1 | tee "${LOG_DIR}/benchmark_all_v3.log"

echo " [Step 3] 完成 — 日志: ${LOG_DIR}/benchmark_all_v3.log"

# ============================================================================
# 步骤 4: 使用更大模型 (medium-160k) 进行训练
# ============================================================================
echo ""
echo "=========================================="
echo " [Step 4] 更大模型训练 — hyenadna-medium-160k-seqlen"
echo " 模型: d_model=512, n_layer=6, d_inner=2048"
echo "=========================================="

if [ -f "${MEDIUM_CKPT}" ]; then
    cd "${PROJECT_ROOT}" && python -u train_finetune.py \
        --dataset_name human_enhancers_cohn \
        --max_length 500 \
        --d_model 512 \
        --n_layer 6 \
        --d_inner 2048 \
        --vocab_size 12 \
        --l_max 160002 \
        --max_epochs 50 \
        --batch_size 16 \
        --lr 3e-4 \
        --head_lr 2e-3 \
        --backbone_lr_mult 0.05 \
        --weight_decay 0.05 \
        --warmup_steps 200 \
        --label_smoothing 0.1 \
        --dropout 0.2 \
        --gradient_accumulation 4 \
        --use_amp \
        --rc_aug \
        --focal_gamma 2.0 \
        --ema_decay 0.999 \
        --ema_eval \
        --use_tta \
        --n_tta 5 \
        --sgdr_t0 500 \
        --sgdr_t_mult 2 \
        --early_stop_patience 7 \
        --early_stop_min_delta 0.001 \
        --data_path "${DATA_PATH}" \
        --pretrained_path "${MEDIUM_CKPT}" \
        --output_dir "${PROJECT_ROOT}/checkpoints_enhanced/human_enhancers_cohn_medium_v3" \
        2>&1 | tee "${LOG_DIR}/train_human_enhancers_cohn_medium_v3.log"
    echo " [Step 4] 完成 — 日志: ${LOG_DIR}/train_human_enhancers_cohn_medium_v3.log"
else
    echo " [Step 4] 跳过 — medium-160k 模型权重不存在 (${MEDIUM_CKPT})"
    echo " 请先下载 hyenadna-medium-160k-seqlen 权重到 ${PROJECT_ROOT}/models/hyenadna-medium-160k-seqlen/"
    echo " 下载地址: https://huggingface.co/LongSafari/hyenadna-medium-160k-seqlen"
fi

# ============================================================================
# 步骤 5: 消融实验 — 对比各改进的效果
# ============================================================================
echo ""
echo "=========================================="
echo " [Step 5] 消融实验 — 各改进效果对比"
echo "=========================================="

# 5a: 无 Focal Loss (gamma=0)
echo "--- 5a: 无 Focal Loss (γ=0) ---"
cd "${PROJECT_ROOT}" && python -u train_finetune.py \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --d_model 256 --n_layer 2 --d_inner 1024 --vocab_size 12 --l_max 1026 \
    --max_epochs 50 --batch_size 32 --lr 6e-4 --head_lr 3e-3 \
    --backbone_lr_mult 0.1 --weight_decay 0.05 --warmup_steps 200 \
    --label_smoothing 0.1 --dropout 0.2 --gradient_accumulation 2 \
    --use_amp --rc_aug \
    --focal_gamma 0.0 \
    --ema_decay 0.999 --ema_eval \
    --use_tta --n_tta 5 \
    --sgdr_t0 500 --sgdr_t_mult 2 \
    --early_stop_patience 5 --early_stop_min_delta 0.001 \
    --data_path "${DATA_PATH}" --pretrained_path "${TINY_CKPT}" \
    --output_dir "${PROJECT_ROOT}/checkpoints_enhanced/ablation_no_focal" \
    2>&1 | tee "${LOG_DIR}/ablation_no_focal.log"

# 5b: 无 EMA (decay=0.0 禁用 EMA)
echo "--- 5b: 无 EMA ---"
cd "${PROJECT_ROOT}" && python -u train_finetune.py \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --d_model 256 --n_layer 2 --d_inner 1024 --vocab_size 12 --l_max 1026 \
    --max_epochs 50 --batch_size 32 --lr 6e-4 --head_lr 3e-3 \
    --backbone_lr_mult 0.1 --weight_decay 0.05 --warmup_steps 200 \
    --label_smoothing 0.1 --dropout 0.2 --gradient_accumulation 2 \
    --use_amp --rc_aug \
    --focal_gamma 2.0 \
    --ema_decay 0.0 \
    --use_tta --n_tta 5 \
    --sgdr_t0 500 --sgdr_t_mult 2 \
    --early_stop_patience 5 --early_stop_min_delta 0.001 \
    --data_path "${DATA_PATH}" --pretrained_path "${TINY_CKPT}" \
    --output_dir "${PROJECT_ROOT}/checkpoints_enhanced/ablation_no_ema" \
    2>&1 | tee "${LOG_DIR}/ablation_no_ema.log"

# 5c: 无 TTA (n_tta=0 禁用 TTA)
echo "--- 5c: 无 TTA ---"
cd "${PROJECT_ROOT}" && python -u train_finetune.py \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --d_model 256 --n_layer 2 --d_inner 1024 --vocab_size 12 --l_max 1026 \
    --max_epochs 50 --batch_size 32 --lr 6e-4 --head_lr 3e-3 \
    --backbone_lr_mult 0.1 --weight_decay 0.05 --warmup_steps 200 \
    --label_smoothing 0.1 --dropout 0.2 --gradient_accumulation 2 \
    --use_amp --rc_aug \
    --focal_gamma 2.0 \
    --ema_decay 0.999 --ema_eval \
    --n_tta 0 \
    --sgdr_t0 500 --sgdr_t_mult 2 \
    --early_stop_patience 5 --early_stop_min_delta 0.001 \
    --data_path "${DATA_PATH}" --pretrained_path "${TINY_CKPT}" \
    --output_dir "${PROJECT_ROOT}/checkpoints_enhanced/ablation_no_tta" \
    2>&1 | tee "${LOG_DIR}/ablation_no_tta.log"

# 5d: 无 SGDR (sgdr_t0=0 退化为普通余弦退火)
echo "--- 5d: 无 SGDR (普通余弦退火) ---"
cd "${PROJECT_ROOT}" && python -u train_finetune.py \
    --dataset_name human_enhancers_cohn \
    --max_length 500 \
    --d_model 256 --n_layer 2 --d_inner 1024 --vocab_size 12 --l_max 1026 \
    --max_epochs 50 --batch_size 32 --lr 6e-4 --head_lr 3e-3 \
    --backbone_lr_mult 0.1 --weight_decay 0.05 --warmup_steps 200 \
    --label_smoothing 0.1 --dropout 0.2 --gradient_accumulation 2 \
    --use_amp --rc_aug \
    --focal_gamma 2.0 \
    --ema_decay 0.999 --ema_eval \
    --use_tta --n_tta 5 \
    --sgdr_t0 0 --sgdr_t_mult 1 \
    --early_stop_patience 5 --early_stop_min_delta 0.001 \
    --data_path "${DATA_PATH}" --pretrained_path "${TINY_CKPT}" \
    --output_dir "${PROJECT_ROOT}/checkpoints_enhanced/ablation_no_sgdr" \
    2>&1 | tee "${LOG_DIR}/ablation_no_sgdr.log"

echo " [Step 5] 消融实验完成"

# ============================================================================
# 汇总结果
# ============================================================================
echo ""
echo "=========================================="
echo " 所有实验完成！"
echo "=========================================="
echo "训练日志: ${LOG_DIR}/"
echo "检查点: ${PROJECT_ROOT}/checkpoints_enhanced/"
echo ""
echo "运行时间: $(date)"
echo "=========================================="