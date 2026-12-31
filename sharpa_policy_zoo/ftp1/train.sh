#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# FTP-1 fine-tuning on D01 zarr data (convert_dataset.py) with FTP-1's own trainer, one copy per node.
#
#   WORK_DIR=<run dir> DATASET=<zarr dir> WEIGHT=<ftp1_v0426_50kstep> bash sharpa_policy_zoo/ftp1/train.sh norm
#   WORK_DIR=<run dir> DATASET=<zarr dir> WEIGHT=<ftp1_v0426_50kstep> bash sharpa_policy_zoo/ftp1/train.sh train
#
# `norm` computes FTP-1's per-domain z-score statistics (10% sample) into $WORK_DIR/assets; run it once, on one
# node, before `train`. `train` writes $WORK_DIR/checkpoints/ftp1/$EXP_NAME/<step>/, each a servable checkpoint.
# Defaults are the D01 benchmark run (5 nodes x 8 A800, global batch 320, 5 epochs): FTP-1's UniVTAC post-training
# recipe (scripts_exp_zarr/univtac) with the batch scaled from 64 to 320 and the peak LR from 5e-5 to 1e-4 (square
# root scaling). STEPS defaults to EPOCHS x the dataset's rows / BATCH. Every variable below can be overridden.
# Nodes: NNODES/NODE_RANK/MASTER_ADDR/MASTER_PORT, or a cluster scheduler's WORLD_SIZE (nodes)/RANK/MASTER_ADDR/
# MASTER_PORT, as Alibaba Cloud PAI DLC sets them.
set -euo pipefail
ulimit -n 1048576 2>/dev/null || true
here="$(cd "$(dirname "$0")" && pwd)"
mode=${1:?usage: train.sh norm|train}
WORK_DIR=${WORK_DIR:?}; DATASET=${DATASET:?}
UPSTREAM=${UPSTREAM:-${SHARPA_POLICY_UPSTREAM:-$here/.upstream}}
PY=${PY:-$here/.venv/bin/python}
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-${SHARPA_BENCH_ROOT:-$HOME/sharpa_bench}/pretrained/openpi_data}
export HYDRA_FULL_ERROR=1
REPO_ID=${REPO_ID:-d01_grimo24}
DATASET_JSON=${DATASET_JSON:-$DATASET/dataset_config.json}
# Representation settings shared by the statistics and training.
REP=(--proprioception_pose_rep=relative --action_pose_rep=relative --proprioception_joint_rep=abs --action_joint_rep=mix)
COMMON=(ftp1 --repo_id=$REPO_ID --data.repo-id=$REPO_ID --dataset_config_path=$DATASET_JSON
  --checkpoint_base_dir=$WORK_DIR/checkpoints --assets_base_dir=$WORK_DIR/assets
  --use_val_dataset --create_train_val_split --val_ratio=0.0 --no-wandb_enabled --action_down_sample_steps=1
  --norm_type=zscore "${REP[@]}")
cd "$UPSTREAM"

if [ "$mode" = norm ]; then
  exec "$PY" -W ignore scripts/zarr_compute_norm_stats.py "${COMMON[@]}" --exp_name=${REPO_ID}_norm \
    --batch_size=256 --norm_sample_ratio=${NORM_RATIO:-0.1} --norm_batch_size=64 --norm_num_workers=${NORM_WORKERS:-12}
fi
[ "$mode" = train ] || { echo "unknown mode $mode (norm|train)"; exit 1; }

NNODES=${NNODES:-${WORLD_SIZE:-1}}; NODE_RANK=${NODE_RANK:-${RANK:-0}}
MASTER_ADDR=${MASTER_ADDR:-localhost}; MASTER_PORT=${MASTER_PORT:-29500}
# Some schedulers also export an elastic layout (PET_*) that torchrun would read; the arguments below describe the job.
for var in $(compgen -e | grep '^PET_' || true); do unset "$var"; done
GPUS_PER_NODE=${GPUS_PER_NODE:-$("$PY" -c "import torch; print(torch.cuda.device_count())")}
BATCH=${BATCH:-$((NNODES * GPUS_PER_NODE * 8))}; EPOCHS=${EPOCHS:-5}
if [ -z "${STEPS:-}" ]; then
  rows=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['rows'])" "$DATASET/conversion.json")
  STEPS=$(( (EPOCHS * rows + BATCH - 1) / BATCH ))
fi
EXP_NAME=${EXP_NAME:-d01_${EPOCHS}ep_b${BATCH}}
WEIGHT=${WEIGHT:?the FTP-1 base weights (ftp1_v0426_50kstep) or a checkpoint step directory}
LOG=${LOG:-100}; SAVE=${SAVE:-5000}; KEEP=${KEEP:-5000}; WORKERS=${WORKERS:-12}
WARMUP=${WARMUP:-500}; PEAK_LR=${PEAK_LR:-1e-4}; DECAY_LR=${DECAY_LR:-5e-6}; SEED=${SEED:-42}
RESUME=${RESUME:-false}; LOAD_OPT=${LOAD_OPT:-false}
if [ -z "${COMPILE:-}" ]; then
  command -v gcc > /dev/null && COMPILE=true || COMPILE=false  # torch.compile (triton) needs a C compiler
fi
if [ "$NNODES" -gt 1 ]; then
  RDZV=(--nnodes=$NNODES --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT)
else
  RDZV=(--standalone --nnodes=1)
fi
ARGS=("${COMMON[@]}" --exp_name=$EXP_NAME
  --batch_size=$BATCH --num_train_steps=$STEPS --log_interval=$LOG --val_interval=$((STEPS + 1))
  --save_interval=$SAVE --keep_period=$KEEP --num_workers=$WORKERS --val_num_workers=2
  --no-check_norm_params_snapshot --norm_image_tactile_mode=channel_wise
  --pytorch_training_precision=bfloat16 --model.state_input_mode=adarms --model.tactile_expert_variant=gemma_small
  --model.use_tactile_input
  --lr_schedule.warmup_steps=$WARMUP --lr_schedule.peak_lr=$PEAK_LR --lr_schedule.decay_steps=$STEPS
  --lr_schedule.decay_lr=$DECAY_LR --optimizer.b1=0.9 --optimizer.b2=0.95 --optimizer.eps=1e-8
  --optimizer.weight_decay=1e-10 --optimizer.clip_gradient_norm=1.0 --lr_decay_till_end --ema_decay=0.99
  --no-gradient_checkpointing_enable --model.tactile-tokenizer-config.no-load-t3-pretrained-checkpoint
  --pytorch_weight_path=$WEIGHT --seed=$SEED)
[ "$COMPILE" = true ] && ARGS+=(--use_torch_compile) || ARGS+=(--no-use_torch_compile)
[ "$RESUME" = true ] && ARGS+=(--resume)
[ "$LOAD_OPT" = true ] && ARGS+=(--load_optimizer_from_weight_path)
echo "$(date) $(hostname) node $NODE_RANK/$NNODES exp $EXP_NAME batch $BATCH steps $STEPS lr $PEAK_LR compile $COMPILE"
exec "$PY" -W ignore -m torch.distributed.run "${RDZV[@]}" --nproc_per_node=$GPUS_PER_NODE \
  scripts/zarr_train_ftp1_pytorch.py "${ARGS[@]}"
