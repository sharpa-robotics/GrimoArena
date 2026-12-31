#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Fine-tune GR00T N1.7 on a converted D01 dataset, following Isaac-GR00T's examples/finetune.sh recipe: frozen VLM,
# colour jitter, state dropout 0.2, quantile normalization, shortest image edge 256 with a 95% crop, lr 1e-4 with 5%
# warmup, global batch 640 x 100k steps.
# Usage: bash train.sh <track> <dataset dir> <base model dir> <output dir> [extra launch_finetune.py args]
# GR00T_SRC names the Isaac-GR00T checkout. The repository root must be on PYTHONPATH and the
# nvidia/Cosmos-Reason2-2B backbone resolvable through HF_HOME. TORCHRUN is the launcher with this node's
# arguments (default: torchrun --standalone on every GPU of this node) and NUM_GPUS the total number of training
# processes, which GR00T checks against the world size. GLOBAL_BATCH_SIZE (640), MAX_STEPS (100000) and
# SAVE_STEPS (10000) override the defaults.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
track="$1"; dataset="$2"; base="$3"; out="$4"; shift 4
num_gpus="${NUM_GPUS:-8}"
read -r -a launcher <<< "${TORCHRUN:-torchrun --standalone --nproc_per_node $num_gpus}"
# The policy server reads the raw tactile statistics next to the checkpoints.
mkdir -p "$out"
# Training runs from the GR00T checkout, so relative paths must be made absolute first. A base that is not a local
# directory stays as it is: it can be a Hugging Face model id.
out="$(cd "$out" && pwd)"
dataset="$(cd "$dataset" && pwd)"
if [ -d "$base" ]; then base="$(cd "$base" && pwd)"; fi
if [ -f "$dataset/meta/tactile_norm.json" ]; then cp "$dataset/meta/tactile_norm.json" "$out/"; fi
cd "${GR00T_SRC:?set GR00T_SRC to the Isaac-GR00T checkout}"
exec "${launcher[@]}" gr00t/experiment/launch_finetune.py \
    --base_model_path "$base" --dataset_path "$dataset" --embodiment_tag NEW_EMBODIMENT \
    --modality_config_path "$here/configs/d01_$track.py" --num_gpus "$num_gpus" --output_dir "$out" \
    --global_batch_size "${GLOBAL_BATCH_SIZE:-640}" --max_steps "${MAX_STEPS:-100000}" \
    --save_steps "${SAVE_STEPS:-10000}" --save_total_limit 10 \
    --learning_rate 1e-4 --warmup_ratio 0.05 --weight_decay 1e-5 --dataloader_num_workers 8 \
    --state_dropout_prob 0.2 --shortest_image_edge 256 --crop_fraction 0.95 \
    --color_jitter_params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 "$@"
