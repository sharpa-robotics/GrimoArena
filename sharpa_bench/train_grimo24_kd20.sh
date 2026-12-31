#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Train LingBot-VLA, MolmoAct2, DP or ACT on the 24 Grimo tasks of grimo24_kd20_20261207 (mobile track) through
# sharpa_bench.launch. LingBot-VLA and MolmoAct2 train one model on all tasks, on 8 GPUs; DP (2 GPUs) and ACT (1 GPU)
# train one model per task, one after another on the visible GPUs. Only settings that differ from the policy's defaults
# or from configs/mobile.json are passed. Every policy trains on all 2400 sessions (100 per task) without validation
# sessions, as the other policies do.
#
#   MANIFESTS=<directory written by sharpa_bench.grimo24_kd20_manifests> \
#     bash sharpa_bench/train_grimo24_kd20.sh lingbot_vla|molmoact2
#   MANIFESTS=... CUDA_VISIBLE_DEVICES=0,1 bash sharpa_bench/train_grimo24_kd20.sh dp [T01 T02 ...]
#   MANIFESTS=... CUDA_VISIBLE_DEVICES=0 bash sharpa_bench/train_grimo24_kd20.sh act [T01 T02 ...]
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MANIFESTS:?set MANIFESTS to the output directory of sharpa_bench.grimo24_kd20_manifests}"
MANIFESTS=$(realpath "$MANIFESTS")
policy=${1:?usage: train_grimo24_kd20.sh lingbot_vla|molmoact2|dp|act [task ...]}
shift
if [ $# -gt 0 ]; then tasks=("$@"); else mapfile -t tasks < <(seq -f 'T%02g' 1 24); fi

launch() { # launch <gpus> <run name> <manifest> [policy train arguments ...]
    local gpus=$1 name=$2 manifest=$3
    shift 3
    .venv/bin/python -m sharpa_bench.launch train "$policy" --track mobile --gpus "$gpus" --name "$name" \
        --manifest "$MANIFESTS/$manifest.json" -- "$@"
}

raise_open_file_limit() { # the joint runs read 2400 sessions in many dataloader workers; the usual soft limit is 1024
    ulimit -n 1048576 2>/dev/null || ulimit -n "$(ulimit -Hn)"
}

case $policy in
lingbot_vla)
    # Every dataloader worker keeps one H5 file open per session.
    raise_open_file_limit
    launch 8 g24kd20_joint joint --max_steps 50495 # 5 epochs of 10099 steps
    ;;
molmoact2)
    raise_open_file_limit
    # 5 epochs of 2,585,500 samples at a global batch of 64; the cosine learning-rate schedule spans the same steps.
    launch 8 g24kd20_joint joint --max_duration 201992 --num_flow_timesteps 8
    ;;
dp)
    for task in "${tasks[@]}"; do
        launch 2 "g24kd20_${task}_h16e8" "$task"
    done
    ;;
act)
    for task in "${tasks[@]}"; do
        launch 1 "g24kd20_${task}" "$task"
    done
    ;;
*)
    echo "unknown policy $policy; expected lingbot_vla, molmoact2, dp or act" >&2
    exit 1
    ;;
esac
