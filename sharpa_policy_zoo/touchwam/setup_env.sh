#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Check out TouchWAM at the pinned commit into .upstream/ and create sharpa_policy_zoo/touchwam/.venv with it
# (editable). The checkout also provides TouchWAM's training entry point, text-cache builder and Hydra configs,
# which the package omits.
set -euo pipefail
cd "$(dirname "$0")"
touchwam_commit="eda9ee6ad61f0fa2c826a9698b379dad883d8115"
if [ ! -d .upstream/.git ]; then
    git clone --quiet --filter=blob:none --no-checkout https://github.com/PhanesAI/TouchWAM .upstream
fi
git -C .upstream fetch --quiet origin "${touchwam_commit}" 2>/dev/null || true
git -C .upstream checkout --quiet --detach "${touchwam_commit}"
test "$(git -C .upstream rev-parse HEAD)" = "${touchwam_commit}"
uv sync --python 3.10
# DeepSpeed probes nvcc on import; runtime-only CUDA images have none (TouchWAM uses a torch optimizer).
DS_IGNORE_CUDA_DETECTION=1 .venv/bin/python -c "import deepspeed, touchwam, torch; print('touchwam environment ready; torch', torch.__version__, 'CUDA', torch.version.cuda, 'deepspeed', deepspeed.__version__)"
echo "Next: place TouchWAM-Pretrain (model.safetensors, config, tactile_encoder/) under \$SHARPA_BENCH_ROOT/pretrained/TouchWAM-Pretrain"
