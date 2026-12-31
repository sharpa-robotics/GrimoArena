#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Check out MolmoAct2 at the pinned commit into .upstream/ and create sharpa_policy_zoo/molmoact2/.venv with its
# experiments package and the LeRobot copy it ships, both editable as MolmoAct2's experiments/README.md installs
# them. The checkout also provides the training launcher, launch_scripts/, which the package omits.
set -euo pipefail
cd "$(dirname "$0")"
molmoact2_commit="6070080a20321b4f498ab30f28e1d09ac465edb7"
if [ ! -d .upstream/.git ]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --quiet --filter=blob:none --no-checkout https://github.com/allenai/molmoact2 .upstream
fi
git -C .upstream fetch --quiet origin "${molmoact2_commit}" 2>/dev/null || true
GIT_LFS_SKIP_SMUDGE=1 git -C .upstream checkout --quiet --detach "${molmoact2_commit}"
test "$(git -C .upstream rev-parse HEAD)" = "${molmoact2_commit}"
uv sync --python 3.12
.venv/bin/python -c "import olmo, lerobot, torch, transformers; print('molmoact2 environment ready; torch', torch.__version__, 'CUDA', torch.version.cuda, 'transformers', transformers.__version__)"
echo "Next: download allenai/MolmoAct2"
