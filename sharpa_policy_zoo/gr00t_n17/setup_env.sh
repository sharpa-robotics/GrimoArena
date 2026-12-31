#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Create a Python 3.12 environment for GR00T N1.7 with the pinned Isaac-GR00T source installed editable.
# Usage: bash setup_env.sh [venv dir] [Isaac-GR00T checkout dir]
# Defaults: sharpa_policy_zoo/gr00t_n17/.venv and sharpa_policy_zoo/gr00t_n17/Isaac-GR00T.
# FLASH_ATTN_WHEEL optionally names a prebuilt flash-attn wheel; without it the model uses PyTorch SDPA.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
venv="${1:-$here/.venv}"
src="${2:-$here/Isaac-GR00T}"
GR00T_COMMIT=7aa0bca50f1097f8b17f5c274c98264b72a1419f

[ -d "$src/.git" ] || git clone https://github.com/NVIDIA/Isaac-GR00T.git "$src"
git -C "$src" checkout --quiet "$GR00T_COMMIT"
uv venv --python 3.12 "$venv"
uv pip install --python "$venv/bin/python" -r "$here/requirements.txt"
uv pip install --python "$venv/bin/python" --no-deps -e "$src"
if [ -n "${FLASH_ATTN_WHEEL:-}" ]; then
    uv pip install --python "$venv/bin/python" --no-deps "$FLASH_ATTN_WHEEL"
fi
"$venv/bin/python" -c "
import torch, torchcodec.decoders, transformers, gr00t.experiment.experiment
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
echo "GR00T N1.7 environment ready: $venv ($src at $GR00T_COMMIT)"
