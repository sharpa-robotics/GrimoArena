#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Create sharpa_policy_zoo/dm05/.venv with OpenDM and its pinned PyTorch / transformers stack.
# FlashAttention is not installed: training and serving default to SDPA attention.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --python 3.10
.venv/bin/python -c "import opendm, torch; print('dm05 environment ready; CUDA:', torch.cuda.is_available())"
echo "Next: .venv/bin/hf download Dexmal/DM05 --local-dir <base_dir>"
