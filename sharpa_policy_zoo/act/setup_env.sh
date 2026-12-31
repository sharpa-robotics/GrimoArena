#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Create sharpa_policy_zoo/act/.venv with the locked PyTorch stack.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --python 3.11
.venv/bin/python -c "import torch, torchvision; print('act environment ready; torch', torch.__version__, 'CUDA', torch.version.cuda)"
