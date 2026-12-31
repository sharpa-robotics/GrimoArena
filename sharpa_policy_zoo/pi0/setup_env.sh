#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Create sharpa_policy_zoo/pi0/.venv and apply the transformers patch openpi's PyTorch model requires.
set -euo pipefail
cd "$(dirname "$0")"
GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11
site_packages="$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')"
cp -r "${site_packages}/openpi/models_pytorch/transformers_replace/"* "${site_packages}/transformers/"
echo "pi0 environment ready: $(pwd)/.venv"
