#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Convert the JAX pi05_base checkpoint (the directory that contains params/) to PyTorch model.safetensors.
# Usage: [PYTHON=<pi0 env python>] convert_base_weights.sh <jax_checkpoint_dir> <output_dir>
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
exec bash "${here}/../pi0/convert_base_weights.sh" "$1" "$2" pi05_aloha
